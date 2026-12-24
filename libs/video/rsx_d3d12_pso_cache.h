/* Persistent ID3D12PipelineLibrary disk cache for guest graphics PSOs. */
#ifndef RSX_D3D12_PSO_CACHE_H
#define RSX_D3D12_PSO_CACHE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define RSX_PSO_LIB_LIMIT (256u * 1024u * 1024u)

static ID3D12PipelineLibrary* s_pso_lib = NULL;
static void*                  s_pso_lib_blob = NULL; /* must outlive s_pso_lib */
static wchar_t                s_pso_cache_path[MAX_PATH];
static CRITICAL_SECTION       s_pso_lib_cs;
static INIT_ONCE              s_pso_lib_cs_once = INIT_ONCE_STATIC_INIT;
static volatile LONG          s_pso_flushing = 0;
static LONG                   s_pso_lib_hits = 0;
static LONG                   s_pso_lib_misses = 0;
static LONG                   s_pso_lib_stored = 0;
static LONG                   s_pso_lib_dirty = 0;
static size_t                 s_pso_lib_saved_bytes = 0;
static int                    s_pso_atexit_reg = 0;

static BOOL CALLBACK rsx_pso_cs_init(PINIT_ONCE once, PVOID param, PVOID* ctx)
{
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&s_pso_lib_cs);
    return TRUE;
}

static void rsx_pso_fnv_bytes(uint64_t* h1, uint64_t* h2, const void* data, size_t n)
{
    const unsigned char* p = (const unsigned char*)data;
    uint64_t a = *h1, b = *h2;
    for (size_t i = 0; i < n; i++) {
        uint64_t v = p[i];
        a = (a ^ v) * 1099511628211ULL;
        b = (b ^ (v + (i & 0xFFu))) * 14695981039346656037ULL;
        b ^= (b >> 33);
    }
    *h1 = a;
    *h2 = b;
}

static void rsx_pso_fnv_u64(uint64_t* h1, uint64_t* h2, uint64_t v)
{
    rsx_pso_fnv_bytes(h1, h2, &v, sizeof(v));
}

static void rsx_pso_cache_make_name(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* pd,
                                    wchar_t out[48])
{
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    rsx_pso_fnv_u64(&h1, &h2, 1ULL); /* key schema version */

    rsx_pso_fnv_u64(&h1, &h2, (uint64_t)pd->VS.BytecodeLength);
    if (pd->VS.pShaderBytecode && pd->VS.BytecodeLength)
        rsx_pso_fnv_bytes(&h1, &h2, pd->VS.pShaderBytecode, pd->VS.BytecodeLength);
    rsx_pso_fnv_u64(&h1, &h2, (uint64_t)pd->PS.BytecodeLength);
    if (pd->PS.pShaderBytecode && pd->PS.BytecodeLength)
        rsx_pso_fnv_bytes(&h1, &h2, pd->PS.pShaderBytecode, pd->PS.BytecodeLength);

    rsx_pso_fnv_u64(&h1, &h2, (uint64_t)pd->InputLayout.NumElements);
    for (UINT i = 0; i < pd->InputLayout.NumElements; i++) {
        const D3D12_INPUT_ELEMENT_DESC* el = &pd->InputLayout.pInputElementDescs[i];
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)el->Format << 32) | (uint64_t)el->AlignedByteOffset);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)el->SemanticIndex << 32) | (uint64_t)el->InputSlot);
    }

    rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)pd->BlendState.AlphaToCoverageEnable << 1) |
                              (uint64_t)pd->BlendState.IndependentBlendEnable);
    UINT nrt = pd->NumRenderTargets <= 8u ? pd->NumRenderTargets : 8u;
    rsx_pso_fnv_u64(&h1, &h2, (uint64_t)nrt);
    for (UINT i = 0; i < nrt; i++) {
        const D3D12_RENDER_TARGET_BLEND_DESC* rt = &pd->BlendState.RenderTarget[i];
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)rt->BlendEnable << 32) | (uint64_t)rt->RenderTargetWriteMask);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)rt->SrcBlend << 24) | ((uint64_t)rt->DestBlend << 16) |
                                  ((uint64_t)rt->BlendOp << 8) | (uint64_t)rt->SrcBlendAlpha);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)rt->DestBlendAlpha << 16) | (uint64_t)rt->BlendOpAlpha);
        rsx_pso_fnv_u64(&h1, &h2, (uint64_t)pd->RTVFormats[i]);
    }
    rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)pd->SampleMask << 32) | (uint64_t)pd->PrimitiveTopologyType);
    rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)pd->DSVFormat << 32) |
                              ((uint64_t)pd->SampleDesc.Count << 16) | (uint64_t)pd->SampleDesc.Quality);

    {
        const D3D12_RASTERIZER_DESC* rs = &pd->RasterizerState;
        uint32_t sb_bits = 0;
        float sb = rs->SlopeScaledDepthBias;
        memcpy(&sb_bits, &sb, sizeof(sb_bits));
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)rs->FillMode << 48) | ((uint64_t)rs->CullMode << 32) |
                                  ((uint64_t)rs->FrontCounterClockwise << 16) | (uint64_t)rs->DepthClipEnable);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)(uint32_t)rs->DepthBias << 32) | (uint64_t)sb_bits);
    }
    {
        const D3D12_DEPTH_STENCIL_DESC* ds = &pd->DepthStencilState;
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)ds->DepthEnable << 48) | ((uint64_t)ds->DepthWriteMask << 32) |
                                  ((uint64_t)ds->DepthFunc << 16) | (uint64_t)ds->StencilEnable);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)ds->StencilReadMask << 8) | (uint64_t)ds->StencilWriteMask);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)ds->FrontFace.StencilFailOp << 24) |
                                  ((uint64_t)ds->FrontFace.StencilDepthFailOp << 16) |
                                  ((uint64_t)ds->FrontFace.StencilPassOp << 8) |
                                  (uint64_t)ds->FrontFace.StencilFunc);
        rsx_pso_fnv_u64(&h1, &h2, ((uint64_t)ds->BackFace.StencilFailOp << 24) |
                                  ((uint64_t)ds->BackFace.StencilDepthFailOp << 16) |
                                  ((uint64_t)ds->BackFace.StencilPassOp << 8) |
                                  (uint64_t)ds->BackFace.StencilFunc);
    }

    swprintf(out, 48, L"g_%016llx_%016llx", (unsigned long long)h1, (unsigned long long)h2);
}

static void rsx_pso_cache_save_ex(int wait_if_busy)
{
    if (!s_pso_lib || !s_pso_cache_path[0]) return;
    while (InterlockedCompareExchange(&s_pso_flushing, 1, 0) != 0) {
        if (!wait_if_busy) return;
        Sleep(1);
    }

    InitOnceExecuteOnce(&s_pso_lib_cs_once, rsx_pso_cs_init, NULL, NULL);
    void* buf = NULL;
    SIZE_T sz = 0;
    LONG flushed_dirty = 0;

    EnterCriticalSection(&s_pso_lib_cs);
    if (s_pso_lib) {
        flushed_dirty = InterlockedCompareExchange(&s_pso_lib_dirty, 0, 0);
        if (flushed_dirty > 0) {
            sz = s_pso_lib->lpVtbl->GetSerializedSize(s_pso_lib);
            if (sz >= 16 && sz <= RSX_PSO_LIB_LIMIT) {
                buf = malloc(sz);
                if (buf && FAILED(s_pso_lib->lpVtbl->Serialize(s_pso_lib, buf, sz))) {
                    free(buf);
                    buf = NULL;
                }
            }
        }
    }
    LeaveCriticalSection(&s_pso_lib_cs);

    if (buf) {
        wchar_t dir[MAX_PATH];
        wcscpy_s(dir, MAX_PATH, s_pso_cache_path);
        wchar_t* slash = wcsrchr(dir, L'\\');
        if (slash) *slash = 0;

        wchar_t temp[MAX_PATH];
        if (GetTempFileNameW(dir, L"pso", 0, temp)) {
            FILE* f = _wfopen(temp, L"wb");
            if (f) {
                int ok = (fwrite(buf, 1, sz, f) == sz);
                if (fclose(f) == 0 && ok &&
                    MoveFileExW(temp, s_pso_cache_path, MOVEFILE_REPLACE_EXISTING)) {
                    EnterCriticalSection(&s_pso_lib_cs);
                    LONG cur = InterlockedCompareExchange(&s_pso_lib_dirty, 0, 0);
                    InterlockedExchange(&s_pso_lib_dirty, cur > flushed_dirty ? (cur - flushed_dirty) : 0);
                    s_pso_lib_saved_bytes = sz;
                    LeaveCriticalSection(&s_pso_lib_cs);
                } else {
                    DeleteFileW(temp);
                }
            } else {
                DeleteFileW(temp);
            }
        }
        free(buf);
    }

    InterlockedExchange(&s_pso_flushing, 0);
}

static void rsx_pso_cache_save(void)
{
    rsx_pso_cache_save_ex(1);
}

static void rsx_pso_cache_init(ID3D12Device* device)
{
    if (!device || s_pso_lib) return;
    InitOnceExecuteOnce(&s_pso_lib_cs_once, rsx_pso_cs_init, NULL, NULL);
    if (getenv("RSX_NO_PSO_DISK_CACHE")) {
        fprintf(stderr, "[D3D12-PSO] disk cache disabled by RSX_NO_PSO_DISK_CACHE\n");
        return;
    }

    wchar_t dir[MAX_PATH] = {0};
    DWORD len = GetEnvironmentVariableW(L"RSX_PSO_CACHE_DIR", dir, MAX_PATH);
    if (len >= MAX_PATH) return;
    if (!len) {
        wchar_t local[MAX_PATH] = {0};
        len = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
        if (!len || len >= MAX_PATH) return;
        int n = swprintf(dir, MAX_PATH, L"%ls\\ps3recomp-d3d12-pso-v1", local);
        if (n < 0 || n >= MAX_PATH) return;
    }
    if (!CreateDirectoryW(dir, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) return;
    int pn = swprintf(s_pso_cache_path, MAX_PATH, L"%ls\\pso_lib_v1.bin", dir);
    if (pn < 0 || pn >= MAX_PATH) { s_pso_cache_path[0] = 0; return; }

    ID3D12Device1* dev1 = NULL;
    if (FAILED(device->lpVtbl->QueryInterface(device, &IID_ID3D12Device1, (void**)&dev1)) || !dev1) {
        fprintf(stderr, "[D3D12-PSO] ID3D12Device1 unavailable; pipeline library disabled\n");
        return;
    }

    size_t loaded_bytes = 0;
    FILE* f = _wfopen(s_pso_cache_path, L"rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long flen = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (flen >= 16 && (size_t)flen <= RSX_PSO_LIB_LIMIT) {
            void* blob = malloc((size_t)flen);
            if (blob && fread(blob, 1, (size_t)flen, f) == (size_t)flen) {
                HRESULT hr = dev1->lpVtbl->CreatePipelineLibrary(
                    dev1, blob, (SIZE_T)flen, &IID_ID3D12PipelineLibrary, (void**)&s_pso_lib);
                if (SUCCEEDED(hr) && s_pso_lib) {
                    s_pso_lib_blob = blob;
                    loaded_bytes = (size_t)flen;
                    s_pso_lib_saved_bytes = loaded_bytes;
                } else {
                    free(blob);
                }
            } else {
                free(blob);
            }
        }
        fclose(f);
    }

    if (!s_pso_lib) {
        if (FAILED(dev1->lpVtbl->CreatePipelineLibrary(
                dev1, NULL, 0, &IID_ID3D12PipelineLibrary, (void**)&s_pso_lib))) {
            s_pso_lib = NULL;
        }
    }
    dev1->lpVtbl->Release(dev1);

    if (s_pso_lib) {
        if (!s_pso_atexit_reg) {
            s_pso_atexit_reg = 1;
            atexit(rsx_pso_cache_save);
        }
        if (loaded_bytes)
            fprintf(stderr, "[D3D12-PSO] library ready (loaded %zu KB from disk)\n", loaded_bytes >> 10);
        else
            fprintf(stderr, "[D3D12-PSO] library ready (fresh empty)\n");
    } else {
        fprintf(stderr, "[D3D12-PSO] CreatePipelineLibrary failed; cache disabled\n");
    }
}

static HRESULT rsx_pso_cache_try_load_graphics(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* pd,
                                               ID3D12PipelineState** out_pso)
{
    if (!s_pso_lib || !pd || !out_pso) return E_FAIL;
    InitOnceExecuteOnce(&s_pso_lib_cs_once, rsx_pso_cs_init, NULL, NULL);
    wchar_t name[48];
    rsx_pso_cache_make_name(pd, name);
    EnterCriticalSection(&s_pso_lib_cs);
    HRESULT hr_load = s_pso_lib
        ? s_pso_lib->lpVtbl->LoadGraphicsPipeline(
              s_pso_lib, name, pd, &IID_ID3D12PipelineState, (void**)out_pso)
        : E_FAIL;
    LeaveCriticalSection(&s_pso_lib_cs);
    if (SUCCEEDED(hr_load) && *out_pso) {
        InterlockedIncrement(&s_pso_lib_hits);
        return S_OK;
    }
    return E_FAIL;
}

static HRESULT rsx_pso_cache_create_graphics(ID3D12Device* device,
                                             const D3D12_GRAPHICS_PIPELINE_STATE_DESC* pd,
                                             ID3D12PipelineState** out_pso)
{
    wchar_t name[48];
    int have_name = 0;
    if (s_pso_lib) {
        InitOnceExecuteOnce(&s_pso_lib_cs_once, rsx_pso_cs_init, NULL, NULL);
        rsx_pso_cache_make_name(pd, name);
        have_name = 1;
        EnterCriticalSection(&s_pso_lib_cs);
        HRESULT hr_load = s_pso_lib
            ? s_pso_lib->lpVtbl->LoadGraphicsPipeline(
                  s_pso_lib, name, pd, &IID_ID3D12PipelineState, (void**)out_pso)
            : E_FAIL;
        LeaveCriticalSection(&s_pso_lib_cs);
        if (SUCCEEDED(hr_load) && *out_pso) {
            InterlockedIncrement(&s_pso_lib_hits);
            return S_OK;
        }
        InterlockedIncrement(&s_pso_lib_misses);
    }

    HRESULT hr = device->lpVtbl->CreateGraphicsPipelineState(
        device, pd, &IID_ID3D12PipelineState, (void**)out_pso);
    if (SUCCEEDED(hr) && *out_pso && s_pso_lib && have_name) {
        EnterCriticalSection(&s_pso_lib_cs);
        HRESULT hr_store = s_pso_lib
            ? s_pso_lib->lpVtbl->StorePipeline(s_pso_lib, name, *out_pso)
            : E_FAIL;
        LeaveCriticalSection(&s_pso_lib_cs);
        if (SUCCEEDED(hr_store)) {
            InterlockedIncrement(&s_pso_lib_stored);
            InterlockedIncrement(&s_pso_lib_dirty);
        }
    }
    return hr;
}

static void rsx_pso_cache_maybe_flush(void)
{
    static ULONGLONG s_last_flush = 0;
    LONG dirty = InterlockedCompareExchange(&s_pso_lib_dirty, 0, 0);
    if (dirty <= 0) return;
    ULONGLONG now = GetTickCount64();
    if (dirty >= 32 || (now - s_last_flush) >= 3000ull) {
        s_last_flush = now;
        rsx_pso_cache_save_ex(0);
    }
}

static void rsx_pso_cache_report(void)
{
    static LONG prev = -1;
    LONG hits = InterlockedCompareExchange(&s_pso_lib_hits, 0, 0);
    LONG misses = InterlockedCompareExchange(&s_pso_lib_misses, 0, 0);
    if (hits + misses == prev) return;
    prev = hits + misses;
    fprintf(stderr, "[D3D12-PSO] lib_hits=%ld lib_misses=%ld stored=%ld saved_kb=%zu\n",
            hits, misses,
            InterlockedCompareExchange(&s_pso_lib_stored, 0, 0),
            s_pso_lib_saved_bytes >> 10);
}

static void rsx_pso_cache_shutdown(void)
{
    rsx_pso_cache_save_ex(1);
    InitOnceExecuteOnce(&s_pso_lib_cs_once, rsx_pso_cs_init, NULL, NULL);
    EnterCriticalSection(&s_pso_lib_cs);
    if (s_pso_lib) {
        s_pso_lib->lpVtbl->Release(s_pso_lib);
        s_pso_lib = NULL;
    }
    if (s_pso_lib_blob) {
        free(s_pso_lib_blob);
        s_pso_lib_blob = NULL;
    }
    LeaveCriticalSection(&s_pso_lib_cs);
}

#endif
