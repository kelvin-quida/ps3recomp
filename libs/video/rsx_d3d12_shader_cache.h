/* Persistent DXBC cache for the D3D12 backend's generated guest shaders. */
#ifndef RSX_D3D12_SHADER_CACHE_H
#define RSX_D3D12_SHADER_CACHE_H

#include <bcrypt.h>
#include <stdint.h>
#include <wchar.h>

#define RSX_DXBC_DIGEST_SIZE 32
#define RSX_DXBC_LIMIT (4u * 1024u * 1024u)

typedef struct {
    unsigned char source[RSX_DXBC_DIGEST_SIZE];
    unsigned char bytecode[RSX_DXBC_DIGEST_SIZE];
    uint32_t size;
    char profile[8];
} rsx_dxbc_header;

static INIT_ONCE rsx_dxbc_once = INIT_ONCE_STATIC_INIT;
static BCRYPT_ALG_HANDLE rsx_dxbc_sha256;
static wchar_t rsx_dxbc_dir[MAX_PATH];
static LONG rsx_dxbc_hits, rsx_dxbc_compiles, rsx_dxbc_writes;

static BOOL CALLBACK rsx_dxbc_init(PINIT_ONCE once, PVOID parameter, PVOID* context)
{
    (void)once;
    (void)parameter;
    (void)context;
    if (getenv("RSX_NO_SHADER_DISK_CACHE")) return TRUE;

    DWORD length = GetEnvironmentVariableW(L"RSX_SHADER_CACHE_DIR", rsx_dxbc_dir, MAX_PATH);
    if (length >= MAX_PATH) return TRUE;
    if (!length) {
        wchar_t local[MAX_PATH];
        length = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
        if (!length || length >= MAX_PATH) return TRUE;
        int count = swprintf(rsx_dxbc_dir, MAX_PATH, L"%ls\\ps3recomp-d3d12-dxbc-v1", local);
        if (count < 0 || count >= MAX_PATH) return TRUE;
    }
    if (!CreateDirectoryW(rsx_dxbc_dir, NULL) && GetLastError() != ERROR_ALREADY_EXISTS)
        return TRUE;
    DWORD attributes = GetFileAttributesW(rsx_dxbc_dir);
    if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY))
        return TRUE;
    if (BCryptOpenAlgorithmProvider(&rsx_dxbc_sha256, BCRYPT_SHA256_ALGORITHM, NULL, 0) < 0)
        rsx_dxbc_sha256 = NULL;
    return TRUE;
}

static int rsx_dxbc_digest(const void* data, ULONG size, unsigned char digest[RSX_DXBC_DIGEST_SIZE])
{
    return BCryptHash(rsx_dxbc_sha256, NULL, 0, (PUCHAR)data, size,
                      digest, RSX_DXBC_DIGEST_SIZE) >= 0;
}

static ID3DBlob* rsx_dxbc_load(const wchar_t* path, const unsigned char* source,
                              const char* profile)
{
    FILE* file = _wfopen(path, L"rb");
    if (!file) return NULL;
    rsx_dxbc_header header;
    ID3DBlob* blob = NULL;
    int valid = fread(&header, sizeof header, 1, file) == 1 &&
        memcmp(header.source, source, sizeof header.source) == 0 &&
        strncmp(header.profile, profile, sizeof header.profile) == 0 &&
        header.size >= 32 && header.size <= RSX_DXBC_LIMIT &&
        SUCCEEDED(D3DCreateBlob(header.size, &blob)) && blob;
    if (valid) {
        unsigned char digest[RSX_DXBC_DIGEST_SIZE];
        void* bytecode = blob->lpVtbl->GetBufferPointer(blob);
        valid = fread(bytecode, 1, header.size, file) == header.size &&
            memcmp(bytecode, "DXBC", 4) == 0 &&
            rsx_dxbc_digest(bytecode, header.size, digest) &&
            memcmp(digest, header.bytecode, sizeof digest) == 0;
    }
    fclose(file);
    if (valid) return blob;
    if (blob) blob->lpVtbl->Release(blob);
    return NULL;
}

static void rsx_dxbc_store(const wchar_t* path, const unsigned char* source,
                           const char* profile, ID3DBlob* blob)
{
    size_t size = blob->lpVtbl->GetBufferSize(blob);
    if (size < 32 || size > RSX_DXBC_LIMIT) return;
    void* bytecode = blob->lpVtbl->GetBufferPointer(blob);
    rsx_dxbc_header header = {0};
    memcpy(header.source, source, sizeof header.source);
    header.size = (uint32_t)size;
    snprintf(header.profile, sizeof header.profile, "%s", profile);
    if (!rsx_dxbc_digest(bytecode, header.size, header.bytecode)) return;

    wchar_t temp[MAX_PATH];
    if (!GetTempFileNameW(rsx_dxbc_dir, L"rsx", 0, temp)) return;
    FILE* file = _wfopen(temp, L"wb");
    if (file) {
        int written = fwrite(&header, sizeof header, 1, file) == 1 &&
                      fwrite(bytecode, 1, size, file) == size;
        if (fclose(file) == 0 && written && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING)) {
            InterlockedIncrement(&rsx_dxbc_writes);
            return;
        }
    }
    DeleteFileW(temp);
}

/* These guest shaders use the same entry point, flags and include policy.
 * Separate filenames per profile keep vertex and pixel bytecode distinct.
 * Bump the directory version if the fixed compile options or format change. */
static HRESULT rsx_compile_guest_shader(const char* hlsl, const char* name,
                                        const char* profile, ID3DBlob** blob, ID3DBlob** errors)
{
    const size_t length = strlen(hlsl);
    InitOnceExecuteOnce(&rsx_dxbc_once, rsx_dxbc_init, NULL, NULL);
    unsigned char digest[RSX_DXBC_DIGEST_SIZE];
    wchar_t path[MAX_PATH];
    int cacheable = 0;
    if (rsx_dxbc_sha256 && length <= UINT32_MAX && rsx_dxbc_digest(hlsl, (ULONG)length, digest)) {
        static const wchar_t hex[] = L"0123456789abcdef";
        wchar_t key[2 * RSX_DXBC_DIGEST_SIZE + 1];
        for (size_t i = 0; i < sizeof digest; i++) {
            key[2*i] = hex[digest[i] >> 4];
            key[2*i + 1] = hex[digest[i] & 15];
        }
        key[2 * RSX_DXBC_DIGEST_SIZE] = 0;
        int count = swprintf(path, MAX_PATH, L"%ls\\%hs_%ls.dxbc", rsx_dxbc_dir, profile, key);
        cacheable = count > 0 && count < MAX_PATH;
        if (cacheable) {
            *blob = rsx_dxbc_load(path, digest, profile);
            if (*blob) {
                *errors = NULL;
                InterlockedIncrement(&rsx_dxbc_hits);
                return S_OK;
            }
        }
    }

    InterlockedIncrement(&rsx_dxbc_compiles);
    HRESULT hr = D3DCompile(hlsl, length, name, NULL, NULL, "main", profile, 0, 0, blob, errors);
    if (cacheable && SUCCEEDED(hr) && *blob) rsx_dxbc_store(path, digest, profile, *blob);
    return hr;
}

static void rsx_dxbc_report(void)
{
    static LONG previous;
    LONG hits = InterlockedCompareExchange(&rsx_dxbc_hits, 0, 0);
    LONG compiles = InterlockedCompareExchange(&rsx_dxbc_compiles, 0, 0);
    if (hits + compiles == previous) return;
    previous = hits + compiles;
    fprintf(stderr, "[D3D12-DXBC] hits=%ld compiles=%ld writes=%ld\n", hits, compiles,
            InterlockedCompareExchange(&rsx_dxbc_writes, 0, 0));
}

#endif
