/* Persistent packed DXBC cache for the D3D12 backend's generated guest shaders.
 *
 * Replaces per-shader _wfopen + triple BCrypt SHA-256 on every first-use in a
 * session with:
 *   - Single packed file on disk: dxbc_pack_v1.bin (loaded in one fread at init)
 *   - Fast dual 64-bit hash + open-addressed in-memory table (zero I/O on hit)
 *   - Seamless lazy migration from legacy <profile>_<sha256>.dxbc files
 *   - Periodic atomic flush (tmp + MoveFileExW) + atexit/shutdown persistence
 */
#ifndef RSX_D3D12_SHADER_CACHE_H
#define RSX_D3D12_SHADER_CACHE_H

#include <bcrypt.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define RSX_DXBC_DIGEST_SIZE 32
#define RSX_DXBC_LIMIT (4u * 1024u * 1024u)
#define RSX_DXBC_PACK_MAX_BYTES (256u * 1024u * 1024u)
#define RSX_DXBC_PACK_MAGIC "RSXDXBC1"
#define RSX_DXBC_PACK_VERSION 1u

typedef struct {
    unsigned char source[RSX_DXBC_DIGEST_SIZE];
    unsigned char bytecode[RSX_DXBC_DIGEST_SIZE];
    uint32_t size;
    char profile[8];
} rsx_dxbc_header;

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t count;
} rsx_dxbc_pack_hdr;

typedef struct {
    uint64_t h1;
    uint64_t h2;
    uint32_t hlsl_len;
    uint32_t size;
    uint32_t bc_hash;
    uint32_t reserved;
    char profile[8];
} rsx_dxbc_pack_entry_hdr;

typedef struct {
    uint64_t h1;
    uint64_t h2;
    uint32_t hlsl_len;
    uint32_t size;
    uint32_t bc_hash;
    uint8_t owned;
    char profile[8];
    uint8_t* data;
} rsx_dxbc_entry;

static INIT_ONCE rsx_dxbc_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION rsx_dxbc_cs;
static BCRYPT_ALG_HANDLE rsx_dxbc_sha256 = NULL;
static int rsx_dxbc_sha256_tried = 0;
static int rsx_dxbc_disk_enabled = 0;
static wchar_t rsx_dxbc_dir[MAX_PATH];
static wchar_t rsx_dxbc_pack_path[MAX_PATH];

static uint8_t* rsx_dxbc_pack_buf = NULL;
static rsx_dxbc_entry* rsx_dxbc_entries = NULL;
static uint32_t rsx_dxbc_entry_count = 0;
static uint32_t rsx_dxbc_entry_cap = 0;
static uint32_t* rsx_dxbc_ht = NULL;
static uint32_t rsx_dxbc_ht_cap = 0;
static uint32_t rsx_dxbc_dirty = 0;
static uint32_t rsx_dxbc_saved_kb = 0;
static ULONGLONG rsx_dxbc_last_flush = 0;
static LONG rsx_dxbc_closed = 0;
static LONG rsx_dxbc_flushing = 0;

static LONG rsx_dxbc_hits, rsx_dxbc_compiles, rsx_dxbc_writes;
static LONG rsx_dxbc_pack_hits, rsx_dxbc_legacy_hits;

static void rsx_dxbc_shutdown(void);

static void rsx_dxbc_hash_hlsl(const char* hlsl, size_t len, const char* profile,
                               uint64_t* out_h1, uint64_t* out_h2)
{
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    const size_t plen = profile ? strlen(profile) : 0;
    for (size_t i = 0; i < plen; i++) {
        const uint8_t c = (uint8_t)profile[i];
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 ^ ((uint64_t)c + i * 31ULL)) * 0xBF58476D1CE4E5B9ULL;
    }
    h1 ^= (uint64_t)len;
    h1 *= 1099511628211ULL;
    h2 ^= (uint64_t)len ^ 0x94D049BB133111EBULL;
    h2 *= 0xBF58476D1CE4E5B9ULL;

    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, hlsl + i, 8);
        h1 = (h1 ^ w) * 1099511628211ULL;
        h2 = (h2 ^ (w + (h2 >> 17))) * 0xBF58476D1CE4E5B9ULL;
        i += 8;
    }
    while (i < len) {
        const uint8_t c = (uint8_t)hlsl[i++];
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 ^ c) * 0xBF58476D1CE4E5B9ULL;
    }
    h2 ^= h2 >> 33;
    h2 *= 0xFF51AFD7ED558CCDULL;
    h2 ^= h2 >> 33;
    *out_h1 = h1;
    *out_h2 = h2;
}

static uint32_t rsx_dxbc_hash_bc(const void* data, uint32_t size)
{
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    uint32_t i = 0;
    while (i + 8u <= size) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211ULL;
        i += 8u;
    }
    while (i < size) {
        h = (h ^ p[i++]) * 1099511628211ULL;
    }
    return (uint32_t)(h ^ (h >> 32));
}

static int rsx_dxbc_ht_rehash_locked(uint32_t new_cap)
{
    uint32_t* ht = (uint32_t*)calloc(new_cap, sizeof(uint32_t));
    if (!ht) return 0;
    const uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0; i < rsx_dxbc_entry_count; i++) {
        uint32_t b = (uint32_t)(rsx_dxbc_entries[i].h1 ^ (rsx_dxbc_entries[i].h2 >> 17)) & mask;
        while (ht[b]) b = (b + 1u) & mask;
        ht[b] = i + 1u;
    }
    free(rsx_dxbc_ht);
    rsx_dxbc_ht = ht;
    rsx_dxbc_ht_cap = new_cap;
    return 1;
}

static int rsx_dxbc_find_locked(uint64_t h1, uint64_t h2, uint32_t hlsl_len, const char* profile)
{
    if (!rsx_dxbc_ht || !rsx_dxbc_ht_cap) return -1;
    const uint32_t mask = rsx_dxbc_ht_cap - 1u;
    uint32_t b = (uint32_t)(h1 ^ (h2 >> 17)) & mask;
    for (uint32_t step = 0; step < rsx_dxbc_ht_cap; step++) {
        uint32_t val = rsx_dxbc_ht[b];
        if (!val) return -1;
        const rsx_dxbc_entry* e = &rsx_dxbc_entries[val - 1u];
        if (e->h1 == h1 && e->h2 == h2 && e->hlsl_len == hlsl_len &&
            strncmp(e->profile, profile, sizeof(e->profile)) == 0) {
            return (int)(val - 1u);
        }
        b = (b + 1u) & mask;
    }
    return -1;
}

static int rsx_dxbc_insert_locked(uint64_t h1, uint64_t h2, uint32_t hlsl_len,
                                  const char* profile, uint8_t* data, uint32_t size,
                                  uint32_t bc_hash, uint8_t owned)
{
    if (rsx_dxbc_find_locked(h1, h2, hlsl_len, profile) >= 0) {
        if (owned) free(data);
        return 1;
    }
    if (rsx_dxbc_entry_count == rsx_dxbc_entry_cap) {
        uint32_t new_cap = rsx_dxbc_entry_cap ? (rsx_dxbc_entry_cap * 2u) : 1024u;
        rsx_dxbc_entry* arr = (rsx_dxbc_entry*)realloc(rsx_dxbc_entries,
                                                       (size_t)new_cap * sizeof(rsx_dxbc_entry));
        if (!arr) {
            if (owned) free(data);
            return 0;
        }
        rsx_dxbc_entries = arr;
        rsx_dxbc_entry_cap = new_cap;
    }
    if (!rsx_dxbc_ht || (rsx_dxbc_entry_count + 1u) * 2u > rsx_dxbc_ht_cap) {
        uint32_t new_ht = rsx_dxbc_ht_cap ? (rsx_dxbc_ht_cap * 2u) : 4096u;
        if (!rsx_dxbc_ht_rehash_locked(new_ht)) {
            if (owned) free(data);
            return 0;
        }
    }
    const uint32_t idx = rsx_dxbc_entry_count++;
    rsx_dxbc_entry* e = &rsx_dxbc_entries[idx];
    memset(e, 0, sizeof(*e));
    e->h1 = h1;
    e->h2 = h2;
    e->hlsl_len = hlsl_len;
    e->size = size;
    e->bc_hash = bc_hash;
    e->owned = owned;
    snprintf(e->profile, sizeof(e->profile), "%s", profile ? profile : "");
    e->data = data;

    const uint32_t mask = rsx_dxbc_ht_cap - 1u;
    uint32_t b = (uint32_t)(h1 ^ (h2 >> 17)) & mask;
    while (rsx_dxbc_ht[b]) b = (b + 1u) & mask;
    rsx_dxbc_ht[b] = idx + 1u;
    return 1;
}

static void rsx_dxbc_load_pack_locked(void)
{
    FILE* f = _wfopen(rsx_dxbc_pack_path, L"rb");
    if (!f) {
        fprintf(stderr, "[D3D12-DXBC] pack ready (fresh empty)\n");
        return;
    }
    fseek(f, 0, SEEK_END);
    long fsz_l = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz_l < (long)sizeof(rsx_dxbc_pack_hdr) || (uint64_t)fsz_l > RSX_DXBC_PACK_MAX_BYTES) {
        fclose(f);
        fprintf(stderr, "[D3D12-DXBC] pack ignored (bad size %ld)\n", fsz_l);
        return;
    }
    const size_t fsz = (size_t)fsz_l;
    uint8_t* buf = (uint8_t*)malloc(fsz);
    if (!buf || fread(buf, 1, fsz, f) != fsz) {
        free(buf);
        fclose(f);
        return;
    }
    fclose(f);

    rsx_dxbc_pack_hdr hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (memcmp(hdr.magic, RSX_DXBC_PACK_MAGIC, 8) != 0 || hdr.version != RSX_DXBC_PACK_VERSION) {
        free(buf);
        fprintf(stderr, "[D3D12-DXBC] pack ignored (bad header)\n");
        return;
    }

    size_t off = sizeof(hdr);
    uint32_t loaded = 0;
    for (uint32_t i = 0; i < hdr.count; i++) {
        if (off + sizeof(rsx_dxbc_pack_entry_hdr) > fsz) break;
        rsx_dxbc_pack_entry_hdr eh;
        memcpy(&eh, buf + off, sizeof(eh));
        off += sizeof(eh);
        if (eh.size < 32u || eh.size > RSX_DXBC_LIMIT || off + eh.size > fsz) break;
        uint8_t* data = buf + off;
        off += eh.size;
        if (memcmp(data, "DXBC", 4) != 0) continue;
        if (rsx_dxbc_hash_bc(data, eh.size) != eh.bc_hash) continue;
        eh.profile[sizeof(eh.profile) - 1] = '\0';
        if (rsx_dxbc_insert_locked(eh.h1, eh.h2, eh.hlsl_len, eh.profile,
                                   data, eh.size, eh.bc_hash, 0)) {
            loaded++;
        }
    }
    if (loaded > 0) {
        rsx_dxbc_pack_buf = buf;
        rsx_dxbc_saved_kb = (uint32_t)(fsz / 1024u);
        fprintf(stderr, "[D3D12-DXBC] pack ready (loaded %u shaders, %u KB from disk)\n",
                loaded, rsx_dxbc_saved_kb);
    } else {
        free(buf);
        fprintf(stderr, "[D3D12-DXBC] pack ready (fresh empty)\n");
    }
}

static BOOL CALLBACK rsx_dxbc_init(PINIT_ONCE once, PVOID parameter, PVOID* context)
{
    (void)once;
    (void)parameter;
    (void)context;
    InitializeCriticalSection(&rsx_dxbc_cs);
    rsx_dxbc_last_flush = GetTickCount64();
    atexit(rsx_dxbc_shutdown);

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

    int pcount = swprintf(rsx_dxbc_pack_path, MAX_PATH, L"%ls\\dxbc_pack_v1.bin", rsx_dxbc_dir);
    if (pcount <= 0 || pcount >= MAX_PATH) return TRUE;

    rsx_dxbc_disk_enabled = 1;
    EnterCriticalSection(&rsx_dxbc_cs);
    rsx_dxbc_load_pack_locked();
    LeaveCriticalSection(&rsx_dxbc_cs);
    return TRUE;
}

static int rsx_dxbc_digest_lazy(const void* data, ULONG size, unsigned char digest[RSX_DXBC_DIGEST_SIZE])
{
    EnterCriticalSection(&rsx_dxbc_cs);
    if (!rsx_dxbc_sha256_tried) {
        rsx_dxbc_sha256_tried = 1;
        if (BCryptOpenAlgorithmProvider(&rsx_dxbc_sha256, BCRYPT_SHA256_ALGORITHM, NULL, 0) < 0)
            rsx_dxbc_sha256 = NULL;
    }
    BCRYPT_ALG_HANDLE alg = rsx_dxbc_sha256;
    LeaveCriticalSection(&rsx_dxbc_cs);
    if (!alg) return 0;
    return BCryptHash(alg, NULL, 0, (PUCHAR)data, size, digest, RSX_DXBC_DIGEST_SIZE) >= 0;
}

static ID3DBlob* rsx_dxbc_load_legacy(const char* hlsl, size_t length, const char* profile,
                                      uint64_t h1, uint64_t h2)
{
    if (!rsx_dxbc_disk_enabled || length > UINT32_MAX) return NULL;
    unsigned char digest[RSX_DXBC_DIGEST_SIZE];
    if (!rsx_dxbc_digest_lazy(hlsl, (ULONG)length, digest)) return NULL;

    static const wchar_t hex[] = L"0123456789abcdef";
    wchar_t key[2 * RSX_DXBC_DIGEST_SIZE + 1];
    for (size_t i = 0; i < sizeof(digest); i++) {
        key[2 * i]     = hex[digest[i] >> 4];
        key[2 * i + 1] = hex[digest[i] & 15];
    }
    key[2 * RSX_DXBC_DIGEST_SIZE] = 0;

    wchar_t path[MAX_PATH];
    int count = swprintf(path, MAX_PATH, L"%ls\\%hs_%ls.dxbc", rsx_dxbc_dir, profile, key);
    if (count <= 0 || count >= MAX_PATH) return NULL;

    FILE* file = _wfopen(path, L"rb");
    if (!file) return NULL;

    rsx_dxbc_header header;
    ID3DBlob* blob = NULL;
    int valid = fread(&header, sizeof(header), 1, file) == 1 &&
        memcmp(header.source, digest, sizeof(header.source)) == 0 &&
        strncmp(header.profile, profile, sizeof(header.profile)) == 0 &&
        header.size >= 32u && header.size <= RSX_DXBC_LIMIT &&
        SUCCEEDED(D3DCreateBlob(header.size, &blob)) && blob;
    if (valid) {
        void* bytecode = blob->lpVtbl->GetBufferPointer(blob);
        valid = fread(bytecode, 1, header.size, file) == header.size &&
                memcmp(bytecode, "DXBC", 4) == 0;
    }
    fclose(file);
    if (!valid) {
        if (blob) blob->lpVtbl->Release(blob);
        return NULL;
    }

    uint8_t* copy = (uint8_t*)malloc(header.size);
    if (copy) {
        const void* bytecode = blob->lpVtbl->GetBufferPointer(blob);
        memcpy(copy, bytecode, header.size);
        const uint32_t bc_hash = rsx_dxbc_hash_bc(copy, header.size);
        EnterCriticalSection(&rsx_dxbc_cs);
        if (rsx_dxbc_insert_locked(h1, h2, (uint32_t)length, profile, copy, header.size, bc_hash, 1))
            rsx_dxbc_dirty++;
        LeaveCriticalSection(&rsx_dxbc_cs);
    }
    return blob;
}

static void rsx_dxbc_flush_unlocked(int wait_if_busy)
{
    if (!rsx_dxbc_disk_enabled || !rsx_dxbc_pack_path[0]) return;
    while (InterlockedCompareExchange(&rsx_dxbc_flushing, 1, 0) != 0) {
        if (!wait_if_busy) return;
        Sleep(1);
    }

    uint8_t* buf = NULL;
    size_t total_bytes = 0;
    uint32_t flushed_dirty = 0;

    EnterCriticalSection(&rsx_dxbc_cs);
    if (rsx_dxbc_dirty > 0) {
        flushed_dirty = rsx_dxbc_dirty;
        total_bytes = sizeof(rsx_dxbc_pack_hdr);
        for (uint32_t i = 0; i < rsx_dxbc_entry_count; i++)
            total_bytes += sizeof(rsx_dxbc_pack_entry_hdr) + rsx_dxbc_entries[i].size;
        buf = (uint8_t*)malloc(total_bytes);
        if (buf) {
            size_t off = 0;
            rsx_dxbc_pack_hdr hdr;
            memcpy(hdr.magic, RSX_DXBC_PACK_MAGIC, 8);
            hdr.version = RSX_DXBC_PACK_VERSION;
            hdr.count = rsx_dxbc_entry_count;
            memcpy(buf + off, &hdr, sizeof(hdr));
            off += sizeof(hdr);
            for (uint32_t i = 0; i < rsx_dxbc_entry_count; i++) {
                const rsx_dxbc_entry* e = &rsx_dxbc_entries[i];
                rsx_dxbc_pack_entry_hdr eh;
                memset(&eh, 0, sizeof(eh));
                eh.h1 = e->h1;
                eh.h2 = e->h2;
                eh.hlsl_len = e->hlsl_len;
                eh.size = e->size;
                eh.bc_hash = e->bc_hash;
                memcpy(eh.profile, e->profile, sizeof(eh.profile));
                memcpy(buf + off, &eh, sizeof(eh));
                off += sizeof(eh);
                memcpy(buf + off, e->data, e->size);
                off += e->size;
            }
        }
    }
    LeaveCriticalSection(&rsx_dxbc_cs);

    if (buf && total_bytes > 0) {
        wchar_t tmp_path[MAX_PATH];
        int n = swprintf(tmp_path, MAX_PATH, L"%ls.tmp", rsx_dxbc_pack_path);
        int wrote = 0;
        if (n > 0 && n < MAX_PATH) {
            FILE* f = _wfopen(tmp_path, L"wb");
            if (f) {
                int ok = (fwrite(buf, 1, total_bytes, f) == total_bytes);
                if (fclose(f) == 0 && ok &&
                    MoveFileExW(tmp_path, rsx_dxbc_pack_path, MOVEFILE_REPLACE_EXISTING)) {
                    wrote = 1;
                } else {
                    DeleteFileW(tmp_path);
                }
            }
        }
        free(buf);
        if (wrote) {
            EnterCriticalSection(&rsx_dxbc_cs);
            if (rsx_dxbc_dirty <= flushed_dirty)
                rsx_dxbc_dirty = 0;
            else
                rsx_dxbc_dirty -= flushed_dirty;
            rsx_dxbc_saved_kb = (uint32_t)(total_bytes / 1024u);
            rsx_dxbc_last_flush = GetTickCount64();
            LeaveCriticalSection(&rsx_dxbc_cs);
        }
    } else if (buf) {
        free(buf);
    }

    InterlockedExchange(&rsx_dxbc_flushing, 0);
}

static int rsx_dxbc_has_cached(const char* hlsl, size_t length, const char* profile)
{
    if (!hlsl || length > UINT32_MAX) return 0;
    InitOnceExecuteOnce(&rsx_dxbc_once, rsx_dxbc_init, NULL, NULL);
    if (InterlockedCompareExchange(&rsx_dxbc_closed, 0, 0)) return 0;
    uint64_t h1 = 0, h2 = 0;
    rsx_dxbc_hash_hlsl(hlsl, length, profile, &h1, &h2);
    EnterCriticalSection(&rsx_dxbc_cs);
    int idx = rsx_dxbc_find_locked(h1, h2, (uint32_t)length, profile);
    LeaveCriticalSection(&rsx_dxbc_cs);
    return idx >= 0;
}

static void rsx_dxbc_maybe_flush(void)
{
    if (InterlockedCompareExchange(&rsx_dxbc_closed, 0, 0)) return;
    if (!rsx_dxbc_disk_enabled || !rsx_dxbc_dirty) return;
    if (rsx_dxbc_dirty >= 32u || (GetTickCount64() - rsx_dxbc_last_flush) >= 3000ULL) {
        rsx_dxbc_flush_unlocked(0);
    }
}

static void rsx_dxbc_shutdown(void)
{
    if (InterlockedExchange(&rsx_dxbc_closed, 1)) return;
    rsx_dxbc_flush_unlocked(1);
    EnterCriticalSection(&rsx_dxbc_cs);
    for (uint32_t i = 0; i < rsx_dxbc_entry_count; i++) {
        if (rsx_dxbc_entries[i].owned) free(rsx_dxbc_entries[i].data);
    }
    free(rsx_dxbc_entries); rsx_dxbc_entries = NULL; rsx_dxbc_entry_count = 0; rsx_dxbc_entry_cap = 0;
    free(rsx_dxbc_ht);      rsx_dxbc_ht = NULL;      rsx_dxbc_ht_cap = 0;
    free(rsx_dxbc_pack_buf); rsx_dxbc_pack_buf = NULL;
    if (rsx_dxbc_sha256) {
        BCryptCloseAlgorithmProvider(rsx_dxbc_sha256, 0);
        rsx_dxbc_sha256 = NULL;
    }
    LeaveCriticalSection(&rsx_dxbc_cs);
}

static HRESULT rsx_compile_guest_shader(const char* hlsl, const char* name,
                                        const char* profile, ID3DBlob** blob, ID3DBlob** errors)
{
    const size_t length = strlen(hlsl);
    InitOnceExecuteOnce(&rsx_dxbc_once, rsx_dxbc_init, NULL, NULL);

    uint64_t h1 = 0, h2 = 0;
    rsx_dxbc_hash_hlsl(hlsl, length, profile, &h1, &h2);

    if (!InterlockedCompareExchange(&rsx_dxbc_closed, 0, 0) && length <= UINT32_MAX) {
        ID3DBlob* hit_blob = NULL;
        uint32_t hit_size = 0;
        EnterCriticalSection(&rsx_dxbc_cs);
        int idx = rsx_dxbc_find_locked(h1, h2, (uint32_t)length, profile);
        if (idx >= 0) {
            const rsx_dxbc_entry* e = &rsx_dxbc_entries[idx];
            hit_size = e->size;
            if (SUCCEEDED(D3DCreateBlob(hit_size, &hit_blob)) && hit_blob) {
                memcpy(hit_blob->lpVtbl->GetBufferPointer(hit_blob), e->data, hit_size);
            }
        }
        LeaveCriticalSection(&rsx_dxbc_cs);
        if (hit_blob) {
            *blob = hit_blob;
            *errors = NULL;
            InterlockedIncrement(&rsx_dxbc_pack_hits);
            InterlockedIncrement(&rsx_dxbc_hits);
            return S_OK;
        }

        ID3DBlob* legacy_blob = rsx_dxbc_load_legacy(hlsl, length, profile, h1, h2);
        if (legacy_blob) {
            *blob = legacy_blob;
            *errors = NULL;
            InterlockedIncrement(&rsx_dxbc_legacy_hits);
            InterlockedIncrement(&rsx_dxbc_hits);
            return S_OK;
        }
    }

    InterlockedIncrement(&rsx_dxbc_compiles);
    HRESULT hr = D3DCompile(hlsl, length, name, NULL, NULL, "main", profile, 0, 0, blob, errors);
    if (SUCCEEDED(hr) && *blob && !InterlockedCompareExchange(&rsx_dxbc_closed, 0, 0) &&
        length <= UINT32_MAX) {
        size_t size = (*blob)->lpVtbl->GetBufferSize(*blob);
        if (size >= 32u && size <= RSX_DXBC_LIMIT) {
            uint8_t* copy = (uint8_t*)malloc(size);
            if (copy) {
                memcpy(copy, (*blob)->lpVtbl->GetBufferPointer(*blob), size);
                const uint32_t bc_hash = rsx_dxbc_hash_bc(copy, (uint32_t)size);
                EnterCriticalSection(&rsx_dxbc_cs);
                if (rsx_dxbc_insert_locked(h1, h2, (uint32_t)length, profile,
                                           copy, (uint32_t)size, bc_hash, 1)) {
                    rsx_dxbc_dirty++;
                    InterlockedIncrement(&rsx_dxbc_writes);
                }
                LeaveCriticalSection(&rsx_dxbc_cs);
            }
        }
    }
    return hr;
}

static void rsx_dxbc_report(void)
{
    static LONG previous;
    LONG hits = InterlockedCompareExchange(&rsx_dxbc_hits, 0, 0);
    LONG compiles = InterlockedCompareExchange(&rsx_dxbc_compiles, 0, 0);
    if (hits + compiles == previous) return;
    previous = hits + compiles;
    fprintf(stderr, "[D3D12-DXBC] hits=%ld compiles=%ld writes=%ld pack_hits=%ld legacy=%ld pack_kb=%u\n",
            hits, compiles,
            InterlockedCompareExchange(&rsx_dxbc_writes, 0, 0),
            InterlockedCompareExchange(&rsx_dxbc_pack_hits, 0, 0),
            InterlockedCompareExchange(&rsx_dxbc_legacy_hits, 0, 0),
            rsx_dxbc_saved_kb);
}

#endif
