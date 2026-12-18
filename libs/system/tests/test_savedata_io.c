/* clang -std=gnu17 -I include libs/system/tests/test_savedata_io.c
 * -Wl,-dead_strip -o /tmp/test_savedata_io && /tmp/test_savedata_io */
#include "../cellSaveData.c"
#include <assert.h>
uint8_t* vm_base;
uint32_t ppu_vm_size;
int g_resv_store_active;
uint32_t g_ww_lo, g_ww_hi;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
int spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
void spu_coh_notify_write(uint32_t a) { (void)a; }
void spu_lockline_lock(void) {}
void spu_lockline_unlock(void) {}

ps3_guest_caller_fn g_ps3_guest_caller;
void ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*))
{
    (void)nid; (void)name; (void)fn;
    assert(0 && "unexpected HLE registration");
}


static unsigned step;
static int loading;
static int recreating;
static int end_in_stat;
static int fail_recreate;
static const char payload[] = "save round trip";
static void callback(u32 opd, u64 cb, u64 get, u64 set,
                     u64 a, u64 b, u64 c, u64 d, u64 e)
{
    assert(!a && !b && !c && !d && !e);
    if (opd == 0x800) {
        assert(vm_read32(cb + 16) == 7);
        vm_write32(cb + 16, 0xBEEF);
        vm_write32(set, 0x300); vm_write32(set + 8, 1);
    } else if (opd == 0x900) {
        assert(vm_read32(cb + 16) == 0xBEEF);
        assert(vm_read32(get + 4) == (loading || recreating ? 0 : 1));
        if (!loading) {
            strcpy((char*)vm_base + get + 64, "Save test");
            vm_write32(get + 64 + 1280, 0x1234);
            vm_write32(set, get + 64);
            if (recreating)
                vm_write32(set + 4, CELL_SAVEDATA_RECREATE_YES | 0x00010000u);
            if (end_in_stat) vm_write32(cb, CELL_SAVEDATA_CBRESULT_OK_LAST);
        } else {
            assert(strcmp((char*)vm_base + get + 64, "Save test") == 0);
            assert(vm_read32(get + 64 + 1280) == 0x1234);
            u32 n = vm_read32(get + 1632), list = vm_read32(get + 1636);
            assert(n == 2 && vm_read32(get + 1628) == 2);
            int found = 0, icon = 0;
            for (u32 i = 0; i < n; i++) {
                if (!strcmp((char*)vm_base + list + i * 56 + 40, "ICON0.PNG")) {
                    assert(vm_read32(list + i * 56) == CELL_SAVEDATA_FILETYPE_CONTENT_ICON0); icon = 1;
                }
                if (!strcmp((char*)vm_base + list + i * 56 + 40, "DATA.BIN")) {
                    assert(vm_read64(list + i * 56 + 8) == sizeof(payload)); found = 1;
                }
            }
            assert(found && icon);
        }
        vm_write32(cb + 16, 0xCAFE);
    } else {
        assert(opd == 0xA00);
        assert(vm_read32(cb + 16) == (step ? 0xCAFE + step : 0xCAFE));
        assert(vm_read32(get) == (step ? sizeof(payload) : 0));
        if (step == 1 && fail_recreate) {
            vm_write32(cb, CELL_SAVEDATA_CBRESULT_ERR_FAILURE);
            return;
        }
        if (step == 2) { vm_write32(cb, 1); step++; return; }
        vm_write32(set, loading ? 0 : 1);
        vm_write32(set + 8, step ? 2 : 1); /* ICON0 has no explicit filename. */
        if (!step) vm_write32(set + 28, 0x340);
        vm_write32(set + 36, sizeof(payload));
        vm_write32(set + 40, sizeof(payload));
        vm_write32(set + 44, loading ? 0x500 + step * 0x100 : 0x400);
        step++; vm_write32(cb + 16, 0xCAFE + step);
    }
}
int main(void)
{
#ifdef _WIN32
    char root[128];
    snprintf(root, sizeof(root), "ps3recomp-savedata-io-%lu", (unsigned long)GetCurrentProcessId());
    assert(HOST_MKDIR(root) == 0);
    vm_base = VirtualAlloc(NULL, 0x200000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    char root[] = "/tmp/ps3recomp-savedata-io-XXXXXX";
    assert(mkdtemp(root));
    vm_base = calloc(1, 0x200000);
#endif
    strcpy(s_save_root, root);
    assert(vm_base);
    assert(cellSaveData_set_scratch_region(0x100000, 0x20000) == CELL_OK);
    strcpy((char*)vm_base + 0x300, "TEST00000");
    strcpy((char*)vm_base + 0x340, "DATA.BIN");
    memcpy(vm_base + 0x400, payload, sizeof(payload));
    vm_write32(0x108, 0x300); vm_write32(0x200, 4); vm_write32(0x204, 2);
    g_ps3_guest_caller = callback;
    assert(cellSaveDataFixedSave2(0, (void*)0x100, (void*)0x200, (void*)0x800,
                                (void*)0x900, (void*)0xA00, 0, (void*)7) == CELL_OK);
    assert(step == 3);
    char path[256], bytes[sizeof(payload)];
    snprintf(path, sizeof(path), "%s/TEST00000/DATA.BIN", root);
    FILE* f = fopen(path, "rb"); assert(f);
    assert(fread(bytes, 1, sizeof(bytes), f) == sizeof(bytes)); fclose(f);
    assert(memcmp(bytes, payload, sizeof(payload)) == 0);
    loading = 1; step = 0;
    assert(cellSaveDataFixedLoad2(0, (void*)0x100, (void*)0x200, (void*)0x800,
                                (void*)0x900, (void*)0xA00, 0, (void*)7) == CELL_OK);
    assert(step == 3);
    assert(memcmp(vm_base + 0x500, payload, sizeof(payload)) == 0);
    assert(memcmp(vm_base + 0x600, payload, sizeof(payload)) == 0);

    char slot[256], old_path[256];
    snprintf(slot, sizeof(slot), "%s/TEST00000", root);
    snprintf(old_path, sizeof(old_path), "%s/OLD.BIN", slot);
    f = fopen(old_path, "wb"); assert(f);
    assert(fputc('x', f) == 'x' && fclose(f) == 0);
    loading = 0; recreating = 1; end_in_stat = 1; step = 0;
    assert(cellSaveDataFixedSave2(0, (void*)0x100, (void*)0x200, (void*)0x800,
                                (void*)0x900, (void*)0xA00, 0, (void*)7) == CELL_OK);
    HOST_STAT_T old_stat;
    assert(step == 0 && HOST_STAT(old_path, &old_stat) == 0);

    end_in_stat = 0; fail_recreate = 1;
    memset(vm_base + 0x400, 'X', sizeof(payload));
    assert(cellSaveDataFixedSave2(0, (void*)0x100, (void*)0x200, (void*)0x800,
                                (void*)0x900, (void*)0xA00, 0, (void*)7) == CELL_SAVEDATA_ERROR_CBRESULT);
    assert(HOST_STAT(old_path, &old_stat) == 0);
    f = fopen(path, "rb"); assert(f);
    assert(fread(bytes, 1, sizeof(bytes), f) == sizeof(bytes)); fclose(f);
    assert(memcmp(bytes, payload, sizeof(payload)) == 0);
    fail_recreate = 0; step = 0;
    assert(cellSaveDataFixedSave2(0, (void*)0x100, (void*)0x200, (void*)0x800,
                                (void*)0x900, (void*)0xA00, 0, (void*)7) == CELL_OK);
    assert(step == 3 && HOST_STAT(old_path, &old_stat) != 0);
    assert(remove(path) == 0);
    snprintf(path, sizeof(path), "%s/TEST00000/ICON0.PNG", root); assert(remove(path) == 0);
    snprintf(path, sizeof(path), "%s/TEST00000/PARAM.SFO", root); assert(remove(path) == 0);
    snprintf(path, sizeof(path), "%s/TEST00000", root); assert(HOST_RMDIR(path) == 0);

    const char* mlb_slot = "BCUS00236_FRAN_0000000000000001";
    snprintf(slot, sizeof(slot), "%s/%s", root, mlb_slot);
    assert(HOST_MKDIR(slot) == 0);
    CellSaveDataFileSet file = {0};
    file.fileOperation = CELL_SAVEDATA_FILEOP_WRITE;
    file.fileType = CELL_SAVEDATA_FILETYPE_SECUREFILE;
    file.fileSize = file.fileBufSize = sizeof(payload);
    file.fileBuf = (void*)payload;
    file.fileName = "S50000";
    assert(process_file_op(slot, &file) == sizeof(payload));
    file.fileName = "S123";
    assert(process_file_op(slot, &file) == sizeof(payload));
    assert(pfd_add(slot, "S456")); /* A missing payload doesn't hide the last complete write. */
    char preferred[CELL_SAVEDATA_FILENAME_SIZE] = {0};
    mlb15_latest_payload(slot, mlb_slot, preferred);
    assert(strcmp(preferred, "S123") == 0);
    CellSaveDataFileStat listed;
    assert(enumerate_save_files(slot, &listed, 1, preferred) == 1);
    assert(strcmp(listed.fileName, "S123") == 0);
    assert(enumerate_save_files(slot, &listed, 1, "") == 2);
    discard_save_directory(slot);

    assert(HOST_RMDIR(root) == 0);
#ifdef _WIN32
    assert(VirtualFree(vm_base, 0, MEM_RELEASE));
#else
    free(vm_base);
#endif
    puts("Save/load round trip, recreate rollback, and legacy save recovery passed");
}
