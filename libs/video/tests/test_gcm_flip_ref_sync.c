/* Regression tests for DisplayFlip / SetFlipImmediate dedup and FIFO
 * SET_REFERENCE <-> USER_COMMAND ordering + poll visibility.
 *
 * Covers the mid-game hang where:
 *   1. cellGcmResetFlipStatus() + cellGcmSetFlipImmediate(bufferId) with
 *      bufferId == s_current_display_buffer_id (e.g. initial buffer 0 or a
 *      retry after the prepared flip was consumed) dropped the flip when
 *      GCM_PREPARE_FLIP_ONLY=1.
 *   2. FIFO USER_COMMAND fired ahead of its preceding NV406E_SET_REFERENCE, or
 *      subsequent ref polls / FIFO drains overwrote ctrl->ref before the
 *      woken condvar equality-waiter observed it.
 *   3. jump-park FIFO resync rescued fences and usercmds out of order.
 */
#include "../cellGcmSys.c"
#include "../rsx_tiling.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t* vm_base;
uint64_t ps3_system_time_us(void) { return 0; }
uint32_t ppu_vm_size;
int g_resv_store_active;
uint32_t g_ww_lo, g_ww_hi;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
int spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
void spu_coh_notify_write(uint32_t a) { (void)a; }
void spu_lockline_lock(void) {}
void spu_lockline_unlock(void) {}
int spu_taskset_round_busy(uint32_t* ts, uint32_t* tid) { (void)ts; (void)tid; return 0; }
ps3_guest_caller_fn g_ps3_guest_caller;
PPU_THREAD_LOCAL ppu_context* g_active_ctx;
u32 g_rsx_last_reference;
void (*g_spu_put_hook)(uint32_t ea, uint32_t size);
void rsx_raise_user_cmd(uint32_t arg) { (void)arg; }
void ppu_dump_bctrl_ring(uint32_t n, const char* why) { (void)n; (void)why; }
void ppu_dump_guest_stack(ppu_context* c, const char* why) { (void)c; (void)why; }
void rsx_state_init(rsx_state* state) { (void)state; }
int  rsx_process_method(rsx_state* state, u32 method, u32 data)
{
    (void)state;
    if (method == 0x0050u) g_rsx_last_reference = data;
    return 0;
}
int  rsx_process_vp_run(rsx_state* state, u32 method, const u8* src, u32 count)
{ (void)state; (void)method; (void)src; (void)count; return 0; }
int  rsx_draw_engine_enabled(void) { return 0; }
rsx_backend* rsx_get_backend(void) { return NULL; }
void rsx_draw_engine_method(u32 method, u32 arg) { (void)method; (void)arg; }
void rsx_draw_engine_note_flip(u32 buffer_id) { (void)buffer_id; }
void rsx_draw_engine_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                        u32 pitch, u32 width, u32 height)
{ (void)buffer_id; (void)location; (void)offset; (void)pitch; (void)width; (void)height; }
void rsx_draw_engine_guest_read(u32 l, u32 o, u32 p, u32 w, u32 h) { (void)l; (void)o; (void)p; (void)w; (void)h; }
void rsx_draw_engine_guest_wrote(u32 l, u32 o, u32 p, u32 w, u32 h) { (void)l; (void)o; (void)p; (void)w; (void)h; }
int  rsx_live_draw_enabled(void) { return 0; }
void rsx_live_draw_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                      u32 pitch, u32 width, u32 height)
{ (void)buffer_id; (void)location; (void)offset; (void)pitch; (void)width; (void)height; }
void rsx_live_draw_method(u32 method, u32 arg) { (void)method; (void)arg; }
int  rsx_live_draw_blit(u32 a, u32 b, u32 c, u32 d, u32 e, u32 f, u32 w, u32 h)
{ (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)w; (void)h; return 0; }
void rsx_live_draw_note_resolve(u32 a, u32 b, u32 c, u32 d) { (void)a; (void)b; (void)c; (void)d; }
int  rsx_live_draw_resolve_blit(u32 a, u32 b, u32 c, u32 d, u32 e, u32 f, u32 g, u32 h,
                                u32 i, u32 j, u32 k, u32 l)
{ (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; (void)k; (void)l; return 0; }

#define IO_ADDR  0x00100000u
#define IO_SIZE  0x00100000u
#define CMD_SIZE 0x00010000u

static uint32_t g_heap = 0x00800000u;
static u32 host_alloc(u32 size, u32 align)
{
    if (!align) align = 4;
    g_heap = (g_heap + align - 1u) & ~(align - 1u);
    u32 r = g_heap;
    g_heap += size;
    return r;
}
static void host_w32(u32 ea, u32 v) { vm_write32(ea, v); }

static void test_setenv(const char* name, const char* value)
{
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

static u64 g_fake_ns = 100000000ull;
static u64 fake_clock_ns(void) { return g_fake_ns; }

static u32 g_user_opd = 0;
static u32 g_flip_opd = 0;
static int g_flip_calls = 0;
typedef struct {
    u32 cmd;
    u32 ref_seen;
} UcmdEvent;
static UcmdEvent g_ucmd_log[32];
static int g_ucmd_count = 0;

static void fake_guest_caller(uint32_t opd_addr,
                              uint64_t arg0, uint64_t arg1,
                              uint64_t arg2, uint64_t arg3,
                              uint64_t arg4, uint64_t arg5,
                              uint64_t arg6, uint64_t arg7)
{
    (void)arg1; (void)arg2; (void)arg3; (void)arg4; (void)arg5; (void)arg6; (void)arg7;
    if (opd_addr == g_flip_opd) {
        g_flip_calls++;
    } else if (opd_addr == g_user_opd) {
        if (g_ucmd_count < 32) {
            g_ucmd_log[g_ucmd_count].cmd = (u32)arg0;
            g_ucmd_log[g_ucmd_count].ref_seen = vm_read32(GCM_CONTROL_GUEST_ADDR + 8);
            g_ucmd_count++;
        }
    }
}

static int g_fails = 0;
static void check(int ok, const char* what)
{
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    g_fails += !ok;
}

static u32 emit_cmd(u32 io, u32 word, u32 data)
{
    vm_write32(IO_ADDR + io, word);
    vm_write32(IO_ADDR + io + 4, data);
    return io + 8;
}

static u32 run_until_put_or_park(u32 target_io)
{
    for (int pass = 0; pass < 32 && s_fifo_getoff != target_io; pass++)
        cellGcm_rsx_process_fifo();
    return s_fifo_getoff;
}

int main(int argc, char** argv)
{
    const int prepare_only = !(argc > 1 && strcmp(argv[1], "default") == 0);
    test_setenv("GCM_PREPARE_FLIP_ONLY", prepare_only ? "1" : NULL);
    test_setenv("PS3RECOMP_GCM_FLIP_PACING", "fixed");
    test_setenv("GCM_FLIPCB_ONTICK", "1");
    test_setenv("GCM_PARK_GRACE_MS", "0");
    setvbuf(stdout, NULL, _IONBF, 0);

    const uint32_t vm_size = ppu_hle_inject_base + 0x10000u;
    vm_base = (uint8_t*)calloc(1, vm_size);
    if (!vm_base) { puts("FAIL: guest VM alloc"); return 1; }
    ppu_vm_size = vm_size;

    s_ref_clock = fake_clock_ns;
    g_ps3_guest_caller = fake_guest_caller;

    u32 ctx_out = host_alloc(4, 4);
    (void)cellGcmSetupContext(ctx_out, CMD_SIZE, IO_SIZE, IO_ADDR, host_alloc, host_w32);
    const u32 ctx = vm_read32(ctx_out);
    const u32 ctrl = (u32)(uintptr_t)cellGcmGetControlRegister();
    s_fifo_getoff = 0;
    vm_write32(ctrl + 0, 0);
    vm_write32(ctrl + 4, 0);

    g_user_opd = host_alloc(16, 4);
    vm_write32(g_user_opd, 0x00010000u);
    g_flip_opd = host_alloc(16, 4);
    vm_write32(g_flip_opd, 0x00010100u);
    cellGcmSetUserHandler((CellGcmUserHandler)(uintptr_t)g_user_opd);
    cellGcmSetFlipHandler((CellGcmFlipHandler)(uintptr_t)g_flip_opd);

    for (u32 id = 0; id < 3; id++)
        s_display_buffer_set[id] = 1;
    (void)GCM_PENDING_TAKE();

    /* 1. Initial flip with bufferId = 0 matching initial s_current_display_buffer_id */
    cellGcmResetFlipStatus();
    check(cellGcmSetFlipImmediate(0) == CELL_OK, "SetFlipImmediate(0) returns CELL_OK");
    cellGcm_request_tick();
    ppu_gcm_pump();
    check(g_flip_calls == 1 && cellGcmGetFlipStatus() == CELL_GCM_FLIP_STATUS_DONE,
          "initial buffer 0 flip completes and invokes FlipHandler");

    /* 2. Retry flip with the same bufferId = 0 once no flip is pending */
    cellGcmResetFlipStatus();
    check(cellGcmSetFlipImmediate(0) == CELL_OK, "repeat SetFlipImmediate(0) returns CELL_OK");
    cellGcm_request_tick();
    ppu_gcm_pump();
    check(g_flip_calls == 2 && cellGcmGetFlipStatus() == CELL_GCM_FLIP_STATUS_DONE,
          "repeat same-buffer SetFlipImmediate(0) is not dropped");

    /* 3. SetPrepareFlip(2) + duplicate SetFlipImmediate(2) dedups when pending */
    if (prepare_only) {
        cellGcmResetFlipStatus();
        check(cellGcmSetPrepareFlip((void*)(uintptr_t)ctx, 2) == 2,
              "SetPrepareFlip(2) returns prepared bufferId 2");
        check(cellGcmSetFlipImmediate(2) == CELL_OK,
              "first SetFlipImmediate(2) returns CELL_OK");
        check(cellGcmSetFlipImmediate(2) == CELL_OK,
              "duplicate SetFlipImmediate(2) while pending returns CELL_OK");
        cellGcm_request_tick();
        ppu_gcm_pump();
        cellGcm_request_tick();
        ppu_gcm_pump();
        check(g_flip_calls == 3 && cellGcmGetFlipStatus() == CELL_GCM_FLIP_STATUS_DONE,
              "prepare+duplicate SetFlipImmediate(2) fires FlipHandler only once while pending");
    }

    /* 4. Retry SetFlipImmediate(2) after gcm_flip_executed_take() consumed pending */
    cellGcmResetFlipStatus();
    check(cellGcmSetPrepareFlip((void*)(uintptr_t)ctx, 2) == 2,
          "re-arm SetPrepareFlip(2) returns bufferId 2");
    cellGcmResetFlipStatus();
    check(cellGcmSetFlipImmediate(2) == CELL_OK,
          "SetFlipImmediate(2) arms flip for buffer 2");
    check(gcm_flip_executed_take() == 1,
          "gcm_flip_executed_take consumes armed buffer 2 flip");
    cellGcmResetFlipStatus();
    check(cellGcmSetFlipImmediate(2) == CELL_OK,
          "post-consume retry SetFlipImmediate(2) returns CELL_OK");
    check(gcm_flip_executed_take() == 1,
          "post-consume retry SetFlipImmediate(2) re-arms pending flip for same buffer 2");
    (void)GCM_PENDING_TAKE();

    /* 5. Normal FIFO walk: SET_REFERENCE + multiple USER_COMMANDs + poll pacing */
    u32 io = 0x1000u;
    s_fifo_getoff = io;
    vm_write32(ctrl + 4, io);
    io = emit_cmd(io, 0x00040050u, 0x1111u);
    io = emit_cmd(io, 0x0004EB00u, 0xA1u);
    io = emit_cmd(io, 0x0004EB00u, 0xA2u);
    io = emit_cmd(io, 0x00040050u, 0x2222u);
    io = emit_cmd(io, 0x0004EB00u, 0xB1u);
    io = emit_cmd(io, 0x00040050u, 0x3333u);
    io = emit_cmd(io, 0x00040050u, 0x4444u);
    io = emit_cmd(io, 0x0004EB00u, 0xC1u);
    vm_write32(ctrl + 0, io);

    cellGcm_rsx_process_fifo();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x1111u && g_ucmd_count == 2 &&
          g_ucmd_log[0].cmd == 0xA1u && g_ucmd_log[0].ref_seen == 0x1111u &&
          g_ucmd_log[1].cmd == 0xA2u && g_ucmd_log[1].ref_seen == 0x1111u,
          "first fence 0x1111 reaches ctrl->ref before paired usercmds A1,A2 fire");

    g_fake_ns += 2500000ull; /* +2.5 ms (< GCM_REF_UCMD_GAP_NS 3 ms) */
    cellGcm_ref_on_poll();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x1111u && g_ucmd_count == 2,
          "ref 0x1111 stays visible under 2.5 ms polling after usercmd wake");

    g_fake_ns += 600000ull; /* total +3.1 ms >= GCM_REF_UCMD_GAP_NS */
    cellGcm_ref_on_poll();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x2222u && g_ucmd_count == 3 &&
          g_ucmd_log[2].cmd == 0xB1u && g_ucmd_log[2].ref_seen == 0x2222u,
          "after 3 ms window, 0x2222 publishes and wakes usercmd B1 seeing 0x2222");

    g_fake_ns += 3000000ull;
    cellGcm_ref_on_poll();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x3333u && g_ucmd_count == 3,
          "fence 0x3333 without usercmd publishes next without spuriously firing C1");

    g_fake_ns += 500000ull; /* +0.5 ms (< GCM_REF_MIN_GAP_NS 1 ms) */
    cellGcm_ref_on_poll();
    check(vm_read32(ctrl + 8) == 0x3333u,
          "non-usercmd fence 0x3333 still holds at least 1 ms visibility");

    g_fake_ns += 600000ull; /* total +1.1 ms >= GCM_REF_MIN_GAP_NS */
    cellGcm_ref_on_poll();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x4444u && g_ucmd_count == 4 &&
          g_ucmd_log[3].cmd == 0xC1u && g_ucmd_log[3].ref_seen == 0x4444u,
          "after 1 ms non-usercmd gap, 0x4444 publishes before C1 fires");

    /* 6. jump-park resync rescues fences + usercmds in exact FIFO order */
    g_fake_ns += 3000000ull;
    const u32 park_io = io;
    s_fifo_getoff = park_io;
    vm_write32(ctrl + 4, park_io);
    vm_write32(IO_ADDR + park_io, 0x20000000u | park_io); /* self-JUMP park */
    io = park_io + 4;
    io = emit_cmd(io, 0x00040050u, 0x5555u);
    io = emit_cmd(io, 0x0004EB00u, 0xD1u);
    io = emit_cmd(io, 0x00040050u, 0x6666u);
    io = emit_cmd(io, 0x0004EB00u, 0xD2u);
    vm_write32(IO_ADDR + io, 0);
    io += 4;
    vm_write32(ctrl + 0, io);

    cellGcm_rsx_process_fifo();
    check(s_fifo_getoff == park_io && vm_read32(ctrl + 8) == 0x4444u && g_ucmd_count == 4,
          "first pass pauses at self-JUMP park before rescuing");

    const u32 resync_get = run_until_put_or_park(io);
    ppu_gcm_pump();
    check(resync_get == io && vm_read32(ctrl + 8) == 0x5555u && g_ucmd_count == 5 &&
          g_ucmd_log[4].cmd == 0xD1u && g_ucmd_log[4].ref_seen == 0x5555u,
          "jump-park resync rescues 0x5555 before releasing D1 (0x6666/D2 still gated)");

    g_fake_ns += 3000000ull;
    cellGcm_ref_on_poll();
    ppu_gcm_pump();
    check(vm_read32(ctrl + 8) == 0x6666u && g_ucmd_count == 6 &&
          g_ucmd_log[5].cmd == 0xD2u && g_ucmd_log[5].ref_seen == 0x6666u,
          "second rescued fence 0x6666 publishes cleanly before D2 after 3 ms");

    /* 7. USER_COMMAND with empty fence queue fires immediately */
    io = emit_cmd(io, 0x0004EB00u, 0xE1u);
    vm_write32(ctrl + 0, io);
    cellGcm_rsx_process_fifo();
    ppu_gcm_pump();
    check(g_ucmd_count == 7 && g_ucmd_log[6].cmd == 0xE1u && g_ucmd_log[6].ref_seen == 0x6666u,
          "USER_COMMAND with empty fence queue fires immediately");

    printf("[gcm_flip_ref_sync %s] %s (%d failed)\n",
           prepare_only ? "prepare_only" : "default",
           g_fails ? "FAIL" : "PASS", g_fails);
    free(vm_base);
    return g_fails ? 1 : 0;
}
