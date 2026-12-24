/* The legacy D3D12 path's texture cache, draw-drop and flip counters: draws
 * reach the backend before its pipeline is up, with a bad vertex count and
 * without vertex-program resources, and each is counted by reason.
 * D3D12_DROP_STATS_EVERY=<n> prints the line on the nth flip; unset, nothing
 * is printed. No window, GPU or game data.
 * python3 tools/test_d3d12_drop_stats.py */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../rsx_d3d12_backend.c"

/* The fixture uses a synthetic guest buffer for the texture cache check. */
u8* vm_base; u32 ppu_vm_size, ppu_hle_inject_base;
static void no_guest(const char* what) { fprintf(stderr, "FAIL fixture reached guest-side %s\n", what); exit(1); }
CellGcmDisplayInfo* cellGcmGetDisplayBufferByFlipIndex(u32 index) { (void)index; no_guest("display buffers"); return NULL; }
u32 cellGcmGetCurrentDisplayBufferId(void) { no_guest("display buffer id"); return 0; }
unsigned cellGcm_flip_request_count(void) { no_guest("flip count"); return 0; }
int cellGcm_current_scanout(u32* off, u32* pitch, u32* w, u32* h) { (void)off; (void)pitch; (void)w; (void)h; no_guest("scanout"); return 0; }
u32 cellGcmResolveOffset(u32 offset) { (void)offset; no_guest("offset"); return 0; }
static int s_test_resolve_override = 0;
static u32 s_test_resolve_ea = 0;
u32 cellGcmResolveLocated(int location, u32 offset)
{
    (void)location;
    if (s_test_resolve_override) return s_test_resolve_ea + offset;
    no_guest("located offset");
    return 0;
}
u32 cellGcmResolveIO(u32 offset) { (void)offset; no_guest("IO offset"); return 0; }
void cellGcmWriteRenderTargetRow(u32 ea, const u8* row, u32 bytes)
{
    (void)ea; (void)row; (void)bytes; no_guest("render target writeback");
}
u64 cellGcmLocalDmaStamp(u32 ea, u32 size)
{
    if (!vm_base || ea >= ppu_vm_size || size > ppu_vm_size - ea)
        no_guest("local memory writes");
    return 0;
}
void cellGcmEnableLocalDmaTracking(int enabled) { (void)enabled; }
int cellGcm_pop_surface_inval(u8* loc, u32* off, u32* size)
{
    no_guest("surface invalidation"); return 0;
}
u32 cellGcm_2d_write_gen(void) { no_guest("2D writes"); return 0; }
void cellGcm_gprof_take(u64* drain_ns, u64* wait_ns, u32* drain_calls, u32* vblank_now,
                        u32* flip_wait, u32* flip_notdue, u32* flips_done)
{
    no_guest("GCM profiling");
}
void spu_coh_gprof_take(unsigned long long* calls, unsigned long long* cont,
                        unsigned long long* sleeps, double* wait_sec)
{
    no_guest("SPU coherency profiling");
}
void cellSpurs_gprof_take(double* busy_sec, unsigned long long* runs, unsigned long long* idle_wakes)
{
    no_guest("SPURS profiling");
}
volatile int g_spu_edge_probe_enabled;
void spu_edge_probe_on_flip(void) { no_guest("Edge flip"); }
void spu_edge_probe_report_window(u32 frames, double wall_s, double spu_busy_s)
{
    no_guest("Edge profiling");
}
int cellGcmOffsetIsDisplay(u32 offset) { (void)offset; no_guest("display offset"); return 0; }
u32 rsx_find_vram_upload(u32 size) { (void)size; no_guest("vram upload"); return 0; }
void rsx_reset_upload_claims(void) { no_guest("upload claims"); }
u32 gcm_io_offset_to_ea(u32 offset) { (void)offset; no_guest("IO map"); return 0; }
void vm_write32(uint32_t a, uint32_t v) { (void)a; (void)v; no_guest("memory write"); }
void ps3_ms(const char* key) { (void)key; }
unsigned long long ps3_ms_now(void) { return 0; }

static int failures, checks;
#define CHECK(v, name) do { checks++; if (!(v)) { failures++; fprintf(stderr, "FAIL %s\n", name); } \
                            else fprintf(stderr, "ok   %s\n", name); } while (0)

int main(void)
{
    D3D12DrawRecord display = {0};
    display.vertex_count = 4;
    display.vp_w = 1280;
    display.vp_h = 720;
    display.tex[0].loc = 1;
    display.tex[0].fmt = 0xA5;
    display.tex[0].w = 2560;
    display.tex[0].h = 720;
    CHECK(is_display_resolve(&display, 0), "double-width loading screen resolve");
    CHECK(!is_display_resolve(&display, 1), "ignore secondary samplers");
    display.rt_off = 0x1110000;
    CHECK(!is_display_resolve(&display, 0), "do not intercept offscreen draws");
    display.rt_off = 0;
    display.tex[0].loc = 2;
    CHECK(!is_display_resolve(&display, 0), "do not intercept main memory");
    display.tex[0].loc = 1;
    display.tex[0].w = 1280;
    CHECK(!is_display_resolve(&display, 0), "do not intercept ordinary textures");

    D3D12DrawRecord slide = {0};
    slide.rt_off = 0x1110000u;
    slide.fp_addr = 0x1181u;
    slide.vertex_count = 6;
    slide.blend = 1;
    slide.tex[0].loc = 1;
    slide.tex[0].raw = 0x2290000u;
    slide.tex[0].fmt = 0x86;
    slide.tex[0].w = 1024;
    slide.tex[0].h = 512;
    CHECK(mlb_license_slide(&slide, 0), "license slide after skipping the movie");
    CHECK(!mlb_license_slide(&slide, 1), "secondary sampler still tracks uploads");
    slide.fp_addr = 0x1201u;
    CHECK(!mlb_license_slide(&slide, 0), "other shaders may reuse slide memory");
    slide.fp_addr = 0x1181u;
    slide.tex[0].raw = 0x58A6500u;
    CHECK(!mlb_license_slide(&slide, 0), "next UI image remains dynamic");

    /* A linear 256x256 team mask changes in the center of a row whose first
     * bytes and the texture's tail are unchanged. No SPU DMA touched it. */
    enum { mask_width = 256, mask_bytes = mask_width * mask_width, mask_ea = 128 };
    static u8 guest[mask_ea + mask_bytes];
    vm_base = guest;
    ppu_vm_size = sizeof guest;
    VPTexSlot mask = {.off = mask_ea, .fmt = 0xA1u};
    mask.csum = vp_tex_csum_bytes(mask.off, mask_bytes, mask.fmt);
    CHECK(vp_tex_source_unchanged(&mask, mask_bytes), "unchanged B8 mask is cached");
    guest[mask_ea + 100 * mask_width + 128] = 0xFF;
    CHECK(!vp_tex_source_unchanged(&mask, mask_bytes), "B8 mask changes between sparse samples invalidate the upload");
    mask.csum = vp_tex_csum_bytes(mask.off, mask_bytes, mask.fmt);
    CHECK(vp_tex_source_unchanged(&mask, mask_bytes), "updated B8 mask is cached");
    vm_base = NULL;
    ppu_vm_size = 0;

    /* Before the pipeline exists: both entry points drop as not_ready. */
    d3d12_draw_arrays(NULL, RSX_PRIMITIVE_TRIANGLES, 0, 3);
    d3d12_draw_indexed(NULL, RSX_PRIMITIVE_TRIANGLES, 0, 3);
    CHECK(s_d3d12_stats.calls == 2, "both draw entry points are counted");
    CHECK(s_d3d12_stats.drop[D3D12_DROP_NOT_READY] == 2, "draws before the pipeline drop as not_ready");

    /* A pipeline but an empty or oversized draw: bad_count. */
    static u8 mapped[64];
    s_d3d.pipeline_ready = 1; s_d3d.vb_mapped = mapped;
    d3d12_draw_arrays(NULL, RSX_PRIMITIVE_TRIANGLES, 0, 0);
    d3d12_draw_indexed(NULL, RSX_PRIMITIVE_TRIANGLES, 0, MAX_VERTICES + 1);
    CHECK(s_d3d12_stats.drop[D3D12_DROP_BAD_COUNT] == 2, "empty and oversized draws drop as bad_count");

    /* An indexed draw without vertex-program resources: no_vp_resources. */
    d3d12_draw_indexed(NULL, RSX_PRIMITIVE_TRIANGLES, 0, 3);
    CHECK(s_d3d12_stats.drop[D3D12_DROP_NO_VP_RESOURCES] == 1, "indexed draw without VP resources is counted");
    CHECK(s_d3d12_stats.calls == 5, "every call is counted once");
    s_d3d.pipeline_ready = 0; s_d3d.vb_mapped = NULL;

    /* GPU Edge host ring wraparound invalidates stale slots even when gen matches,
     * and sentinel draws must never fall through to raw index decoding. */
    {
        static EdgeHostSlot eg_slot_fix;
        eg_slot_fix.gen = 77u;
        eg_slot_fix.raw_seq_start = 100u;
        s_eg_raw_written = 100u + (u64)EDGE_HOST_RAW_BYTES;
        CHECK(edge_slot_raw_valid(&eg_slot_fix, 77u), "edge ring slot still valid right at capacity");
        s_eg_raw_written = 100u + (u64)EDGE_HOST_RAW_BYTES + 1u;
        CHECK(!edge_slot_raw_valid(&eg_slot_fix, 77u), "edge ring wraparound invalidates slot despite matching gen");
        s_eg_raw_written = 0u;

        static u8 eg_guest[256];
        memset(eg_guest, 0, sizeof(eg_guest));
        EdgeGpuSentinel sen = { EDGE_GPU_MAGIC, 0u, 99u, 64u, 0u };
        memcpy(eg_guest + 64u, &sen, sizeof(sen));
        vm_base = eg_guest;
        ppu_vm_size = sizeof(eg_guest);
        s_test_resolve_override = 1;
        s_test_resolve_ea = 0u;
        rsx_state st_sen = {0};
        st_sen.index_array_dma = 0u;
        st_sen.index_array_offset = 64u;
        CHECK(edge_try_draw_indexed(&st_sen, -1, 0xFFFFu, 0u, 3u) == 1,
              "sentinel draw is consumed even when edge_gpu/vs_idx unavailable");
        st_sen.index_array_offset = 0u;
        CHECK(edge_try_draw_indexed(&st_sen, -1, 0xFFFFu, 0u, 3u) == 0,
              "non-sentinel index buffer passes through normally");
        s_test_resolve_override = 0;
        vm_base = NULL;
        ppu_vm_size = 0;
    }

    /* Ignored Edge ring-buffer labels must short-circuit d3d12_sync_main_rts
     * only while the RSX is still targeting the same dirty sync RT. */
    {
        memset(s_main_rt_sync_ignore_mask, 0, sizeof(s_main_rt_sync_ignore_mask));
        s_d3d.initialized = 1;
        s_has_main_rt_draw = 1;
        s_has_sync_rt_draw = 1;
        s_dirty_sync_rt_off = 0x1000u;
        s_main_rt_sync_first = 0x1000u;
        s_main_rt_sync_end = 0x2000u;
        rsx_state st_sync = {0};
        st_sync.color_target = 1;
        st_sync.surface_color_dma[0] = 0xFEED0001u;
        st_sync.surface_color_offset[0] = 0x1000u;
        s_d3d.current_rsx_state = &st_sync;
        rsx_d3d12_backend_ignore_main_rt_sync_label(0x0F0u);
        CHECK(d3d12_main_rt_sync_label_ignored(0x0F0u) == 1,
              "ignored Edge ring label is skipped by sync_main_rts");
        CHECK(d3d12_main_rt_sync_label_ignored(0x480u) == 0,
              "non-ignored texture label is still checked by sync_main_rts");
        CHECK(d3d12_current_rt_matches_sync(0x1000u) == 1,
              "current RT matches dirty MAIN-RAM sync RT");
        /* Ensure d3d12_sync_main_rts returns early for ignored label while still on dirty sync RT. */
        s_d3d.draw_count = 1;
        d3d12_sync_main_rts(NULL, 0x0F0u);
        CHECK(s_sync_main_rts_flush == 0,
              "d3d12_sync_main_rts does not flush on ignored Edge ring label while still on sync RT");
        st_sync.surface_color_offset[0] = 0x2000u;
        CHECK(d3d12_current_rt_matches_sync(0x1000u) == 0,
              "switching surface offset no longer matches dirty sync RT");
        st_sync.surface_color_offset[0] = 0x1000u;
        st_sync.surface_color_dma[0] = 0xFEED0000u;
        CHECK(d3d12_current_rt_matches_sync(0x1000u) == 0,
              "switching surface DMA to local VRAM no longer matches dirty sync RT");
        st_sync.surface_color_dma[0] = 0xFEED0001u;
        st_sync.color_target = 0;
        CHECK(d3d12_current_rt_matches_sync(0x1000u) == 0,
              "disabling color target no longer matches dirty sync RT");
        s_d3d.current_rsx_state = NULL;
        s_d3d.draw_count = 0;
        s_has_main_rt_draw = 0;
        s_has_sync_rt_draw = 0;
        s_dirty_sync_rt_off = 0;
        s_main_rt_sync_first = 0;
        s_main_rt_sync_end = 0;
        s_d3d.initialized = 0;
        memset(s_main_rt_sync_ignore_mask, 0, sizeof(s_main_rt_sync_ignore_mask));
    }

    /* Async PSO skipping must stay restricted to backbuffer and full-res VRAM
     * scene targets so offscreen sky/cubemap baking draws are never dropped. */
    {
        s_d3d.guest_width = 1280u;
        s_d3d.guest_height = 720u;
        D3D12DrawRecord dr = {0};
        dr.rt_off = 0u;
        dr.rt_loc = 1u;
        dr.rt_w = 1280u;
        dr.rt_h = 720u;
        CHECK(d3d12_pso_async_rt_allowed(&dr) == 1,
              "async PSO allowed on backbuffer");
        dr.rt_off = 0x1110000u;
        CHECK(d3d12_pso_async_rt_allowed(&dr) == 1,
              "async PSO allowed on full-res VRAM scene RT");
        const u32 bake_w[] = {1024u, 1024u, 512u, 64u};
        const u32 bake_h[] = {512u, 1024u, 512u, 64u};
        for (int bi = 0; bi < 4; bi++) {
            dr.rt_w = bake_w[bi];
            dr.rt_h = bake_h[bi];
            CHECK(d3d12_pso_async_rt_allowed(&dr) == 0,
                  "async PSO disallowed on offscreen baking RT");
        }
        dr.rt_w = 1280u;
        dr.rt_h = 720u;
        dr.rt_loc = 2u;
        CHECK(d3d12_pso_async_rt_allowed(&dr) == 0,
              "async PSO disallowed on MAIN-RAM RT");
        dr.rt_loc = 1u;
        dr.rt_mrt_loc[0] = 2u;
        CHECK(d3d12_pso_async_rt_allowed(&dr) == 0,
              "async PSO disallowed when MRT0 targets MAIN-RAM");
        dr.rt_mrt_loc[0] = 0u;
        dr.no_color = 1u;
        CHECK(d3d12_pso_async_rt_allowed(&dr) == 0,
              "async PSO disallowed on depth-only draw");
        s_d3d.guest_width = 0u;
        s_d3d.guest_height = 0u;
    }

    /* Video-board readback range must default to synchronous readback (0.4.3
     * behavior) unless explicitly opted out via PS3RECOMP_MAIN_RB_SYNC=0. */
    CHECK(main_rt_force_sync() == 1,
          "main_rt_force_sync defaults to synchronous video-board readback");

    /* The report: the driver checks stdout for the line (or its absence). */
    s_d3d12_stats.flips = 1;
    d3d12_print_stats();
    fflush(stdout);
    fprintf(stderr, "%s (%d/%d)\n", failures ? "FAILED" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
