/*
 * ps3recomp - Optional Sony Edge Geometry telemetry & offline capture probe.
 *
 * Targets jobmod_8985f4aa5d54_eF5B8 (overlay image_id = 204, entry PC = 0x135B8).
 * Disabled by default (g_spu_edge_probe_enabled == 0): costs one cold branch.
 *
 * Environment controls:
 *   EDGE_PROF=1           Emit lightweight per-window [EDGE-PROF] telemetry
 *                         (jobs/frame, time in module 204, avg verts/idx,
 *                          non-zero 47-opcode histogram) + cumulative summary.
 *   EDGE_DUMP=<dir>       Write offline .edgebin + .txt captures into <dir>
 *                         with entry/exit GPR+LS, VM opcodes, atomic ring
 *                         buffer (0x0E0A8) before/after snapshots, and DMA
 *                         GET/PUT + RSX patch before/after payloads.
 *   EDGE_DUMP_MAX=<N>     Max captures to write (default 16, max 256).
 *   EDGE_DUMP_MIN_VERTS=V Only dump jobs with num_verts >= V (default 1).
 *   EDGE_DUMP_SKIP=<N>    Skip first N qualifying jobs before capturing.
 */

#ifndef SPU_EDGE_PROBE_H
#define SPU_EDGE_PROBE_H

#include <stdint.h>
#include "spu_context.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPU_EDGE_OVERLAY_ID    204
#define SPU_EDGE_ENTRY_PC      0x135B8u
#define SPU_EDGE_VM_RET_PC     0x108E8u
#define SPU_EDGE_NUM_OPCODES   47u

extern volatile int g_spu_edge_probe_enabled;

static inline int spu_edge_probe_is_edge_active(const spu_context* ctx, uint32_t pc)
{
    uint32_t lsa = pc & SPU_LS_MASK;
    unsigned slot;
    if (ctx->resident_ovl == SPU_EDGE_OVERLAY_ID) return 1;
    for (slot = 0; slot < 4u; ++slot) {
        if (ctx->resident_code[slot].image_id == SPU_EDGE_OVERLAY_ID &&
            lsa >= ctx->resident_code[slot].lsa &&
            (lsa - ctx->resident_code[slot].lsa) < ctx->resident_code[slot].size) {
            return 1;
        }
    }
    return 0;
}

static inline int spu_edge_probe_owner_image(const spu_context* ctx, uint32_t pc)
{
    uint32_t lsa = pc & SPU_LS_MASK;
    unsigned slot;
    if (!ctx) return 0;
    for (slot = 0; slot < 4u; ++slot) {
        if (ctx->resident_code[slot].image_id &&
            lsa >= ctx->resident_code[slot].lsa &&
            (lsa - ctx->resident_code[slot].lsa) < ctx->resident_code[slot].size) {
            return ctx->resident_code[slot].image_id;
        }
    }
    if (ctx->resident_task) return ctx->resident_task;
    if (ctx->resident_ovl && lsa >= 0x4000u) return ctx->resident_ovl;
    return ctx->image_id;
}

void spu_edge_probe_init(void);
int  spu_edge_probe_in_job(void);
void spu_edge_probe_job_begin(spu_context* ctx);
void spu_edge_probe_on_branch(spu_context* ctx, uint32_t target_pc);
void spu_edge_probe_job_end(spu_context* ctx);
void spu_edge_probe_on_drain_return(spu_context* ctx, uint32_t return_pc);

void spu_edge_probe_pm_begin(int pm_image_id);
void spu_edge_probe_pm_end(void);
void spu_edge_probe_on_dispatch(spu_context* ctx, uint32_t target_pc);
void spu_edge_probe_on_irq(spu_context* ctx);
void spu_edge_probe_mod_atomic(spu_context* ctx, uint32_t cmd);
void spu_edge_probe_mod_dma(spu_context* ctx, uint32_t cmd, uint32_t ea, uint32_t size);

void spu_edge_probe_on_mfc_pre(spu_context* ctx, uint32_t cmd, uint32_t ea,
                               uint32_t lsa, uint32_t size, uint32_t tag,
                               const uint8_t* guest_mem_before);
void spu_edge_probe_on_mfc_post(spu_context* ctx, uint32_t cmd, uint32_t ea,
                                uint32_t lsa, uint32_t size, uint32_t tag);
void spu_edge_probe_on_atomic(spu_context* ctx, uint32_t cmd, uint32_t ea,
                              uint32_t lsa, const uint8_t before_line[128],
                              const uint8_t after_line[128], uint32_t atomic_stat);

void spu_edge_probe_report_window(uint32_t frames, double wall_s, double spu_busy_s);
void spu_edge_probe_on_flip(void);

#ifdef __cplusplus
}
#endif

#endif /* SPU_EDGE_PROBE_H */
