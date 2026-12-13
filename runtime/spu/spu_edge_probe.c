/*
 * ps3recomp - Optional Sony Edge Geometry telemetry & offline capture probe.
 */

#include "spu_edge_probe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#else
#  include <pthread.h>
#  include <sys/stat.h>
#  include <time.h>
#endif

#if defined(__clang__) || defined(__GNUC__)
#  define EDGE_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define EDGE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define EDGE_LIKELY(x)   (x)
#  define EDGE_UNLIKELY(x) (x)
#endif

#define EDGE_MAX_OP_EVENTS      4096u
#define EDGE_MAX_DMA_EVENTS     512u
#define EDGE_MAX_ATOMIC_EVENTS  256u
#define EDGE_ARENA_CAP          (4u * 1024u * 1024u)
#define EDGE_SINGLE_DMA_CAP     SPU_LS_SIZE
#define EDGE_BEFORE_CAP         256u

volatile int g_spu_edge_probe_enabled = 0;

static volatile int g_probe_inited = 0;
static volatile int g_prof_enabled = 0;
static volatile int g_dump_active  = 0;

static char     g_dump_dir[512];
static uint32_t g_dump_max       = 16u;
static uint32_t g_dump_min_verts = 1u;
static uint32_t g_dump_skip      = 0u;
static int      g_dump_unique    = 0;
static uint64_t g_seen_sigs[256];
static uint32_t g_seen_sig_count = 0u;

static volatile int64_t g_qualifying_seen = 0;
static volatile int64_t g_dump_written    = 0;
static volatile int64_t g_global_job_seq  = 0;

static uint64_t edge_compute_op_mask(const uint32_t op_hist[SPU_EDGE_NUM_OPCODES])
{
    uint64_t mask = 0ull;
    uint32_t i;
    for (i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
        if (op_hist[i]) mask |= (1ull << i);
    }
    return mask;
}

static void edge_disable_dump_if_full(int64_t written)
{
    if (written >= (int64_t)g_dump_max) {
        g_dump_active = 0;
        if (!g_prof_enabled) {
            g_spu_edge_probe_enabled = 0;
        }
    }
}

#ifdef _WIN32
static CRITICAL_SECTION g_probe_lock;
static double           g_qpc_inv_ns = 0.0;
#else
static pthread_mutex_t  g_probe_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

static void probe_lock(void)
{
#ifdef _WIN32
    EnterCriticalSection(&g_probe_lock);
#else
    pthread_mutex_lock(&g_probe_lock);
#endif
}

static void probe_unlock(void)
{
#ifdef _WIN32
    LeaveCriticalSection(&g_probe_lock);
#else
    pthread_mutex_unlock(&g_probe_lock);
#endif
}

static uint64_t edge_now_ns(void)
{
#ifdef _WIN32
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * g_qpc_inv_ns);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

static void ensure_dir_exists(const char* dir)
{
    char tmp[512];
    size_t len;
    if (!dir || !dir[0]) return;
    snprintf(tmp, sizeof(tmp), "%s", dir);
    len = strlen(tmp);
    while (len > 0 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
        tmp[--len] = '\0';
    }
    for (size_t i = 1; i < len; ++i) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char ch = tmp[i];
            if (!(i == 2 && tmp[1] == ':')) {
                tmp[i] = '\0';
#ifdef _WIN32
                _mkdir(tmp);
#else
                mkdir(tmp, 0755);
#endif
            }
            tmp[i] = ch;
        }
    }
#ifdef _WIN32
    _mkdir(tmp);
#else
    mkdir(tmp, 0755);
#endif
}

static inline uint32_t edge_be32(const uint8_t* ls, uint32_t off)
{
    const uint32_t o = off & (SPU_LS_SIZE - 4u);
    return ((uint32_t)ls[o] << 24) | ((uint32_t)ls[o + 1] << 16) |
           ((uint32_t)ls[o + 2] << 8) | (uint32_t)ls[o + 3];
}

static inline uint32_t edge_buf_be32(const uint8_t* p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline int is_mfc_put_cmd(uint32_t cmd)
{
    uint32_t c = cmd & 0xFFu;
    return (c >= 0x20u && c <= 0x22u) || (c >= 0x24u && c <= 0x26u);
}

static inline int is_mfc_get_cmd(uint32_t cmd)
{
    uint32_t c = cmd & 0xFFu;
    return (c >= 0x40u && c <= 0x42u) || (c >= 0x44u && c <= 0x46u);
}

static inline int is_mfc_list_cmd(uint32_t cmd)
{
    uint32_t c = cmd & 0xFFu;
    return (c >= 0x24u && c <= 0x26u) || (c >= 0x44u && c <= 0x46u);
}

/* ---------------------------------------------------------------------------
 * Binary dump format structs (EDGEJOB1)
 * ---------------------------------------------------------------------------*/
#pragma pack(push, 1)
typedef struct EdgeDumpFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t header_size;
    uint32_t job_seq;
    uint32_t spu_id;
    uint64_t duration_ns;
    uint32_t entry_pc;
    uint32_t ret_pc;
    uint32_t job_desc_lsa;
    uint32_t r4_flag;
    uint32_t edge_ctx_lsa;
    uint32_t num_verts;
    uint32_t num_active_verts;
    uint32_t num_idx_in;
    uint32_t num_idx_out;
    uint32_t op_count;
    uint32_t dma_count;
    uint32_t atomic_count;
    uint32_t rsx_patch_count;
    uint32_t op_hist[SPU_EDGE_NUM_OPCODES];
} EdgeDumpFileHeader;

typedef struct EdgeDumpOpEvent {
    uint32_t seq;
    uint32_t op;
    uint32_t handler_pc;
    uint32_t edge_ctx_lsa;
    uint32_t bytecode_cursor;
    uint32_t cmd_words[4];
    uint32_t num_verts;
    uint32_t num_active_verts;
    uint32_t num_idx;
    uint32_t max_idx;
    uint32_t out_info_lsa;
    uint32_t jts_field;
} EdgeDumpOpEvent;

typedef struct EdgeDumpAtomicEvent {
    uint32_t seq;
    uint32_t cmd;
    uint32_t ea;
    uint32_t lsa;
    uint32_t atomic_stat;
    uint32_t req_bytes;
    uint32_t out_info_lsa;
    uint32_t has_out_info;
    uint8_t  before_line[128];
    uint8_t  after_line[128];
    uint8_t  out_info_bytes[144];
} EdgeDumpAtomicEvent;

typedef struct EdgeDumpDmaHeader {
    uint32_t seq;
    uint32_t cmd;
    uint32_t ea;
    uint32_t lsa;
    uint32_t size;
    uint32_t tag;
    uint32_t is_put;
    uint32_t is_rsx_patch;
    uint32_t before_len;
    uint32_t payload_len;
} EdgeDumpDmaHeader;
#pragma pack(pop)

typedef struct EdgeDmaMemRecord {
    EdgeDumpDmaHeader hdr;
    uint32_t before_off;
    uint32_t payload_off;
} EdgeDmaMemRecord;

typedef struct EdgeDumpWorkspace {
    u128             entry_gprs[128];
    uint8_t          entry_ls[SPU_LS_SIZE];
    u128             exit_gprs[128];
    uint8_t          exit_ls[SPU_LS_SIZE];
    EdgeDumpOpEvent  ops[EDGE_MAX_OP_EVENTS];
    EdgeDumpAtomicEvent atomics[EDGE_MAX_ATOMIC_EVENTS];
    EdgeDmaMemRecord dmas[EDGE_MAX_DMA_EVENTS];
    uint8_t          arena[EDGE_ARENA_CAP];
    uint32_t         op_count;
    uint32_t         atomic_count;
    uint32_t         dma_count;
    uint32_t         rsx_patch_count;
    uint32_t         arena_used;
    uint32_t         seq_ctr;
} EdgeDumpWorkspace;

typedef struct EdgeThreadState {
    int      in_job;
    int      capturing_dump;
    uint64_t t0_ns;
    uint32_t job_seq;
    uint32_t ret_pc;
    uint32_t job_desc_lsa;
    uint32_t r4_flag;
    uint32_t edge_ctx_lsa;
    uint32_t num_verts;
    uint32_t num_active_verts;
    uint32_t num_idx_in;
    uint32_t num_idx_out;
    uint32_t op_hist[SPU_EDGE_NUM_OPCODES];

    uint32_t dma_gets;
    uint32_t dma_puts;
    uint32_t jts_patches;
    uint32_t atom_llar;
    uint32_t atom_putllc_ok;
    uint32_t atom_putllc_fail;
    uint64_t dma_get_bytes;
    uint64_t dma_put_bytes;
    uint64_t ring_alloc_bytes;

    /* Pending pre-MFC capture between on_mfc_pre and on_mfc_post */
    int      mfc_pending_valid;
    uint32_t mfc_pending_cmd;
    uint32_t mfc_pending_ea;
    uint32_t mfc_pending_before_len;
    uint8_t  mfc_pending_before[EDGE_BEFORE_CAP];

    EdgeDumpWorkspace* ws;
} EdgeThreadState;

static SPU_THREAD_LOCAL EdgeThreadState t_edge;

/* Global window + cumulative telemetry stats (protected by g_probe_lock on fold/report) */
typedef struct EdgeTelemetryStats {
    uint64_t jobs;
    uint64_t time_ns;
    uint64_t sum_verts;
    uint64_t sum_active_verts;
    uint64_t sum_idx_in;
    uint64_t sum_idx_out;
    uint64_t dma_gets;
    uint64_t dma_puts;
    uint64_t dma_get_bytes;
    uint64_t dma_put_bytes;
    uint64_t jts_patches;
    uint64_t atom_llar;
    uint64_t atom_putllc_ok;
    uint64_t atom_putllc_fail;
    uint64_t ring_alloc_bytes;
    uint64_t op_hist[SPU_EDGE_NUM_OPCODES];
} EdgeTelemetryStats;

static EdgeTelemetryStats g_win_stats;
static EdgeTelemetryStats g_tot_stats;

/* ---------------------------------------------------------------------------
 * Per-module 100% SPU breakdown profiler (img 1, 2, 3, 4, 5, 7, 204, 205, 206, other)
 * ---------------------------------------------------------------------------*/
#define EDGE_MOD_BUCKETS    10u
#define EDGE_MOD_OTHER_CAP   8u

typedef struct EdgeModStats {
    uint64_t time_ns[EDGE_MOD_BUCKETS];
    uint64_t jobs[EDGE_MOD_BUCKETS];
    uint64_t llar[EDGE_MOD_BUCKETS];
    uint64_t putllc[EDGE_MOD_BUCKETS];
    uint64_t dma_get_bytes[EDGE_MOD_BUCKETS];
    uint64_t dma_put_bytes[EDGE_MOD_BUCKETS];
    int      other_imgs[EDGE_MOD_OTHER_CAP];
    uint32_t other_cnt;
} EdgeModStats;

#define EDGE_DIAG_CAP        32u
#define EDGE_DIAG_LIVE_LIMIT 16

typedef struct EdgeDiagTransEntry {
    int      img;
    int      src; /* 1=dispatch, 2=drain, 3=irq */
    uint32_t pc;
    uint32_t lr;
    uint64_t count;
    uint64_t with_act_ret;
    uint64_t after_edge_end;
} EdgeDiagTransEntry;

typedef struct EdgeDiagPutEntry {
    int      entry_src;
    int      res0_img;
    uint32_t entry_pc;
    uint32_t pc;
    uint32_t lr;
    uint64_t count;
    uint64_t bytes;
    uint32_t min_bytes;
    uint32_t max_bytes;
} EdgeDiagPutEntry;

typedef struct EdgeDiagLlarEntry {
    int      entry_src;
    int      res0_img;
    uint32_t entry_pc;
    uint32_t pc;
    uint32_t lr;
    uint64_t count;
} EdgeDiagLlarEntry;

typedef struct EdgeDiagStats {
    uint64_t via_dispatch_135b8;
    uint64_t via_dispatch_other;
    uint64_t via_drain_return;
    uint64_t reenter_after_end;
    uint64_t hits_0f5b8;
    uint64_t nojob_puts;
    uint64_t nojob_put_bytes;
    uint64_t nojob_llars;
    EdgeDiagTransEntry trans[EDGE_DIAG_CAP];
    uint32_t           trans_cnt;
    EdgeDiagPutEntry   puts[EDGE_DIAG_CAP];
    uint32_t           puts_cnt;
    EdgeDiagLlarEntry  llars[EDGE_DIAG_CAP];
    uint32_t           llars_cnt;
} EdgeDiagStats;

typedef struct EdgeModThreadState {
    int           in_pm;
    int           pm_image_id;
    int           cur_img;
    uint32_t      cur_entry_pc;
    uint32_t      cur_entry_lr;
    int           cur_entry_src;
    uint32_t      active_job_ret_pc;
    int           edge_just_ended;
    uint32_t      edge_last_ret_pc;
    uint64_t      edge_end_ns;
    uint64_t      t_switch_ns;
    EdgeModStats  acc;
    EdgeDiagStats diag;
} EdgeModThreadState;

static SPU_THREAD_LOCAL EdgeModThreadState t_mod;
static EdgeModStats  g_mod_win;
static EdgeModStats  g_mod_tot;
static EdgeDiagStats g_diag_tot;
static volatile LONG g_diag_trans_logs   = 0;
static volatile LONG g_diag_reenter_logs = 0;

static int edge_mod_bucket(int img)
{
    switch (img) {
    case 1:   return 0;
    case 2:   return 1;
    case 3:   return 2;
    case 4:   return 3;
    case 5:   return 4;
    case 7:   return 5;
    case 204: return 6;
    case 205: return 7;
    case 206: return 8;
    default:  return 9;
    }
}

static const char* edge_mod_id_str(int b)
{
    static const char* const kIds[EDGE_MOD_BUCKETS] = {
        "1", "2", "3", "4", "5", "7", "204", "205", "206", "*"
    };
    return (b >= 0 && b < (int)EDGE_MOD_BUCKETS) ? kIds[b] : "*";
}

static const char* edge_mod_name_str(int b)
{
    static const char* const kNames[EDGE_MOD_BUCKETS] = {
        "pm_wwsjob", "spu_0000", "spu_0001", "spu_0002", "spu_0003",
        "spu_0005", "jobmod_204", "jobmod_205", "jobmod_206", "other"
    };
    return (b >= 0 && b < (int)EDGE_MOD_BUCKETS) ? kNames[b] : "other";
}

static void edge_mod_record_other_img(EdgeModStats* dst, int img)
{
    uint32_t i;
    for (i = 0; i < dst->other_cnt; ++i) {
        if (dst->other_imgs[i] == img) return;
    }
    if (dst->other_cnt < EDGE_MOD_OTHER_CAP) {
        dst->other_imgs[dst->other_cnt++] = img;
    }
}

static void edge_mod_fold_locked(EdgeModStats* dst, const EdgeModStats* src)
{
    uint32_t i;
    for (i = 0; i < EDGE_MOD_BUCKETS; ++i) {
        dst->time_ns[i]       += src->time_ns[i];
        dst->jobs[i]          += src->jobs[i];
        dst->llar[i]          += src->llar[i];
        dst->putllc[i]        += src->putllc[i];
        dst->dma_get_bytes[i] += src->dma_get_bytes[i];
        dst->dma_put_bytes[i] += src->dma_put_bytes[i];
    }
    for (i = 0; i < src->other_cnt; ++i) {
        edge_mod_record_other_img(dst, src->other_imgs[i]);
    }
}

static const char* edge_diag_src_str(int src)
{
    switch (src) {
    case 1:  return "dispatch";
    case 2:  return "drain";
    case 3:  return "irq";
    default: return "pm_begin";
    }
}

static void edge_diag_record_trans(EdgeDiagStats* ds, int img, int src,
                                   uint32_t pc, uint32_t lr,
                                   uint64_t count, uint64_t with_act_ret, uint64_t after_end)
{
    uint32_t i;
    for (i = 0; i < ds->trans_cnt; ++i) {
        EdgeDiagTransEntry* e = &ds->trans[i];
        if (e->img == img && e->src == src && e->pc == pc && e->lr == lr) {
            e->count += count;
            e->with_act_ret += with_act_ret;
            e->after_edge_end += after_end;
            return;
        }
    }
    if (ds->trans_cnt < EDGE_DIAG_CAP) {
        EdgeDiagTransEntry* e = &ds->trans[ds->trans_cnt++];
        e->img = img;
        e->src = src;
        e->pc = pc;
        e->lr = lr;
        e->count = count;
        e->with_act_ret = with_act_ret;
        e->after_edge_end = after_end;
    }
}

static void edge_diag_record_put(EdgeDiagStats* ds, int entry_src, uint32_t entry_pc,
                                 uint32_t pc, uint32_t lr, int res0_img,
                                 uint64_t count, uint64_t bytes,
                                 uint32_t min_b, uint32_t max_b)
{
    uint32_t i;
    for (i = 0; i < ds->puts_cnt; ++i) {
        EdgeDiagPutEntry* e = &ds->puts[i];
        if (e->entry_src == entry_src && e->entry_pc == entry_pc &&
            e->pc == pc && e->lr == lr && e->res0_img == res0_img) {
            e->count += count;
            e->bytes += bytes;
            if (min_b < e->min_bytes) e->min_bytes = min_b;
            if (max_b > e->max_bytes) e->max_bytes = max_b;
            return;
        }
    }
    if (ds->puts_cnt < EDGE_DIAG_CAP) {
        EdgeDiagPutEntry* e = &ds->puts[ds->puts_cnt++];
        e->entry_src = entry_src;
        e->res0_img = res0_img;
        e->entry_pc = entry_pc;
        e->pc = pc;
        e->lr = lr;
        e->count = count;
        e->bytes = bytes;
        e->min_bytes = min_b;
        e->max_bytes = max_b;
    }
}

static void edge_diag_record_llar(EdgeDiagStats* ds, int entry_src, uint32_t entry_pc,
                                  uint32_t pc, uint32_t lr, int res0_img, uint64_t count)
{
    uint32_t i;
    for (i = 0; i < ds->llars_cnt; ++i) {
        EdgeDiagLlarEntry* e = &ds->llars[i];
        if (e->entry_src == entry_src && e->entry_pc == entry_pc &&
            e->pc == pc && e->lr == lr && e->res0_img == res0_img) {
            e->count += count;
            return;
        }
    }
    if (ds->llars_cnt < EDGE_DIAG_CAP) {
        EdgeDiagLlarEntry* e = &ds->llars[ds->llars_cnt++];
        e->entry_src = entry_src;
        e->res0_img = res0_img;
        e->entry_pc = entry_pc;
        e->pc = pc;
        e->lr = lr;
        e->count = count;
    }
}

static void edge_diag_fold_locked(EdgeDiagStats* dst, const EdgeDiagStats* src)
{
    uint32_t i;
    dst->via_dispatch_135b8 += src->via_dispatch_135b8;
    dst->via_dispatch_other += src->via_dispatch_other;
    dst->via_drain_return   += src->via_drain_return;
    dst->reenter_after_end  += src->reenter_after_end;
    dst->hits_0f5b8         += src->hits_0f5b8;
    dst->nojob_puts         += src->nojob_puts;
    dst->nojob_put_bytes    += src->nojob_put_bytes;
    dst->nojob_llars        += src->nojob_llars;
    for (i = 0; i < src->trans_cnt; ++i) {
        const EdgeDiagTransEntry* e = &src->trans[i];
        edge_diag_record_trans(dst, e->img, e->src, e->pc, e->lr,
                               e->count, e->with_act_ret, e->after_edge_end);
    }
    for (i = 0; i < src->puts_cnt; ++i) {
        const EdgeDiagPutEntry* e = &src->puts[i];
        edge_diag_record_put(dst, e->entry_src, e->entry_pc, e->pc, e->lr,
                             e->res0_img, e->count, e->bytes, e->min_bytes, e->max_bytes);
    }
    for (i = 0; i < src->llars_cnt; ++i) {
        const EdgeDiagLlarEntry* e = &src->llars[i];
        edge_diag_record_llar(dst, e->entry_src, e->entry_pc, e->pc, e->lr,
                              e->res0_img, e->count);
    }
}

static void edge_diag_on_enter_target(const spu_context* ctx, int prev_img, int new_img,
                                      int src, uint32_t pc, uint64_t now_ns)
{
    uint32_t lr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    uint64_t with_act = t_mod.active_job_ret_pc ? 1ull : 0ull;
    uint64_t after_end = 0ull;

    if (new_img == SPU_EDGE_OVERLAY_ID) {
        if (src == 1) {
            if (pc == SPU_EDGE_ENTRY_PC) t_mod.diag.via_dispatch_135b8++;
            else t_mod.diag.via_dispatch_other++;
        } else if (src == 2) {
            t_mod.diag.via_drain_return++;
        }

        if (t_mod.edge_just_ended && pc != SPU_EDGE_ENTRY_PC) {
            after_end = 1ull;
            t_mod.diag.reenter_after_end++;
            if (InterlockedIncrement(&g_diag_reenter_logs) <= EDGE_DIAG_LIVE_LIMIT) {
                uint64_t dt_us = (now_ns >= t_mod.edge_end_ns)
                                 ? ((now_ns - t_mod.edge_end_ns) / 1000ull) : 0ull;
                fprintf(stderr,
                        "[EDGE-DIAG-REENTER] spu=%u src=%s %d->204 pc=0x%05X lr=0x%05X "
                        "last_ret=0x%05X act_ret=0x%05X dt=%lluus\n",
                        ctx->spu_id & 7u, edge_diag_src_str(src), prev_img, pc, lr,
                        t_mod.edge_last_ret_pc, t_mod.active_job_ret_pc,
                        (unsigned long long)dt_us);
                fflush(stderr);
            }
        }

        edge_diag_record_trans(&t_mod.diag, new_img, src, pc, lr, 1ull, with_act, after_end);

        if (pc != SPU_EDGE_ENTRY_PC &&
            InterlockedIncrement(&g_diag_trans_logs) <= EDGE_DIAG_LIVE_LIMIT) {
            fprintf(stderr,
                    "[EDGE-DIAG-TRANS] spu=%u src=%s %d->204 pc=0x%05X lr=0x%05X "
                    "act_ret=0x%05X in_edge=%d just_ended=%d ovl=%d",
                    ctx->spu_id & 7u, edge_diag_src_str(src), prev_img, pc, lr,
                    t_mod.active_job_ret_pc, t_edge.in_job, t_mod.edge_just_ended,
                    ctx->resident_ovl);
            for (unsigned s = 0; s < 4u; ++s) {
                if (ctx->resident_code[s].image_id) {
                    fprintf(stderr, " rc%u=%d@0x%05X+0x%X", s,
                            ctx->resident_code[s].image_id,
                            ctx->resident_code[s].lsa,
                            ctx->resident_code[s].size);
                }
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }
    } else if (new_img == 3) {
        edge_diag_record_trans(&t_mod.diag, new_img, src, pc, lr, 1ull, with_act, 0ull);
        if (InterlockedIncrement(&g_diag_trans_logs) <= EDGE_DIAG_LIVE_LIMIT) {
            fprintf(stderr,
                    "[EDGE-DIAG-TRANS] spu=%u src=%s %d->3 pc=0x%05X lr=0x%05X "
                    "act_ret=0x%05X in_edge=%d just_ended=%d ovl=%d\n",
                    ctx->spu_id & 7u, edge_diag_src_str(src), prev_img, pc, lr,
                    t_mod.active_job_ret_pc, t_edge.in_job, t_mod.edge_just_ended,
                    ctx->resident_ovl);
            fflush(stderr);
        }
    }
}

static void edge_print_diag_summary(const EdgeDiagStats* ds)
{
    uint32_t i, j;
    EdgeDiagTransEntry tr[EDGE_DIAG_CAP];
    EdgeDiagPutEntry   pt[EDGE_DIAG_CAP];
    EdgeDiagLlarEntry  ll[EDGE_DIAG_CAP];

    if (!ds->trans_cnt && !ds->nojob_puts && !ds->nojob_llars && !ds->hits_0f5b8) return;

    fprintf(stderr,
            "[EDGE-DIAG-SUMMARY] enter204: dispatch_135B8=%llu dispatch_other=%llu "
            "drain=%llu reenter_after_end=%llu hits_0F5B8=%llu | "
            "nojob(cur204 && !in_job): puts=%llu (%.1fMB, avg=%.0fB) llars=%llu\n",
            (unsigned long long)ds->via_dispatch_135b8,
            (unsigned long long)ds->via_dispatch_other,
            (unsigned long long)ds->via_drain_return,
            (unsigned long long)ds->reenter_after_end,
            (unsigned long long)ds->hits_0f5b8,
            (unsigned long long)ds->nojob_puts,
            (double)ds->nojob_put_bytes / (1024.0 * 1024.0),
            ds->nojob_puts ? ((double)ds->nojob_put_bytes / (double)ds->nojob_puts) : 0.0,
            (unsigned long long)ds->nojob_llars);

    if (ds->trans_cnt) {
        memcpy(tr, ds->trans, ds->trans_cnt * sizeof(EdgeDiagTransEntry));
        for (i = 0; i < ds->trans_cnt; ++i) {
            for (j = i + 1u; j < ds->trans_cnt; ++j) {
                if (tr[j].count > tr[i].count) {
                    EdgeDiagTransEntry tmp = tr[i]; tr[i] = tr[j]; tr[j] = tmp;
                }
            }
        }
        fprintf(stderr, "[EDGE-DIAG-SUMMARY] top transitions to 204/3 (%u):\n", ds->trans_cnt);
        for (i = 0; i < ds->trans_cnt && i < 12u; ++i) {
            fprintf(stderr,
                    "  #%02u img=%-3d src=%-8s pc=0x%05X lr=0x%05X count=%-7llu act_ret=%-7llu after_end=%llu\n",
                    i + 1u, tr[i].img, edge_diag_src_str(tr[i].src), tr[i].pc, tr[i].lr,
                    (unsigned long long)tr[i].count,
                    (unsigned long long)tr[i].with_act_ret,
                    (unsigned long long)tr[i].after_edge_end);
        }
    }

    if (ds->puts_cnt) {
        memcpy(pt, ds->puts, ds->puts_cnt * sizeof(EdgeDiagPutEntry));
        for (i = 0; i < ds->puts_cnt; ++i) {
            for (j = i + 1u; j < ds->puts_cnt; ++j) {
                if (pt[j].bytes > pt[i].bytes) {
                    EdgeDiagPutEntry tmp = pt[i]; pt[i] = pt[j]; pt[j] = tmp;
                }
            }
        }
        fprintf(stderr, "[EDGE-DIAG-SUMMARY] top DMA PUT (cur_img==204 && !in_job) (%u):\n", ds->puts_cnt);
        for (i = 0; i < ds->puts_cnt && i < 12u; ++i) {
            double avg_b = pt[i].count ? ((double)pt[i].bytes / (double)pt[i].count) : 0.0;
            fprintf(stderr,
                    "  #%02u entry=%-8s@0x%05X dma_pc=0x%05X lr=0x%05X rc0=%d | n=%-7llu total=%.1fMB avg=%.0fB [%u..%u]\n",
                    i + 1u, edge_diag_src_str(pt[i].entry_src), pt[i].entry_pc,
                    pt[i].pc, pt[i].lr, pt[i].res0_img,
                    (unsigned long long)pt[i].count,
                    (double)pt[i].bytes / (1024.0 * 1024.0),
                    avg_b, pt[i].min_bytes, pt[i].max_bytes);
        }
    }

    if (ds->llars_cnt) {
        memcpy(ll, ds->llars, ds->llars_cnt * sizeof(EdgeDiagLlarEntry));
        for (i = 0; i < ds->llars_cnt; ++i) {
            for (j = i + 1u; j < ds->llars_cnt; ++j) {
                if (ll[j].count > ll[i].count) {
                    EdgeDiagLlarEntry tmp = ll[i]; ll[i] = ll[j]; ll[j] = tmp;
                }
            }
        }
        fprintf(stderr, "[EDGE-DIAG-SUMMARY] top GETLLAR (cur_img==204 && !in_job) (%u):\n", ds->llars_cnt);
        for (i = 0; i < ds->llars_cnt && i < 12u; ++i) {
            fprintf(stderr,
                    "  #%02u entry=%-8s@0x%05X llar_pc=0x%05X lr=0x%05X rc0=%d | n=%llu\n",
                    i + 1u, edge_diag_src_str(ll[i].entry_src), ll[i].entry_pc,
                    ll[i].pc, ll[i].lr, ll[i].res0_img,
                    (unsigned long long)ll[i].count);
        }
    }
}

static uint64_t edge_mfc_xfer_bytes(const spu_context* ctx, uint32_t cmd, uint32_t ea, uint32_t size)
{
    if (!is_mfc_get_cmd(cmd) && !is_mfc_put_cmd(cmd)) return 0ull;
    if (!is_mfc_list_cmd(cmd)) return (uint64_t)size;
    if (!ctx || !ctx->ls) return 0ull;
    {
        uint32_t elem_lsa = ea & SPU_LS_MASK;
        uint32_t num_elems = size / 8u;
        uint64_t sum = 0ull;
        uint32_t i;
        if (num_elems > 2048u) num_elems = 2048u;
        for (i = 0; i < num_elems; ++i) {
            uint32_t el = elem_lsa + i * 8u;
            uint32_t w0 = edge_be32(ctx->ls, el);
            sum += (uint64_t)(w0 & 0x7FFFu);
        }
        return sum;
    }
}

static void edge_mod_switch_image(int new_img, uint64_t now_ns)
{
    int prev_b = edge_mod_bucket(t_mod.cur_img);
    uint64_t dt = (now_ns >= t_mod.t_switch_ns) ? (now_ns - t_mod.t_switch_ns) : 0ull;
    t_mod.acc.time_ns[prev_b] += dt;
    if (prev_b == 9) edge_mod_record_other_img(&t_mod.acc, t_mod.cur_img);
    t_mod.t_switch_ns = now_ns;
    t_mod.cur_img = new_img;
}

static void edge_print_mod_table(const char* tag, const EdgeModStats* s,
                                 uint32_t frames, double gprof_spu_s)
{
    uint64_t tot_ns = 0ull, tot_llar = 0ull, tot_putllc = 0ull;
    uint64_t tot_get = 0ull, tot_put = 0ull;
    int order[EDGE_MOD_BUCKETS];
    int active_n = 0;
    uint32_t i, j;

    for (i = 0; i < EDGE_MOD_BUCKETS; ++i) {
        tot_ns     += s->time_ns[i];
        tot_llar   += s->llar[i];
        tot_putllc += s->putllc[i];
        tot_get    += s->dma_get_bytes[i];
        tot_put    += s->dma_put_bytes[i];
        if (s->time_ns[i] || s->jobs[i] || s->llar[i] || s->putllc[i] ||
            s->dma_get_bytes[i] || s->dma_put_bytes[i]) {
            order[active_n++] = (int)i;
        }
    }
    if (!active_n) return;

    for (i = 0; i < (uint32_t)active_n; ++i) {
        for (j = i + 1u; j < (uint32_t)active_n; ++j) {
            int bi = order[i], bj = order[j];
            if (s->time_ns[bj] > s->time_ns[bi] ||
                (s->time_ns[bj] == s->time_ns[bi] &&
                 (s->llar[bj] + s->dma_get_bytes[bj] + s->dma_put_bytes[bj]) >
                 (s->llar[bi] + s->dma_get_bytes[bi] + s->dma_put_bytes[bi]))) {
                order[i] = bj;
                order[j] = bi;
            }
        }
    }

    if (frames > 0u) {
        fprintf(stderr,
                "[%s] tracked=%.3fs (gprof_spu=%.2fs, %u frames) | llar=%llu putllc=%llu | dma get=%.1fMB put=%.1fMB\n",
                tag, (double)tot_ns * 1e-9, gprof_spu_s, frames,
                (unsigned long long)tot_llar, (unsigned long long)tot_putllc,
                (double)tot_get / (1024.0 * 1024.0),
                (double)tot_put / (1024.0 * 1024.0));
    } else {
        fprintf(stderr,
                "[%s] tracked=%.3fs | llar=%llu putllc=%llu | dma get=%.1fMB put=%.1fMB\n",
                tag, (double)tot_ns * 1e-9,
                (unsigned long long)tot_llar, (unsigned long long)tot_putllc,
                (double)tot_get / (1024.0 * 1024.0),
                (double)tot_put / (1024.0 * 1024.0));
    }

    for (i = 0; i < (uint32_t)active_n; ++i) {
        int b = order[i];
        double sec = (double)s->time_ns[b] * 1e-9;
        double pct = (tot_ns > 0ull) ? (100.0 * (double)s->time_ns[b] / (double)tot_ns) : 0.0;
        fprintf(stderr,
                "[%s]   img=%-3s (%-10s): t=%.3fs (%5.1f%%) | jobs=%-6llu | llar=%-7llu putllc=%-6llu | dma get=%6.2fMB put=%6.2fMB",
                tag, edge_mod_id_str(b), edge_mod_name_str(b),
                sec, pct,
                (unsigned long long)s->jobs[b],
                (unsigned long long)s->llar[b],
                (unsigned long long)s->putllc[b],
                (double)s->dma_get_bytes[b] / (1024.0 * 1024.0),
                (double)s->dma_put_bytes[b] / (1024.0 * 1024.0));
        if (b == 9 && s->other_cnt > 0u) {
            fprintf(stderr, " [ids:");
            for (j = 0; j < s->other_cnt; ++j) {
                fprintf(stderr, "%s%d", j ? "," : "", s->other_imgs[j]);
            }
            fprintf(stderr, "]");
        }
        fprintf(stderr, "\n");
    }
}

static void edge_fold_stats_locked(EdgeTelemetryStats* dst, const EdgeThreadState* st, uint64_t dt_ns)
{
    dst->jobs += 1;
    dst->time_ns += dt_ns;
    dst->sum_verts += st->num_verts;
    dst->sum_active_verts += st->num_active_verts;
    dst->sum_idx_in += st->num_idx_in;
    dst->sum_idx_out += st->num_idx_out;
    dst->dma_gets += st->dma_gets;
    dst->dma_puts += st->dma_puts;
    dst->dma_get_bytes += st->dma_get_bytes;
    dst->dma_put_bytes += st->dma_put_bytes;
    dst->jts_patches += st->jts_patches;
    dst->atom_llar += st->atom_llar;
    dst->atom_putllc_ok += st->atom_putllc_ok;
    dst->atom_putllc_fail += st->atom_putllc_fail;
    dst->ring_alloc_bytes += st->ring_alloc_bytes;
    for (uint32_t i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
        dst->op_hist[i] += st->op_hist[i];
    }
}

static void edge_atexit_summary(void)
{
    EdgeTelemetryStats tot;
    EdgeModStats mtot;
    EdgeDiagStats dtot;
    uint32_t seen_sigs;
    if (!g_prof_enabled) return;
    probe_lock();
    tot = g_tot_stats;
    mtot = g_mod_tot;
    dtot = g_diag_tot;
    seen_sigs = g_seen_sig_count;
    probe_unlock();
    edge_print_mod_table("SPU-MOD-TOTAL", &mtot, 0u, 0.0);
    edge_print_diag_summary(&dtot);
    if (g_dump_unique && seen_sigs) {
        fprintf(stderr, "[edge-dump] unique signatures captured: %u/%u\n",
                seen_sigs, g_dump_max);
    }
    if (!tot.jobs) {
        fflush(stderr);
        return;
    }

    double sec = (double)tot.time_ns * 1e-9;
    fprintf(stderr,
            "[EDGE-PROF-TOTAL] jobs=%llu | cpu_time=%.3fs (%.2f ms/job) | avg_v=%.1f (act=%.1f) avg_idx=%.1f->%.1f | "
            "dma get=%llu (%.1fMB) put=%llu (%.1fMB) jts_patch=%llu | atomic llar=%llu ok=%llu fail=%llu ring=%.1fMB\n",
            (unsigned long long)tot.jobs,
            sec,
            (sec * 1000.0) / (double)tot.jobs,
            (double)tot.sum_verts / (double)tot.jobs,
            (double)tot.sum_active_verts / (double)tot.jobs,
            (double)tot.sum_idx_in / (double)tot.jobs,
            (double)tot.sum_idx_out / (double)tot.jobs,
            (unsigned long long)tot.dma_gets,
            (double)tot.dma_get_bytes / (1024.0 * 1024.0),
            (unsigned long long)tot.dma_puts,
            (double)tot.dma_put_bytes / (1024.0 * 1024.0),
            (unsigned long long)tot.jts_patches,
            (unsigned long long)tot.atom_llar,
            (unsigned long long)tot.atom_putllc_ok,
            (unsigned long long)tot.atom_putllc_fail,
            (double)tot.ring_alloc_bytes / (1024.0 * 1024.0));
    fprintf(stderr, "[EDGE-OPHIST-TOTAL]");
    for (uint32_t i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
        if (tot.op_hist[i]) {
            fprintf(stderr, " op%u=%llu", i, (unsigned long long)tot.op_hist[i]);
        }
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

void spu_edge_probe_init(void)
{
    if (g_probe_inited) return;
    g_probe_inited = 1;

#ifdef _WIN32
    InitializeCriticalSection(&g_probe_lock);
    {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        g_qpc_inv_ns = (freq.QuadPart > 0) ? (1e9 / (double)freq.QuadPart) : 0.0;
    }
#endif

    {
        const char* ep = getenv("EDGE_PROF");
        const char* ed = getenv("EDGE_DUMP");
        const char* em = getenv("EDGE_DUMP_MAX");
        const char* ev = getenv("EDGE_DUMP_MIN_VERTS");
        const char* es = getenv("EDGE_DUMP_SKIP");
        const char* eu = getenv("EDGE_DUMP_UNIQUE");

        if (ep && ep[0] && ep[0] != '0') {
            g_prof_enabled = 1;
            atexit(edge_atexit_summary);
        }
        if (ed && ed[0]) {
            snprintf(g_dump_dir, sizeof(g_dump_dir), "%s", ed);
            ensure_dir_exists(g_dump_dir);
            if (em && em[0]) {
                long v = strtol(em, NULL, 10);
                if (v < 1) v = 1;
                if (v > 256) v = 256;
                g_dump_max = (uint32_t)v;
            }
            if (ev && ev[0]) {
                long v = strtol(ev, NULL, 10);
                if (v < 0) v = 0;
                g_dump_min_verts = (uint32_t)v;
            }
            if (es && es[0]) {
                long v = strtol(es, NULL, 10);
                if (v < 0) v = 0;
                g_dump_skip = (uint32_t)v;
            }
            if (eu && eu[0] && eu[0] != '0') {
                g_dump_unique = 1;
            }
            g_dump_active = 1;
        }
        if (g_prof_enabled || g_dump_active) {
            g_spu_edge_probe_enabled = 1;
            fprintf(stderr,
                    "[edge-probe] active: EDGE_PROF=%d EDGE_DUMP=%s max=%u min_verts=%u skip=%u unique=%d\n",
                    (int)g_prof_enabled,
                    g_dump_active ? g_dump_dir : "(off)",
                    g_dump_max, g_dump_min_verts, g_dump_skip, g_dump_unique);
            fflush(stderr);
        }
    }
}

static inline int64_t atomic_inc64(volatile int64_t* ptr)
{
#ifdef _WIN32
    return InterlockedIncrement64((volatile LONG64*)ptr);
#else
    return __atomic_add_fetch(ptr, 1, __ATOMIC_SEQ_CST);
#endif
}

int spu_edge_probe_in_job(void)
{
    return t_edge.in_job;
}

static void refresh_counts_from_ctx(const uint8_t* ls, uint32_t ctx_lsa,
                                    uint32_t* out_v100, uint32_t* out_v104,
                                    uint32_t* out_i114, uint32_t* out_i118,
                                    uint32_t* out_info, uint32_t* out_jts)
{
    if (ctx_lsa == 0 || ctx_lsa >= SPU_LS_SIZE - 0x480u) {
        *out_v100 = *out_v104 = *out_i114 = *out_i118 = *out_info = *out_jts = 0;
        return;
    }
    *out_v100 = edge_be32(ls, ctx_lsa + 0x100u);
    *out_v104 = edge_be32(ls, ctx_lsa + 0x104u);
    *out_i114 = edge_be32(ls, ctx_lsa + 0x114u);
    *out_i118 = edge_be32(ls, ctx_lsa + 0x118u);
    *out_info = edge_be32(ls, ctx_lsa + 0x1D0u);
    *out_jts  = edge_be32(ls, ctx_lsa + 0x340u);
}

void spu_edge_probe_job_begin(spu_context* ctx)
{
    if (!g_probe_inited) spu_edge_probe_init();
    if (!g_spu_edge_probe_enabled) return;

    EdgeThreadState* st = &t_edge;
    EdgeDumpWorkspace* ws = st->ws;

    memset(st, 0, sizeof(*st));
    st->ws = ws;
    st->in_job = 1;
    st->job_seq = (uint32_t)atomic_inc64(&g_global_job_seq);
    st->ret_pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
    st->job_desc_lsa = ctx->gpr[3]._u32[0] & SPU_LS_MASK;
    st->r4_flag = ctx->gpr[4]._u32[0];
    st->t0_ns = edge_now_ns();
    t_mod.edge_just_ended = 0;

    if (g_dump_active) {
        if (!st->ws) {
            st->ws = (EdgeDumpWorkspace*)calloc(1, sizeof(EdgeDumpWorkspace));
        }
        if (st->ws) {
            st->capturing_dump = 1;
            st->ws->op_count = 0;
            st->ws->atomic_count = 0;
            st->ws->dma_count = 0;
            st->ws->rsx_patch_count = 0;
            st->ws->arena_used = 0;
            st->ws->seq_ctr = 0;
            memcpy(st->ws->entry_gprs, ctx->gpr, sizeof(st->ws->entry_gprs));
            memcpy(st->ws->entry_ls, ctx->ls, SPU_LS_SIZE);
        }
    }
}

void spu_edge_probe_on_branch(spu_context* ctx, uint32_t target_pc)
{
    EdgeThreadState* st = &t_edge;
    uint32_t pc = target_pc & SPU_LS_MASK;
    if (!st->in_job) return;

    if (pc == st->ret_pc) {
        spu_edge_probe_job_end(ctx);
        return;
    }

    if ((ctx->gpr[0]._u32[0] & SPU_LS_MASK) == SPU_EDGE_VM_RET_PC &&
        spu_edge_probe_is_edge_active(ctx, pc)) {
        uint32_t op = ctx->gpr[80]._u32[0];
        uint32_t ctx_lsa = ctx->gpr[3]._u32[0] & SPU_LS_MASK;
        uint32_t v100 = 0, v104 = 0, i114 = 0, i118 = 0, out_info = 0, jts = 0;

        if (!st->edge_ctx_lsa) {
            if (ctx_lsa >= 0x4000u && ctx_lsa < SPU_LS_SIZE - 0x480u) {
                st->edge_ctx_lsa = ctx_lsa;
            }
        } else if (ctx_lsa != st->edge_ctx_lsa) {
            return;
        }

        if (op < SPU_EDGE_NUM_OPCODES) {
            st->op_hist[op]++;
        }
        refresh_counts_from_ctx(ctx->ls, st->edge_ctx_lsa,
                                &v100, &v104, &i114, &i118, &out_info, &jts);
        if (op == 6u) {
            uint32_t op6_v = ctx->gpr[4]._u32[0] & 0xFFFFu;
            if (op6_v > v100) v100 = op6_v;
        }
        if (v100 > st->num_verts) st->num_verts = v100;
        if (v104 > st->num_active_verts) st->num_active_verts = v104;
        if (i114 > st->num_idx_in) st->num_idx_in = i114;
        st->num_idx_out = i114;

        if (st->capturing_dump && st->ws && st->ws->op_count < EDGE_MAX_OP_EVENTS) {
            EdgeDumpOpEvent* ev = &st->ws->ops[st->ws->op_count++];
            ev->seq = ++st->ws->seq_ctr;
            ev->op = op;
            ev->handler_pc = pc;
            ev->edge_ctx_lsa = st->edge_ctx_lsa;
            ev->bytecode_cursor = (st->edge_ctx_lsa >= 0x4000u && st->edge_ctx_lsa < SPU_LS_SIZE - 0x480u)
                                  ? edge_be32(ctx->ls, st->edge_ctx_lsa + 0xF0u) : 0u;
            ev->cmd_words[0] = ctx->gpr[4]._u32[0];
            ev->cmd_words[1] = ctx->gpr[4]._u32[1];
            ev->cmd_words[2] = ctx->gpr[4]._u32[2];
            ev->cmd_words[3] = ctx->gpr[4]._u32[3];
            ev->num_verts = v100;
            ev->num_active_verts = v104;
            ev->num_idx = i114;
            ev->max_idx = i118;
            ev->out_info_lsa = out_info;
            ev->jts_field = jts;
        }
    }
}

void spu_edge_probe_on_mfc_pre(spu_context* ctx, uint32_t cmd, uint32_t ea,
                               uint32_t lsa, uint32_t size, uint32_t tag,
                               const uint8_t* guest_mem_before)
{
    EdgeThreadState* st = &t_edge;
    (void)ctx; (void)lsa; (void)tag;
    if (!st->in_job) return;

    st->mfc_pending_valid = 1;
    st->mfc_pending_cmd = cmd;
    st->mfc_pending_ea = ea;
    st->mfc_pending_before_len = 0;

    if (st->capturing_dump && is_mfc_put_cmd(cmd) && !is_mfc_list_cmd(cmd) &&
        guest_mem_before && size > 0 && size <= EDGE_BEFORE_CAP) {
        memcpy(st->mfc_pending_before, guest_mem_before, size);
        st->mfc_pending_before_len = size;
    }
}

void spu_edge_probe_on_mfc_post(spu_context* ctx, uint32_t cmd, uint32_t ea,
                                uint32_t lsa, uint32_t size, uint32_t tag)
{
    EdgeThreadState* st = &t_edge;
    int is_put, is_get, is_list, is_patch;

    if (!st->in_job) return;

    is_put = is_mfc_put_cmd(cmd);
    is_get = is_mfc_get_cmd(cmd);
    is_list = is_mfc_list_cmd(cmd);
    is_patch = (is_put && !is_list && size > 0 && size <= 64u) ? 1 : 0;

    {
        uint64_t xfer_bytes = edge_mfc_xfer_bytes(ctx, cmd, ea, size);
        if (is_get) {
            st->dma_gets++;
            st->dma_get_bytes += xfer_bytes;
        } else if (is_put) {
            st->dma_puts++;
            st->dma_put_bytes += xfer_bytes;
            if (is_patch) st->jts_patches++;
        }
    }

    if (st->capturing_dump && st->ws && st->ws->dma_count < EDGE_MAX_DMA_EVENTS) {
        EdgeDumpWorkspace* ws = st->ws;
        EdgeDmaMemRecord* rec = &ws->dmas[ws->dma_count++];
        uint32_t blen = 0, plen = 0;

        memset(rec, 0, sizeof(*rec));
        rec->hdr.seq = ++ws->seq_ctr;
        rec->hdr.cmd = cmd;
        rec->hdr.ea = ea;
        rec->hdr.lsa = lsa;
        rec->hdr.size = size;
        rec->hdr.tag = tag;
        rec->hdr.is_put = (uint32_t)is_put;
        rec->hdr.is_rsx_patch = (uint32_t)is_patch;
        if (is_patch) ws->rsx_patch_count++;

        if (st->mfc_pending_valid && st->mfc_pending_cmd == cmd && st->mfc_pending_ea == ea) {
            blen = st->mfc_pending_before_len;
            if (blen > 0 && ws->arena_used + blen <= EDGE_ARENA_CAP) {
                rec->before_off = ws->arena_used;
                memcpy(ws->arena + ws->arena_used, st->mfc_pending_before, blen);
                ws->arena_used += blen;
                rec->hdr.before_len = blen;
            }
        }

        if ((is_get || is_put) && size > 0 && size <= EDGE_SINGLE_DMA_CAP) {
            uint32_t src_lsa = is_list ? (ea & SPU_LS_MASK) : (lsa & SPU_LS_MASK);
            if (src_lsa + size <= SPU_LS_SIZE) {
                plen = size;
                if (ws->arena_used + plen <= EDGE_ARENA_CAP) {
                    rec->payload_off = ws->arena_used;
                    memcpy(ws->arena + ws->arena_used, ctx->ls + src_lsa, plen);
                    ws->arena_used += plen;
                    rec->hdr.payload_len = plen;
                }
            }
        }
    }

    st->mfc_pending_valid = 0;
}

void spu_edge_probe_on_atomic(spu_context* ctx, uint32_t cmd, uint32_t ea,
                              uint32_t lsa, const uint8_t before_line[128],
                              const uint8_t after_line[128], uint32_t atomic_stat)
{
    EdgeThreadState* st = &t_edge;
    if (!st->in_job) return;

    if (cmd == MFC_GETLLAR_CMD) {
        st->atom_llar++;
    } else if (cmd == MFC_PUTLLC_CMD) {
        if (atomic_stat == 0u) {
            uint32_t old_w0 = edge_buf_be32(before_line);
            uint32_t new_w0 = edge_buf_be32(after_line);
            st->atom_putllc_ok++;
            if (new_w0 >= old_w0 && (new_w0 - old_w0) < (64u * 1024u * 1024u)) {
                st->ring_alloc_bytes += (uint64_t)(new_w0 - old_w0);
            }
        } else {
            st->atom_putllc_fail++;
        }
    }

    if (st->capturing_dump && st->ws && st->ws->atomic_count < EDGE_MAX_ATOMIC_EVENTS) {
        EdgeDumpWorkspace* ws = st->ws;
        EdgeDumpAtomicEvent* ev = &ws->atomics[ws->atomic_count++];
        memset(ev, 0, sizeof(*ev));
        ev->seq = ++ws->seq_ctr;
        ev->cmd = cmd;
        ev->ea = ea;
        ev->lsa = lsa;
        ev->atomic_stat = atomic_stat;
        ev->req_bytes = ctx->gpr[4]._u32[0];
        if (st->edge_ctx_lsa >= 0x4000u && st->edge_ctx_lsa < SPU_LS_SIZE - 0x480u) {
            ev->out_info_lsa = edge_be32(ctx->ls, st->edge_ctx_lsa + 0x1D0u);
            if (ev->out_info_lsa >= 0x4000u && ev->out_info_lsa <= SPU_LS_SIZE - 144u) {
                ev->has_out_info = 1;
                memcpy(ev->out_info_bytes, ctx->ls + ev->out_info_lsa, 144u);
            }
        }
        memcpy(ev->before_line, before_line, 128u);
        memcpy(ev->after_line, after_line, 128u);
    }
}

static void write_job_dump(const spu_context* ctx, const EdgeThreadState* st,
                           const EdgeDumpFileHeader* hdr, uint32_t slot_idx)
{
    EdgeDumpWorkspace* ws = st->ws;
    uint64_t op_mask = edge_compute_op_mask(hdr->op_hist);
    char bin_path[640], txt_path[640];
    FILE* f;

    snprintf(bin_path, sizeof(bin_path), "%s/job_%04u.edgebin", g_dump_dir, slot_idx);
    snprintf(txt_path, sizeof(txt_path), "%s/job_%04u.txt", g_dump_dir, slot_idx);

    f = fopen(bin_path, "wb");
    if (f) {
        fwrite(hdr, sizeof(*hdr), 1, f);
        fwrite(ws->entry_gprs, sizeof(ws->entry_gprs), 1, f);
        fwrite(ws->entry_ls, sizeof(ws->entry_ls), 1, f);
        fwrite(ws->exit_gprs, sizeof(ws->exit_gprs), 1, f);
        fwrite(ws->exit_ls, sizeof(ws->exit_ls), 1, f);
        if (ws->op_count) {
            fwrite(ws->ops, sizeof(EdgeDumpOpEvent), ws->op_count, f);
        }
        if (ws->atomic_count) {
            fwrite(ws->atomics, sizeof(EdgeDumpAtomicEvent), ws->atomic_count, f);
        }
        for (uint32_t i = 0; i < ws->dma_count; ++i) {
            const EdgeDmaMemRecord* r = &ws->dmas[i];
            fwrite(&r->hdr, sizeof(EdgeDumpDmaHeader), 1, f);
            if (r->hdr.before_len) {
                fwrite(ws->arena + r->before_off, 1, r->hdr.before_len, f);
            }
            if (r->hdr.payload_len) {
                fwrite(ws->arena + r->payload_off, 1, r->hdr.payload_len, f);
            }
        }
        fclose(f);
    }

    f = fopen(txt_path, "w");
    if (f) {
        fprintf(f, "job_seq=%u slot=%u spu_id=%u duration=%.3f ms\n",
                hdr->job_seq, slot_idx, hdr->spu_id, (double)hdr->duration_ns * 1e-6);
        fprintf(f, "entry=0x%05X ret=0x%05X job_desc_lsa=0x%05X r4=0x%08X edge_ctx_lsa=0x%05X\n",
                hdr->entry_pc, hdr->ret_pc, hdr->job_desc_lsa, hdr->r4_flag, hdr->edge_ctx_lsa);
        fprintf(f, "verts=%u active_verts=%u idx_in=%u idx_out=%u\n",
                hdr->num_verts, hdr->num_active_verts, hdr->num_idx_in, hdr->num_idx_out);
        fprintf(f, "events: ops=%u atomics=%u dmas=%u rsx_patches=%u\n",
                hdr->op_count, hdr->atomic_count, hdr->dma_count, hdr->rsx_patch_count);
        fprintf(f, "op_mask=0x%012llX\nop_hist:", (unsigned long long)op_mask);
        for (uint32_t i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
            if (hdr->op_hist[i]) fprintf(f, " op%u=%u", i, hdr->op_hist[i]);
        }
        fprintf(f, "\n\n[OPCODES (%u)]\n", ws->op_count);
        for (uint32_t i = 0; i < ws->op_count; ++i) {
            const EdgeDumpOpEvent* e = &ws->ops[i];
            fprintf(f, "  #%04u op=%2u hdl=0x%05X cur=0x%05X cmd=%08X.%08X v=%u act=%u idx=%u/%u jts=0x%08X\n",
                    e->seq, e->op, e->handler_pc, e->bytecode_cursor,
                    e->cmd_words[0], e->cmd_words[1],
                    e->num_verts, e->num_active_verts, e->num_idx, e->max_idx, e->jts_field);
        }
        fprintf(f, "\n[ATOMICS (%u)]\n", ws->atomic_count);
        for (uint32_t i = 0; i < ws->atomic_count; ++i) {
            const EdgeDumpAtomicEvent* a = &ws->atomics[i];
            fprintf(f, "  #%04u cmd=0x%02X stat=%u ea=0x%08X lsa=0x%05X req=%u outInfo=0x%05X\n",
                    a->seq, a->cmd, a->atomic_stat, a->ea, a->lsa, a->req_bytes, a->out_info_lsa);
            fprintf(f, "    before:");
            for (int w = 0; w < 8; ++w) fprintf(f, " %08X", edge_buf_be32(a->before_line + w * 4));
            fprintf(f, "\n    after: ");
            for (int w = 0; w < 8; ++w) fprintf(f, " %08X", edge_buf_be32(a->after_line + w * 4));
            fprintf(f, "\n");
        }
        fprintf(f, "\n[DMAs (%u)]\n", ws->dma_count);
        for (uint32_t i = 0; i < ws->dma_count; ++i) {
            const EdgeDmaMemRecord* r = &ws->dmas[i];
            fprintf(f, "  #%04u %s cmd=0x%02X ea=0x%08X lsa=0x%05X size=%u tag=%u%s\n",
                    r->hdr.seq,
                    r->hdr.is_put ? "PUT" : (is_mfc_get_cmd(r->hdr.cmd) ? "GET" : "MFC"),
                    r->hdr.cmd, r->hdr.ea, r->hdr.lsa, r->hdr.size, r->hdr.tag,
                    r->hdr.is_rsx_patch ? " [RSX_PATCH]" : "");
            if (r->hdr.before_len) {
                uint32_t nw = r->hdr.before_len / 4u;
                if (nw > 8u) nw = 8u;
                fprintf(f, "    before:");
                for (uint32_t w = 0; w < nw; ++w)
                    fprintf(f, " %08X", edge_buf_be32(ws->arena + r->before_off + w * 4u));
                fprintf(f, "\n");
            }
            if (r->hdr.payload_len) {
                uint32_t nw = r->hdr.payload_len / 4u;
                if (nw > 8u) nw = 8u;
                fprintf(f, "    after: ");
                for (uint32_t w = 0; w < nw; ++w)
                    fprintf(f, " %08X", edge_buf_be32(ws->arena + r->payload_off + w * 4u));
                fprintf(f, "\n");
            }
        }
        fclose(f);
    }

    (void)ctx;
    fprintf(stderr, "[edge-dump] wrote %s (verts=%u idx=%u->%u ops=%u atomics=%u dmas=%u patches=%u mask=0x%012llX)\n",
            bin_path, hdr->num_verts, hdr->num_idx_in, hdr->num_idx_out,
            hdr->op_count, hdr->atomic_count, hdr->dma_count, hdr->rsx_patch_count,
            (unsigned long long)op_mask);
    fflush(stderr);
}

void spu_edge_probe_job_end(spu_context* ctx)
{
    EdgeThreadState* st = &t_edge;
    uint64_t t1_ns, dt_ns;
    uint32_t v100 = 0, v104 = 0, i114 = 0, i118 = 0, out_info = 0, jts = 0;

    if (!st->in_job) return;
    t1_ns = edge_now_ns();
    dt_ns = (t1_ns >= st->t0_ns) ? (t1_ns - st->t0_ns) : 0ull;

    refresh_counts_from_ctx(ctx->ls, st->edge_ctx_lsa,
                            &v100, &v104, &i114, &i118, &out_info, &jts);
    if (v100 > st->num_verts) st->num_verts = v100;
    if (v104 > st->num_active_verts) st->num_active_verts = v104;
    st->num_idx_out = i114;

    if (g_prof_enabled) {
        probe_lock();
        edge_fold_stats_locked(&g_win_stats, st, dt_ns);
        edge_fold_stats_locked(&g_tot_stats, st, dt_ns);
        probe_unlock();
    }

    if (st->capturing_dump && st->ws && g_dump_active && st->num_verts >= g_dump_min_verts) {
        int do_write = 0;
        uint32_t slot_idx = 0u;

        if (g_dump_unique) {
            uint64_t sig = edge_compute_op_mask(st->op_hist) |
                           ((st->num_idx_out > 0u) ? (1ull << 63) : 0ull);
            probe_lock();
            if (g_dump_active && g_dump_written < (int64_t)g_dump_max &&
                g_seen_sig_count < 256u) {
                uint32_t i;
                int seen = 0;
                for (i = 0; i < g_seen_sig_count; ++i) {
                    if (g_seen_sigs[i] == sig) {
                        seen = 1;
                        break;
                    }
                }
                if (!seen) {
                    g_seen_sigs[g_seen_sig_count++] = sig;
                    slot_idx = (uint32_t)g_dump_written;
                    g_dump_written++;
                    do_write = 1;
                    edge_disable_dump_if_full(g_dump_written);
                }
            }
            probe_unlock();
        } else {
            int64_t q = atomic_inc64(&g_qualifying_seen) - 1;
            if (q >= (int64_t)g_dump_skip) {
                uint64_t rel = (uint64_t)(q - (int64_t)g_dump_skip);
                if (rel < (uint64_t)g_dump_max) {
                    slot_idx = (uint32_t)rel;
                    do_write = 1;
                }
            }
        }

        if (do_write) {
            EdgeDumpFileHeader hdr;
            EdgeDumpWorkspace* ws = st->ws;

            memcpy(ws->exit_gprs, ctx->gpr, sizeof(ws->exit_gprs));
            memcpy(ws->exit_ls, ctx->ls, SPU_LS_SIZE);

            memset(&hdr, 0, sizeof(hdr));
            memcpy(hdr.magic, "EDGEJOB1", 8);
            hdr.version = 1u;
            hdr.header_size = (uint32_t)sizeof(hdr);
            hdr.job_seq = st->job_seq;
            hdr.spu_id = ctx->spu_id;
            hdr.duration_ns = dt_ns;
            hdr.entry_pc = SPU_EDGE_ENTRY_PC;
            hdr.ret_pc = st->ret_pc;
            hdr.job_desc_lsa = st->job_desc_lsa;
            hdr.r4_flag = st->r4_flag;
            hdr.edge_ctx_lsa = st->edge_ctx_lsa;
            hdr.num_verts = st->num_verts;
            hdr.num_active_verts = st->num_active_verts;
            hdr.num_idx_in = st->num_idx_in;
            hdr.num_idx_out = st->num_idx_out;
            hdr.op_count = ws->op_count;
            hdr.dma_count = ws->dma_count;
            hdr.atomic_count = ws->atomic_count;
            hdr.rsx_patch_count = ws->rsx_patch_count;
            for (uint32_t i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
                hdr.op_hist[i] = st->op_hist[i];
            }

            probe_lock();
            write_job_dump(ctx, st, &hdr, slot_idx);
            probe_unlock();

            if (!g_dump_unique) {
                edge_disable_dump_if_full(atomic_inc64(&g_dump_written));
            }
        }
    }

    st->in_job = 0;
    st->capturing_dump = 0;
    t_mod.edge_just_ended = 1;
    t_mod.edge_last_ret_pc = st->ret_pc;
    t_mod.edge_end_ns = t1_ns;
}

void spu_edge_probe_on_drain_return(spu_context* ctx, uint32_t return_pc)
{
    EdgeThreadState* st = &t_edge;
    uint32_t rpc = return_pc & SPU_LS_MASK;
    if (EDGE_UNLIKELY(st->in_job) && rpc == st->ret_pc) {
        spu_edge_probe_job_end(ctx);
    }
    if (g_prof_enabled && t_mod.in_pm) {
        int new_img = spu_edge_probe_owner_image(ctx, rpc);
        if (new_img != t_mod.cur_img) {
            int prev_img = t_mod.cur_img;
            uint64_t now_ns = edge_now_ns();
            edge_mod_switch_image(new_img, now_ns);
            t_mod.cur_entry_pc = rpc;
            t_mod.cur_entry_lr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            t_mod.cur_entry_src = 2;
            edge_diag_on_enter_target(ctx, prev_img, new_img, 2, rpc, now_ns);
            if (new_img != t_mod.pm_image_id && new_img != SPU_EDGE_OVERLAY_ID) {
                t_mod.edge_just_ended = 0;
            }
        }
        if (new_img == t_mod.pm_image_id && rpc == t_mod.active_job_ret_pc) {
            t_mod.active_job_ret_pc = 0u;
        }
    }
}

void spu_edge_probe_pm_begin(int pm_image_id)
{
    int b;
    if (!g_probe_inited) spu_edge_probe_init();
    if (!g_prof_enabled) return;

    memset(&t_mod, 0, sizeof(t_mod));
    t_mod.in_pm = 1;
    t_mod.pm_image_id = pm_image_id;
    t_mod.cur_img = pm_image_id;
    t_mod.cur_entry_src = 0;
    t_mod.t_switch_ns = edge_now_ns();
    b = edge_mod_bucket(pm_image_id);
    t_mod.acc.jobs[b]++;
    if (b == 9) edge_mod_record_other_img(&t_mod.acc, pm_image_id);
}

void spu_edge_probe_pm_end(void)
{
    if (!g_prof_enabled || !t_mod.in_pm) return;
    edge_mod_switch_image(t_mod.pm_image_id, edge_now_ns());
    t_mod.in_pm = 0;

    probe_lock();
    edge_mod_fold_locked(&g_mod_win, &t_mod.acc);
    edge_mod_fold_locked(&g_mod_tot, &t_mod.acc);
    edge_diag_fold_locked(&g_diag_tot, &t_mod.diag);
    probe_unlock();
}

void spu_edge_probe_on_dispatch(spu_context* ctx, uint32_t target_pc)
{
    uint32_t pc = target_pc & SPU_LS_MASK;
    if (g_prof_enabled && pc == 0x0F5B8u && spu_edge_probe_is_edge_active(ctx, pc)) {
        t_mod.diag.hits_0f5b8++;
    }
    if (g_prof_enabled && t_mod.in_pm) {
        int new_img = spu_edge_probe_owner_image(ctx, pc);
        if (new_img != t_mod.cur_img) {
            int prev_img = t_mod.cur_img;
            uint64_t now_ns = edge_now_ns();
            edge_mod_switch_image(new_img, now_ns);
            t_mod.cur_entry_pc = pc;
            t_mod.cur_entry_lr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            t_mod.cur_entry_src = 1;
            edge_diag_on_enter_target(ctx, prev_img, new_img, 1, pc, now_ns);
            if (prev_img == t_mod.pm_image_id && new_img != t_mod.pm_image_id &&
                t_mod.active_job_ret_pc == 0u) {
                int nb = edge_mod_bucket(new_img);
                t_mod.acc.jobs[nb]++;
                if (nb == 9) edge_mod_record_other_img(&t_mod.acc, new_img);
                t_mod.active_job_ret_pc = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
            }
            if (new_img != t_mod.pm_image_id && new_img != SPU_EDGE_OVERLAY_ID) {
                t_mod.edge_just_ended = 0;
            }
        }
        if (new_img == t_mod.pm_image_id && pc == t_mod.active_job_ret_pc) {
            t_mod.active_job_ret_pc = 0u;
        }
    }

    if (pc == SPU_EDGE_ENTRY_PC && spu_edge_probe_is_edge_active(ctx, pc)) {
        spu_edge_probe_job_begin(ctx);
    } else if (t_edge.in_job) {
        spu_edge_probe_on_branch(ctx, pc);
    }
}

void spu_edge_probe_on_irq(spu_context* ctx)
{
    if (!g_prof_enabled || !t_mod.in_pm) return;
    if (ctx->image_id != t_mod.cur_img) {
        edge_mod_switch_image(ctx->image_id, edge_now_ns());
        t_mod.cur_entry_pc = ctx->pc & SPU_LS_MASK;
        t_mod.cur_entry_lr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
        t_mod.cur_entry_src = 3;
    }
}

void spu_edge_probe_mod_atomic(spu_context* ctx, uint32_t cmd)
{
    int is_llar = (cmd == MFC_GETLLAR_CMD);
    int is_putllc = (cmd == MFC_PUTLLC_CMD);
    if (!g_prof_enabled || (!is_llar && !is_putllc)) return;

    if (t_mod.in_pm) {
        int b = edge_mod_bucket(t_mod.cur_img);
        if (is_llar) {
            t_mod.acc.llar[b]++;
            if (t_mod.cur_img == SPU_EDGE_OVERLAY_ID && !t_edge.in_job) {
                uint32_t cpc = ctx->pc & SPU_LS_MASK;
                uint32_t clr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
                int r0 = ctx->resident_code[0].image_id;
                t_mod.diag.nojob_llars++;
                edge_diag_record_llar(&t_mod.diag, t_mod.cur_entry_src,
                                      t_mod.cur_entry_pc, cpc, clr, r0, 1ull);
            }
        }
        if (is_putllc) t_mod.acc.putllc[b]++;
        if (b == 9) edge_mod_record_other_img(&t_mod.acc, t_mod.cur_img);
    } else {
        int img = spu_edge_probe_owner_image(ctx, ctx->pc);
        int b = edge_mod_bucket(img);
        probe_lock();
        if (is_llar) { g_mod_win.llar[b]++; g_mod_tot.llar[b]++; }
        if (is_putllc) { g_mod_win.putllc[b]++; g_mod_tot.putllc[b]++; }
        if (b == 9) {
            edge_mod_record_other_img(&g_mod_win, img);
            edge_mod_record_other_img(&g_mod_tot, img);
        }
        probe_unlock();
    }
}

void spu_edge_probe_mod_dma(spu_context* ctx, uint32_t cmd, uint32_t ea, uint32_t size)
{
    int is_get, is_put;
    uint64_t bytes;
    if (!g_prof_enabled) return;

    is_get = is_mfc_get_cmd(cmd);
    is_put = is_mfc_put_cmd(cmd);
    if (!is_get && !is_put) return;

    bytes = edge_mfc_xfer_bytes(ctx, cmd, ea, size);
    if (t_mod.in_pm) {
        int b = edge_mod_bucket(t_mod.cur_img);
        if (is_get) t_mod.acc.dma_get_bytes[b] += bytes;
        if (is_put) {
            t_mod.acc.dma_put_bytes[b] += bytes;
            if (t_mod.cur_img == SPU_EDGE_OVERLAY_ID && !t_edge.in_job) {
                uint32_t cpc = ctx->pc & SPU_LS_MASK;
                uint32_t clr = ctx->gpr[0]._u32[0] & SPU_LS_MASK;
                uint32_t b32 = (bytes > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)bytes;
                int r0 = ctx->resident_code[0].image_id;
                t_mod.diag.nojob_puts++;
                t_mod.diag.nojob_put_bytes += bytes;
                edge_diag_record_put(&t_mod.diag, t_mod.cur_entry_src,
                                     t_mod.cur_entry_pc, cpc, clr, r0,
                                     1ull, bytes, b32, b32);
            }
        }
        if (b == 9) edge_mod_record_other_img(&t_mod.acc, t_mod.cur_img);
    } else {
        int img = spu_edge_probe_owner_image(ctx, ctx->pc);
        int b = edge_mod_bucket(img);
        probe_lock();
        if (is_get) { g_mod_win.dma_get_bytes[b] += bytes; g_mod_tot.dma_get_bytes[b] += bytes; }
        if (is_put) { g_mod_win.dma_put_bytes[b] += bytes; g_mod_tot.dma_put_bytes[b] += bytes; }
        if (b == 9) {
            edge_mod_record_other_img(&g_mod_win, img);
            edge_mod_record_other_img(&g_mod_tot, img);
        }
        probe_unlock();
    }
}

void spu_edge_probe_report_window(uint32_t frames, double wall_s, double spu_busy_s)
{
    static uint32_t s_diag_wins = 0;
    EdgeTelemetryStats w;
    EdgeModStats mw;
    EdgeDiagStats dsnap;
    int print_diag = 0;
    double edge_s, jpf, avg_v, avg_av, avg_ii, avg_io, pct_spu;

    if (!g_prof_enabled) return;
    if (!frames) frames = 20u;

    probe_lock();
    w = g_win_stats;
    memset(&g_win_stats, 0, sizeof(g_win_stats));
    mw = g_mod_win;
    memset(&g_mod_win, 0, sizeof(g_mod_win));
    if (mw.time_ns[6] > 0ull || g_diag_tot.nojob_puts > 0ull) {
        if ((++s_diag_wins % 30u) == 1u) {
            dsnap = g_diag_tot;
            print_diag = 1;
        }
    }
    probe_unlock();

    edge_s = (double)w.time_ns * 1e-9;
    jpf = (double)w.jobs / (double)frames;
    avg_v = w.jobs ? ((double)w.sum_verts / (double)w.jobs) : 0.0;
    avg_av = w.jobs ? ((double)w.sum_active_verts / (double)w.jobs) : 0.0;
    avg_ii = w.jobs ? ((double)w.sum_idx_in / (double)w.jobs) : 0.0;
    avg_io = w.jobs ? ((double)w.sum_idx_out / (double)w.jobs) : 0.0;
    pct_spu = (spu_busy_s > 0.0) ? (100.0 * edge_s / spu_busy_s) : 0.0;

    fprintf(stderr,
            "[EDGE-PROF] jobs=%llu (%.1f/f) | t=%.3fs (%.0f%% SPU, %.2fms/f, wall=%.2fs) | "
            "avg v=%.0f (act=%.0f) idx=%.0f->%.0f | dma g=%llu(%.1fMB) p=%llu(%.1fMB) jts=%llu | "
            "atom llar=%llu ok=%llu fail=%llu ring=%.1fMB\n",
            (unsigned long long)w.jobs, jpf,
            edge_s, pct_spu, (edge_s * 1000.0) / (double)frames, wall_s,
            avg_v, avg_av, avg_ii, avg_io,
            (unsigned long long)w.dma_gets, (double)w.dma_get_bytes / (1024.0 * 1024.0),
            (unsigned long long)w.dma_puts, (double)w.dma_put_bytes / (1024.0 * 1024.0),
            (unsigned long long)w.jts_patches,
            (unsigned long long)w.atom_llar, (unsigned long long)w.atom_putllc_ok,
            (unsigned long long)w.atom_putllc_fail, (double)w.ring_alloc_bytes / (1024.0 * 1024.0));

    if (w.jobs) {
        fprintf(stderr, "[EDGE-OPHIST]");
        for (uint32_t i = 0; i < SPU_EDGE_NUM_OPCODES; ++i) {
            if (w.op_hist[i]) {
                fprintf(stderr, " op%u=%llu", i, (unsigned long long)w.op_hist[i]);
            }
        }
        fprintf(stderr, "\n");
    }
    edge_print_mod_table("SPU-MOD", &mw, frames, spu_busy_s);
    if (print_diag) {
        edge_print_diag_summary(&dsnap);
    }
    fflush(stderr);
}

void spu_edge_probe_on_flip(void)
{
    static uint32_t s_flips = 0;
    static uint64_t s_t0 = 0;
    if (!g_prof_enabled) return;
    if (!s_t0) s_t0 = edge_now_ns();
    if (++s_flips % 20u == 0u) {
        uint64_t t1 = edge_now_ns();
        double wall_s = (t1 > s_t0) ? ((double)(t1 - s_t0) * 1e-9) : 0.0;
        s_t0 = t1;
        spu_edge_probe_report_window(20u, wall_s, 0.0);
    }
}
