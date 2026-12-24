/*
 * ps3recomp - D3D12 RSX Backend
 *
 * Translates RSX GPU state to D3D12 rendering commands.
 *
 * Phase 1 implementation:
 *   - Win32 window + D3D12 device + swap chain
 *   - Clear render target to RSX clear color
 *   - Present with vsync
 *   - Basic vertex-colored triangle rendering
 *
 * This file is C with COM calls (D3D12 is a COM API).
 * We use the C interface (__uuidof not available in C, so we
 * define GUIDs manually).
 */

#ifdef _WIN32

#include <time.h>
#include <stdarg.h>
#include "ps3emu/log_first.h"
#include "ps3emu/ps3_ftrace.h"
#include "rsx_d3d12_backend.h"
#include "rsx_d3d12_edge_gpu.h"
#include "rsx_present_policy.h"
#include "rsx_gpu_wait.h"
#include "rsx_primitives.h"
#include "rsx_vertex_fetch.h"
#include "rsx_texture_layout.h"
#include "cellGcmSys.h"   /* cellGcmGetDisplayBufferByFlipIndex: the flipped buffer, for the drop counters */
#include "rsx_present_thread.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

/* We need these GUIDs — define them here to avoid uuid.lib dependency.
 * initguid.h only turns DEFINE_GUID into a definition for headers included
 * after it, so it has to come first. */
#include <initguid.h>

/* D3D12 headers */
#include <d3d12.h>
#include <d3d12sdklayers.h>   /* ID3D12Debug / ID3D12InfoQueue */
#include <dxgi1_4.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include "rsx_d3d12_shader_cache.h"
#include "rsx_d3d12_pso_cache.h"
#if defined(__AVX2__) || defined(__SSE4_1__) || defined(__F16C__)
#include <immintrin.h>
#endif
#include "rsx_d3d12_device.h"
#include "rsx_fp_decompiler.h"
#include "rsx_vp_decompiler.h"

/* Link libraries */
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

/* ---------------------------------------------------------------------------
 * Constants
 * -----------------------------------------------------------------------*/

#define FRAME_COUNT         2   /* double buffering */
#define MAX_VERTICES   1048576  /* legacy non-VP buffer / non-GF max */
#define VP_VB_MAX_VERTS_GF 262144u /* 64 MB/parity = 128 MB UPLOAD + 64 MB DEFAULT when GPU-fetch is on */
#define VP_MAX_INDICES  (1u << 21)  /* per-frame index buffer (16 MB UPLOAD + 8 MB DEFAULT; holds 4M 16-bit indices) */
#define MAX_DRAWS         6144  /* per-frame draw records */
/* Per-draw VP constant-buffer slot: vp_c[512] + posscale + posoffset
 * (514 vec4 = 8224 B) rounded up to D3D12's 256-byte CBV alignment.
 * Constants are snapshotted at RECORD time -- wave's passes each set their
 * own texScale/offset uniforms, so one per-frame snapshot ran every pass
 * with the LAST pass's constants. */
#define VP_CB_STRIDE      8448
/* b1 per-draw FP slot: fp_constants[0..254] + fp_alpha (256 float4 = 4096 B). */
#define VP_FPCB_STRIDE    4096
#define VERTEX_STRIDE       36  /* bytes per host vertex: pos3 + col4 + uv2 */

typedef struct {
    u32 vb_byte_offset; /* offset into vb_mapped where this draw's verts live */
    u32 vertex_count;
    u32 topology;       /* rsx_topology (NOT a D3D value; see topo_to_d3d) */
    int textured;       /* 1 = sample the bound font/atlas texture (dbgfont) */
    int is_vp;          /* 1 = real VP path: vb_byte_offset indexes vp_vb (float4) */
    /* VP path per-draw shader/texture state, captured at draw_arrays time. */
    u32 fp_addr;        /* SET_SHADER_PROGRAM value (guest FP ucode location)   */
    u32 fp_ctrl;        /* SET_SHADER_CONTROL export bits at draw time (FP_CTRL_BITS) */
    u32 shader_packer;  /* SET_SHADER_PACKER (0x1FEC: integer FB sRGB output)   */
    u32 alpha_ctl;      /* alpha test: enable<<16 | (func&0xFF)<<8 | ref */
    u32 begin_epoch;    /* SET_BEGIN_END generation, for batch concatenation */
    u32 cull;           /* packed face culling: bit0 enable, bit1 cull FRONT
                         * (else BACK), bit2 front face is CCW. RSX culls back
                         * faces on most solid geometry; rendering everything
                         * double-sided lets a shell's interior faces show
                         * through and shade unlit (black). */
    u64 zs_key;         /* packed guest depth/stencil state (rsx_zs_key), PSO key */
    u32 stencil_ref;    /* guest stencil reference at draw time (dynamic state) */
    int depth_bias;     /* polygon offset constant bias (D24_UNORM units) */
    float slope_bias;   /* polygon offset slope-scaled depth bias */
    u32 cmask;          /* D3D write mask from SET_COLOR_MASK at draw time
                         * (wave's sim passes write single lanes of the height
                         * maps; ignoring the mask stomped persistent state) */
    /* Per-unit textures (t0-t3): decompiled FPs sample up to 4 units
     * (demosaic's interpolation passes read 3). Captured at draw time. */
    struct {
        u32 off;        /* resolved vm offset (guest upload source), 0 = none */
        u32 raw;        /* raw RSX offset (offscreen-RT matching) */
        u32 w, h, fmt;  /* dims + RSX base format */
        u32 ctrl1;      /* NV4097 TEXTURE_CONTROL1: component remap crossbar */
        u32 mips;       /* SET_TEXTURE_FORMAT bits 16..31: mipmap level count.
                         * Cube faces sit one whole mip pyramid apart, so this
                         * is what sets the face stride. */
        u32 pitch;      /* SET_TEXTURE_CONTROL3 bits 0..19: row pitch for linear textures */
        int cube;       /* SET_TEXTURE_FORMAT bit 2: a cube texture. Sampled
                         * with a 3-component direction, not a 2D uv -- treating
                         * one as 2D is what makes an environment-mapped chrome
                         * surface come out with black patches and banding. */
        int set;
        u32 addr, filter, ctrl0, border;   /* TEXTURE_ADDRESS/FILTER/CONTROL0/BORDER_COLOR */
        u8  loc;        /* 1 = LOCAL, 2 = MAIN */
    } tex[16];
    int tex_rt[16];     /* pre-pass: OffRT index sampled by unit, -1 = none */
    int tex_ds[16];     /* pre-pass: OffDS read through unit u (its colour copy is tex_rt), -1 = none */
    int tex_cube[16];   /* pre-pass: OffCube index sampled by unit (GPU-rendered cubemap), -1 = none */
    u32 tex_cube_stride[16]; /* byte stride between consecutive cubemap face OffRTs */
    int tex_mip[16];    /* pre-pass: OffMip index sampled by unit (GPU-rendered mip chain), -1 = none */
    int tex_slot;       /* legacy single-slot path (atlas); -1 = none */
    int vs_idx;         /* VPVSEntry slot for this draw's vertex program (-1 = primary) */
    int blend;          /* guest blend enable at draw time */
    u32 blend_key;      /* packed guest blend state (factors+equation), PSO key */
    float blend_factor[4]; /* OMSetBlendFactor RGBA for CONSTANT_COLOR/ALPHA */
    /* Render-to-texture: which colour surface this op targets. 0 = a display
     * buffer (the swap-chain backbuffer); else the resolved vm offset of an
     * offscreen surface (demosaic chains its effect passes through local-
     * memory buffers and composites from them). */
    u32 rt_off;
    /* Which per-draw constant slot this record's constants were written to.
     * vp_record_cb writes them keyed by the RECORD index, so any pass that
     * reorders or compacts s_d3d.draws (DRAW_KEEP_TEX, DRAW_LAST_TEX,
     * DRAW_LIMIT) would otherwise make every surviving draw read some other
     * object's MVP -- silently transforming it somewhere else entirely. */
    u32 cb_slot;
    u32 fpcb_slot;
    ID3D12PipelineState* pso;   /* resolved once in render_frame prepass */
    u16 fp_sampled_mask;        /* texture units actually sampled by fp_addr */
    u32 srv_draw_idx;           /* pre-pass: draw index owning the 16-slot SRV window */
    u32 rt_mrt[3];      /* colour targets B,C,D (MRT1/2/3), 0 = none. Deferred
                         * shading G-buffers write 3-4 targets in one pass. */
    u32 rt_w, rt_h;     /* surface clip dims at record time (offscreen RT size) */
    u32 rt_fmt;         /* RSX surface colour format (SET_SURFACE_FORMAT [4:0]) */
    u32 rt_pitch[4];    /* guest row pitch for the primary and additional colour targets */
    u32 zeta_off;       /* depth surface (SET_SURFACE_ZETA_OFFSET) when the surface has one */
    u8  rt_loc;         /* 1 = LOCAL, 2 = MAIN */
    u8  rt_mrt_loc[3];  /* 1 = LOCAL, 2 = MAIN */
    u8  zeta_loc;       /* 1 = LOCAL, 2 = MAIN */
    int no_color;       /* colour target NONE with a depth surface: a depth-only pass */
    /* Guest viewport rect at draw time (target pixels). Sub-viewport layouts
     * (wave's debug tiles) position quads with this, not with constants --
     * forcing full-target viewports drew every tile window-sized. */
    u32 vp_x, vp_y, vp_w, vp_h;
    u32 sc_x, sc_y, sc_w, sc_h; /* guest scissor rect (NV4097_SET_SCISSOR_HORIZONTAL/VERTICAL) */
    float vp_scale[3], vp_off[3]; /* guest viewport scale/offset (0x0A20/0x0A30) */
    /* Ordered clear op (offscreen surfaces only; display clears stay the
     * frame-start backbuffer clear). is_clear records also set is_vp so the
     * legacy replay pass skips them. */
    int   is_clear;
    float cc[4];
    u32   clear_mask;   /* CLEAR_SURFACE bits: 0x01 depth, 0x02 stencil, 0xF0 colour */
    float clear_z;
    u8    clear_s;
    /* Indexed VP draw (upload_tris_vp_ix): ib_first/index_count are u32
     * indices into vp_ib, relative to the vertex at vb_byte_offset. */
    int   indexed;
    u8    static_geom;
    u8    gpu_fetch;
    u8    ib_16bit;
    int   edge_gpu_slot; /* >= 0 if drawn via GPU Edge Compute + ExecuteIndirect */
    u32   ib_first, index_count;
    u32   gf_desc_slot, gf_start_vtx;
} D3D12DrawRecord;
/* An indexed run (upload_tris_vp_ix) may take the next batch; cleared with the records. */
static int s_ix_run_valid;

/* Per-frame multi-pass indexed draw cache: reuses already-unpacked (vp_vb, vp_ib)
 * slices when the same static mesh is drawn again in a later pass of the same
 * frame (e.g. shadow map -> depth prepass -> G-buffer -> reflection). Validated
 * by both stream signature and a fast guest vertex/index content fingerprint so
 * ring-buffer overwrites (Edge Geometry scratch) never return stale vertices. */
#define IX_DC_SIZE 32768u
typedef struct {
    u64 key;
    u64 fp;
    u32 gen;
    u32 first;
    u32 count;
    u32 decoded_mask;
    u32 vb_byte_offset;
    u32 vertex_count;
    u32 ib_first;
    u32 index_count;
    u8  gpu_fetch;
    u8  ib_16bit;
    u32 gf_desc_slot;
} IxDrawCacheEntry;
static IxDrawCacheEntry s_ix_dc[IX_DC_SIZE];
static u32 s_ix_dc_gen = 1;
static void ix_dc_reset(void)
{
    if (++s_ix_dc_gen == 0) { memset(s_ix_dc, 0, sizeof s_ix_dc); s_ix_dc_gen = 1; }
}

/* Cross-frame persistent static geometry cache in DEFAULT-heap VRAM:
 * indexed draws whose key+fingerprint stay identical across consecutive frames
 * are promoted once from vp_vb/vp_ib into static_vb_gpu/static_ib_gpu and
 * reused across subsequent frames with zero CPU vertex/index unpacking. */
#define VP_STATIC_MAX_VERTS     786432u     /* 192 MB DEFAULT-heap VRAM */
#define VP_STATIC_MAX_INDICES   (1u << 22)  /* 16 MB DEFAULT-heap VRAM */
#define VP_STATIC_SETS          16384u      /* 2-way set-associative = 32768 entries */
#define VP_STATIC_MAX_PROMOTES  4096u

typedef struct {
    u64 key;
    u64 fp;
    u32 gen;
    u32 first;
    u32 count;
    u32 decoded_mask;
    u32 vb_byte_offset;
    u32 vertex_count;
    u32 ib_first;
    u32 index_count;
    u64 last_frame;
    u8  state; /* 0=empty, 1=candidate(seen 1 frame), 2=resident in static VRAM */
    u8  churn; /* increments on fp mismatch; >=2 skips promotion */
} StaticGeomEntry;

typedef struct {
    u32 src_vb_byte;
    u32 dst_vb_byte;
    u32 vb_bytes;
    u32 src_ib_off;
    u32 dst_ib_off;
    u32 ib_count;
} StaticPromoteCopy;

static StaticGeomEntry   s_sc_table[VP_STATIC_SETS][2];
static u32               s_sc_gen = 1;
static u32               s_static_vb_used = 0;
static u32               s_static_ib_used = 0;
static int               s_static_need_reset = 0;
static StaticPromoteCopy s_static_promotes[2][VP_STATIC_MAX_PROMOTES];
static u32               s_static_promote_n[2] = {0, 0};

/* Cached CPU scratch index buffer so vertex decoding never interleaves
 * writes across two Write-Combined UPLOAD heaps (vp_vb and vp_ib). */
static u32* s_ib_scratch = NULL;
static u32  s_ib_scratch_cap = 0;
static inline u32* ib_scratch_get(u32 need)
{
    if (need <= s_ib_scratch_cap) return s_ib_scratch;
    u32 cap = s_ib_scratch_cap ? s_ib_scratch_cap : 65536u;
    while (cap < need) cap *= 2u;
    u32* nb = (u32*)realloc(s_ib_scratch, (size_t)cap * sizeof(u32));
    if (!nb) return NULL;
    s_ib_scratch = nb;
    s_ib_scratch_cap = cap;
    return s_ib_scratch;
}

#define GF_RAW_MAX_BYTES (64u * 1024u * 1024u)
#define EDGE_GPU_VB_MAX_BYTES         (48u * 1024u * 1024u)
#define EDGE_GPU_IN_MAX_BYTES         (32u * 1024u * 1024u)
#define EDGE_GPU_IB_MAX_INDICES       (4u * 1024u * 1024u)
#define EDGE_GPU_CULL_MAX_VERTS       (1024u * 1024u)
#define EDGE_GPU_MAX_JOBS_PER_FRAME   4096u
#define EDGE_GPU_MAX_DEC_GROUPS       24576u /* 24576 * 8B = 192 KB per parity */
#define EDGE_GPU_MAX_CULL_GROUPS      24576u /* 24576 * 8B = 192 KB per parity */
#define EDGE_GPU_TILES_PARITY_BYTES   ((EDGE_GPU_MAX_DEC_GROUPS + EDGE_GPU_MAX_CULL_GROUPS) * 8u) /* 384 KB */
#define GF_DESC_STRIDE   512u
typedef struct {
    u32   attr[16][4];
    float def[16][4];
} GPUVtxDesc;

/* Offscreen render target (render-to-texture). Persistent across frames --
 * pass N's output is sampled by pass N+1 and possibly by later frames. */
typedef struct {
    ID3D12Resource*       res;
    ID3D12Resource*       up;          /* init-upload staging (kept alive) */
    u32                   off, w, h;   /* raw RSX offset + guest dims */
    u32                   rw, rh;      /* host D3D12 resource dims (scaled) */
    u32                   dxgi;        /* DXGI_FORMAT of the resource */
    D3D12_RESOURCE_STATES st;          /* tracked resource state */
    u32                   write_gen;   /* bumped by every clear/draw into this RT */
    int                   used;        /* referenced this frame */
    u8                    loc;         /* 1 = LOCAL, 2 = MAIN */
    u8                    is_ds_copy;  /* 1 = packed colour copy created by ds_convert */
    u64                   last_used_frame; /* frame_count when last targeted or sampled (LRU) */
    u32                   byte_size;   /* guest surface byte footprint for overlap invalidation */
    u64                   write_epoch; /* present_epoch when last targeted */
    u64                   display_epoch; /* last display resolve, independent of mid-frame flushes */
    u64                   csum_checked_epoch;
    u32                   csum_2d_gen; /* cellGcm_2d_write_gen() when csum was verified */
    u32                   guest_ea;
    u32                   guest_csum;
    u32                   guest_probe_len;
} OffRT;

/* MLB presents a color surface through a double-width ARGB view. During
 * loading its backing memory may already contain unrelated texture data. */
static int is_display_resolve(const D3D12DrawRecord* dr, int unit)
{
    return unit == 0 && !dr->rt_off && !dr->blend && dr->vertex_count == 4 &&
           dr->tex[0].loc == 1 && dr->tex[0].fmt == 0xA5 &&
           dr->tex[0].w == 2 * dr->vp_w && dr->tex[0].h == dr->vp_h;
}
#define MAX_OFF_RTS  1024 /* titles with 40+ light-probe cubemaps (240+ faces) + bloom/impostor RTs */

/* GPU-rendered cubemap assembled from 6 consecutive OffRT face targets. */
typedef struct {
    ID3D12Resource*       res;         /* Texture2D array (6 slices), sampled as TextureCube */
    u32                   off, w, h;   /* base raw RSX offset + face dims */
    u32                   dxgi;        /* DXGI_FORMAT */
    D3D12_RESOURCE_STATES st;
    u32                   face_gen[6]; /* write_gen last copied from each face OffRT */
    u8                    loc;         /* 1 = LOCAL, 2 = MAIN */
    u64                   last_used_frame;
    int                   used;
} OffCube;
#define MAX_OFF_CUBES 128

/* GPU-rendered mipmapped 2D texture assembled from contiguous half-size OffRT
 * targets (e.g. MLB 15's 512->256->128->64->32 stadium crowd billboard atlas). */
#define MAX_OFF_MIPS   64
#define OFF_MIP_LEVELS 10
typedef struct {
    ID3D12Resource*       res;
    u32                   off, w, h;
    u32                   gw, gh;      /* guest level-0 dims */
    u32                   dxgi;
    u32                   levels;
    D3D12_RESOURCE_STATES st;
    u32                   mip_gen[OFF_MIP_LEVELS];
    u8                    loc;         /* 1 = LOCAL, 2 = MAIN */
    u64                   last_used_frame;
    int                   used;
} OffMip;

/* Depth surface, one per guest zeta offset. The pass chain keeps several
 * (God of War HD: the scene's 2x-AA depth at 0x17F0000 and the resolved depth
 * at 0x2240000) and reads one back as a texture, so they cannot share the one
 * depth buffer that is reset whenever a pass changes targets. */
typedef struct {
    ID3D12Resource*       res;         /* R24G8_TYPELESS: a D24S8 DSV and two SRVs */
    u32                   off, w, h;
    u32                   rw, rh;      /* host D3D12 resource dims (scaled) */
    D3D12_RESOURCE_STATES st;
    int                   cleared;     /* initialised to 1.0/0 on first use */
    u32                   gen;         /* bumped by every draw or clear that writes it */
    u32                   conv_gen;    /* gen its colour copy was made from */
    u64                   last_frame;  /* frame_count of the last pass that bound it */
    u8                    loc;         /* 1 = LOCAL, 2 = MAIN */
    u32                   byte_size;   /* guest depth surface byte footprint */
    u64                   write_epoch; /* present_epoch when last targeted */
    u64                   csum_checked_epoch;
    u32                   csum_2d_gen; /* cellGcm_2d_write_gen() when csum was verified */
    u32                   guest_ea;
    u32                   guest_csum;
    u32                   guest_probe_len;
} OffDS;
#define MAX_OFF_DS   64
#define RT_SRV_BASE  5   /* SRV heap slots 5..1028 hold offscreen-RT SRVs */
#define DS_SRV_BASE  (RT_SRV_BASE + MAX_OFF_RTS + 11) /* SRV heap slots 1040..1167 hold depth + stencil SRVs (2 per OffDS) */
/* Per-draw SRV windows: each VP draw gets 16 consecutive descriptors (t0-t15)
 * so multi-unit fragment programs see all their textures. */
#define DRAW_SRV_BASE (DS_SRV_BASE + MAX_OFF_DS * 2 + 16)
#define DRAW_SRV_STRIDE 16
#define DRAW_SRV_PER_FRAME (MAX_DRAWS * DRAW_SRV_STRIDE)
#define CS_DESC_PER_FRAME 256
#define CS_DESC_BASE (DRAW_SRV_BASE + FRAME_COUNT * DRAW_SRV_PER_FRAME)
#define CS_DESC_COUNT (FRAME_COUNT * CS_DESC_PER_FRAME)
#define SRV_HEAP_SIZE (CS_DESC_BASE + CS_DESC_COUNT)

typedef struct {
    ID3D12Resource* res;
    u32             fmt;
    u32             mapping;
    u32             gen;
    u8              cube;
} SrvCacheEntry;
static SrvCacheEntry                 s_srv_cache[SRV_HEAP_SIZE];
static u32                           s_srv_cache_gen = 1;
static D3D12_CPU_DESCRIPTOR_HANDLE   s_srv_cpu_start;

/* Per-frame VP texture slot: a guest texture uploaded for this frame's VP
 * draws (re-uploaded every frame -- gcm/cube's plasma animates in guest
 * memory). Each draw that samples it writes its own SRV into its window at
 * DRAW_SRV_BASE. */
typedef struct {
    ID3D12Resource* res;
    ID3D12Resource* up;
    u32 off, w, h, fmt; /* current contents (resource reused when dims match) */
    u32 pitch;
    u32 csum;           /* sparse checksum of the source bytes last uploaded */
    u64 local_dma_stamp;
    u64 raw_span;
    int cube;           /* resource is a 6-face cube, sampled as TextureCube */
    u8  uav_capable;    /* 1 if res was created with ALLOW_UNORDERED_ACCESS */
    u32 nmips;          /* mip levels in the resource (guest chain uploaded) */
    u32 raw_mips;       /* guest mips argument (fast-path cache key before layout calc) */
    u64 slide_epoch;    /* last present using this upload for the licensing slide */
    u32 key;            /* the ORIGINAL bound offset -- the cache lookup key. */
    int used;           /* referenced this frame */
    u64 last_frame;     /* frame_count when last referenced: the slot least
                         * recently used is the one given to a new texture */
} VPTexSlot;

/* When Start skips the movie, MLB can recycle the licensing slide's DXT1
 * allocation for player data before the last queued UI draw is consumed.
 * Keep the first upload for this sequence only. Other uses of this address
 * (including the player texture itself) still validate guest writes. */
static int mlb_license_slide(const D3D12DrawRecord* dr, int unit)
{
    return unit == 0 && dr->rt_off == 0x1110000u && dr->fp_addr == 0x1181u &&
           dr->vertex_count == 6 && dr->blend && dr->tex[0].loc == 1 &&
           dr->tex[0].raw == 0x2290000u && dr->tex[0].fmt == 0x86u &&
           dr->tex[0].w == 1024 && dr->tex[0].h == 512 && !dr->tex[0].cube;
}
/* Distinct textures uploadable per frame. */
#define VP_TEX_SLOTS 2048
/* Guest texture uploads are staged in one persistently mapped upload buffer,
 * a part per frame in flight, reset when that frame's command allocator is
 * (the GPU has finished its copies by then). A committed upload buffer per
 * texture cost about two thirds of a texture burst in God of War HD: 50 new
 * textures in one report interval spent 41 ms creating their upload buffers.
 * A texture that does not fit in what is left of the part uses its own buffer,
 * as before. */
#define TEX_RING_PART (16u << 20)

/* Decompiled-VS cache: one entry per distinct vertex-program ucode seen at
 * draw time (hashed). Apps switch VPs between draws (gcm/cube: its MVP cube VP
 * vs dbgfont-gcm's text VP); compiling only the first left later draws
 * transformed by the wrong program (text offscreen). */
typedef struct {
    u32 hash;               /* FNV-1a of the ucode */
    u32 branch_bits;        /* SET_TRANSFORM_BRANCH_BITS baked into BRB/CLB */
    ID3DBlob* vs;
    ID3DBlob* vs_gf;
    int uses_c03;
    u32 input_mask;
    u64 last_frame;
} VPVSEntry;
#define VP_VS_CACHE 2048 /* wave uses 5+ distinct VPs; at 4 the cache
                         * thrashed every frame and eviction shifted slots
                         * under recorded vs_idx values -- the display mesh
                         * drew with the WRONG vertex program (sub-rect +
                         * edge slivers instead of fullscreen). A fight in
                         * SoulCalibur II HD uses more than 16. */

/* Compiled guest-FP pipeline cache: decompiled VS (by cache slot) + decompiled
 * PS (fragment ucode at fp_addr). */
typedef struct {
    u32 fp_addr;
    int vs_idx;             /* VPVSEntry slot this PSO's VS came from */
    u32 vs_hash;            /* validates the slot hasn't been evicted */
    u32 gen;
    u32 blend;              /* packed guest blend key (enable+factors+eq, PSO key) */
    int nrt;                /* bound colour target count (PSO key)       */
    u32 rtfmt;              /* DXGI format of the colour targets (PSO key) */
    u32 ctrl;               /* SHADER_CONTROL export bits (PSO key)       */
    u32 ucode_hash;         /* FNV-1a of the FP ucode: apps re-patch inline
                             * constants per frame (wave's stamp position/
                             * amplitude) -- address-only keying served the
                             * stale compile forever. */
    u32 cmask;              /* colour write mask (PSO key) */
    u32 cull;               /* packed face culling (PSO key) */
    u32 cube_mask;          /* which units are cube textures (PSO key): the HLSL
                             * declares those samplers as TextureCube, so a cube
                             * and a 2D variant of the same program are different
                             * pipelines and must not share a cache entry. */
    u32 unnorm_mask;        /* unnormalized textures mask (PSO key) */
    u32 unnorm_dim[16][3];  /* unnormalized dimensions for scaling */
    u8  gamma_masks[16];    /* sRGB input texture lane masks (PSO key) */
    u8  expand_masks[16];   /* UNSIGNED_REMAP_BIASED lane masks (PSO key) */
    rsx_fp_shadow_desc shadow[16]; /* hardware depth-compare shadow maps (PSO key) */
    u32 srgb_out;           /* integer FB sRGB output conversion (PSO key) */
    u32 alpha_func;         /* buffered alpha-test compare func, 0 = off (PSO key) */
    u64 zs;                 /* depth/stencil state, rsx_zs_key (PSO key) */
    int depth_bias;         /* polygon offset depth bias (PSO key) */
    u32 slope_bias_bits;    /* polygon offset slope bias bit pattern (PSO key) */
    u8  gpu_fetch;          /* 1 = VS reads gf_raw(t20) + gf_desc(b2), empty InputLayout */
    volatile u8 compiling;  /* 1 = async worker compiling/loading PSO */
    volatile u8 failed;     /* 1 = async compile failed; do not re-enqueue */
    u64 last_frame;
    ID3D12PipelineState* pso;
} VPFPEntry;

#define PSO_ASYNC_PENDING ((ID3D12PipelineState*)(uintptr_t)1)
/* Guest-FP PSO cache. 16 entries thrashed badly: this title needs far more
 * distinct (fp, vs, blend, rt, cmask, ucode-hash) combinations than that in a
 * single frame, so the FIFO evicted entries that were needed again immediately
 * and ~17 shaders were recompiled EVERY frame -- about half the frame's CPU
 * time. Entries are small (a PSO pointer plus key fields). */
#define VP_FP_CACHE 8192

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

typedef struct {
    /* Window */
    HWND hwnd;
    u32  width;
    u32  height;
    u32  guest_width;
    u32  guest_height;
    u32  res_num;
    u32  res_den;
    int  window_closed;

    /* D3D12 core */
    ID3D12Device*              device;
    ID3D12CommandQueue*        cmd_queue;
    IDXGISwapChain3*           swap_chain;
    int                        tearing;     /* D3D12_VSYNC=0 and the swap chain allows tearing */
    ID3D12DescriptorHeap*      rtv_heap;
    u32                        rtv_descriptor_size;
    ID3D12Resource*            render_targets[FRAME_COUNT];
    ID3D12CommandAllocator*    cmd_allocators[FRAME_COUNT];
    ID3D12GraphicsCommandList* cmd_list;

    /* Synchronization */
    ID3D12Fence* fence;
    HANDLE       fence_event;
    u64          fence_values[FRAME_COUNT];
    u32          frame_index;
    u32          present_buffer_id;   /* buffer the current flip names (for
                                       * the CPU-blit scanout fallback) */

    /* Hardware GPU timestamp queries (pipelined per FRAME_COUNT slot) */
    ID3D12QueryHeap* ts_query_heap;
    ID3D12Resource*  ts_readback_buf;
    u64              ts_freq;
    int              ts_pending[FRAME_COUNT];
    u32              ts_meta_draws[FRAME_COUNT];
    u32              ts_meta_passes[FRAME_COUNT];
    u32              ts_meta_present[FRAME_COUNT];
    u64              ts_submit_ns[FRAME_COUNT];

    /* Pipeline */
    ID3D12RootSignature*  root_signature;
    ID3D12PipelineState*  pipeline_state;         /* triangle class — default */
    ID3D12PipelineState*  pipeline_state_lines;   /* line class */
    ID3D12PipelineState*  pipeline_state_points;  /* point class */

    /* Depth/stencil */
    ID3D12DescriptorHeap* dsv_heap;
    ID3D12Resource*       depth_buffer;

    /* Dynamic vertex buffer (upload heap) */
    ID3D12Resource*       vertex_buffer;
    D3D12_VERTEX_BUFFER_VIEW vb_view;
    void*                 vb_mapped;      /* persistently mapped */
    u32                   vb_offset;      /* current write position */

    int                   pipeline_ready; /* 1 if root sig + PSO created */

    /* Debug: copy the presented backbuffer to disk as BMP for the first N
     * frames (enabled by env CELLMARK_DUMP). Lets us verify what actually
     * rendered without racing the window/process lifetime. */
    ID3D12Resource*       readback_buf;
    u32                   readback_pitch;
    int                   dump_frames_left;
    int                   dump_skip_left;   /* CELLMARK_DUMP_SKIP: presents to ignore first */

    /* Textured pipeline (dbgfont / 2D atlas quads). The font atlas is an 8-bit
     * coverage texture uploaded as R8_UNORM and sampled in the pixel shader. */
    ID3D12PipelineState*  pipeline_state_tex;   /* triangle + texture + blend */
    ID3D12DescriptorHeap* srv_heap;             /* shader-visible, 1 SRV slot  */
    ID3D12Resource*       tex_resource;         /* current atlas texture       */
    ID3D12Resource*       tex_upload;           /* staging buffer for uploads  */
    u32                   tex_w, tex_h;         /* dims of tex_resource         */
    int                   tex_ready;            /* 1 once an atlas is uploaded  */
    u32                   tex_src_offset;       /* guest RSX offset of atlas    */
    int                   tex_bound;            /* a texture is bound for draws */
    int                   tex_dirty;            /* re-upload needed this frame  */

    /* Real RSX vertex-program path: the captured VP is decompiled to HLSL and
     * used as the vertex shader, fed the raw float4 attrib0 + the vp_c[]
     * constant bank. This produces exact position + texcoord (vs. the frac
     * approximation). Used for the 2D/dbgfont quad draws. */
    ID3D12RootSignature*  vp_root_sig;          /* CBV(b0) + SRV table + sampler */
    ID3D12PipelineState*  pipeline_state_vp;    /* decompiled VS + atlas PS      */
    ID3D12PipelineState*  pipeline_state_vp_color; /* decompiled VS + colour PS (untextured 3D) */
    ID3D12Resource*       vp_vb;                /* raw float4 attrib0, per-frame */
    void*                 vp_vb_mapped;
    u32                   vp_vb_offset;
    u32                   vp_vb_max_verts;      /* runtime cap: 262144 w/ GF, MAX_VERTICES w/o */
    ID3D12Resource*       vp_vb_gpu;            /* DEFAULT-heap VRAM copy of used vp_vb slice */
    D3D12_RESOURCE_STATES vp_vb_gpu_st;
    ID3D12Resource*       vp_ib;                /* u32 indices of indexed VP draws, per-frame */
    void*                 vp_ib_mapped;
    u32                   vp_ib_offset;         /* in indices */
    ID3D12Resource*       vp_ib_gpu;            /* DEFAULT-heap VRAM copy of used vp_ib slice */
    D3D12_RESOURCE_STATES vp_ib_gpu_st;
    ID3D12Resource*       static_vb_gpu;        /* cross-frame static vertex VRAM cache */
    D3D12_RESOURCE_STATES static_vb_gpu_st;
    ID3D12Resource*       static_ib_gpu;        /* cross-frame static index VRAM cache */
    D3D12_RESOURCE_STATES static_ib_gpu_st;
    ID3D12Resource*       gf_raw_vb;            /* GPU vertex-fetch raw BE vertex upload, x2 parity */
    u8*                   gf_raw_vb_mapped;
    ID3D12Resource*       gf_raw_vb_gpu;        /* DEFAULT-heap VRAM mirror of used gf_raw_vb slice */
    D3D12_RESOURCE_STATES gf_raw_vb_gpu_st;
    ID3D12Resource*       gf_desc_cb;           /* GPU vertex-fetch per-draw descriptors (b2), x2 parity */
    u8*                   gf_desc_cb_mapped;
    u32                   gf_raw_offset;
    u32                   gf_desc_count;
    int                   gf_enabled;
    u64                   vp_parity_fence[2];   /* fence value last submitted for each parity */
    HANDLE                vp_parity_fence_event; /* producer-only event for vp_parity waits */
    ID3D12Resource*       vp_cb;                /* per-draw VP constant slots    */
    void*                 vp_cb_mapped;
    ID3D12Resource*       vp_fpcb;              /* per-draw FP texscale (b1)     */
    void*                 vp_fpcb_mapped;
    int                   vp_ready;             /* VS+PSO compiled ok            */
    u32                   vp_compiled_bytes;    /* ucode size when last compiled */
    ID3DBlob*             vp_vs_blob;           /* kept for guest-FP PSO builds  */
    u32                   vp_gen;               /* bumped per VP recompile       */
    int                   vp_uses_c03;          /* VS references vp_c[0..3]      */
    VPTexSlot             vp_tex[VP_TEX_SLOTS]; /* per-frame VP texture slots    */
    ID3D12Heap*           startup_tex_heap;
    u64                   startup_tex_offset;
    ID3D12Resource*       tex_ring;             /* texture upload ring, FRAME_COUNT parts */
    u8*                   tex_ring_ptr;         /* persistently mapped           */
    u64                   tex_ring_used[FRAME_COUNT];
    VPVSEntry             vp_vs[VP_VS_CACHE];   /* per-draw decompiled VS cache  */
    int                   vp_vs_n;
    VPFPEntry             vp_fp[VP_FP_CACHE];   /* guest-FP PSO cache            */
    int                   vp_fp_n;
    u32                   srv_inc;              /* CBV_SRV_UAV descriptor size   */
    /* VP path: latest texture bound per unit (t0-t15). */
    struct { u32 off, raw, w, h, fmt, ctrl1, mips, pitch; int cube; int set;
             u32 addr, filter, ctrl0, border; u8 loc; } cur_texs[16];
    /* Guest sampler states, one shader-visible descriptor each (samp_key[i]
     * describes descriptor i; 0 and 1 are the defaults for units with none). */
    ID3D12DescriptorHeap* samp_heap;
    u32                   samp_inc, samp_n;
    u32                   samp_key[2048][4];

    /* Render-to-texture: offscreen RT pool + their RTV heap. */
    OffRT                 off_rt[MAX_OFF_RTS];
    OffCube               off_cube[MAX_OFF_CUBES];
    OffMip                off_mip[MAX_OFF_MIPS];
    OffDS                 off_ds[MAX_OFF_DS];
    ID3D12DescriptorHeap* ds_heap;              /* one DSV per OffDS              */
    ID3D12RootSignature*  dsconv_rs;            /* depth -> guest colour bytes    */
    ID3D12PipelineState*  dsconv_pso;
    /* Compute shader infrastructure (CS_TexDecode + CS_MainRbPack) */
    ID3D12RootSignature*  cs_tex_rs;
    ID3D12PipelineState*  cs_tex_pso_rgba8;
    ID3D12PipelineState*  cs_tex_pso_r32f;
    ID3D12RootSignature*  cs_main_rb_rs;
    ID3D12PipelineState*  cs_main_rb_pso;
    int                   cs_tex_init_tried;
    int                   cs_main_rb_init_tried;
    u32                   cs_desc_cursor;
    int                   cs_heaps_bound;
    /* Zero-readback GPU Edge Geometry (CS_EdgeDecompress + CS_EdgeCull + ExecuteIndirect) */
    ID3D12RootSignature*  cs_edge_dec_rs;
    ID3D12PipelineState*  cs_edge_dec_pso;
    ID3D12RootSignature*  cs_edge_cull_rs;
    ID3D12PipelineState*  cs_edge_cull_pso;
    ID3D12CommandSignature* edge_cmd_sig;
    ID3D12Resource*       edge_in_buf;          /* UPLOAD, x2 parity */
    u8*                   edge_in_buf_mapped;
    ID3D12Resource*       edge_args_up;         /* UPLOAD, x2 parity */
    u8*                   edge_args_up_mapped;
    ID3D12Resource*       edge_tiles_up;        /* UPLOAD, x2 parity (dec + cull mega-dispatch tiles) */
    u8*                   edge_tiles_up_mapped;
    ID3D12Resource*       edge_gpu_ib;          /* DEFAULT + UAV, u32 indices */
    D3D12_RESOURCE_STATES edge_gpu_ib_st;
    ID3D12Resource*       edge_cull_verts;      /* DEFAULT + UAV, float4 per active vert */
    D3D12_RESOURCE_STATES edge_cull_verts_st;
    ID3D12Resource*       edge_gpu_args;        /* DEFAULT + UAV, DrawIndexedIndirectArgs */
    D3D12_RESOURCE_STATES edge_gpu_args_st;
    u32                   edge_job_count;
    u32                   edge_dec_groups;
    u32                   edge_cull_groups;
    u32                   edge_in_offset;
    u32                   edge_vb_offset;
    u32                   edge_ib_offset;
    u32                   edge_cull_voff;
    int                   edge_gpu_ready;
    /* DRAW_ARRAYS batch merging (see d3d12_draw_arrays): the vertex index one
     * past the last batch, and whether the current BEGIN/END may still be
     * extended. */
    u32                   merge_first_end;
    u32                   merge_run_first;
    int                   merge_prev_draw;
    int                   merge_run_dc;
    ID3D12DescriptorHeap* rt_rtv_heap;          /* MAX_OFF_RTS RTVs (CPU only)   */

    /* Frame-parity double buffering for the per-draw upload streams (vp_vb
     * vertices, vp_cb constants, vp_fpcb texscales): records for frame N+1
     * are written while frame N's GPU work may still be reading -- writes go
     * to the other half. Toggled at the end of render_frame. */
    int                   vp_parity;

    /* Per-frame draw recording (double-buffered for dedicated render thread) */
    int                   frame_recording; /* 1 if cmd list is open for recording */
    u32                   draw_count;      /* draws this frame */
    D3D12DrawRecord*      draws_buf[2];
    D3D12DrawRecord*      draws;           /* points to draws_buf[vp_parity] */

    /* Pointer to current RSX state (set before draw calls) */
    const rsx_state*      current_rsx_state;

    /* Current frame state */
    float clear_color[4];  /* RGBA float */

    /* Stats */
    u64 frame_count;          /* consumer/render-thread frame counter */
    u64 producer_frame_count; /* producer/FIFO-walker frame counter */
    u64 present_epoch;
    u64 last_fps_time;
    u32 fps;

    /* Resources retired while a command list is still open; double-buffered by
     * frame_index so resources retired during frame N are released only after
     * frame N's GPU work completes (no synchronous wait_for_gpu needed). */
#define DEFER_REL_CAP     4096u
#define DEFER_REL_PSO_CAP 1024u
    ID3D12Resource*       defer_rel[FRAME_COUNT][DEFER_REL_CAP];
    u32                   defer_rel_count[FRAME_COUNT];
    ID3D12PipelineState*  defer_rel_pso[FRAME_COUNT][DEFER_REL_PSO_CAP];
    u32                   defer_rel_pso_count[FRAME_COUNT];

    int initialized;
} D3D12State;

static D3D12State s_d3d;
char g_rsx_title_base[128] = "ps3recomp";
static u32 s_dbg_last_draws = 0;
static u64 s_req_verts = 0, s_req_draws = 0, s_drop_draws = 0;
/* Raw bind offset of the duck's texture, identified by CONTENT (duck.tga is
 * overwhelmingly yellow, avg 243,191,23). VRAM offsets move between runs, so a
 * hard-coded offset in a filter silently matches nothing and the run looks like
 * "renders nothing" -- which cost real time. DRAW_KEEP_TEX=duck resolves here. */
/* Copy of the last completed frame, bound wherever a draw samples a
 * DISPLAY-SIZED texture. On RSX this title renders its reflection into a corner
 * of the render surface and then samples that surface as a texture; our backend
 * renders into a D3D backbuffer, so the guest memory behind that sampler is
 * never written and it reads empty -- which is why the water had no reflection.
 * Feeding it the previous frame costs one frame of latency, which for a water
 * reflection is not visible. */
static ID3D12Resource* s_screen_copy = NULL;
/* Sub-viewport render-to-texture. This title renders its reflection/refraction
 * pre-pass into a REGION of the same surface (vp 0,208 512x512 and 0,208
 * 1024x512, cmask=F) and then samples a texture of exactly that size. On
 * hardware the pass lands in the buffer that texture points at; our backend
 * renders into D3D resources, so that guest buffer is never written and every
 * fluid sampler reads zero. Capture each region into a matching resource and
 * bind it for samplers whose guest source is empty and whose size matches.
 *
 * SUBVP_RTT=1 to enable. OFF by default because it cannot be validated on this
 * title yet: the fluid draws that would consume these captures never rasterize
 * (see below), so binding them changes nothing observable. The capture and
 * binding themselves are confirmed working -- SUBVP_DBG shows the 512x512 and
 * 256x256 regions captured and handed to fp 0x5DB81/0x5EA81/0x5EF81/0x5E381. */
#define SUBVP_SLOTS 4
static struct { ID3D12Resource* res; u32 x, y, w, h; u32 sx, sy, sw, sh; u64 last_frame; } s_subvp[SUBVP_SLOTS];
static int s_subvp_n = 0;

static u32 gcd_u32(u32 a, u32 b)
{
    while (b) { u32 t = a % b; a = b; b = t; }
    return a ? a : 1u;
}

static int rsx_should_scale_rt(u32 w, u32 h)
{
    return s_d3d.res_den > 0u && s_d3d.res_num != s_d3d.res_den && w >= 32u && h >= 32u;
}

static u32 rsx_scale_axis(u32 v)
{
    if (s_d3d.res_den == 0u || s_d3d.res_num == s_d3d.res_den) return v;
    u64 sv = ((u64)v * s_d3d.res_num + s_d3d.res_den / 2u) / s_d3d.res_den;
    return sv ? (u32)sv : 1u;
}

static void rsx_scale_dims(u32 gw, u32 gh, u32* out_rw, u32* out_rh)
{
    if (rsx_should_scale_rt(gw, gh)) {
        *out_rw = rsx_scale_axis(gw);
        *out_rh = rsx_scale_axis(gh);
    } else {
        *out_rw = gw;
        *out_rh = gh;
    }
}

static void subvp_note(u32 x, u32 y, u32 w, u32 h)
{
    if (!w || !h || w > s_d3d.guest_width || h > s_d3d.guest_height) return;
    if (w == s_d3d.guest_width && h == s_d3d.guest_height) return;      /* full-screen pass */
    u32 sx = rsx_scale_axis(x), sy = rsx_scale_axis(y);
    u32 sw = rsx_scale_axis(w), sh = rsx_scale_axis(h);
    for (int i = 0; i < s_subvp_n; i++)
        if (s_subvp[i].w == w && s_subvp[i].h == h) {
            s_subvp[i].x = x; s_subvp[i].y = y;
            s_subvp[i].sx = sx; s_subvp[i].sy = sy;
            return;
        }
    if (s_subvp_n >= SUBVP_SLOTS) return;
    s_subvp[s_subvp_n].x = x; s_subvp[s_subvp_n].y = y;
    s_subvp[s_subvp_n].w = w; s_subvp[s_subvp_n].h = h;
    s_subvp[s_subvp_n].sx = sx; s_subvp[s_subvp_n].sy = sy;
    s_subvp[s_subvp_n].sw = sw; s_subvp[s_subvp_n].sh = sh;
    s_subvp[s_subvp_n].res = NULL;
    s_subvp_n++;
}

/* Copy each noted region out of the backbuffer. Called at the same moment as
 * screen_copy_capture -- after the reduced-viewport passes and before the
 * full-screen scene overwrites them. */
static void subvp_capture(u32 fi)
{
    static int en = -1;
    if (en < 0) { const char* e = getenv("SUBVP_RTT"); en = e ? atoi(e) : 0; }
    if (!en || !s_d3d.device || !s_subvp_n) return;
    for (int i = 0; i < s_subvp_n; i++) {
        u32 cw = s_subvp[i].sw ? s_subvp[i].sw : s_subvp[i].w;
        u32 ch = s_subvp[i].sh ? s_subvp[i].sh : s_subvp[i].h;
        u32 cx = s_subvp[i].sx;
        u32 cy = s_subvp[i].sy;
        if (!s_subvp[i].res) {
            D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC td = {0};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = cw; td.Height = ch;
            td.DepthOrArraySize = 1; td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
            td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, NULL,
                    &IID_ID3D12Resource, (void**)&s_subvp[i].res)))
                { s_subvp[i].res = NULL; continue; }
        }
        D3D12_RESOURCE_BARRIER bb[2] = {0};
        bb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bb[0].Transition.pResource   = s_d3d.render_targets[fi];
        bb[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        bb[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
        bb[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bb[1] = bb[0];
        bb[1].Transition.pResource   = s_subvp[i].res;
        bb[1].Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        bb[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, bb);

        D3D12_TEXTURE_COPY_LOCATION dstl = {0}, srcl = {0};
        dstl.pResource = s_subvp[i].res;
        dstl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dstl.SubresourceIndex = 0;
        srcl.pResource = s_d3d.render_targets[fi];
        srcl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; srcl.SubresourceIndex = 0;
        D3D12_BOX box; box.left = cx; box.top = cy;
        box.front = 0; box.right = cx + cw;
        box.bottom = cy + ch; box.back = 1;
        if (box.right > s_d3d.width)  box.right  = s_d3d.width;
        if (box.bottom > s_d3d.height) box.bottom = s_d3d.height;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dstl, 0, 0, 0, &srcl, &box);

        bb[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        bb[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
        bb[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        bb[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, bb);
        s_subvp[i].last_frame = s_d3d.frame_count;
        { static int _n = 0; if (getenv("SUBVP_DBG") && PS3_LOG_FIRST(_n, 8))
            fprintf(stderr, "[SUBVP] captured %ux%u from (%u,%u)%c",
                    s_subvp[i].w, s_subvp[i].h, s_subvp[i].x, s_subvp[i].y, 10); }
    }
}
static void screen_copy_capture(u32 fi);   /* fwd */
static int  s_sc_dump_pending = 0;
static u32 s_duck_raw = 0;   /* as BOUND (what draw records carry) */
static u32 s_duck_off = 0;   /* as RESOLVED (what the uploader sees)   */
/* PERF=1: where a frame's CPU time actually goes. Guessing at this is how you
 * spend an afternoon optimising the wrong loop. */
static double s_perf_tex = 0.0, s_perf_frame = 0.0, s_perf_vtx = 0.0, s_perf_rf = 0.0;
static double s_perf_gpu = 0.0, s_perf_pre = 0.0, s_perf_srv = 0.0, s_perf_pso = 0.0;
static int s_perf_pso_calls = 0, s_perf_pso_miss = 0, s_perf_pso_hashbytes = 0;
static u64    s_perf_nverts = 0;
static u64    s_perf_texbytes = 0;
static int    s_perf_ntex = 0;
static u32    s_perf_sc_hit = 0, s_perf_sc_miss = 0, s_perf_sc_prom = 0;
static u32    s_perf_gf_draws = 0, s_perf_gf_fb = 0;
static u64    s_perf_gf_bytes = 0;
static double s_perf_cb = 0.0, s_perf_key = 0.0;
static u32    s_perf_cb_cp = 0, s_perf_fpcb_cp = 0;
static double s_perf_gpu_exec_s = 0.0;
static double s_perf_gpu_exec_max_ms = 0.0;
static u32    s_perf_gpu_exec_n = 0;
static u32    s_perf_gpu_passes = 0;
static double s_perf_gpu_wait_s = 0.0;
static double s_perf_readback_s = 0.0;
static u32    s_perf_readback_n = 0;
static u32    s_perf_cs_tex = 0;
static u32    s_perf_cs_rb = 0;
static u32    s_perf_cs_edge_jobs = 0;

static int d3d12_gpu_edge_enabled(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("D3D12_GPU_EDGE");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int d3d12_ib16_enabled(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("D3D12_IB16");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int d3d12_gpu_tex_decode_enabled(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("D3D12_GPU_TEX_DECODE");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int d3d12_gpu_main_rb_enabled(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("D3D12_GPU_MAIN_RB");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int cs_alloc_desc_slot(u32 fi)
{
    if (s_d3d.cs_desc_cursor >= CS_DESC_PER_FRAME) return -1;
    return (int)(CS_DESC_BASE + (fi % FRAME_COUNT) * CS_DESC_PER_FRAME + s_d3d.cs_desc_cursor++);
}

static inline void cs_ensure_heaps_bound(void)
{
    if (!s_d3d.cs_heaps_bound && s_d3d.srv_heap) {
        ID3D12DescriptorHeap* heaps[] = { s_d3d.srv_heap, s_d3d.samp_heap };
        s_d3d.cmd_list->lpVtbl->SetDescriptorHeaps(s_d3d.cmd_list, s_d3d.samp_heap ? 2 : 1, heaps);
        s_d3d.cs_heaps_bound = 1;
    }
}

static int d3d12_ensure_legacy_vb(void)
{
    if (s_d3d.vertex_buffer && s_d3d.vb_mapped) return 1;
    if (!s_d3d.device) return 0;
    D3D12_HEAP_PROPERTIES heap_props = {0};
    heap_props.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC buf_desc = {0};
    buf_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf_desc.Width = (u64)MAX_VERTICES * VERTEX_STRIDE;
    buf_desc.Height = 1;
    buf_desc.DepthOrArraySize = 1;
    buf_desc.MipLevels = 1;
    buf_desc.SampleDesc.Count = 1;
    buf_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    HRESULT hr = s_d3d.device->lpVtbl->CreateCommittedResource(
        s_d3d.device, &heap_props, D3D12_HEAP_FLAG_NONE,
        &buf_desc, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
        &IID_ID3D12Resource, (void**)&s_d3d.vertex_buffer);
    if (FAILED(hr) || !s_d3d.vertex_buffer) {
        s_d3d.vertex_buffer = NULL;
        return 0;
    }
    D3D12_RANGE read_range = {0, 0};
    if (FAILED(s_d3d.vertex_buffer->lpVtbl->Map(
            s_d3d.vertex_buffer, 0, &read_range, &s_d3d.vb_mapped)) || !s_d3d.vb_mapped) {
        s_d3d.vertex_buffer->lpVtbl->Release(s_d3d.vertex_buffer);
        s_d3d.vertex_buffer = NULL;
        s_d3d.vb_mapped = NULL;
        return 0;
    }
    s_d3d.vb_view.BufferLocation =
        s_d3d.vertex_buffer->lpVtbl->GetGPUVirtualAddress(s_d3d.vertex_buffer);
    s_d3d.vb_view.StrideInBytes = VERTEX_STRIDE;
    s_d3d.vb_view.SizeInBytes = MAX_VERTICES * VERTEX_STRIDE;
    printf("[D3D12] Legacy vertex buffer lazily created (%u KB)\n",
           (MAX_VERTICES * VERTEX_STRIDE) / 1024);
    return 1;
}

static ID3D12Resource* s_main_rb_pack_gpu = NULL;
static u64 s_main_rb_pack_cap = 0;
static D3D12_RESOURCE_STATES s_main_rb_pack_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

static void d3d12_defer_release(ID3D12Resource* res);
static void d3d12_rt_wait_idle(void);

static int d3d12_ensure_uav_buf(ID3D12Resource** slot_buf, u64* slot_cap,
                                D3D12_RESOURCE_STATES* slot_st, u64 bytes)
{
    if (*slot_buf && *slot_cap >= bytes) return 1;
    if (*slot_buf) {
        d3d12_defer_release(*slot_buf);
        *slot_buf = NULL;
        *slot_cap = 0;
    }
    D3D12_HEAP_PROPERTIES heap = {0};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc = {0};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = (bytes + 65535ull) & ~65535ull;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL,
            &IID_ID3D12Resource, (void**)slot_buf)))
        return 0;
    *slot_cap = desc.Width;
    *slot_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    return 1;
}

static int cs_tex_ensure_ready(void)
{
    if (s_d3d.cs_tex_rs && s_d3d.cs_tex_pso_rgba8 && s_d3d.cs_tex_pso_r32f) return 1;
    if (s_d3d.cs_tex_init_tried || !s_d3d.device) return 0;
    s_d3d.cs_tex_init_tried = 1;

    static const char hlsl_rgba8[] =
        "cbuffer Params : register(b0) {\n"
        "    uint w, h, src_row_bytes, src_byte_off;\n"
        "    uint base_fmt, swizzled, log2w, log2h;\n"
        "    uint argb_is_rgba, sbpp;\n"
        "};\n"
        "ByteAddressBuffer src_buf : register(t0);\n"
        "RWTexture2D<unorm float4> dst_tex : register(u0);\n"
        "uint swizzle_off(uint x, uint y, uint l2w, uint l2h) {\n"
        "    uint off = 0u, shift = 0u;\n"
        "    [loop] while (l2w > 0u && l2h > 0u) {\n"
        "        off |= (x & 1u) << shift; x >>= 1; shift++;\n"
        "        off |= (y & 1u) << shift; y >>= 1; shift++;\n"
        "        l2w--; l2h--;\n"
        "    }\n"
        "    off |= (x | y) << shift;\n"
        "    return off;\n"
        "}\n"
        "uint load_u8(uint addr) {\n"
        "    return (src_buf.Load(addr & ~3u) >> ((addr & 3u) * 8u)) & 0xFFu;\n"
        "}\n"
        "uint load_be16(uint addr) {\n"
        "    return (load_u8(addr) << 8) | load_u8(addr + 1u);\n"
        "}\n"
        "[numthreads(8, 8, 1)]\n"
        "void main(uint3 tid : SV_DispatchThreadID) {\n"
        "    if (tid.x >= w || tid.y >= h) return;\n"
        "    uint byte_pos = src_byte_off + (swizzled != 0u\n"
        "        ? (swizzle_off(tid.x, tid.y, log2w, log2h) * sbpp)\n"
        "        : (tid.y * src_row_bytes + tid.x * sbpp));\n"
        "    uint r = 0u, g = 0u, b = 0u, a = 255u;\n"
        "    if (base_fmt == 0x85u || base_fmt == 0x9Eu) {\n"
        "        uint pk;\n"
        "        if ((byte_pos & 3u) == 0u) {\n"
        "            pk = src_buf.Load(byte_pos);\n"
        "        } else {\n"
        "            pk = load_u8(byte_pos) | (load_u8(byte_pos + 1u) << 8)\n"
        "               | (load_u8(byte_pos + 2u) << 16) | (load_u8(byte_pos + 3u) << 24);\n"
        "        }\n"
        "        uint b0 = pk & 0xFFu;\n"
        "        uint b1 = (pk >> 8) & 0xFFu;\n"
        "        uint b2 = (pk >> 16) & 0xFFu;\n"
        "        uint b3 = (pk >> 24) & 0xFFu;\n"
        "        if (argb_is_rgba != 0u) { r = b0; g = b1; b = b2; a = b3; }\n"
        "        else { r = b1; g = b2; b = b3; a = b0; }\n"
        "        if (base_fmt == 0x9Eu) a = 255u;\n"
        "    } else if (base_fmt == 0x82u || base_fmt == 0x9Du) {\n"
        "        uint v = load_be16(byte_pos);\n"
        "        r = ((v >> 10) & 31u) * 255u / 31u;\n"
        "        g = ((v >> 5) & 31u) * 255u / 31u;\n"
        "        b = (v & 31u) * 255u / 31u;\n"
        "        a = (base_fmt == 0x9Du) ? 255u : ((v & 0x8000u) != 0u ? 255u : 0u);\n"
        "    } else if (base_fmt == 0x83u) {\n"
        "        uint v = load_be16(byte_pos);\n"
        "        r = ((v >> 8) & 15u) * 17u;\n"
        "        g = ((v >> 4) & 15u) * 17u;\n"
        "        b = (v & 15u) * 17u;\n"
        "        a = ((v >> 12) & 15u) * 17u;\n"
        "    } else if (base_fmt == 0x84u) {\n"
        "        uint v = load_be16(byte_pos);\n"
        "        r = ((v >> 11) & 31u) * 255u / 31u;\n"
        "        g = ((v >> 5) & 63u) * 255u / 63u;\n"
        "        b = (v & 31u) * 255u / 31u;\n"
        "        a = 255u;\n"
        "    } else if (base_fmt == 0x97u) {\n"
        "        uint v = load_be16(byte_pos);\n"
        "        r = ((v >> 11) & 31u) * 255u / 31u;\n"
        "        g = ((v >> 6) & 31u) * 255u / 31u;\n"
        "        b = ((v >> 1) & 31u) * 255u / 31u;\n"
        "        a = ((v & 1u) != 0u) ? 255u : 0u;\n"
        "    }\n"
        "    dst_tex[tid.xy] = float4(r, g, b, a) * (1.0 / 255.0);\n"
        "}\n";

    static const char hlsl_r32f[] =
        "cbuffer Params : register(b0) {\n"
        "    uint w, h, src_row_bytes, src_byte_off;\n"
        "    uint base_fmt, swizzled, log2w, log2h;\n"
        "    uint argb_is_rgba, sbpp;\n"
        "};\n"
        "ByteAddressBuffer src_buf : register(t0);\n"
        "RWTexture2D<float> dst_tex : register(u0);\n"
        "uint swizzle_off(uint x, uint y, uint l2w, uint l2h) {\n"
        "    uint off = 0u, shift = 0u;\n"
        "    [loop] while (l2w > 0u && l2h > 0u) {\n"
        "        off |= (x & 1u) << shift; x >>= 1; shift++;\n"
        "        off |= (y & 1u) << shift; y >>= 1; shift++;\n"
        "        l2w--; l2h--;\n"
        "    }\n"
        "    off |= (x | y) << shift;\n"
        "    return off;\n"
        "}\n"
        "uint load_u8(uint addr) {\n"
        "    return (src_buf.Load(addr & ~3u) >> ((addr & 3u) * 8u)) & 0xFFu;\n"
        "}\n"
        "[numthreads(8, 8, 1)]\n"
        "void main(uint3 tid : SV_DispatchThreadID) {\n"
        "    if (tid.x >= w || tid.y >= h) return;\n"
        "    uint byte_pos = src_byte_off + (swizzled != 0u\n"
        "        ? (swizzle_off(tid.x, tid.y, log2w, log2h) * sbpp)\n"
        "        : (tid.y * src_row_bytes + tid.x * sbpp));\n"
        "    uint be;\n"
        "    if ((byte_pos & 3u) == 0u) {\n"
        "        uint le = src_buf.Load(byte_pos);\n"
        "        be = ((le & 0xFFu) << 24) | ((le & 0xFF00u) << 8) | ((le >> 8) & 0xFF00u) | (le >> 24);\n"
        "    } else {\n"
        "        be = (load_u8(byte_pos) << 24) | (load_u8(byte_pos + 1u) << 16)\n"
        "           | (load_u8(byte_pos + 2u) << 8) | load_u8(byte_pos + 3u);\n"
        "    }\n"
        "    dst_tex[tid.xy] = (float)(be >> 8) / 16777215.0;\n"
        "}\n";

    D3D12_DESCRIPTOR_RANGE uav_range = {0};
    uav_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav_range.NumDescriptors = 1;
    uav_range.BaseShaderRegister = 0;
    uav_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_ROOT_PARAMETER rp[3] = {0};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants.ShaderRegister = 0;
    rp[0].Constants.Num32BitValues = 10;
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[1].Descriptor.ShaderRegister = 0;
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[2].DescriptorTable.NumDescriptorRanges = 1;
    rp[2].DescriptorTable.pDescriptorRanges = &uav_range;
    rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rd = {0};
    rd.NumParameters = 3;
    rd.pParameters = rp;
    ID3DBlob* sig = NULL; ID3DBlob* err = NULL;
    HRESULT hr = D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (FAILED(hr) || !sig) {
        fprintf(stderr, "[D3D12-CS] tex rootsig serialize failed 0x%08lX: %s\n",
                (unsigned long)hr, err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    hr = s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0,
        sig->lpVtbl->GetBufferPointer(sig), sig->lpVtbl->GetBufferSize(sig),
        &IID_ID3D12RootSignature, (void**)&s_d3d.cs_tex_rs);
    sig->lpVtbl->Release(sig);
    if (FAILED(hr) || !s_d3d.cs_tex_rs) {
        fprintf(stderr, "[D3D12-CS] tex CreateRootSignature failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    ID3DBlob* b_rgba8 = NULL; ID3DBlob* b_r32f = NULL;
    hr = D3DCompile(hlsl_rgba8, sizeof(hlsl_rgba8) - 1, "cs_tex_rgba8", NULL, NULL, "main", "cs_5_0", 0, 0, &b_rgba8, &err);
    if (FAILED(hr) || !b_rgba8) {
        fprintf(stderr, "[D3D12-CS] cs_tex_rgba8 compile failed: %s\n",
                err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    hr = D3DCompile(hlsl_r32f, sizeof(hlsl_r32f) - 1, "cs_tex_r32f", NULL, NULL, "main", "cs_5_0", 0, 0, &b_r32f, &err);
    if (FAILED(hr) || !b_r32f) {
        fprintf(stderr, "[D3D12-CS] cs_tex_r32f compile failed: %s\n",
                err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        b_rgba8->lpVtbl->Release(b_rgba8);
        return 0;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = s_d3d.cs_tex_rs;
    pd.CS.pShaderBytecode = b_rgba8->lpVtbl->GetBufferPointer(b_rgba8);
    pd.CS.BytecodeLength = b_rgba8->lpVtbl->GetBufferSize(b_rgba8);
    hr = s_d3d.device->lpVtbl->CreateComputePipelineState(
        s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.cs_tex_pso_rgba8);
    b_rgba8->lpVtbl->Release(b_rgba8);
    if (FAILED(hr) || !s_d3d.cs_tex_pso_rgba8) {
        fprintf(stderr, "[D3D12-CS] cs_tex_rgba8 PSO failed 0x%08lX\n", (unsigned long)hr);
        b_r32f->lpVtbl->Release(b_r32f);
        return 0;
    }

    pd.CS.pShaderBytecode = b_r32f->lpVtbl->GetBufferPointer(b_r32f);
    pd.CS.BytecodeLength = b_r32f->lpVtbl->GetBufferSize(b_r32f);
    hr = s_d3d.device->lpVtbl->CreateComputePipelineState(
        s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.cs_tex_pso_r32f);
    b_r32f->lpVtbl->Release(b_r32f);
    if (FAILED(hr) || !s_d3d.cs_tex_pso_r32f) {
        fprintf(stderr, "[D3D12-CS] cs_tex_r32f PSO failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    fprintf(stderr, "[D3D12-CS] CS_TexDecode ready (rgba8 + r32f)\n");
    return 1;
}

static int cs_main_rb_ensure_ready(void)
{
    if (s_d3d.cs_main_rb_rs && s_d3d.cs_main_rb_pso) return 1;
    if (s_d3d.cs_main_rb_init_tried || !s_d3d.device) return 0;
    s_d3d.cs_main_rb_init_tried = 1;

    static const char hlsl_rb[] =
        "cbuffer Params : register(b0) {\n"
        "    uint dst_w, dst_h, src_w, src_h;\n"
        "    uint dst_byte_off, pad0, pad1, pad2;\n"
        "};\n"
        "Texture2D<float4> src_tex : register(t0);\n"
        "RWByteAddressBuffer dst_buf : register(u0);\n"
        "[numthreads(8, 8, 1)]\n"
        "void main(uint3 tid : SV_DispatchThreadID) {\n"
        "    if (tid.x >= dst_w || tid.y >= dst_h) return;\n"
        "    uint sx = (dst_w == src_w) ? tid.x : ((tid.x * src_w + (src_w >> 1)) / dst_w);\n"
        "    uint sy = (dst_h == src_h) ? tid.y : ((tid.y * src_h + (src_h >> 1)) / dst_h);\n"
        "    float4 c = src_tex.Load(int3(sx, sy, 0));\n"
        "    uint r = (uint)(saturate(c.r) * 255.0 + 0.5);\n"
        "    uint g = (uint)(saturate(c.g) * 255.0 + 0.5);\n"
        "    uint b = (uint)(saturate(c.b) * 255.0 + 0.5);\n"
        "    uint a = (uint)(saturate(c.a) * 255.0 + 0.5);\n"
        "    uint argb_be = a | (r << 8) | (g << 16) | (b << 24);\n"
        "    dst_buf.Store(dst_byte_off + (tid.y * dst_w + tid.x) * 4u, argb_be);\n"
        "}\n";

    D3D12_DESCRIPTOR_RANGE srv_range = {0};
    srv_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srv_range.NumDescriptors = 1;
    srv_range.BaseShaderRegister = 0;
    srv_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_ROOT_PARAMETER rp[3] = {0};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants.ShaderRegister = 0;
    rp[0].Constants.Num32BitValues = 8;
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[1].DescriptorTable.NumDescriptorRanges = 1;
    rp[1].DescriptorTable.pDescriptorRanges = &srv_range;
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[2].Descriptor.ShaderRegister = 0;
    rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rd = {0};
    rd.NumParameters = 3;
    rd.pParameters = rp;
    ID3DBlob* sig = NULL; ID3DBlob* err = NULL;
    HRESULT hr = D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (FAILED(hr) || !sig) {
        fprintf(stderr, "[D3D12-CS] main_rb rootsig serialize failed 0x%08lX: %s\n",
                (unsigned long)hr, err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    hr = s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0,
        sig->lpVtbl->GetBufferPointer(sig), sig->lpVtbl->GetBufferSize(sig),
        &IID_ID3D12RootSignature, (void**)&s_d3d.cs_main_rb_rs);
    sig->lpVtbl->Release(sig);
    if (FAILED(hr) || !s_d3d.cs_main_rb_rs) {
        fprintf(stderr, "[D3D12-CS] main_rb CreateRootSignature failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    ID3DBlob* b_rb = NULL;
    hr = D3DCompile(hlsl_rb, sizeof(hlsl_rb) - 1, "cs_main_rb_pack", NULL, NULL, "main", "cs_5_0", 0, 0, &b_rb, &err);
    if (FAILED(hr) || !b_rb) {
        fprintf(stderr, "[D3D12-CS] cs_main_rb_pack compile failed: %s\n",
                err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = s_d3d.cs_main_rb_rs;
    pd.CS.pShaderBytecode = b_rb->lpVtbl->GetBufferPointer(b_rb);
    pd.CS.BytecodeLength = b_rb->lpVtbl->GetBufferSize(b_rb);
    hr = s_d3d.device->lpVtbl->CreateComputePipelineState(
        s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.cs_main_rb_pso);
    b_rb->lpVtbl->Release(b_rb);
    if (FAILED(hr) || !s_d3d.cs_main_rb_pso) {
        fprintf(stderr, "[D3D12-CS] cs_main_rb_pack PSO failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    fprintf(stderr, "[D3D12-CS] CS_MainRbPack ready\n");
    return 1;
}

/* ---------------------------------------------------------------------------
 * Zero-Readback GPU Edge Geometry: Host SPU->RSX Ring Pool + Compute Shaders
 * -----------------------------------------------------------------------*/

#define EDGE_HOST_POOL_SLOTS 16384u
#define EDGE_HOST_RAW_BYTES  (128u * 1024u * 1024u)

typedef struct {
    u32            gen;
    u32            raw_off;
    u32            raw_bytes;
    u64            raw_seq_start;
    EdgeGpuJobDesc desc;
} EdgeHostSlot;

static SRWLOCK       s_eg_lock = SRWLOCK_INIT;
static volatile LONG s_eg_ready = 0;
static EdgeHostSlot* s_eg_slots = NULL;
static u8*           s_eg_raw = NULL;
static u32           s_eg_slot_cursor = 0;
static u32           s_eg_gen_cursor = 1;
static u32           s_eg_raw_cursor = 0;
static u64           s_eg_raw_written = 0;

static inline int edge_slot_raw_valid(const EdgeHostSlot* hslot, u32 want_gen)
{
    if (!hslot || want_gen == 0u) return 0;
    if (__atomic_load_n(&hslot->gen, __ATOMIC_ACQUIRE) != want_gen) return 0;
    const u64 written = __atomic_load_n(&s_eg_raw_written, __ATOMIC_ACQUIRE);
    return (written >= hslot->raw_seq_start) &&
           ((written - hslot->raw_seq_start) <= (u64)EDGE_HOST_RAW_BYTES);
}

int rsx_d3d12_edge_gpu_is_ready(void)
{
    return __atomic_load_n(&s_eg_ready, __ATOMIC_ACQUIRE) != 0;
}

int rsx_d3d12_edge_gpu_submit(const EdgeGpuJobDesc* desc,
                              const EdgeGpuChunk* chunks,
                              uint32_t num_chunks,
                              uint32_t* out_slot,
                              uint32_t* out_gen)
{
    if (!desc || !out_slot || !out_gen || num_chunks > EDGE_GPU_MAX_CHUNKS) return 0;
    if (!rsx_d3d12_edge_gpu_is_ready()) return 0;

    u32 total_bytes = 0;
    for (u32 i = 0; i < num_chunks; i++) {
        if (!chunks[i].ptr && chunks[i].bytes) return 0;
        total_bytes += (chunks[i].bytes + 3u) & ~3u;
    }
    total_bytes += 8u; /* trailing zero guard for bitfield lookahead */
    if (total_bytes > (EDGE_HOST_RAW_BYTES >> 2)) return 0;

    AcquireSRWLockExclusive(&s_eg_lock);
    if (!s_eg_slots) {
        s_eg_slots = (EdgeHostSlot*)calloc(EDGE_HOST_POOL_SLOTS, sizeof(EdgeHostSlot));
        s_eg_raw   = (u8*)malloc(EDGE_HOST_RAW_BYTES);
        if (!s_eg_slots || !s_eg_raw) {
            free(s_eg_slots); s_eg_slots = NULL;
            free(s_eg_raw);   s_eg_raw = NULL;
            ReleaseSRWLockExclusive(&s_eg_lock);
            return 0;
        }
    }
    const u32 slot = (s_eg_slot_cursor++) & (EDGE_HOST_POOL_SLOTS - 1u);
    u32 gen = s_eg_gen_cursor++;
    if (gen == 0u) gen = s_eg_gen_cursor++;
    if (s_eg_raw_cursor + total_bytes > EDGE_HOST_RAW_BYTES) {
        s_eg_raw_written += (u64)(EDGE_HOST_RAW_BYTES - s_eg_raw_cursor);
        s_eg_raw_cursor = 0u;
    }
    const u64 raw_seq_start = s_eg_raw_written;
    const u32 raw_off = s_eg_raw_cursor;
    s_eg_raw_cursor += total_bytes;
    __atomic_store_n(&s_eg_raw_written, raw_seq_start + (u64)total_bytes, __ATOMIC_RELEASE);
    __atomic_store_n(&s_eg_slots[slot].gen, 0u, __ATOMIC_RELEASE); /* mark in-flight */
    ReleaseSRWLockExclusive(&s_eg_lock);

    u8* dst = s_eg_raw + raw_off;
    u32 off = 0u;
    for (u32 i = 0; i < num_chunks; i++) {
        const u32 b = chunks[i].bytes;
        const u32 ab = (b + 3u) & ~3u;
        if (b) memcpy(dst + off, chunks[i].ptr, b);
        if (ab > b) memset(dst + off + b, 0, ab - b);
        off += ab;
    }
    memset(dst + off, 0, 8u);

    s_eg_slots[slot].raw_off = raw_off;
    s_eg_slots[slot].raw_bytes = total_bytes;
    s_eg_slots[slot].raw_seq_start = raw_seq_start;
    memcpy(&s_eg_slots[slot].desc, desc, sizeof(*desc));
    __atomic_store_n(&s_eg_slots[slot].gen, gen, __ATOMIC_RELEASE);

    *out_slot = slot;
    *out_gen  = gen;
    return 1;
}

static int cs_edge_ensure_ready(void)
{
    if (s_d3d.edge_gpu_ready) return 1;
    if (!d3d12_gpu_edge_enabled() || !s_d3d.device || !s_d3d.gf_enabled || !s_d3d.gf_raw_vb_gpu)
        return 0;

    static const char hlsl_dec_p1[] =
        "ByteAddressBuffer in_buf : register(t0);\n"
        "ByteAddressBuffer tiles : register(t1);\n"
        "RWByteAddressBuffer dst_vb : register(u0);\n"
        "RWByteAddressBuffer cull_verts : register(u1);\n"
        "groupshared uint gs_vb[1024];\n"
        "uint bswap32(uint v) {\n"
        "    return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | (v >> 24);\n"
        "}\n"
        "uint rd_u32(uint a) { return in_buf.Load(a); }\n"
        "uint rd_u8(uint a) { return (in_buf.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }\n"
        "uint rd_be16(uint a) { return (rd_u8(a) << 8) | rd_u8(a + 1u); }\n"
        "uint rd_be32(uint a) {\n"
        "    uint al = a & ~3u;\n"
        "    uint rem = a & 3u;\n"
        "    if (rem == 0u) return bswap32(in_buf.Load(al));\n"
        "    uint2 w = in_buf.Load2(al);\n"
        "    uint sh = rem * 8u;\n"
        "    return (bswap32(w.x) << sh) | (bswap32(w.y) >> (32u - sh));\n"
        "}\n"
        "uint rd_bits_be(uint base, uint bit_pos, uint nbits) {\n"
        "    if (nbits == 0u) return 0u;\n"
        "    uint bo = base + (bit_pos >> 3);\n"
        "    uint al = bo & ~3u;\n"
        "    uint sh = ((bo & 3u) << 3) + (bit_pos & 7u);\n"
        "    uint2 w = in_buf.Load2(al);\n"
        "    uint w0 = bswap32(w.x);\n"
        "    uint w1 = bswap32(w.y);\n"
        "    uint v = (sh == 0u) ? w0 : ((w0 << sh) | (w1 >> (32u - sh)));\n"
        "    return v >> (32u - nbits);\n"
        "}\n"
        "uint cflts_scaled(float scaled) {\n"
        "    if (scaled >= 2147483648.0) return 0x7FFFFFFFu;\n"
        "    if (scaled <= -2147483648.0) return 0x80000000u;\n"
        "    return asuint((int)clamp(scaled, -2147483648.0, 2147483520.0));\n"
        "}\n"
        "uint f32_to_f16_spu(float vf) {\n"
        "    uint u = asuint(vf);\n"
        "    uint hi = u >> 16;\n"
        "    uint exp_chk = hi & 0x7800u;\n"
        "    if (exp_chk > 0x4000u) return 0x7BFFu;\n"
        "    if (exp_chk < 0x3800u) return 0u;\n"
        "    return (hi & 0xC000u) | (((u << 3) >> 16) & 0x3FFFu);\n"
        "}\n"
        "float4 decode_in_attr(uint ia_base, uint raw_base, uint v) {\n"
        "    uint is_op10     = rd_u32(ia_base + 0u);\n"
        "    uint src_off     = rd_u32(ia_base + 20u);\n"
        "    uint base        = raw_base + src_off;\n"
        "    if (is_op10 != 0u) {\n"
        "        uint stride_bits = rd_u32(ia_base + 24u);\n"
        "        uint4 bits   = in_buf.Load4(ia_base + 32u);\n"
        "        float4 sc    = asfloat(in_buf.Load4(ia_base + 48u));\n"
        "        float4 ofs   = asfloat(in_buf.Load4(ia_base + 64u));\n"
        "        uint4 ibias  = in_buf.Load4(ia_base + 80u);\n"
        "        uint bp = v * stride_bits;\n"
        "        uint r0 = rd_bits_be(base, bp, bits.x); bp += bits.x;\n"
        "        uint r1 = rd_bits_be(base, bp, bits.y); bp += bits.y;\n"
        "        uint r2 = rd_bits_be(base, bp, bits.z); bp += bits.z;\n"
        "        uint r3 = rd_bits_be(base, bp, bits.w);\n"
        "        uint4 ri = uint4(r0, r1, r2, r3);\n"
        "        if (stride_bits == 0u) ri = uint4(0u, 0u, 0u, 0u);\n"
        "        uint4 fi = (0x3F800000u | (ri << 2)) + ibias;\n"
        "        return asfloat(fi) * sc + ofs;\n"
        "    } else {\n"
        "        uint op9_fmt    = rd_u32(ia_base + 4u);\n"
        "        uint op9_cnt    = rd_u32(ia_base + 8u);\n"
        "        uint op9_stride = rd_u32(ia_base + 12u);\n"
        "        uint op9_off    = rd_u32(ia_base + 16u);\n"
        "        uint p = base + v * op9_stride + op9_off;\n"
        "        float4 res = float4(0.0, 0.0, 0.0, 1.0);\n"
        "        [unroll] for (uint c = 0u; c < 4u; c++) {\n"
        "            if (c < op9_cnt) {\n"
        "                float val = 0.0;\n"
        "                if (op9_fmt == 0u) val = asfloat(rd_be32(p + c * 4u));\n"
        "                else if (op9_fmt == 1u) val = f16tof32(rd_be16(p + c * 2u));\n"
        "                else if (op9_fmt == 2u) { int s = (int)(rd_be16(p + c * 2u) << 16) >> 16; val = (float)s / 32767.0; }\n"
        "                else if (op9_fmt == 3u) { int s = (int)(rd_be16(p + c * 2u) << 16) >> 16; val = (float)s; }\n"
        "                else if (op9_fmt == 5u) val = (float)rd_u8(p + c) / 255.0;\n"
        "                else if (op9_fmt == 6u) val = (float)rd_u8(p + c);\n"
        "                if (c == 0u) res.x = val;\n"
        "                else if (c == 1u) res.y = val;\n"
        "                else if (c == 2u) res.z = val;\n"
        "                else res.w = val;\n"
        "            }\n"
        "        }\n"
        "        return res;\n"
        "    }\n"
        "}\n"
        "uint bs_find_idx(uint runs_base, uint num_runs, uint v) {\n"
        "    int lo = 0;\n"
        "    int hi = (int)num_runs - 1;\n"
        "    [loop] while (lo <= hi) {\n"
        "        int mid = (lo + hi) >> 1;\n"
        "        uint e = rd_u32(runs_base + (uint)mid * 4u);\n"
        "        uint sv = e & 0xFFFu;\n"
        "        uint cnt = (e >> 12) & 0x3Fu;\n"
        "        if (v < sv) {\n"
        "            hi = mid - 1;\n"
        "        } else if (v >= sv + cnt) {\n"
        "            lo = mid + 1;\n"
        "        } else {\n"
        "            return (e >> 18) + (v - sv);\n"
        "        }\n"
        "    }\n"
        "    return 0xFFFFFFFFu;\n"
        "}\n"
        "float4 apply_blendshapes(uint in_idx, uint raw_base, uint num_bs_ops, uint bs_ops_base, uint v, float4 val) {\n"
        "    uint cached_runs_off = 0xFFFFFFFFu;\n"
        "    uint cached_bs_i = 0xFFFFFFFFu;\n"
        "    [loop] for (uint bi = 0u; bi < num_bs_ops; bi++) {\n"
        "        uint bo = bs_ops_base + bi * 80u;\n"
        "        if (rd_u32(bo + 0u) != in_idx) continue;\n"
        "        uint runs_off = rd_u32(bo + 8u);\n"
        "        uint num_runs = rd_u32(bo + 12u);\n"
        "        uint bs_i;\n"
        "        if (runs_off == cached_runs_off) {\n"
        "            bs_i = cached_bs_i;\n"
        "        } else {\n"
        "            bs_i = bs_find_idx(raw_base + runs_off, num_runs, v);\n"
        "            cached_runs_off = runs_off;\n"
        "            cached_bs_i = bs_i;\n"
        "        }\n"
        "        if (bs_i == 0xFFFFFFFFu) continue;\n"
        "        uint cnt = rd_u32(bo + 4u);\n"
        "        uint data_base = raw_base + rd_u32(bo + 16u);\n"
        "        uint total_bits = rd_u32(bo + 20u);\n"
        "        float weight = asfloat(rd_u32(bo + 24u));\n"
        "        uint bpk = rd_u32(bo + 28u);\n"
        "        float4 sc = asfloat(in_buf.Load4(bo + 32u));\n"
        "        float4 bs = asfloat(in_buf.Load4(bo + 48u));\n"
        "        uint4 iadd = in_buf.Load4(bo + 64u);\n"
        "        uint b0 = bpk & 0xFFu;\n"
        "        uint b1 = (bpk >> 8) & 0xFFu;\n"
        "        uint b2 = (bpk >> 16) & 0xFFu;\n"
        "        uint b3 = (bpk >> 24) & 0xFFu;\n"
        "        uint bp = bs_i * total_bits;\n"
        "        uint r0 = rd_bits_be(data_base, bp, b0); bp += b0;\n"
        "        uint r1 = rd_bits_be(data_base, bp, b1); bp += b1;\n"
        "        uint r2 = rd_bits_be(data_base, bp, b2); bp += b2;\n"
        "        uint r3 = rd_bits_be(data_base, bp, b3);\n"
        "        uint4 ri = uint4(r0, r1, r2, r3);\n"
        "        uint4 fi = (0x3F800000u | (ri << 2)) + iadd;\n"
        "        float4 delta = (asfloat(fi) * sc + bs) * weight;\n"
        "        if (cnt > 0u) val.x += delta.x;\n"
        "        if (cnt > 1u) val.y += delta.y;\n"
        "        if (cnt > 2u) val.z += delta.z;\n"
        "        if (cnt > 3u) val.w += delta.w;\n"
        "    }\n"
        "    return val;\n"
        "}\n"
        "void compute_skin(uint has_skin, uint raw_base, uint mats_off, uint blocks_off,\n"
        "                  uint s1_off, uint s2_off, uint s3_off, uint v,\n"
        "                  out float4 sa, out float4 sb, out float4 sc) {\n"
        "    sa = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    sb = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    sc = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    uint mats_base = raw_base + mats_off;\n"
        "    uint s1_base = raw_base + s1_off;\n"
        "    uint s2_base = raw_base + s2_off;\n"
        "    uint s3_base = raw_base + s3_off;\n"
        "    uint binfo = rd_u32(raw_base + blocks_off + (v >> 2) * 4u);\n"
        "    uint stype = binfo & 3u;\n"
        "    uint ipos = (binfo >> 2) & 0x7FFFu;\n"
        "    uint wpos = (binfo >> 17) << 2;\n"
        "    uint lane4 = v & 3u;\n"
        "    if (has_skin == 1u) {\n"
        "        if (stype == 0u) {\n"
        "            uint mi = (rd_be16(s1_base + ipos * 2u) & ~7u) / 48u;\n"
        "            uint mb = mats_base + mi * 48u;\n"
        "            sa = asfloat(in_buf.Load4(mb + 0u));\n"
        "            sb = asfloat(in_buf.Load4(mb + 16u));\n"
        "            sc = asfloat(in_buf.Load4(mb + 32u));\n"
        "        } else if (stype == 1u) {\n"
        "            uint mi = (rd_be16(s2_base + (ipos + (lane4 ^ 1u)) * 2u) & ~7u) / 48u;\n"
        "            uint mb = mats_base + mi * 48u;\n"
        "            sa = asfloat(in_buf.Load4(mb + 0u));\n"
        "            sb = asfloat(in_buf.Load4(mb + 16u));\n"
        "            sc = asfloat(in_buf.Load4(mb + 32u));\n"
        "        } else if (stype == 2u) {\n"
        "            uint p1 = ipos; uint p3 = wpos;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s1_base + p1 * 2u); p1++;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                uint mb = mats_base + mi * 48u;\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                sa += asfloat(in_buf.Load4(mb + 0u)) * w;\n"
        "                sb += asfloat(in_buf.Load4(mb + 16u)) * w;\n"
        "                sc += asfloat(in_buf.Load4(mb + 32u)) * w;\n"
        "                if ((entry & 4u) == 0u) break;\n"
        "            }\n"
        "        } else {\n"
        "            uint p2 = ipos; uint p3 = wpos;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s2_base + (p2 + (lane4 ^ 1u)) * 2u);\n"
        "                uint cont = rd_be16(s2_base + (p2 + 3u) * 2u) & 4u;\n"
        "                p2 += 4u;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                uint mb = mats_base + mi * 48u;\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                sa += asfloat(in_buf.Load4(mb + 0u)) * w;\n"
        "                sb += asfloat(in_buf.Load4(mb + 16u)) * w;\n"
        "                sc += asfloat(in_buf.Load4(mb + 32u)) * w;\n"
        "                if (cont == 0u) break;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        if (stype == 0u) {\n"
        "            uint mi = (rd_be16(s1_base + ipos * 2u) & ~7u) / 48u;\n"
        "            uint mb = mats_base + mi * 48u;\n"
        "            sa = asfloat(in_buf.Load4(mb + 0u));\n"
        "            sb = asfloat(in_buf.Load4(mb + 16u));\n"
        "            sc = asfloat(in_buf.Load4(mb + 32u));\n"
        "        } else if (stype == 1u) {\n"
        "            uint mi = (rd_be16(s2_base + (ipos + (lane4 ^ 1u)) * 2u) & ~7u) / 48u;\n"
        "            uint mb = mats_base + mi * 48u;\n"
        "            sa = asfloat(in_buf.Load4(mb + 0u));\n"
        "            sb = asfloat(in_buf.Load4(mb + 16u));\n"
        "            sc = asfloat(in_buf.Load4(mb + 32u));\n"
        "        } else if (stype == 2u) {\n"
        "            uint p1 = ipos; uint p3 = wpos;\n"
        "            float max_w = 0.0; float4 q_pivot = float4(0.0, 0.0, 0.0, 1.0); bool first = true;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s1_base + p1 * 2u); p1++;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                float4 bqr = asfloat(in_buf.Load4(mats_base + mi * 48u));\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                if (first || w > max_w) { max_w = w; q_pivot = bqr; first = false; }\n"
        "                if ((entry & 4u) == 0u) break;\n"
        "            }\n"
        "            p1 = ipos; p3 = wpos;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s1_base + p1 * 2u); p1++;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                uint mb = mats_base + mi * 48u;\n"
        "                float4 bqr = asfloat(in_buf.Load4(mb + 0u));\n"
        "                float4 bqd = asfloat(in_buf.Load4(mb + 16u));\n"
        "                float4 bsc = asfloat(in_buf.Load4(mb + 32u));\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                float sw = (dot(q_pivot, bqr) < 0.0) ? -w : w;\n"
        "                sa += bqr * sw; sb += bqd * sw; sc += bsc * w;\n"
        "                if ((entry & 4u) == 0u) break;\n"
        "            }\n"
        "        } else {\n"
        "            uint p2 = ipos; uint p3 = wpos;\n"
        "            float max_w = 0.0; float4 q_pivot = float4(0.0, 0.0, 0.0, 1.0); bool first = true;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s2_base + (p2 + (lane4 ^ 1u)) * 2u);\n"
        "                uint cont = rd_be16(s2_base + (p2 + 3u) * 2u) & 4u;\n"
        "                p2 += 4u;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                float4 bqr = asfloat(in_buf.Load4(mats_base + mi * 48u));\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                if (first || w > max_w) { max_w = w; q_pivot = bqr; first = false; }\n"
        "                if (cont == 0u) break;\n"
        "            }\n"
        "            p2 = ipos; p3 = wpos;\n"
        "            [loop] for (;;) {\n"
        "                uint entry = rd_be16(s2_base + (p2 + (lane4 ^ 1u)) * 2u);\n"
        "                uint cont = rd_be16(s2_base + (p2 + 3u) * 2u) & 4u;\n"
        "                p2 += 4u;\n"
        "                uint mi = (entry & ~7u) / 48u;\n"
        "                uint mb = mats_base + mi * 48u;\n"
        "                float4 bqr = asfloat(in_buf.Load4(mb + 0u));\n"
        "                float4 bqd = asfloat(in_buf.Load4(mb + 16u));\n"
        "                float4 bsc = asfloat(in_buf.Load4(mb + 32u));\n"
        "                float w = (float)rd_u8(s3_base + p3 + lane4) * asfloat(0x3B808081u); p3 += 4u;\n"
        "                float sw = (dot(q_pivot, bqr) < 0.0) ? -w : w;\n"
        "                sa += bqr * sw; sb += bqd * sw; sc += bsc * w;\n"
        "                if (cont == 0u) break;\n"
        "            }\n"
        "        }\n"
        "        float qlen2 = dot(sa, sa);\n"
        "        float qinv = (qlen2 > 0.0) ? min(rsqrt(qlen2), 3.402823466e+38) : 0.0;\n"
        "        sa *= qinv;\n"
        "        sb *= qinv;\n"
        "        sb -= dot(sa, sb) * sa;\n"
        "    }\n"
        "}\n";

    static const char hlsl_dec_p2[] =
        "float4 apply_skin_attr(uint has_skin, uint skin_mode, uint role,\n"
        "                       float4 sa, float4 sb, float4 sc, float4 val) {\n"
        "    if (has_skin == 1u) {\n"
        "        if (role == 1u) {\n"
        "            float3 p = val.xyz;\n"
        "            val.xyz = float3(dot(p, sa.xyz) + sa.w, dot(p, sb.xyz) + sb.w, dot(p, sc.xyz) + sc.w);\n"
        "        } else if (role == 2u && skin_mode >= 3u) {\n"
        "            float3 c0 = cross(sb.xyz, sc.xyz);\n"
        "            float3 c1 = cross(sc.xyz, sa.xyz);\n"
        "            float3 c2 = cross(sa.xyz, sb.xyz);\n"
        "            float3 o = float3(dot(val.xyz, c0), dot(val.xyz, c1), dot(val.xyz, c2));\n"
        "            float l2 = dot(o, o);\n"
        "            val.xyz = (l2 > 0.0) ? (o * min(rsqrt(l2), 3.402823466e+38)) : float3(0.0, 0.0, 0.0);\n"
        "        } else if (role == 3u && skin_mode >= 7u) {\n"
        "            float3 o = float3(dot(val.xyz, sa.xyz), dot(val.xyz, sb.xyz), dot(val.xyz, sc.xyz));\n"
        "            float l2 = dot(o, o);\n"
        "            val.xyz = (l2 > 0.0) ? (o * min(rsqrt(l2), 3.402823466e+38)) : float3(0.0, 0.0, 0.0);\n"
        "        }\n"
        "    } else {\n"
        "        if (role == 1u) {\n"
        "            float3 p = val.xyz;\n"
        "            float3 u = sa.w * p + sb.xyz + cross(sa.xyz, p);\n"
        "            float3 vd = sa.w * sb.xyz - sa.xyz * sb.w + cross(sa.xyz, u);\n"
        "            val.xyz = (p + 2.0 * vd) * sc.xyz;\n"
        "        } else if (role == 2u && skin_mode == 7u) {\n"
        "            float3 d = val.xyz;\n"
        "            float3 u = sa.w * d + cross(sa.xyz, d);\n"
        "            float3 o = d + 2.0 * cross(sa.xyz, u);\n"
        "            float3 inv_sc = float3(\n"
        "                (sc.x != 0.0) ? min(1.0 / sc.x, 3.402823466e+38) : 3.402823466e+38,\n"
        "                (sc.y != 0.0) ? min(1.0 / sc.y, 3.402823466e+38) : 3.402823466e+38,\n"
        "                (sc.z != 0.0) ? min(1.0 / sc.z, 3.402823466e+38) : 3.402823466e+38);\n"
        "            val.xyz = o * inv_sc;\n"
        "        } else if (role == 3u && skin_mode == 7u) {\n"
        "            float3 d = val.xyz;\n"
        "            float3 u = sa.w * d + cross(sa.xyz, d);\n"
        "            val.xyz = (d + 2.0 * cross(sa.xyz, u)) * sc.xyz;\n"
        "        }\n"
        "    }\n"
        "    return val;\n"
        "}\n"
        "void put_byte(uint lane, uint byte_off, uint b) {\n"
        "    uint dw = byte_off >> 2;\n"
        "    uint sh = (byte_off & 3u) * 8u;\n"
        "    if (dw < 16u) gs_vb[(dw << 6) + lane] |= (b & 0xFFu) << sh;\n"
        "}\n"
        "void put_be16(uint lane, uint byte_off, uint v) {\n"
        "    v &= 0xFFFFu;\n"
        "    if ((byte_off & 1u) == 0u) {\n"
        "        uint dw = byte_off >> 2;\n"
        "        if (dw < 16u) {\n"
        "            uint sw = ((v & 0xFFu) << 8) | (v >> 8);\n"
        "            gs_vb[(dw << 6) + lane] |= sw << ((byte_off & 2u) * 8u);\n"
        "        }\n"
        "    } else {\n"
        "        put_byte(lane, byte_off, v >> 8);\n"
        "        put_byte(lane, byte_off + 1u, v);\n"
        "    }\n"
        "}\n"
        "void put_be32(uint lane, uint byte_off, uint v) {\n"
        "    if ((byte_off & 3u) == 0u) {\n"
        "        uint dw = byte_off >> 2;\n"
        "        if (dw < 16u) gs_vb[(dw << 6) + lane] |= bswap32(v);\n"
        "    } else {\n"
        "        put_byte(lane, byte_off, v >> 24);\n"
        "        put_byte(lane, byte_off + 1u, v >> 16);\n"
        "        put_byte(lane, byte_off + 2u, v >> 8);\n"
        "        put_byte(lane, byte_off + 3u, v);\n"
        "    }\n"
        "}\n"
        "[numthreads(64, 1, 1)]\n"
        "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {\n"
        "    uint2 tile = tiles.Load2(gid.x * 8u);\n"
        "    uint param_off = tile.x;\n"
        "    uint lane = gtid.x;\n"
        "    uint v = tile.y + lane;\n"
        "    uint num_active = rd_u32(param_off + 4u);\n"
        "    if (v >= num_active) return;\n"
        "    uint raw_base    = rd_u32(param_off + 16u);\n"
        "    uint dst_vb_base = rd_u32(param_off + 20u);\n"
        "    uint cull_vbase  = rd_u32(param_off + 24u);\n"
        "    uint num_in      = rd_u32(param_off + 36u);\n"
        "    uint num_out     = rd_u32(param_off + 40u);\n"
        "    uint pos_in_idx  = rd_u32(param_off + 44u);\n"
        "    uint num_streams = rd_u32(param_off + 48u);\n"
        "    uint has_cull    = rd_u32(param_off + 52u);\n"
        "    uint has_skin    = rd_u32(param_off + 192u);\n"
        "    uint skin_mode   = rd_u32(param_off + 196u);\n"
        "    uint norm_in_idx = rd_u32(param_off + 200u);\n"
        "    uint tan_in_idx  = rd_u32(param_off + 204u);\n"
        "    uint mats_off    = rd_u32(param_off + 212u);\n"
        "    uint blocks_off  = rd_u32(param_off + 216u);\n"
        "    uint s1_off      = rd_u32(param_off + 220u);\n"
        "    uint s2_off      = rd_u32(param_off + 224u);\n"
        "    uint s3_off      = rd_u32(param_off + 228u);\n"
        "    uint num_bs_ops  = rd_u32(param_off + 232u);\n"
        "    uint bs_ops_base = raw_base + rd_u32(param_off + 236u);\n"
        "    uint bs_amask    = rd_u32(param_off + 240u);\n"
        "    uint in_base     = param_off + 256u;\n"
        "    uint out_base    = in_base + num_in * 96u;\n"
        "    float4 skin_a = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    float4 skin_b = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    float4 skin_c = float4(0.0, 0.0, 0.0, 0.0);\n"
        "    if (has_skin != 0u) {\n"
        "        compute_skin(has_skin, raw_base, mats_off, blocks_off, s1_off, s2_off, s3_off, v, skin_a, skin_b, skin_c);\n"
        "    }\n"
        "    float4 cached_pos = float4(0.0, 0.0, 0.0, 1.0);\n"
        "    uint got_pos = 0u;\n"
        "    for (uint s = 0u; s < num_streams; s++) {\n"
        "        uint gstride = rd_u32(param_off + 84u + s * 4u);\n"
        "        uint svb_off = rd_u32(param_off + 100u + s * 4u);\n"
        "        uint n_dw = gstride >> 2;\n"
        "        for (uint z = 0u; z < n_dw; z++) gs_vb[(z << 6) + lane] = 0u;\n"
        "        for (uint oa = 0u; oa < num_out; oa++) {\n"
        "            uint ob = out_base + oa * 64u;\n"
        "            if (rd_u32(ob + 16u) != s) continue;\n"
        "            uint in_idx = rd_u32(ob + 0u);\n"
        "            if (in_idx == 0xFFFFFFFFu) continue;\n"
        "            uint fmt      = rd_u32(ob + 4u);\n"
        "            uint cnt      = rd_u32(ob + 8u);\n"
        "            uint do_scale = rd_u32(ob + 12u);\n"
        "            uint attr_off = rd_u32(ob + 20u);\n"
        "            float4 sc     = asfloat(in_buf.Load4(ob + 32u));\n"
        "            float4 bs     = asfloat(in_buf.Load4(ob + 48u));\n"
        "            float4 val;\n"
        "            if (in_idx == 0xFFFFFFFEu) {\n"
        "                val = float4(0.0, 0.0, 0.0, 0.0);\n"
        "            } else {\n"
        "                val = decode_in_attr(in_base + in_idx * 96u, raw_base, v);\n"
        "                if ((bs_amask & (1u << in_idx)) != 0u) {\n"
        "                    val = apply_blendshapes(in_idx, raw_base, num_bs_ops, bs_ops_base, v, val);\n"
        "                }\n"
        "                if (has_skin != 0u) {\n"
        "                    uint role = (in_idx == pos_in_idx) ? 1u : ((in_idx == norm_in_idx) ? 2u : ((in_idx == tan_in_idx) ? 3u : 0u));\n"
        "                    if (role != 0u) val = apply_skin_attr(has_skin, skin_mode, role, skin_a, skin_b, skin_c, val);\n"
        "                }\n"
        "                if (in_idx == pos_in_idx) { cached_pos = val; got_pos = 1u; }\n"
        "            }\n"
        "            if (fmt == 0u) {\n"
        "                if (do_scale != 0u) val = val * sc + bs;\n"
        "                if (cnt > 0u) put_be32(lane, attr_off + 0u,  asuint(val.x));\n"
        "                if (cnt > 1u) put_be32(lane, attr_off + 4u,  asuint(val.y));\n"
        "                if (cnt > 2u) put_be32(lane, attr_off + 8u,  asuint(val.z));\n"
        "                if (cnt > 3u) put_be32(lane, attr_off + 12u, asuint(val.w));\n"
        "            } else if (fmt == 1u) {\n"
        "                if (do_scale != 0u) val = val * sc + bs;\n"
        "                if (cnt > 0u) put_be16(lane, attr_off + 0u, f32_to_f16_spu(val.x));\n"
        "                if (cnt > 1u) put_be16(lane, attr_off + 2u, f32_to_f16_spu(val.y));\n"
        "                if (cnt > 2u) put_be16(lane, attr_off + 4u, f32_to_f16_spu(val.z));\n"
        "                if (cnt > 3u) put_be16(lane, attr_off + 6u, f32_to_f16_spu(val.w));\n"
        "            } else if (fmt == 2u || fmt == 3u) {\n"
        "                val = val * sc + bs;\n"
        "                if (cnt > 0u) put_be16(lane, attr_off + 0u, cflts_scaled(val.x * 65536.0) >> 16);\n"
        "                if (cnt > 1u) put_be16(lane, attr_off + 2u, cflts_scaled(val.y * 65536.0) >> 16);\n"
        "                if (cnt > 2u) put_be16(lane, attr_off + 4u, cflts_scaled(val.z * 65536.0) >> 16);\n"
        "                if (cnt > 3u) put_be16(lane, attr_off + 6u, cflts_scaled(val.w * 65536.0) >> 16);\n"
        "            } else if (fmt == 4u) {\n"
        "                float3 xsc = sc.xyz * asfloat(uint3(0x3F7FE000u, 0x3F7FE000u, 0x3F7FC000u));\n"
        "                float3 xbs = bs.xyz * asfloat(uint3(0x3F7FE000u, 0x3F7FE000u, 0x3F7FC000u)) + asfloat(uint3(0xBA000000u, 0xBA000000u, 0xBA800000u));\n"
        "                float3 pv = val.xyz * xsc + xbs;\n"
        "                uint ix = cflts_scaled(pv.x * 2147483648.0);\n"
        "                uint iy = cflts_scaled(pv.y * 2147483648.0);\n"
        "                uint iz = cflts_scaled(pv.z * 2147483648.0);\n"
        "                uint pk = (iz & 0xFFC00000u) | ((iy >> 10) & 0x003FF800u) | ((ix >> 21) & 0x000007FFu);\n"
        "                put_be32(lane, attr_off, pk);\n"
        "            } else if (fmt == 5u || fmt == 6u) {\n"
        "                val = clamp(val * sc + bs, 0.0, 255.0);\n"
        "                if (cnt > 0u) put_byte(lane, attr_off + 0u, (uint)val.x);\n"
        "                if (cnt > 1u) put_byte(lane, attr_off + 1u, (uint)val.y);\n"
        "                if (cnt > 2u) put_byte(lane, attr_off + 2u, (uint)val.z);\n"
        "                if (cnt > 3u) put_byte(lane, attr_off + 3u, (uint)val.w);\n"
        "            }\n"
        "        }\n"
        "        uint out_a = dst_vb_base + svb_off + v * gstride;\n"
        "        for (uint dw = 0u; dw < n_dw; dw++) {\n"
        "            dst_vb.Store(out_a + dw * 4u, gs_vb[(dw << 6) + lane]);\n"
        "        }\n"
        "    }\n"
        "    if (has_cull != 0u && pos_in_idx != 0xFFFFFFFFu) {\n"
        "        float4 p = cached_pos;\n"
        "        if (got_pos == 0u) {\n"
        "            p = decode_in_attr(in_base + pos_in_idx * 96u, raw_base, v);\n"
        "            if ((bs_amask & (1u << pos_in_idx)) != 0u) {\n"
        "                p = apply_blendshapes(pos_in_idx, raw_base, num_bs_ops, bs_ops_base, v, p);\n"
        "            }\n"
        "            if (has_skin != 0u) {\n"
        "                p = apply_skin_attr(has_skin, skin_mode, 1u, skin_a, skin_b, skin_c, p);\n"
        "            }\n"
        "        }\n"
        "        float4 r0 = asfloat(in_buf.Load4(param_off + 128u));\n"
        "        float4 r1 = asfloat(in_buf.Load4(param_off + 144u));\n"
        "        float4 r2 = asfloat(in_buf.Load4(param_off + 160u));\n"
        "        float4 r3 = asfloat(in_buf.Load4(param_off + 176u));\n"
        "        float sw = asfloat(rd_u32(param_off + 76u));\n"
        "        float sh = asfloat(rd_u32(param_off + 80u));\n"
        "        float tx = p.x * r0.x + p.y * r0.y + p.z * r0.z + r0.w;\n"
        "        float ty = p.x * r1.x + p.y * r1.y + p.z * r1.z + r1.w;\n"
        "        float tz = p.x * r2.x + p.y * r2.y + p.z * r2.z + r2.w;\n"
        "        float tw = p.x * r3.x + p.y * r3.y + p.z * r3.z + r3.w;\n"
        "        float aw = abs(tw);\n"
        "        float inv_w = (aw == 0.0) ? 3.402823466e+38 : min(1.0 / aw, 3.402823466e+38);\n"
        "        float nw = (tw < 0.0) ? 1.0 : 0.0;\n"
        "        float sx = nw * sw + tx * inv_w - 0.015625;\n"
        "        float sy = nw * sh + ty * inv_w - 0.015625;\n"
        "        uint cf = (tw < 0.0 ? 1u : 0u) | (tz > aw ? 2u : 0u) | (-aw > tz ? 4u : 0u);\n"
        "        cull_verts.Store4((cull_vbase + v) * 16u, uint4(asuint(sx), asuint(sy), cf, 0u));\n"
        "    }\n"
        "}\n";

    static const char hlsl_cull[] =
        "ByteAddressBuffer in_buf : register(t0);\n"
        "ByteAddressBuffer cull_verts : register(t1);\n"
        "ByteAddressBuffer tiles : register(t2);\n"
        "RWByteAddressBuffer dst_ib : register(u0);\n"
        "RWByteAddressBuffer draw_args : register(u1);\n"
        "groupshared uint gs_count;\n"
        "groupshared uint gs_base;\n"
        "uint bswap32(uint v) {\n"
        "    return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | (v >> 24);\n"
        "}\n"
        "uint rd_u32(uint a) { return in_buf.Load(a); }\n"
        "static const uint kMsaa4[64] = {\n"
        "    0x060504FFu, 0xFFFFFFFFu, 0xFFFFFF03u, 0x02010007u,\n"
        "    0x020100FFu, 0xFFFFFFFFu, 0xFFFFFF07u, 0x06050403u,\n"
        "    0x040302FFu, 0xFFFFFFFFu, 0xFFFFFF01u, 0x00070605u,\n"
        "    0x000706FFu, 0xFFFFFFFFu, 0xFFFFFF05u, 0x04030201u,\n"
        "    0x06050403u, 0x02010007u, 0x06050403u, 0x02010007u,\n"
        "    0x02010007u, 0x06050403u, 0x02010007u, 0x06050403u,\n"
        "    0x04030201u, 0x00070605u, 0x04030201u, 0x00070605u,\n"
        "    0x00070605u, 0x04030201u, 0x00070605u, 0x04030201u,\n"
        "    0x02010003u, 0x02010007u, 0x06050403u, 0x02010003u,\n"
        "    0x02010007u, 0x06050403u, 0x02010001u, 0x00050403u,\n"
        "    0x00030201u, 0x00070605u, 0x04030201u, 0x00030201u,\n"
        "    0x00050405u, 0x04030201u, 0x00070603u, 0x02010001u,\n"
        "    0x02010003u, 0x02010003u, 0x02010003u, 0x02010003u,\n"
        "    0x02010001u, 0x00050403u, 0x02010001u, 0x00050403u,\n"
        "    0x00030201u, 0x00030201u, 0x00030201u, 0x00030201u,\n"
        "    0x00050403u, 0x02010001u, 0x00050403u, 0x02010001u\n"
        "};\n"
        "[numthreads(64, 1, 1)]\n"
        "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {\n"
        "    if (gtid.x == 0u) gs_count = 0u;\n"
        "    GroupMemoryBarrierWithGroupSync();\n"
        "    uint2 tile = tiles.Load2(gid.x * 8u);\n"
        "    uint param_off = tile.x;\n"
        "    uint t = tile.y + gtid.x;\n"
        "    uint num_tris = rd_u32(param_off + 8u);\n"
        "    uint job_id   = rd_u32(param_off + 32u);\n"
        "    bool keep = false;\n"
        "    uint i0 = 0u, i1 = 0u, i2 = 0u, ib_base = 0u;\n"
        "    if (t < num_tris) {\n"
        "        uint idx_off    = rd_u32(param_off + 12u);\n"
        "        uint raw_base   = rd_u32(param_off + 16u);\n"
        "        uint cull_vbase = rd_u32(param_off + 24u);\n"
        "        ib_base         = rd_u32(param_off + 28u);\n"
        "        uint has_cull   = rd_u32(param_off + 52u);\n"
        "        uint ibo = raw_base + idx_off + t * 6u;\n"
        "        uint2 iw = in_buf.Load2(ibo & ~3u);\n"
        "        uint iw0 = bswap32(iw.x);\n"
        "        uint iw1 = bswap32(iw.y);\n"
        "        if ((ibo & 2u) == 0u) {\n"
        "            i0 = iw0 >> 16; i1 = iw0 & 0xFFFFu; i2 = iw1 >> 16;\n"
        "        } else {\n"
        "            i0 = iw0 & 0xFFFFu; i1 = iw1 >> 16; i2 = iw1 & 0xFFFFu;\n"
        "        }\n"
        "        keep = true;\n"
        "        if (has_cull != 0u) {\n"
        "            uint is_msaa4      = rd_u32(param_off + 56u);\n"
        "            uint clip_and_mask = rd_u32(param_off + 60u);\n"
        "            uint check_winding = rd_u32(param_off + 64u);\n"
        "            uint flip_wind     = rd_u32(param_off + 68u);\n"
        "            int  mask_sub      = asint(rd_u32(param_off + 72u));\n"
        "            float sw           = asfloat(rd_u32(param_off + 76u));\n"
        "            float sh           = asfloat(rd_u32(param_off + 80u));\n"
        "            uint4 v0 = cull_verts.Load4((cull_vbase + i0) * 16u);\n"
        "            uint4 v1 = cull_verts.Load4((cull_vbase + i1) * 16u);\n"
        "            uint4 v2 = cull_verts.Load4((cull_vbase + i2) * 16u);\n"
        "            keep = ((v0.z & v1.z & v2.z & clip_and_mask) == 0u);\n"
        "            float x0 = asfloat(v0.x), y0 = asfloat(v0.y);\n"
        "            float x1 = asfloat(v1.x), y1 = asfloat(v1.y);\n"
        "            float x2 = asfloat(v2.x), y2 = asfloat(v2.y);\n"
        "            float min_x = min(x0, min(x1, x2));\n"
        "            float max_x = max(x0, max(x1, x2));\n"
        "            float min_y = min(y0, min(y1, y2));\n"
        "            float max_y = max(y0, max(y1, y2));\n"
        "            keep = keep && !(max_x < 0.0 || min_x > sw || max_y < 0.0 || min_y > sh);\n"
        "            if (keep && (((v0.z | v1.z | v2.z) & 1u) == 0u)) {\n"
        "                if (check_winding != 0u) {\n"
        "                    float dx02 = x0 - x2, dy02 = y0 - y2;\n"
        "                    float dx12 = x1 - x2, dy12 = y1 - y2;\n"
        "                    float perim = abs(dx02) + abs(dx12) + abs(dy02) + abs(dy12);\n"
        "                    float eps = perim * asfloat(0x34000000u) + asfloat(0x28800000u);\n"
        "                    float det = dx12 * dy02 - dy12 * dx02 + eps;\n"
        "                    float sdet = (flip_wind != 0u) ? -det : det;\n"
        "                    if (det == eps || sdet < 0.0) keep = false;\n"
        "                }\n"
        "                if (keep) {\n"
        "                    if (is_msaa4 != 0u) {\n"
        "                        int fx0 = (int)(min_x * 4.0);\n"
        "                        int fx1 = (int)((max_x + 0.03125) * 4.0);\n"
        "                        int fy0 = (int)(min_y * 4.0);\n"
        "                        int fy1 = (int)((max_y + 0.03125) * 4.0);\n"
        "                        if (fx0 >= fx1 || fy0 >= fy1) {\n"
        "                            keep = false;\n"
        "                        } else if ((fx0 >> 2) == (fx1 >> 2) && (fy0 >> 2) == (fy1 >> 2)) {\n"
        "                            uint xr = (kMsaa4[fy0 & 3] >> ((fx0 & 3) * 8)) & 0xFFu;\n"
        "                            bool cov = ((uint)fx1 > (xr & 3u) + (uint)(fx0 & ~3));\n"
        "                            if (!cov && kMsaa4[((fy0 & 3) * 4 + (fy1 & 3)) * 4 + (fx0 & 3)] == 0xFFFFFFFFu)\n"
        "                                keep = false;\n"
        "                        }\n"
        "                    } else {\n"
        "                        int min_ix = (int)(min_x * 2.0);\n"
        "                        int max_ix = ((int)((max_x + 0.03125) * 2.0)) & mask_sub;\n"
        "                        int min_iy = (int)(min_y * 2.0);\n"
        "                        int max_iy = ((int)((max_y + 0.03125) * 2.0)) & mask_sub;\n"
        "                        if (!(min_ix < max_ix && min_iy < max_iy)) keep = false;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint local_off = 0u;\n"
        "    if (keep) InterlockedAdd(gs_count, 3u, local_off);\n"
        "    GroupMemoryBarrierWithGroupSync();\n"
        "    if (gtid.x == 0u && gs_count > 0u) {\n"
        "        draw_args.InterlockedAdd(job_id * 20u, gs_count, gs_base);\n"
        "    }\n"
        "    GroupMemoryBarrierWithGroupSync();\n"
        "    if (keep) {\n"
        "        dst_ib.Store3((ib_base + gs_base + local_off) * 4u, uint3(i0, i1, i2));\n"
        "    }\n"
        "}\n";

    /* Root sig 1: CS_EdgeDecompress (mega-dispatch: t0=in_buf, t1=tiles, u0=dst_vb, u1=cull_verts) */
    ID3DBlob* sig = NULL; ID3DBlob* err = NULL;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {0};
    D3D12_ROOT_PARAMETER rpd[4] = {0};
    rpd[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rpd[0].Descriptor.ShaderRegister = 0;
    rpd[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rpd[1].Descriptor.ShaderRegister = 1;
    rpd[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rpd[2].Descriptor.ShaderRegister = 0;
    rpd[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rpd[3].Descriptor.ShaderRegister = 1;
    D3D12_ROOT_SIGNATURE_DESC rsd = {0};
    rsd.NumParameters = 4; rsd.pParameters = rpd;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (FAILED(hr) || !sig) {
        fprintf(stderr, "[D3D12-CS] edge_dec rootsig failed 0x%08lX: %s\n",
                (unsigned long)hr, err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    hr = s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0,
        sig->lpVtbl->GetBufferPointer(sig), sig->lpVtbl->GetBufferSize(sig),
        &IID_ID3D12RootSignature, (void**)&s_d3d.cs_edge_dec_rs);
    sig->lpVtbl->Release(sig);
    if (FAILED(hr) || !s_d3d.cs_edge_dec_rs) return 0;

    ID3DBlob* b_dec = NULL;
    {
        const size_t len1 = sizeof(hlsl_dec_p1) - 1;
        const size_t len2 = sizeof(hlsl_dec_p2) - 1;
        char* hlsl_dec = (char*)malloc(len1 + len2 + 1);
        if (!hlsl_dec) return 0;
        memcpy(hlsl_dec, hlsl_dec_p1, len1);
        memcpy(hlsl_dec + len1, hlsl_dec_p2, len2);
        hlsl_dec[len1 + len2] = '\0';
        hr = D3DCompile(hlsl_dec, len1 + len2, "cs_edge_dec", NULL, NULL, "main", "cs_5_0",
                        D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &b_dec, &err);
        free(hlsl_dec);
    }
    if (FAILED(hr) || !b_dec) {
        fprintf(stderr, "[D3D12-CS] CS_EdgeDecompress compile failed: %s\n",
                err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    pd.pRootSignature = s_d3d.cs_edge_dec_rs;
    pd.CS.pShaderBytecode = b_dec->lpVtbl->GetBufferPointer(b_dec);
    pd.CS.BytecodeLength = b_dec->lpVtbl->GetBufferSize(b_dec);
    hr = s_d3d.device->lpVtbl->CreateComputePipelineState(
        s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.cs_edge_dec_pso);
    b_dec->lpVtbl->Release(b_dec);
    if (FAILED(hr) || !s_d3d.cs_edge_dec_pso) {
        fprintf(stderr, "[D3D12-CS] CS_EdgeDecompress PSO failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    /* Root sig 2: CS_EdgeCull (mega-dispatch: t0=in_buf, t1=cull_verts, t2=tiles, u0=dst_ib, u1=draw_args) */
    D3D12_ROOT_PARAMETER rpc[5] = {0};
    rpc[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rpc[0].Descriptor.ShaderRegister = 0;
    rpc[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rpc[1].Descriptor.ShaderRegister = 1;
    rpc[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rpc[2].Descriptor.ShaderRegister = 2;
    rpc[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rpc[3].Descriptor.ShaderRegister = 0;
    rpc[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rpc[4].Descriptor.ShaderRegister = 1;
    D3D12_ROOT_SIGNATURE_DESC rsc = {0};
    rsc.NumParameters = 5; rsc.pParameters = rpc;
    hr = D3D12SerializeRootSignature(&rsc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (FAILED(hr) || !sig) {
        fprintf(stderr, "[D3D12-CS] edge_cull rootsig failed 0x%08lX: %s\n",
                (unsigned long)hr, err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    hr = s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0,
        sig->lpVtbl->GetBufferPointer(sig), sig->lpVtbl->GetBufferSize(sig),
        &IID_ID3D12RootSignature, (void**)&s_d3d.cs_edge_cull_rs);
    sig->lpVtbl->Release(sig);
    if (FAILED(hr) || !s_d3d.cs_edge_cull_rs) return 0;

    ID3DBlob* b_cull = NULL;
    hr = D3DCompile(hlsl_cull, sizeof(hlsl_cull) - 1, "cs_edge_cull", NULL, NULL, "main", "cs_5_0",
                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &b_cull, &err);
    if (FAILED(hr) || !b_cull) {
        fprintf(stderr, "[D3D12-CS] CS_EdgeCull compile failed: %s\n",
                err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "");
        if (err) err->lpVtbl->Release(err);
        return 0;
    }
    pd.pRootSignature = s_d3d.cs_edge_cull_rs;
    pd.CS.pShaderBytecode = b_cull->lpVtbl->GetBufferPointer(b_cull);
    pd.CS.BytecodeLength = b_cull->lpVtbl->GetBufferSize(b_cull);
    hr = s_d3d.device->lpVtbl->CreateComputePipelineState(
        s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.cs_edge_cull_pso);
    b_cull->lpVtbl->Release(b_cull);
    if (FAILED(hr) || !s_d3d.cs_edge_cull_pso) {
        fprintf(stderr, "[D3D12-CS] CS_EdgeCull PSO failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    /* Command signature for ExecuteIndirect(DrawIndexedInstanced) */
    D3D12_INDIRECT_ARGUMENT_DESC argd = {0};
    argd.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    D3D12_COMMAND_SIGNATURE_DESC csd = {0};
    csd.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    csd.NumArgumentDescs = 1;
    csd.pArgumentDescs = &argd;
    hr = s_d3d.device->lpVtbl->CreateCommandSignature(
        s_d3d.device, &csd, NULL, &IID_ID3D12CommandSignature, (void**)&s_d3d.edge_cmd_sig);
    if (FAILED(hr) || !s_d3d.edge_cmd_sig) {
        fprintf(stderr, "[D3D12-CS] edge CreateCommandSignature failed 0x%08lX\n", (unsigned long)hr);
        return 0;
    }

    /* Allocate UPLOAD + DEFAULT buffers */
    D3D12_HEAP_PROPERTIES hu = {0}; hu.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_HEAP_PROPERTIES hd = {0}; hd.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC bd = {0};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
    bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_RANGE nr = {0, 0};
    void* mp = NULL;

    bd.Width = (u64)EDGE_GPU_IN_MAX_BYTES * 2ull;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hu,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_in_buf)) ||
        FAILED(s_d3d.edge_in_buf->lpVtbl->Map(s_d3d.edge_in_buf, 0, &nr, &mp)) || !mp)
        return 0;
    s_d3d.edge_in_buf_mapped = (u8*)mp;

    mp = NULL;
    bd.Width = (u64)EDGE_GPU_MAX_JOBS_PER_FRAME * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) * 2ull;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hu,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_args_up)) ||
        FAILED(s_d3d.edge_args_up->lpVtbl->Map(s_d3d.edge_args_up, 0, &nr, &mp)) || !mp)
        return 0;
    s_d3d.edge_args_up_mapped = (u8*)mp;

    mp = NULL;
    bd.Width = (u64)EDGE_GPU_TILES_PARITY_BYTES * 2ull;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hu,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_tiles_up)) ||
        FAILED(s_d3d.edge_tiles_up->lpVtbl->Map(s_d3d.edge_tiles_up, 0, &nr, &mp)) || !mp)
        return 0;
    s_d3d.edge_tiles_up_mapped = (u8*)mp;

    bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    bd.Width = (u64)EDGE_GPU_IB_MAX_INDICES * 4ull;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hd,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_gpu_ib)))
        return 0;
    s_d3d.edge_gpu_ib_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    bd.Width = (u64)EDGE_GPU_CULL_MAX_VERTS * 16ull;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hd,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_cull_verts)))
        return 0;
    s_d3d.edge_cull_verts_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    bd.Width = (u64)EDGE_GPU_MAX_JOBS_PER_FRAME * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hd,
            D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.edge_gpu_args)))
        return 0;
    s_d3d.edge_gpu_args_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    s_d3d.edge_gpu_ready = 1;
    __atomic_store_n(&s_eg_ready, 1, __ATOMIC_RELEASE);
    fprintf(stderr, "[D3D12-CS] CS_EdgeDecompress + CS_EdgeCull v3 ready (mega-dispatch+skin+bs, in=%uMBx2 vb=%uMB ib=%uMB cull=%uMB)\n",
            EDGE_GPU_IN_MAX_BYTES >> 20, EDGE_GPU_VB_MAX_BYTES >> 20,
            (EDGE_GPU_IB_MAX_INDICES * 4u) >> 20, (EDGE_GPU_CULL_MAX_VERTS * 16u) >> 20);
    return 1;
}
static double s_perf_vp_dec_s = 0.0;
static double s_perf_fp_dec_s = 0.0;
static double s_perf_dxbc_s = 0.0;
static double s_perf_pso_create_s = 0.0;
static u32    s_perf_vp_dec_n = 0;
static u32    s_perf_fp_dec_n = 0;
static u32    s_perf_dxbc_n = 0;
static u32    s_perf_pso_create_n = 0;
static double perf_now(void)
{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static int perf_on(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("PERF"); v = e ? atoi(e) : 0; }
    return v;
}
/* Debug switches read on every draw, quad or bind go through this: getenv
 * takes the CRT environment lock and scans every variable, and a dozen of
 * them per draw was a quarter of God of War HD's drain-thread time (ucrtbase
 * in PS3_SAMPLE_DRAIN). Read once, like the switches that already cache. */
static int env_on(const char* name, int* cache)
{
    if (*cache < 0) *cache = getenv(name) ? 1 : 0;
    return *cache;
}
static int s_env_noalphatest = -1, s_env_vp_nofixproj = -1, s_env_vp_fixproj = -1,
           s_env_vp_attrs = -1, s_env_vtx_dump = -1, s_env_movie_bind = -1;
/* The switches whose VALUE is read, not just their presence, need the string
 * back rather than a flag. The cache starts at (char*)1, which getenv never
 * returns, so a switch that is genuinely unset is still only looked up once. */
static const char* env_str(const char* name, const char** cache)
{
    if (*cache == (const char*)1) *cache = getenv(name);
    return *cache;
}
static const char *s_env_rtt_dump = (const char*)1, *s_env_rtt_pass = (const char*)1,
                  *s_env_rtt_savert = (const char*)1, *s_env_mempeek = (const char*)1,
                  *s_env_rsx_cap = (const char*)1, *s_env_texfmtdbg = (const char*)1;
static void vp_sampler_defaults(void);
/* RENDERDOC_DLL=<path to renderdoc.dll>: load RenderDoc's capture layer before
 * the device exists, and after each CELLMARK_DUMP capture the next frame that
 * carries at least CELLMARK_DUMP_MINDRAWS draws, up to RENDERDOC_MAX captures
 * (default 2), as RENDERDOC_DIR/gcm_*.rdc (default directory "rdoc"). The
 * in-application API is a table of function pointers (renderdoc_app.h,
 * RENDERDOC_API_1_6_0); only the slots used here are named. */
typedef int (__cdecl* rdoc_get_api_fn)(int version, void** out);
static void** s_rdoc;
static int    s_rdoc_pending, s_rdoc_active, s_rdoc_done, s_rdoc_max;
enum { RDOC_SET_CAPTURE_PATH = 11, RDOC_START_FRAME = 19, RDOC_END_FRAME = 21 };

static void rdoc_load(void)
{
    const char* dll = getenv("RENDERDOC_DLL");
    if (!dll || !*dll) return;
    HMODULE m = LoadLibraryA(dll);
    rdoc_get_api_fn get = m ? (rdoc_get_api_fn)(void*)GetProcAddress(m, "RENDERDOC_GetAPI") : NULL;
    void* api = NULL;
    if (!get || !get(10600, &api) || !api) {
        printf("[rdoc] cannot load RenderDoc from %s%c", dll, 10);
        return;
    }
    s_rdoc = (void**)api;
    const char* dir = getenv("RENDERDOC_DIR");
    char tmpl[512];
    snprintf(tmpl, sizeof tmpl, "%s/gcm", dir && *dir ? dir : "rdoc");
    ((void (__cdecl*)(const char*))s_rdoc[RDOC_SET_CAPTURE_PATH])(tmpl);
    const char* mx = getenv("RENDERDOC_MAX");
    s_rdoc_max = mx ? atoi(mx) : 2;
    printf("[rdoc] RenderDoc loaded; up to %d captures as %s_*.rdc%c", s_rdoc_max, tmpl, 10);
}

static void rdoc_frame_begin(u32 draws)
{
    static int mind = -1;
    if (mind < 0) { const char* e = getenv("CELLMARK_DUMP_MINDRAWS"); mind = e ? atoi(e) : 0; }
    if (!s_rdoc || !s_rdoc_pending || draws < (u32)mind) return;
    ((void (__cdecl*)(void*, void*))s_rdoc[RDOC_START_FRAME])(NULL, NULL);
    s_rdoc_pending = 0;
    s_rdoc_active = 1;
}

static void rdoc_frame_end(void)
{
    if (!s_rdoc_active) return;
    const u32 ok = ((u32 (__cdecl*)(void*, void*))s_rdoc[RDOC_END_FRAME])(NULL, NULL);
    s_rdoc_active = 0;
    s_rdoc_done++;
    printf("[rdoc] capture %d %s%c", s_rdoc_done, ok ? "written" : "FAILED", 10);
}

/* While RenderDoc is loaded, name a D3D12 object after the guest data it holds
 * (texture offset and format, render-target offset, fragment program), so a
 * capture reads in guest terms. */
static void rdoc_name(ID3D12Object* o, const char* fmt, ...)
{
    if (!s_rdoc || !o) return;
    char s[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    WCHAR w[160];
    MultiByteToWideChar(CP_ACP, 0, s, -1, w, 160);
    o->lpVtbl->SetName(o, w);
}

static void rdoc_request(void)
{
    if (s_rdoc && !s_rdoc_pending && !s_rdoc_active && s_rdoc_done < s_rdoc_max) s_rdoc_pending = 1;
}


/* DBG_LOCK: running clip-space centroid of the tracked mesh (RSX_DBG_VTX's
 * texture), so the debug camera can follow it. The ducks are driven by the
 * physics sim and drift every frame, so a fixed DBG_CENTER loses them as soon
 * as the magnification is high enough to make one recognisable. */
static float s_lock_x = 0.0f, s_lock_y = 0.0f;
static int   s_lock_valid = 0;
/* Accumulated over one frame, published at the frame boundary. Averaging as the
 * frame is recorded makes the aim wander while it is being used, which at high
 * magnification walks the target off-screen entirely. */
static double s_lock_sx = 0.0, s_lock_sy = 0.0;
static u32    s_lock_n  = 0;

/* ---------------------------------------------------------------------------
 * Win32 window
 * -----------------------------------------------------------------------*/

static LRESULT CALLBACK d3d12_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_CLOSE:
        s_d3d.window_closed = 1;
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) {
            s_d3d.window_closed = 1;
            DestroyWindow(hwnd);
        }
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static HWND create_window(u32 width, u32 height, const char* title)
{
    WNDCLASSEXA wc = {0};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = d3d12_wndproc;
    wc.hInstance = GetModuleHandle(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = "ps3recomp_d3d12";
    RegisterClassExA(&wc);

    RECT wr = {0, 0, (LONG)width, (LONG)height};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);

    /* Keep the display awake (see rsx_null_backend.c). */
    SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
    return CreateWindowExA(
        0, "ps3recomp_d3d12",
        title ? title : "ps3recomp (D3D12)",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT,
        wr.right - wr.left, wr.bottom - wr.top,
        NULL, NULL, GetModuleHandle(NULL), NULL);
}

/* ---------------------------------------------------------------------------
 * D3D12 initialization
 * -----------------------------------------------------------------------*/

/* D3D12_VSYNC=0: present without waiting for the vblank, for measuring a title
 * past the display's rate. Read once. */
static int d3d12_vsync_off(void)
{
    static int off = -1;
    if (off < 0) { const char* e = getenv("D3D12_VSYNC"); off = e && *e == '0'; }
    return off;
}

static int init_d3d12(u32 width, u32 height)
{
    HRESULT hr;

    /* Enable debug layer in debug builds */
    /* Debug layer: on in debug builds, or in any build when D3D12_DBG is set
     * (so a Release run can capture exact PSO/validation errors). */
    if (
#ifdef NDEBUG
        getenv("D3D12_DBG")
#else
        !getenv("D3D12_NO_DBG") /* D3D12_NO_DBG=1 disables the debug layer in debug builds */
#endif
    ) {
        ID3D12Debug* debug_controller = NULL;
        hr = D3D12GetDebugInterface(&IID_ID3D12Debug, (void**)&debug_controller);
        if (SUCCEEDED(hr) && debug_controller) {
            debug_controller->lpVtbl->EnableDebugLayer(debug_controller);
            debug_controller->lpVtbl->Release(debug_controller);
            printf("[D3D12] Debug layer enabled\n");
        } else {
            printf("[D3D12] Debug layer requested but unavailable (0x%08lX) -- "
                   "install 'Graphics Tools' optional feature\n", hr);
        }
    }

    rdoc_load();   /* before the factory and device: RenderDoc hooks their creation */

    /* Create DXGI factory */
    IDXGIFactory4* factory = NULL;
    hr = CreateDXGIFactory1(&IID_IDXGIFactory4, (void**)&factory);
    if (FAILED(hr)) {
        printf("[D3D12] ERROR: CreateDXGIFactory1 failed (0x%08lX)\n", hr);
        return -1;
    }

    if (rsx_d3d12_create_device(factory, &s_d3d.device, "d3d12 backend",
                                getenv("CELLMARK_IGPU")
                                    ? DXGI_GPU_PREFERENCE_MINIMUM_POWER
                                    : DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) < 0) {
        factory->lpVtbl->Release(factory);
        return -1;
    }
    rsx_pso_cache_init(s_d3d.device);

    /* Create command queue */
    D3D12_COMMAND_QUEUE_DESC queue_desc = {0};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    hr = s_d3d.device->lpVtbl->CreateCommandQueue(
        s_d3d.device, &queue_desc, &IID_ID3D12CommandQueue, (void**)&s_d3d.cmd_queue);
    if (FAILED(hr)) {
        printf("[D3D12] ERROR: CreateCommandQueue failed\n");
        factory->lpVtbl->Release(factory);
        return -1;
    }

    /* Create swap chain */
    DXGI_SWAP_CHAIN_DESC1 sc_desc = {0};
    sc_desc.Width = width;
    sc_desc.Height = height;
    sc_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sc_desc.SampleDesc.Count = 1;
    sc_desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sc_desc.BufferCount = FRAME_COUNT;
    sc_desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    /* D3D12_VSYNC=0 presents with a sync interval of 0, but a windowed
     * flip-model swap chain still waits for the compositor, which runs at the
     * display's rate, unless it allows tearing. So allow it where DXGI can. */
    if (d3d12_vsync_off()) {
        IDXGIFactory5* factory5 = NULL;
        BOOL tear = FALSE;
        if (SUCCEEDED(factory->lpVtbl->QueryInterface(
                factory, &IID_IDXGIFactory5, (void**)&factory5))) {
            if (FAILED(factory5->lpVtbl->CheckFeatureSupport(
                    factory5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof tear)))
                tear = FALSE;
            factory5->lpVtbl->Release(factory5);
        }
        s_d3d.tearing = tear ? 1 : 0;
        if (tear) sc_desc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        printf("[D3D12] D3D12_VSYNC=0: tearing %s\n", tear ? "allowed" : "not supported");
    }

    IDXGISwapChain1* swap_chain1 = NULL;
    hr = factory->lpVtbl->CreateSwapChainForHwnd(
        factory, (IUnknown*)s_d3d.cmd_queue,
        s_d3d.hwnd, &sc_desc, NULL, NULL, &swap_chain1);
    if (FAILED(hr)) {
        printf("[D3D12] ERROR: CreateSwapChainForHwnd failed (0x%08lX)\n", hr);
        factory->lpVtbl->Release(factory);
        return -1;
    }

    /* Disable Alt+Enter fullscreen toggle */
    factory->lpVtbl->MakeWindowAssociation(factory, s_d3d.hwnd, DXGI_MWA_NO_ALT_ENTER);
    factory->lpVtbl->Release(factory);

    /* Query SwapChain3 interface */
    hr = swap_chain1->lpVtbl->QueryInterface(
        swap_chain1, &IID_IDXGISwapChain3, (void**)&s_d3d.swap_chain);
    swap_chain1->lpVtbl->Release(swap_chain1);
    if (FAILED(hr)) {
        printf("[D3D12] ERROR: QueryInterface for SwapChain3 failed\n");
        return -1;
    }

    s_d3d.frame_index = s_d3d.swap_chain->lpVtbl->GetCurrentBackBufferIndex(s_d3d.swap_chain);

    /* Create RTV descriptor heap */
    D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc = {0};
    rtv_heap_desc.NumDescriptors = FRAME_COUNT;
    rtv_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hr = s_d3d.device->lpVtbl->CreateDescriptorHeap(
        s_d3d.device, &rtv_heap_desc, &IID_ID3D12DescriptorHeap, (void**)&s_d3d.rtv_heap);
    if (FAILED(hr)) return -1;

    s_d3d.rtv_descriptor_size = s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
        s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    /* Create RTVs for each frame */
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handle;
    s_d3d.rtv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.rtv_heap, &rtv_handle);

    for (u32 i = 0; i < FRAME_COUNT; i++) {
        hr = s_d3d.swap_chain->lpVtbl->GetBuffer(
            s_d3d.swap_chain, i, &IID_ID3D12Resource, (void**)&s_d3d.render_targets[i]);
        if (FAILED(hr)) return -1;

        s_d3d.device->lpVtbl->CreateRenderTargetView(
            s_d3d.device, s_d3d.render_targets[i], NULL, rtv_handle);
        rtv_handle.ptr += s_d3d.rtv_descriptor_size;
    }

    /* ---------------------------------------------------------------
     * Depth/stencil buffer
     * 24-bit depth + 8-bit stencil (DXGI_FORMAT_D24_UNORM_S8_UINT).
     * One shared depth texture across both frames — RSX games on PS3
     * typically use a single zeta surface.
     * ---------------------------------------------------------------*/
    {
        D3D12_DESCRIPTOR_HEAP_DESC dsv_heap_desc = {0};
        dsv_heap_desc.NumDescriptors = 1;
        dsv_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        hr = s_d3d.device->lpVtbl->CreateDescriptorHeap(
            s_d3d.device, &dsv_heap_desc, &IID_ID3D12DescriptorHeap,
            (void**)&s_d3d.dsv_heap);
        if (FAILED(hr)) {
            printf("[D3D12] DSV heap creation failed\n");
            return -1;
        }

        D3D12_HEAP_PROPERTIES heap_props = {0};
        heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;

        D3D12_RESOURCE_DESC depth_desc = {0};
        depth_desc.Dimension          = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        /* Sized to cover the LARGEST render target, not just the window:
         * D3D12 clips rasterization to the smallest bound attachment, and
         * this DSV is shared by every pass -- with a window-sized depth
         * buffer, draws into larger offscreen RTs (wave's 1920x1080 input
         * image) were silently cropped to the window rect. */
        u32 dsv_w = rsx_scale_axis(2048u);
        u32 dsv_h = rsx_scale_axis(2048u);
        if (dsv_w < 2048u) dsv_w = 2048u;
        if (dsv_h < 2048u) dsv_h = 2048u;
        if (dsv_w < s_d3d.width)  dsv_w = s_d3d.width;
        if (dsv_h < s_d3d.height) dsv_h = s_d3d.height;
        depth_desc.Width              = dsv_w;
        depth_desc.Height             = dsv_h;
        depth_desc.DepthOrArraySize   = 1;
        depth_desc.MipLevels          = 1;
        depth_desc.Format             = DXGI_FORMAT_D24_UNORM_S8_UINT;
        depth_desc.SampleDesc.Count   = 1;
        depth_desc.Layout             = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        depth_desc.Flags              = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

        D3D12_CLEAR_VALUE depth_clear = {0};
        depth_clear.Format                       = DXGI_FORMAT_D24_UNORM_S8_UINT;
        depth_clear.DepthStencil.Depth           = 1.0f;
        depth_clear.DepthStencil.Stencil         = 0;

        hr = s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &heap_props, D3D12_HEAP_FLAG_NONE,
            &depth_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, &depth_clear,
            &IID_ID3D12Resource, (void**)&s_d3d.depth_buffer);
        if (FAILED(hr)) {
            printf("[D3D12] Depth buffer creation failed (0x%08lX)\n", hr);
            return -1;
        }

        D3D12_DEPTH_STENCIL_VIEW_DESC dsv_desc = {0};
        dsv_desc.Format         = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dsv_desc.ViewDimension  = D3D12_DSV_DIMENSION_TEXTURE2D;

        D3D12_CPU_DESCRIPTOR_HANDLE dsv_handle;
        s_d3d.dsv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.dsv_heap, &dsv_handle);
        s_d3d.device->lpVtbl->CreateDepthStencilView(
            s_d3d.device, s_d3d.depth_buffer, &dsv_desc, dsv_handle);

        printf("[D3D12] Depth buffer created (%ux%u D24S8)\n", dsv_w, dsv_h);
    }

    /* Create command allocators and command list */
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        hr = s_d3d.device->lpVtbl->CreateCommandAllocator(
            s_d3d.device, D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12CommandAllocator, (void**)&s_d3d.cmd_allocators[i]);
        if (FAILED(hr)) return -1;
    }

    hr = s_d3d.device->lpVtbl->CreateCommandList(
        s_d3d.device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT,
        s_d3d.cmd_allocators[0], NULL,
        &IID_ID3D12GraphicsCommandList, (void**)&s_d3d.cmd_list);
    if (FAILED(hr)) return -1;

    /* Close the command list (it starts in recording state) */
    s_d3d.cmd_list->lpVtbl->Close(s_d3d.cmd_list);

    /* Create fence */
    hr = s_d3d.device->lpVtbl->CreateFence(
        s_d3d.device, 0, D3D12_FENCE_FLAG_NONE,
        &IID_ID3D12Fence, (void**)&s_d3d.fence);
    if (FAILED(hr)) return -1;

    s_d3d.fence_event = CreateEvent(NULL, FALSE, FALSE, NULL);
    s_d3d.vp_parity_fence_event = CreateEvent(NULL, FALSE, FALSE, NULL);
    memset(s_d3d.fence_values, 0, sizeof(s_d3d.fence_values));
    if (!s_d3d.draws_buf[0]) s_d3d.draws_buf[0] = (D3D12DrawRecord*)calloc(MAX_DRAWS, sizeof(D3D12DrawRecord));
    if (!s_d3d.draws_buf[1]) s_d3d.draws_buf[1] = (D3D12DrawRecord*)calloc(MAX_DRAWS, sizeof(D3D12DrawRecord));
    if (!s_d3d.draws_buf[0] || !s_d3d.draws_buf[1]) {
        fprintf(stderr, "[D3D12] ERROR: failed to allocate double-buffered draw records\n");
        return -1;
    }
    s_d3d.draws = s_d3d.draws_buf[0];

    /* Hardware GPU timestamp queries (non-fatal if unsupported) */
    {
        u64 freq = 0;
        if (SUCCEEDED(s_d3d.cmd_queue->lpVtbl->GetTimestampFrequency(s_d3d.cmd_queue, &freq)) && freq > 0) {
            D3D12_QUERY_HEAP_DESC qhd = {0};
            qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            qhd.Count = FRAME_COUNT * 2;
            D3D12_HEAP_PROPERTIES rhp = {0};
            rhp.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC rrd = {0};
            rrd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rrd.Width = (u64)FRAME_COUNT * 2u * sizeof(u64);
            rrd.Height = 1;
            rrd.DepthOrArraySize = 1;
            rrd.MipLevels = 1;
            rrd.SampleDesc.Count = 1;
            rrd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateQueryHeap(
                    s_d3d.device, &qhd, &IID_ID3D12QueryHeap, (void**)&s_d3d.ts_query_heap)) &&
                SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &rhp, D3D12_HEAP_FLAG_NONE, &rrd,
                    D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                    &IID_ID3D12Resource, (void**)&s_d3d.ts_readback_buf))) {
                s_d3d.ts_freq = freq;
                fprintf(stderr, "[D3D12-GPU] timestamp queries enabled (freq=%llu Hz, %u slots)\n",
                        (unsigned long long)freq, (unsigned)FRAME_COUNT);
            } else {
                if (s_d3d.ts_query_heap) {
                    s_d3d.ts_query_heap->lpVtbl->Release(s_d3d.ts_query_heap);
                    s_d3d.ts_query_heap = NULL;
                }
                if (s_d3d.ts_readback_buf) {
                    s_d3d.ts_readback_buf->lpVtbl->Release(s_d3d.ts_readback_buf);
                    s_d3d.ts_readback_buf = NULL;
                }
                fprintf(stderr, "[D3D12-GPU] timestamp queries unavailable\n");
            }
        }
    }

    /* ---------------------------------------------------------------
     * Create root signature with 16 root constants (one mat4 MVP at b0).
     * Visible only to the vertex shader — pixel shader doesn't need it.
     * ---------------------------------------------------------------*/
    {
        /* param 0: mat4 MVP as 16 root constants at b0 (vertex shader).
         * param 1: one SRV (t0) descriptor table for the atlas texture (pixel).
         * static sampler s0: linear clamp. The plain (untextured) PSO simply
         * never references t0/s0, so it ignores them. */
        D3D12_DESCRIPTOR_RANGE srv_range = {0};
        srv_range.RangeType          = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srv_range.NumDescriptors     = 1;
        srv_range.BaseShaderRegister = 0;   /* t0 */
        srv_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

        D3D12_ROOT_PARAMETER root_params[2] = {0};
        root_params[0].ParameterType            = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        root_params[0].Constants.ShaderRegister = 0;   /* b0 */
        root_params[0].Constants.RegisterSpace  = 0;
        root_params[0].Constants.Num32BitValues = 16;  /* mat4 */
        root_params[0].ShaderVisibility         = D3D12_SHADER_VISIBILITY_VERTEX;
        root_params[1].ParameterType            = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        root_params[1].DescriptorTable.NumDescriptorRanges = 1;
        root_params[1].DescriptorTable.pDescriptorRanges   = &srv_range;
        root_params[1].ShaderVisibility         = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_STATIC_SAMPLER_DESC samp = {0};
        samp.Filter           = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ShaderRegister   = 0;   /* s0 */
        samp.MaxLOD           = D3D12_FLOAT32_MAX;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_ROOT_SIGNATURE_DESC rs_desc = {0};
        rs_desc.NumParameters     = 2;
        rs_desc.pParameters       = root_params;
        rs_desc.NumStaticSamplers = 1;
        rs_desc.pStaticSamplers   = &samp;
        rs_desc.Flags         = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                              | D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
                              | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
                              | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;

        ID3DBlob* signature_blob = NULL;
        ID3DBlob* error_blob = NULL;
        hr = D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                          &signature_blob, &error_blob);
        if (FAILED(hr)) {
            printf("[D3D12] Root signature serialization failed: %s\n",
                   error_blob ? (const char*)error_blob->lpVtbl->GetBufferPointer(error_blob) : "?");
            if (error_blob) error_blob->lpVtbl->Release(error_blob);
            return -1;
        }

        hr = s_d3d.device->lpVtbl->CreateRootSignature(
            s_d3d.device, 0,
            signature_blob->lpVtbl->GetBufferPointer(signature_blob),
            signature_blob->lpVtbl->GetBufferSize(signature_blob),
            &IID_ID3D12RootSignature, (void**)&s_d3d.root_signature);
        signature_blob->lpVtbl->Release(signature_blob);
        if (FAILED(hr)) {
            printf("[D3D12] Root signature creation failed\n");
            return -1;
        }
    }

    /* ---------------------------------------------------------------
     * Compile shaders and create PSO
     * ---------------------------------------------------------------*/
    {
        /* Basic vertex-colored shader.
         * The MVP matrix arrives via root constants as 4 vec4 columns
         * (PS3/OpenGL column-major convention). We multiply explicitly so
         * we don't depend on HLSL's matrix packing — matches PS3 semantics
         * `gl_Position = MVP * vec4(pos, 1.0)`. */
        static const char vs_hlsl[] =
            "cbuffer cb0 : register(b0) {\n"
            "    float4 mvp_col0;\n"
            "    float4 mvp_col1;\n"
            "    float4 mvp_col2;\n"
            "    float4 mvp_col3;\n"
            "};\n"
            "struct VSInput  { float3 pos : POSITION; float4 col : COLOR; };\n"
            "struct VSOutput { float4 pos : SV_POSITION; float4 col : COLOR; };\n"
            "VSOutput main(VSInput i) {\n"
            "    VSOutput o;\n"
            "    float4 p = float4(i.pos, 1.0);\n"
            "    o.pos = mvp_col0 * p.x + mvp_col1 * p.y + mvp_col2 * p.z + mvp_col3 * p.w;\n"
            "    o.col = i.col;\n"
            "    return o;\n"
            "}\n";
        static const char ps_hlsl[] =
            "struct PSInput { float4 pos : SV_POSITION; float4 col : COLOR; };\n"
            "float4 main(PSInput i) : SV_TARGET { return i.col; }\n";

        ID3DBlob* vs_blob = NULL;
        ID3DBlob* ps_blob = NULL;
        ID3DBlob* err = NULL;

        hr = D3DCompile(vs_hlsl, sizeof(vs_hlsl) - 1, "vs_basic", NULL, NULL,
                        "main", "vs_5_0", 0, 0, &vs_blob, &err);
        if (FAILED(hr)) {
            printf("[D3D12] VS compile failed: %s\n",
                   err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "unknown");
            if (err) err->lpVtbl->Release(err);
        }

        hr = D3DCompile(ps_hlsl, sizeof(ps_hlsl) - 1, "ps_basic", NULL, NULL,
                        "main", "ps_5_0", 0, 0, &ps_blob, &err);
        if (FAILED(hr)) {
            printf("[D3D12] PS compile failed: %s\n",
                   err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "unknown");
            if (err) err->lpVtbl->Release(err);
        }

        if (vs_blob && ps_blob) {
            D3D12_INPUT_ELEMENT_DESC input_layout[] = {
                {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
                 D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12,
                 D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 28,
                 D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            };

            D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc = {0};
            pso_desc.pRootSignature = s_d3d.root_signature;
            pso_desc.VS.pShaderBytecode = vs_blob->lpVtbl->GetBufferPointer(vs_blob);
            pso_desc.VS.BytecodeLength = vs_blob->lpVtbl->GetBufferSize(vs_blob);
            pso_desc.PS.pShaderBytecode = ps_blob->lpVtbl->GetBufferPointer(ps_blob);
            pso_desc.PS.BytecodeLength = ps_blob->lpVtbl->GetBufferSize(ps_blob);
            pso_desc.InputLayout.pInputElementDescs = input_layout;
            pso_desc.InputLayout.NumElements = 3;
            pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            pso_desc.RasterizerState.DepthClipEnable = TRUE;
            pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL;
            pso_desc.SampleMask = UINT_MAX;
            pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            pso_desc.NumRenderTargets = 1;
            pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
            /* Depth test enabled, write enabled, LESS func.
             * Games with depth_test_enable=0 in RSX state can still render —
             * LESS just means new-z must be less than existing — but future
             * work should mirror RSX depth state into a PSO cache. */
            pso_desc.DepthStencilState.DepthEnable    = TRUE;
            pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            pso_desc.DepthStencilState.DepthFunc      = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            pso_desc.DepthStencilState.StencilEnable  = FALSE;
            pso_desc.SampleDesc.Count = 1;

            hr = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
                s_d3d.device, &pso_desc,
                &IID_ID3D12PipelineState, (void**)&s_d3d.pipeline_state);
            if (SUCCEEDED(hr)) {
                s_d3d.pipeline_ready = 1;
                printf("[D3D12] Pipeline state created (triangle class)\n");
            } else {
                printf("[D3D12] PSO TRIANGLE creation failed (0x%08lX)\n", hr);
            }

            /* Line-class PSO — same shader, LINE topology type. */
            pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
            hr = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
                s_d3d.device, &pso_desc,
                &IID_ID3D12PipelineState, (void**)&s_d3d.pipeline_state_lines);
            if (SUCCEEDED(hr)) printf("[D3D12] Pipeline state created (line class)\n");
            else printf("[D3D12] PSO LINE creation failed (0x%08lX)\n", hr);

            /* Point-class PSO. */
            pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
            hr = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
                s_d3d.device, &pso_desc,
                &IID_ID3D12PipelineState, (void**)&s_d3d.pipeline_state_points);
            if (SUCCEEDED(hr)) printf("[D3D12] Pipeline state created (point class)\n");
            else printf("[D3D12] PSO POINT creation failed (0x%08lX)\n", hr);

            vs_blob->lpVtbl->Release(vs_blob);
            ps_blob->lpVtbl->Release(ps_blob);
        }

        /* -----------------------------------------------------------------
         * Textured triangle PSO (dbgfont / 2D atlas quads). Same MVP VS but
         * carrying UV; the PS samples the single-channel atlas as coverage
         * and modulates the vertex color, with straight alpha blending so
         * glyph edges composite over the framebuffer. Depth off (2D overlay).
         * ----------------------------------------------------------------*/
        {
            static const char vs_tex[] =
                "cbuffer cb0 : register(b0){float4 c0;float4 c1;float4 c2;float4 c3;};\n"
                "struct VSIn { float3 pos:POSITION; float4 col:COLOR; float2 uv:TEXCOORD; };\n"
                "struct VSOut{ float4 pos:SV_POSITION; float4 col:COLOR; float2 uv:TEXCOORD; };\n"
                "VSOut main(VSIn i){ VSOut o; float4 p=float4(i.pos,1.0);\n"
                "  o.pos=c0*p.x+c1*p.y+c2*p.z+c3*p.w; o.col=i.col; o.uv=i.uv; return o; }\n";
            static const char ps_tex[] =
                "Texture2D tex : register(t0);\n"
                "SamplerState smp : register(s0);\n"
                "struct PSIn{ float4 pos:SV_POSITION; float4 col:COLOR; float2 uv:TEXCOORD; };\n"
                "float4 main(PSIn i):SV_TARGET{\n"
                /* dbgfont texcoords are compressed ~10x (U) / ~8x (V) vs. the
                 * atlas; scale to recover glyph cells. Exact per-glyph offset
                 * still being calibrated. */
                "  float2 uv2 = float2(i.uv.x*10.0, i.uv.y*8.0 + 0.59);\n"
                "  float cov = tex.Sample(smp, uv2).r;\n"
                "  return float4(i.col.rgb, i.col.a * cov); }\n";

            ID3DBlob *vtb = NULL, *ptb = NULL, *e2 = NULL;
            hr = D3DCompile(vs_tex, sizeof(vs_tex) - 1, "vs_tex", NULL, NULL, "main", "vs_5_0", 0, 0, &vtb, &e2);
            if (FAILED(hr)) printf("[D3D12] VS(tex) compile failed: %s\n", e2 ? (const char*)e2->lpVtbl->GetBufferPointer(e2) : "?");
            hr = D3DCompile(ps_tex, sizeof(ps_tex) - 1, "ps_tex", NULL, NULL, "main", "ps_5_0", 0, 0, &ptb, &e2);
            if (FAILED(hr)) printf("[D3D12] PS(tex) compile failed: %s\n", e2 ? (const char*)e2->lpVtbl->GetBufferPointer(e2) : "?");

            if (vtb && ptb) {
                D3D12_INPUT_ELEMENT_DESC il[] = {
                    {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                };
                D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {0};
                pd.pRootSignature = s_d3d.root_signature;
                pd.VS.pShaderBytecode = vtb->lpVtbl->GetBufferPointer(vtb);
                pd.VS.BytecodeLength  = vtb->lpVtbl->GetBufferSize(vtb);
                pd.PS.pShaderBytecode = ptb->lpVtbl->GetBufferPointer(ptb);
                pd.PS.BytecodeLength  = ptb->lpVtbl->GetBufferSize(ptb);
                pd.InputLayout.pInputElementDescs = il;
                pd.InputLayout.NumElements = 3;
                pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                pd.BlendState.RenderTarget[0].BlendEnable    = TRUE;
                pd.BlendState.RenderTarget[0].SrcBlend       = D3D12_BLEND_SRC_ALPHA;
                pd.BlendState.RenderTarget[0].DestBlend      = D3D12_BLEND_INV_SRC_ALPHA;
                pd.BlendState.RenderTarget[0].BlendOp        = D3D12_BLEND_OP_ADD;
                pd.BlendState.RenderTarget[0].SrcBlendAlpha  = D3D12_BLEND_ONE;
                pd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
                pd.BlendState.RenderTarget[0].BlendOpAlpha   = D3D12_BLEND_OP_ADD;
                pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                pd.SampleMask = UINT_MAX;
                pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                pd.NumRenderTargets = 1;
                pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
                pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
                pd.DepthStencilState.DepthEnable = FALSE;
                pd.DepthStencilState.StencilEnable = FALSE;
                pd.SampleDesc.Count = 1;
                hr = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
                    s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.pipeline_state_tex);
                if (SUCCEEDED(hr)) printf("[D3D12] Pipeline state created (textured class)\n");
                else printf("[D3D12] PSO TEX creation failed (0x%08lX)\n", hr);
            }
            if (vtb) vtb->lpVtbl->Release(vtb);
            if (ptb) ptb->lpVtbl->Release(ptb);
        }

        /* SRV descriptor heap (shader-visible). Layout: slot 0 = legacy atlas
         * (dbgfont / textured 2D path), slots 1-4 = per-draw VP textures,
         * 5-20 = offscreen render targets (render-to-texture), rest spare.
         * All slots start as null SRVs so any 4-wide table window (the
         * root signature binds t0-t3) is valid on tier-1 hardware. */
        {
            D3D12_DESCRIPTOR_HEAP_DESC hd = {0};
            {
                D3D12_DESCRIPTOR_HEAP_DESC sh = {0};
                sh.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
                sh.NumDescriptors = 2048;
                sh.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
                if (FAILED(s_d3d.device->lpVtbl->CreateDescriptorHeap(
                        s_d3d.device, &sh, &IID_ID3D12DescriptorHeap, (void**)&s_d3d.samp_heap)))
                    printf("[D3D12] sampler heap creation failed%c", 10);
                else {
                    s_d3d.samp_inc = s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
                        s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
                    vp_sampler_defaults();
                }
            }
            hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            hd.NumDescriptors = SRV_HEAP_SIZE;
            hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            hr = s_d3d.device->lpVtbl->CreateDescriptorHeap(
                s_d3d.device, &hd, &IID_ID3D12DescriptorHeap, (void**)&s_d3d.srv_heap);
            if (FAILED(hr)) printf("[D3D12] SRV heap creation failed (0x%08lX)\n", hr);
            else {
                s_d3d.srv_inc = s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
                    s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                D3D12_SHADER_RESOURCE_VIEW_DESC nv = {0};
                nv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                nv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                nv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                nv.Texture2D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE hh;
                s_d3d.srv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &hh);
                s_srv_cpu_start = hh;
                s_srv_cache_gen = 1;
                for (int _i = 0; _i < SRV_HEAP_SIZE; _i++) {
                    s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, NULL, &nv, hh);
                    s_srv_cache[_i].res     = NULL;
                    s_srv_cache[_i].fmt     = (u32)DXGI_FORMAT_R8G8B8A8_UNORM;
                    s_srv_cache[_i].mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    s_srv_cache[_i].gen     = 1;
                    s_srv_cache[_i].cube    = 0;
                    hh.ptr += s_d3d.srv_inc;
                }
            }
        }

        /* RTV heap for offscreen render targets (CPU-visible only). */
        {
            D3D12_DESCRIPTOR_HEAP_DESC hd = {0};
            hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
            hd.NumDescriptors = MAX_OFF_RTS;
            hr = s_d3d.device->lpVtbl->CreateDescriptorHeap(
                s_d3d.device, &hd, &IID_ID3D12DescriptorHeap, (void**)&s_d3d.rt_rtv_heap);
            if (FAILED(hr)) printf("[D3D12] offscreen RTV heap creation failed (0x%08lX)\n", hr);
        }
    }

    /* Legacy fixed-function vertex buffer is allocated lazily by
     * d3d12_ensure_legacy_vb() only when a non-VP draw actually occurs,
     * saving 36 MB of Shared VRAM in VP-only titles like MLB 16. */

    /* ---------------------------------------------------------------
     * Real vertex-program path resources: root signature (CBV b0 for the
     * vp_c[] bank + SRV t0 + static sampler s0), a raw-float4 vertex buffer,
     * and the constant-bank buffer. The PSO itself is built lazily once the
     * game uploads its VP microcode (render_frame).
     * ---------------------------------------------------------------*/
    {
        /* 4-descriptor SRV table (t0-t3) so decompiled fragment programs can
         * sample up to 4 texture units; the hardcoded atlas/colour PSs use only
         * t0 and are unaffected. Matching 4 static samplers s0-s3. */
        D3D12_DESCRIPTOR_RANGE srv_range = {0};
        srv_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srv_range.NumDescriptors = 16;
        srv_range.BaseShaderRegister = 0;
        srv_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

        D3D12_ROOT_PARAMETER rp[21] = {0};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;   /* b0 = vp_c bank */
        rp[0].Descriptor.ShaderRegister = 0;
        rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[1].DescriptorTable.NumDescriptorRanges = 1;
        rp[1].DescriptorTable.pDescriptorRanges = &srv_range;
        rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;   /* b1 = FP texscale */
        rp[2].Descriptor.ShaderRegister = 1;
        rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        /* s0-s15: one sampler table per unit, filled per draw from the guest's
         * TEXTURE_ADDRESS/FILTER/CONTROL0 (vp_sampler). */
        D3D12_DESCRIPTOR_RANGE samp_range[16] = {0};
        for (int _s = 0; _s < 16; _s++) {
            samp_range[_s].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
            samp_range[_s].NumDescriptors = 1;
            samp_range[_s].BaseShaderRegister = (UINT)_s;
            rp[3 + _s].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            rp[3 + _s].DescriptorTable.NumDescriptorRanges = 1;
            rp[3 + _s].DescriptorTable.pDescriptorRanges = &samp_range[_s];
            rp[3 + _s].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        rp[19].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;  /* t20 = gf_raw BE vertex stream */
        rp[19].Descriptor.ShaderRegister = 20;
        rp[19].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        rp[20].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;  /* b2 = per-draw GPUVtxDesc */
        rp[20].Descriptor.ShaderRegister = 2;
        rp[20].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;

        D3D12_ROOT_SIGNATURE_DESC rd = {0};
        rd.NumParameters = 21; rd.pParameters = rp;
        rd.NumStaticSamplers = 0; rd.pStaticSamplers = NULL;
        rd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

        ID3DBlob* sig = NULL; ID3DBlob* err = NULL;
        hr = D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
        if (SUCCEEDED(hr)) {
            s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0,
                sig->lpVtbl->GetBufferPointer(sig), sig->lpVtbl->GetBufferSize(sig),
                &IID_ID3D12RootSignature, (void**)&s_d3d.vp_root_sig);
            sig->lpVtbl->Release(sig);
        } else if (err) { printf("[D3D12] VP root sig: %s\n", (const char*)err->lpVtbl->GetBufferPointer(err)); err->lpVtbl->Release(err); }

        /* raw float4 vertex buffer + constant bank (both UPLOAD, persistently mapped) */
        D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd = {0};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Height = 1;
        bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_RANGE nr = {0,0};

        {
            const int want_gf = (!getenv("VP_NO_GPU_FETCH") && !getenv("VP_BYPASS")) ? 1 : 0;
            u32 vcap = want_gf ? VP_VB_MAX_VERTS_GF : (u32)MAX_VERTICES;
            const char* ve = getenv("VP_MAX_VERTS");
            if (ve && ve[0]) {
                long parsed = strtol(ve, NULL, 10);
                if (parsed >= 65536L && parsed <= (long)MAX_VERTICES)
                    vcap = (u32)parsed;
            }
            s_d3d.vp_vb_max_verts = vcap;
        }
        bd.Width = (u64)s_d3d.vp_vb_max_verts * 256u * 2ull;  /* generic VP vertex: 16 float4 slots,
                                          * DOUBLE-buffered by frame parity so a
                                          * new frame's upload never overwrites
                                          * vertices the in-flight GPU frame is
                                          * still reading (was: torn/missing
                                          * triangles mixing stale+new verts) */
        /* Failure here leaves vp_vb_mapped NULL and every VP draw silently
         * declines to upload -- the scene just does not render, with no error
         * anywhere. Report the size too: this buffer is
         * vp_vb_max_verts * 256 * 2 bytes and grows fast. */
        fprintf(stderr, "[VPVB] per-frame vertex buffer: %llu MB (%u verts, x2 parity)%c",
                (unsigned long long)(bd.Width >> 20), (unsigned)s_d3d.vp_vb_max_verts, 10);
        if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.vp_vb)))
            s_d3d.vp_vb->lpVtbl->Map(s_d3d.vp_vb, 0, &nr, &s_d3d.vp_vb_mapped);
        else
            fprintf(stderr, "[VPVB] ALLOCATION FAILED -- no VP geometry will render%c", 10);

        /* DEFAULT-heap VRAM mirrors for vp_vb and vp_ib: staging only the used
         * bytes once per frame via CopyBufferRegion keeps the GPU vertex/index
         * fetch units on GDDR6 VRAM instead of stalling over PCIe. */
        if (!getenv("VP_NO_VRAM_STAGE")) {
            D3D12_HEAP_PROPERTIES hp_def = {0};
            hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC gd = bd;
            gd.Width = (u64)s_d3d.vp_vb_max_verts * 256u;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp_def,
                    D3D12_HEAP_FLAG_NONE, &gd, D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                    &IID_ID3D12Resource, (void**)&s_d3d.vp_vb_gpu)))
                s_d3d.vp_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            gd.Width = (u64)VP_MAX_INDICES * 4;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp_def,
                    D3D12_HEAP_FLAG_NONE, &gd, D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                    &IID_ID3D12Resource, (void**)&s_d3d.vp_ib_gpu)))
                s_d3d.vp_ib_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
        }
        if (!getenv("VP_NO_VRAM_STAGE") && !getenv("VP_NO_STATIC_CACHE")) {
            D3D12_HEAP_PROPERTIES hp_def = {0};
            hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC gd = bd;
            gd.Width = (u64)VP_STATIC_MAX_VERTS * 256ull;
            HRESULT hr_sv = s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp_def, D3D12_HEAP_FLAG_NONE, &gd,
                D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.static_vb_gpu);
            gd.Width = (u64)VP_STATIC_MAX_INDICES * 4ull;
            HRESULT hr_si = s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp_def, D3D12_HEAP_FLAG_NONE, &gd,
                D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.static_ib_gpu);
            if (SUCCEEDED(hr_sv) && SUCCEEDED(hr_si)) {
                s_d3d.static_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
                s_d3d.static_ib_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            } else {
                if (s_d3d.static_vb_gpu) { s_d3d.static_vb_gpu->lpVtbl->Release(s_d3d.static_vb_gpu); s_d3d.static_vb_gpu = NULL; }
                if (s_d3d.static_ib_gpu) { s_d3d.static_ib_gpu->lpVtbl->Release(s_d3d.static_ib_gpu); s_d3d.static_ib_gpu = NULL; }
            }
        }
        if (!getenv("VP_NO_GPU_FETCH") && !getenv("VP_BYPASS")) {
            void* gp = NULL;
            D3D12_RESOURCE_DESC gfd = bd;
            gfd.Width = (u64)GF_RAW_MAX_BYTES * 2ull;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                    D3D12_HEAP_FLAG_NONE, &gfd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                    &IID_ID3D12Resource, (void**)&s_d3d.gf_raw_vb)) &&
                SUCCEEDED(s_d3d.gf_raw_vb->lpVtbl->Map(s_d3d.gf_raw_vb, 0, &nr, &gp)) && gp) {
                s_d3d.gf_raw_vb_mapped = (u8*)gp;
            }
            gp = NULL;
            gfd.Width = (u64)GF_DESC_STRIDE * MAX_DRAWS * 2ull;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                    D3D12_HEAP_FLAG_NONE, &gfd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                    &IID_ID3D12Resource, (void**)&s_d3d.gf_desc_cb)) &&
                SUCCEEDED(s_d3d.gf_desc_cb->lpVtbl->Map(s_d3d.gf_desc_cb, 0, &nr, &gp)) && gp) {
                s_d3d.gf_desc_cb_mapped = (u8*)gp;
            }
            if (!getenv("VP_NO_VRAM_STAGE") && s_d3d.gf_raw_vb_mapped) {
                D3D12_HEAP_PROPERTIES hp_def = {0};
                hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
                gfd.Width = (u64)GF_RAW_MAX_BYTES + (d3d12_gpu_edge_enabled() ? (u64)EDGE_GPU_VB_MAX_BYTES : 0ull);
                gfd.Flags = d3d12_gpu_edge_enabled() ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
                if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp_def,
                        D3D12_HEAP_FLAG_NONE, &gfd, D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                        &IID_ID3D12Resource, (void**)&s_d3d.gf_raw_vb_gpu)))
                    s_d3d.gf_raw_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
                gfd.Flags = D3D12_RESOURCE_FLAG_NONE;
            }
            s_d3d.gf_enabled = (s_d3d.gf_raw_vb_mapped && s_d3d.gf_desc_cb_mapped) ? 1 : 0;
            fprintf(stderr, "[GFVB] gpu-fetch raw=%uMB desc=%lluMB vram=%d enabled=%d%c",
                    GF_RAW_MAX_BYTES >> 20, ((u64)GF_DESC_STRIDE * MAX_DRAWS * 2ull) >> 20,
                    s_d3d.gf_raw_vb_gpu ? 1 : 0, s_d3d.gf_enabled, 10);
        }

        bd.Width = (u64)VP_MAX_INDICES * 4 * 2;   /* u32 indices, x2 parity */
        if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.vp_ib)))
            s_d3d.vp_ib->lpVtbl->Map(s_d3d.vp_ib, 0, &nr, &s_d3d.vp_ib_mapped);
        else
            fprintf(stderr, "[VPIB] allocation failed -- indexed draws are expanded to lists%c", 10);

        bd.Width = (u64)VP_CB_STRIDE * MAX_DRAWS * 2;   /* per-draw constant slots, x2 parity */
        /* A failure here is silent and catastrophic: vp_record_cb returns early,
         * every draw loses its constants, and the whole scene transforms by
         * zeros -- indistinguishable from a broken vertex program. Say so. */
        fprintf(stderr, "[VPCB] per-draw constant buffer: %llu MB (%d draws)%c",
                (unsigned long long)(bd.Width >> 20), MAX_DRAWS, 10);
        if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.vp_cb)))
            s_d3d.vp_cb->lpVtbl->Map(s_d3d.vp_cb, 0, &nr, &s_d3d.vp_cb_mapped);

        bd.Width = (u64)VP_FPCB_STRIDE * MAX_DRAWS * 2;  /* per-draw FP slots (b1), x2 parity */
        if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(s_d3d.device, &hp,
                D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.vp_fpcb)))
            s_d3d.vp_fpcb->lpVtbl->Map(s_d3d.vp_fpcb, 0, &nr, &s_d3d.vp_fpcb_mapped);

        printf("[D3D12] VP path resources: rootsig=%p vb=%p cb=%p\n",
               (void*)s_d3d.vp_root_sig, (void*)s_d3d.vp_vb, (void*)s_d3d.vp_cb);
    }

    printf("[D3D12] Initialization complete (%ux%u, %u buffers, pipeline=%s)\n",
           width, height, FRAME_COUNT,
           s_d3d.pipeline_ready ? "ready" : "NOT ready");
    return 0;
}

/* ---------------------------------------------------------------------------
 * Frame sync helpers
 * -----------------------------------------------------------------------*/

typedef struct { const char* what; u64 want; HANDLE ev; } D3DFenceWaitCtx;
static int d3d_fw_wait_2s(void* c) {
    D3DFenceWaitCtx* w = (D3DFenceWaitCtx*)c;
    return WaitForSingleObject(w->ev ? w->ev : s_d3d.fence_event, 2000) != WAIT_TIMEOUT;
}
static int d3d_fw_removed(void* c) {
    (void)c;
    return s_d3d.device->lpVtbl->GetDeviceRemovedReason(s_d3d.device) != 0 /* != S_OK */;
}
static void d3d_fw_timeout(void* c, unsigned timeouts, int removed) {
    D3DFenceWaitCtx* w = (D3DFenceWaitCtx*)c;
    printf("[D3D12] %s STUCK %us: want %llu got %llu removed=0x%08lX%s\n", w->what, 2 * timeouts,
           (unsigned long long)w->want,
           (unsigned long long)s_d3d.fence->lpVtbl->GetCompletedValue(s_d3d.fence),
           (long)s_d3d.device->lpVtbl->GetDeviceRemovedReason(s_d3d.device),
           removed ? " (device removed, giving up)" : "");
    fflush(stdout);
}
/* The fence event is already armed for `want`. Returns 1 when reached, 0 for a removed device. */
static int fence_wait_alive_ev(const char* what, u64 want, HANDLE ev)
{
    D3DFenceWaitCtx w = { what, want, ev };
    RsxGpuWaitOps ops = { d3d_fw_wait_2s, d3d_fw_removed, d3d_fw_timeout };
    return rsx_gpu_wait_alive(&ops, &w);
}
static int fence_wait_alive(const char* what, u64 want)
{
    return fence_wait_alive_ev(what, want, s_d3d.fence_event);
}

static void d3d12_defer_release(ID3D12Resource* res)
{
    if (!res) return;
    s_srv_cache_gen++;
    if (s_srv_cache_gen == 0) {
        memset(s_srv_cache, 0, sizeof(s_srv_cache));
        s_srv_cache_gen = 1;
    }
    const u32 slot = s_d3d.frame_index % FRAME_COUNT;
    if (s_d3d.defer_rel_count[slot] < DEFER_REL_CAP) {
        s_d3d.defer_rel[slot][s_d3d.defer_rel_count[slot]++] = res;
    } else {
        res->lpVtbl->Release(res);
    }
}

static void d3d12_defer_release_pso(ID3D12PipelineState* pso)
{
    if (!pso) return;
    const u32 slot = s_d3d.frame_index % FRAME_COUNT;
    if (s_d3d.defer_rel_pso_count[slot] < DEFER_REL_PSO_CAP) {
        s_d3d.defer_rel_pso[slot][s_d3d.defer_rel_pso_count[slot]++] = pso;
    } else {
        pso->lpVtbl->Release(pso);
    }
}

static void d3d12_flush_deferred_releases_slot(u32 slot)
{
    slot %= FRAME_COUNT;
    for (u32 i = 0; i < s_d3d.defer_rel_count[slot]; i++) {
        if (s_d3d.defer_rel[slot][i]) {
            s_d3d.defer_rel[slot][i]->lpVtbl->Release(s_d3d.defer_rel[slot][i]);
            s_d3d.defer_rel[slot][i] = NULL;
        }
    }
    s_d3d.defer_rel_count[slot] = 0;
    for (u32 i = 0; i < s_d3d.defer_rel_pso_count[slot]; i++) {
        if (s_d3d.defer_rel_pso[slot][i]) {
            s_d3d.defer_rel_pso[slot][i]->lpVtbl->Release(s_d3d.defer_rel_pso[slot][i]);
            s_d3d.defer_rel_pso[slot][i] = NULL;
        }
    }
    s_d3d.defer_rel_pso_count[slot] = 0;
}

static void d3d12_flush_deferred_releases(void)
{
    for (u32 s = 0; s < FRAME_COUNT; s++)
        d3d12_flush_deferred_releases_slot(s);
}

static void wait_for_fence_val_ev(const char* what, u64 val, HANDLE ev)
{
    if (!val || !s_d3d.fence) return;
    if (s_d3d.fence->lpVtbl->GetCompletedValue(s_d3d.fence) < val) {
        const double pw0 = perf_on() ? perf_now() : 0.0;
        const uint64_t fw0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        HANDLE h = ev ? ev : s_d3d.fence_event;
        s_d3d.fence->lpVtbl->SetEventOnCompletion(s_d3d.fence, val, h);
        fence_wait_alive_ev(what, val, h);
        if (pw0 > 0.0) s_perf_gpu_wait_s += perf_now() - pw0;
        if (fw0) {
            const uint64_t fw1 = ps3_ft_now();
            if (fw1 - fw0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_GPU_WAIT, 0, 2u, 0u, fw0, fw1);
        }
    }
}

static void wait_for_fence_val(const char* what, u64 val)
{
    wait_for_fence_val_ev(what, val, s_d3d.fence_event);
}

static void wait_for_gpu(void)
{
    u32 fi = s_d3d.frame_index;
    s_d3d.fence_values[fi]++;
    s_d3d.cmd_queue->lpVtbl->Signal(s_d3d.cmd_queue, s_d3d.fence, s_d3d.fence_values[fi]);

    if (s_d3d.fence->lpVtbl->GetCompletedValue(s_d3d.fence) < s_d3d.fence_values[fi]) {
        s_d3d.fence->lpVtbl->SetEventOnCompletion(
            s_d3d.fence, s_d3d.fence_values[fi], s_d3d.fence_event);
        /* Wait for as long as the device is alive. Callers reset the command allocator, rewrite the upload rings and
         * release evicted objects once this returns, so giving up on a GPU that is only slow (loaded, shared, a first
         * use cache flush) corrupts the command stream under a batch that is still running. The one wait that must be
         * given up on is a removed device (TDR): its fence never signals, and an INFINITE wait froze the whole
         * emulation (observed on LBP as a boot that died when the 2048x2048 offscreen RT was created, every guest
         * thread parked, because this runs on the vblank ticker that also drives the guest's vblank handlers, the
         * FIFO drain and the fence publication). A removed device is logged and carried on headless; every 2 s on a
         * live device a STUCK line says what is being waited for. */
        fence_wait_alive("wait_for_gpu", s_d3d.fence_values[fi]);
    }
}

static void move_to_next_frame(void)
{
    u64 current_fence = s_d3d.fence_values[s_d3d.frame_index];
    s_d3d.cmd_queue->lpVtbl->Signal(s_d3d.cmd_queue, s_d3d.fence, current_fence);

    s_d3d.frame_index = s_d3d.swap_chain->lpVtbl->GetCurrentBackBufferIndex(s_d3d.swap_chain);

    if (s_d3d.fence->lpVtbl->GetCompletedValue(s_d3d.fence) < s_d3d.fence_values[s_d3d.frame_index]) {
        const double pw0 = perf_on() ? perf_now() : 0.0;
        const uint64_t fw0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        s_d3d.fence->lpVtbl->SetEventOnCompletion(
            s_d3d.fence, s_d3d.fence_values[s_d3d.frame_index], s_d3d.fence_event);
        /* This frame's allocator and rings are reset next: wait while the device is alive (see wait_for_gpu). */
        fence_wait_alive("move_to_next_frame", s_d3d.fence_values[s_d3d.frame_index]);
        if (pw0 > 0.0) s_perf_gpu_wait_s += perf_now() - pw0;
        if (fw0) {
            const uint64_t fw1 = ps3_ft_now();
            if (fw1 - fw0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_GPU_WAIT, 0, 2u, 0u, fw0, fw1);
        }
    }

    s_d3d.fence_values[s_d3d.frame_index] = current_fence + 1;
}

/* ---------------------------------------------------------------------------
 * Render a frame (clear + present)
 * -----------------------------------------------------------------------*/

/* Write the mapped readback buffer (R8G8B8A8, row pitch = readback_pitch) out
 * as a 24-bit bottom-up BMP. Debug-only. */
/* Name prefix for the next readback dump: lets the same writer emit the
 * backbuffer and the screen-copy texture under different filenames. */
static const char* s_dump_name = NULL;

static void dump_backbuffer_bmp(void)
{
    if (!s_d3d.readback_buf) return;
    void* mapped = NULL;
    D3D12_RANGE rr = {0, (SIZE_T)s_d3d.readback_pitch * s_d3d.height};
    if (FAILED(s_d3d.readback_buf->lpVtbl->Map(s_d3d.readback_buf, 0, &rr, &mapped)) || !mapped)
        return;

    static int idx = 0;
    char path[512];
    const char* dir = getenv("CELLMARK_DUMP_DIR");   /* default: current dir */
    snprintf(path, sizeof(path), "%s%s%s_%03d.bmp",
             dir ? dir : "", dir ? "/" : "", s_dump_name ? s_dump_name : "frame", idx++);
    FILE* f = fopen(path, "wb");
    if (f) {
        u32 w = s_d3d.width, h = s_d3d.height;
        u32 padded = (w * 3 + 3) & ~3u;
        u32 imgsz  = padded * h;
        u32 filesz = 54 + imgsz;
        unsigned char hdr[54] = {0};
        hdr[0] = 'B'; hdr[1] = 'M';
        hdr[2]=filesz&0xFF; hdr[3]=(filesz>>8)&0xFF; hdr[4]=(filesz>>16)&0xFF; hdr[5]=(filesz>>24)&0xFF;
        hdr[10]=54; hdr[14]=40;
        hdr[18]=w&0xFF; hdr[19]=(w>>8)&0xFF; hdr[20]=(w>>16)&0xFF; hdr[21]=(w>>24)&0xFF;
        hdr[22]=h&0xFF; hdr[23]=(h>>8)&0xFF; hdr[24]=(h>>16)&0xFF; hdr[25]=(h>>24)&0xFF;
        hdr[26]=1; hdr[28]=24;
        hdr[34]=imgsz&0xFF; hdr[35]=(imgsz>>8)&0xFF; hdr[36]=(imgsz>>16)&0xFF; hdr[37]=(imgsz>>24)&0xFF;
        fwrite(hdr, 1, 54, f);
        unsigned char* row = (unsigned char*)malloc(padded);
        if (row) {
            memset(row, 0, padded);
            for (int y = (int)h - 1; y >= 0; y--) {   /* BMP is bottom-up */
                unsigned char* src = (unsigned char*)mapped + (u32)y * s_d3d.readback_pitch;
                for (u32 x = 0; x < w; x++) {
                    row[x*3+0] = src[x*4+2]; /* B */
                    row[x*3+1] = src[x*4+1]; /* G */
                    row[x*3+2] = src[x*4+0]; /* R */
                }
                fwrite(row, 1, padded, f);
            }
            free(row);
        }
        fclose(f);
        printf("[D3D12] dumped %s (%ux%u)\n", path, s_d3d.width, s_d3d.height);
    }
    D3D12_RANGE wr = {0, 0};
    s_d3d.readback_buf->lpVtbl->Unmap(s_d3d.readback_buf, 0, &wr);
}

/* ---------------------------------------------------------------------------
 * RSX frame capture ("rsxcap") -- a purpose-built GPU debugger. RSX_CAP=start
 * [:count[:stride]] snapshots whole frames to <RSX_CAP_DIR>/frame_NN/: a text
 * manifest of every op (in submission order, with full surface/shader/texture
 * state) plus a BMP of the backbuffer and every offscreen colour RT used that
 * frame. One frame, captured atomically -- no cross-frame guessing.
 * -----------------------------------------------------------------------*/

/* Shared 24-bit BMP writer for readbacks. R8G8B8A8_UNORM straight; the half/
 * float RT formats are |v|-tonemapped so signed/HDR data is visible. */
static void cap_write_bmp(const char* path, const void* mapped, u32 w, u32 h,
                          u32 pitch, u32 dxgi)
{
    FILE* f = fopen(path, "wb");
    if (!f) return;
    u32 rowb = (w * 3 + 3) & ~3u, datasz = rowb * h;
    u8 hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    *(u32*)(hdr+2) = 54 + datasz; *(u32*)(hdr+10) = 54; *(u32*)(hdr+14) = 40;
    *(int*)(hdr+18) = (int)w; *(int*)(hdr+22) = (int)h;
    *(u16*)(hdr+26) = 1; *(u16*)(hdr+28) = 24; *(u32*)(hdr+34) = datasz;
    fwrite(hdr, 1, 54, f);
    u8* line = (u8*)malloc(rowb);
    if (line) for (int y = (int)h - 1; y >= 0; y--) {   /* BMP is bottom-up */
        const u8* srow = (const u8*)mapped + (u64)y * pitch;
        memset(line, 0, rowb);
        for (u32 x = 0; x < w; x++) {
            float rv, gv, bv;
            if (dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                const u16* hp = (const u16*)(srow + (u64)x * 8);
                float v[3];
                for (int c = 0; c < 3; c++) {
                    u16 hv = hp[c]; u32 s = (hv>>15)&1, e = (hv>>10)&0x1F, m = hv&0x3FF; float fv;
                    if (e == 0) fv = (float)m / 16777216.0f;
                    else { u32 fb = (s<<31)|((e-15+127)<<23)|(m<<13); memcpy(&fv,&fb,4); }
                    v[c] = fv;
                }
                rv = v[0]; gv = v[1]; bv = v[2];
            } else if (dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) {
                const float* fp = (const float*)(srow + (u64)x * 16);
                rv = fp[0]; gv = fp[1]; bv = fp[2];
            } else if (dxgi == DXGI_FORMAT_R32_FLOAT) {
                float fv = *(const float*)(srow + (u64)x * 4);
                rv = gv = bv = fv;
            } else if (dxgi == DXGI_FORMAT_R24_UNORM_X8_TYPELESS) {
                u32 dv = (*(const u32*)(srow + (u64)x * 4)) & 0xFFFFFFu;
                rv = gv = bv = (float)dv / 16777215.0f;
            } else {
                const u8* p = srow + (u64)x * 4;
                rv = p[0]/255.0f; gv = p[1]/255.0f; bv = p[2]/255.0f;
            }
            float ar = rv<0?-rv:rv, ag = gv<0?-gv:gv, ab = bv<0?-bv:bv;
            if (ar>1) ar=1; if (ag>1) ag=1; if (ab>1) ab=1;
            line[x*3+0] = (u8)(ab*255.0f);
            line[x*3+1] = (u8)(ag*255.0f);
            line[x*3+2] = (u8)(ar*255.0f);
        }
        fwrite(line, 1, rowb, f);
    }
    free(line);
    fclose(f);
}

/* Copy one GPU resource into a fresh readback buffer and write it as a BMP.
 * Self-contained: waits, resets the frame command list, copies, executes,
 * waits, maps. `prior` is the resource's current tracked state (restored after
 * the copy so the caller's state tracking stays valid). */
static void cap_readback_write(ID3D12Resource* res, u32 w, u32 h, u32 dxgi,
                               D3D12_RESOURCE_STATES prior, u32 fi, const char* path)
{
    if (!res || !w || !h) return;
    u32 bpp = (dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8 :
              (dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16 : 4;
    u32 pitch = (w * bpp + 255) & ~255u;
    UINT64 buf_size = (UINT64)pitch * h;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {0};
    int use_fp = (dxgi == DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
    if (use_fp) {
        D3D12_RESOURCE_DESC res_desc = {0};
        res->lpVtbl->GetDesc(res, &res_desc);
        UINT64 total_bytes = 0;
        s_d3d.device->lpVtbl->GetCopyableFootprints(
            s_d3d.device, &res_desc, 0, 1, 0, &fp, NULL, NULL, &total_bytes);
        if (total_bytes == 0 || fp.Footprint.RowPitch == 0) return;
        pitch = fp.Footprint.RowPitch;
        buf_size = total_bytes;
    }

    ID3D12Resource* rb = NULL;
    D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {0};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = buf_size; rd.Height = 1; rd.DepthOrArraySize = 1;
    rd.MipLevels = 1; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL,
            &IID_ID3D12Resource, (void**)&rb)) || !rb)
        return;

    wait_for_gpu();
    s_d3d.cmd_allocators[fi]->lpVtbl->Reset(s_d3d.cmd_allocators[fi]);
    s_d3d.cmd_list->lpVtbl->Reset(s_d3d.cmd_list, s_d3d.cmd_allocators[fi], NULL);

    D3D12_RESOURCE_BARRIER b = {0};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    if (prior != D3D12_RESOURCE_STATE_COPY_SOURCE) {
        b.Transition.StateBefore = prior;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    }

    D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
    dst.pResource = rb; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    if (use_fp) {
        dst.PlacedFootprint = fp;
    } else {
        dst.PlacedFootprint.Footprint.Format = (DXGI_FORMAT)dxgi;
        dst.PlacedFootprint.Footprint.Width = w; dst.PlacedFootprint.Footprint.Height = h;
        dst.PlacedFootprint.Footprint.Depth = 1; dst.PlacedFootprint.Footprint.RowPitch = pitch;
    }
    src.pResource = res; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
        /* TEXUP_DBG=1: texture uploads per second. A cache that misses every
         * draw re-uploads megabytes per frame, which is the kind of GPU work
         * that trips a 2-second TDR while looking like nothing in a draw count. */
        { static int td = -1; if (td < 0) td = getenv("TEXUP_DBG") ? 1 : 0;
          if (td) { static long long n = 0, bytes = 0; static clock_t t0 = 0;
              n++; bytes += (long long)pitch * h;
              const clock_t now = clock();
              if (!t0) t0 = now;
              if (now - t0 >= CLOCKS_PER_SEC) {
                  fprintf(stderr, "[TEXUP] %lld uploads/s, %.1f MB/s\n",
                          n, bytes / 1048576.0);
                  n = 0; bytes = 0; t0 = now; } } }

    if (prior != D3D12_RESOURCE_STATE_COPY_SOURCE) {
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter  = prior;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    }

    s_d3d.cmd_list->lpVtbl->Close(s_d3d.cmd_list);
    ID3D12CommandList* cl[] = { (ID3D12CommandList*)s_d3d.cmd_list };
    s_d3d.cmd_queue->lpVtbl->ExecuteCommandLists(s_d3d.cmd_queue, 1, cl);
    wait_for_gpu();

    void* mp = NULL; D3D12_RANGE rr = {0, (SIZE_T)buf_size};
    if (SUCCEEDED(rb->lpVtbl->Map(rb, 0, &rr, &mp)) && mp) {
        cap_write_bmp(path, (const u8*)mp + (use_fp ? fp.Offset : 0), w, h, pitch, dxgi);
        D3D12_RANGE wr = {0, 0};
        rb->lpVtbl->Unmap(rb, 0, &wr);
    }
    rb->lpVtbl->Release(rb);
}

static void rsx_capture_frame(u32 fi, u32 ndraws, u32 capidx)
{
    char dir[300]; const char* base = getenv("RSX_CAP_DIR");
    if (!base || !*base) base = "rsxcap";
    CreateDirectoryA(base, NULL);
    snprintf(dir, sizeof dir, "%s/frame_%02u", base, capidx);
    CreateDirectoryA(dir, NULL);
    char path[512];

    /* Manifest: every op in submission order with full state. */
    snprintf(path, sizeof path, "%s/manifest.txt", dir);
    FILE* mf = fopen(path, "w");
    if (mf) {
        fprintf(mf, "frame_count=%llu draws=%u backbuffer=%ux%u\n",
                (unsigned long long)s_d3d.frame_count, ndraws, s_d3d.width, s_d3d.height);
        for (int i = 0; i < MAX_OFF_RTS; i++)
            if (s_d3d.off_rt[i].res && s_d3d.off_rt[i].used)
                fprintf(mf, "offrt[%d] off=0x%08X %ux%u (host %ux%u) dxgi=%u\n", i, s_d3d.off_rt[i].off,
                        s_d3d.off_rt[i].w, s_d3d.off_rt[i].h, s_d3d.off_rt[i].rw, s_d3d.off_rt[i].rh, s_d3d.off_rt[i].dxgi);
        for (int i = 0; i < MAX_OFF_DS; i++)
            if (s_d3d.off_ds[i].res)
                fprintf(mf, "offds[%d] off=0x%08X %ux%u (host %ux%u) cleared=%d gen=%u last_frame=%llu\n",
                        i, s_d3d.off_ds[i].off, s_d3d.off_ds[i].w, s_d3d.off_ds[i].h,
                        s_d3d.off_ds[i].rw, s_d3d.off_ds[i].rh,
                        s_d3d.off_ds[i].cleared, s_d3d.off_ds[i].gen,
                        (unsigned long long)s_d3d.off_ds[i].last_frame);
        fprintf(mf, "--- ops ---\n");
        for (u32 d = 0; d < ndraws && d < MAX_DRAWS; d++) {
            const D3D12DrawRecord* r = &s_d3d.draws[d];
            if (r->is_clear)
                fprintf(mf, "op%03u CLEAR rt=0x%08X mrt=0x%X/0x%X/0x%X ds=0x%08X nc=%d mask=0x%X cz=%.6g cc=(%.3f,%.3f,%.3f,%.3f)\n",
                        d, r->rt_off, r->rt_mrt[0], r->rt_mrt[1], r->rt_mrt[2],
                        r->zeta_off, r->no_color, r->clear_mask, r->clear_z,
                        r->cc[0], r->cc[1], r->cc[2], r->cc[3]);
            else {
                fprintf(mf, "op%03u DRAW  rt=0x%08X mrt=0x%X/0x%X/0x%X ds=0x%08X nc=%d pso=%s cull=0x%X zs=0x%llX db=%d sb=%.4g rtfmt=0x%X vp=%u,%u,%ux%u sc=%u,%u,%ux%u vps=(%.1f,%.1f,%.3f) vpo=(%.1f,%.1f,%.3f) fp=0x%08X vs=%d "
                            "n=%u cmask=%X blend=%d bk=0x%X t0=0x%08X t1=0x%08X t2=0x%08X t3=0x%08X\n",
                        d, r->rt_off, r->rt_mrt[0], r->rt_mrt[1], r->rt_mrt[2], r->zeta_off,
                        r->no_color, r->pso == PSO_ASYNC_PENDING ? "pend" : (r->pso ? "fp" : "FB"), r->cull, (unsigned long long)r->zs_key,
                        r->depth_bias, r->slope_bias, r->rt_fmt,
                        r->vp_x, r->vp_y, r->vp_w, r->vp_h,
                        r->sc_x, r->sc_y, r->sc_w, r->sc_h,
                        r->vp_scale[0], r->vp_scale[1], r->vp_scale[2],
                        r->vp_off[0], r->vp_off[1], r->vp_off[2],
                        r->fp_addr, r->vs_idx, r->vertex_count, r->cmask, r->blend, r->blend_key,
                        r->tex[0].raw, r->tex[1].raw, r->tex[2].raw, r->tex[3].raw);
                for (int u = 0; u < 16; u++)
                    if (r->tex[u].set) {
                        u8 gm = rsx_texture_gamma_mask(r->tex[u].fmt, r->tex[u].ctrl1, r->tex[u].filter, r->tex[u].addr);
                        u8 em = rsx_texture_expand_mask(r->tex[u].fmt, r->tex[u].ctrl1, r->tex[u].filter, r->tex[u].addr);
                        fprintf(mf, "      t%d off=0x%08X raw=0x%08X fmt=0x%02X (%s%s%s) %ux%u remap=0x%04X addr=0x%08X filt=0x%08X ctrl0=0x%08X rt=%d ds=%d gm=0x%X em=0x%X\n", u,
                                r->tex[u].off, r->tex[u].raw, r->tex[u].fmt,
                                (r->tex[u].fmt & 0x20) ? "LN" : "SZ",
                                (r->tex[u].fmt & 0x40) ? ",NR" : "",
                                r->tex[u].cube ? ",CUBE" : "",
                                r->tex[u].w, r->tex[u].h, r->tex[u].ctrl1 & 0xFFFF,
                                r->tex[u].addr, r->tex[u].filter, r->tex[u].ctrl0,
                                r->tex_rt[u], r->tex_ds[u], gm, em);
                    }
            }
        }
        /* Per-draw VP constant banks for the first few offscreen-RT geometry
         * draws: c[0..3] is the projection row-major for most CG VPs; also scan
         * for the largest non-zero slot so a mis-placed MVP is obvious. Records
         * live at slot==draw-index; parity is post-^1 here (capture is after the
         * frame's vp_parity flip), so read the other half. */
        if (s_d3d.vp_cb_mapped) {
            u32 par = (u32)(s_d3d.vp_parity ^ 1);
            fprintf(mf, "--- vp constants (first offscreen geometry draws) ---\n");
            int shown = 0;
            for (u32 d = 0; d < ndraws && d < MAX_DRAWS && shown < 4; d++) {
                const D3D12DrawRecord* r = &s_d3d.draws[d];
                if (r->is_clear || !r->rt_off) continue;
                const float* c = (const float*)((const char*)s_d3d.vp_cb_mapped
                    + ((u64)par * MAX_DRAWS + d) * VP_CB_STRIDE);
                int last_nz = -1; float maxabs = 0.0f;
                for (int i = 0; i < RSX_MAX_VERTEX_CONSTANTS * 4; i++) {
                    float a = c[i] < 0 ? -c[i] : c[i];
                    if (a > 1e-9f) last_nz = i;
                    if (a > maxabs) maxabs = a;
                }
                fprintf(mf, "op%03u vs=%d lastNZslot=%d maxabs=%.3f\n",
                        d, r->vs_idx, last_nz / 4, maxabs);
                if (shown == 0) {   /* full non-zero slot dump for the 1st draw */
                    for (int s = 0; s <= last_nz / 4; s++) {
                        const float* v = c + s * 4;
                        if ((v[0]||v[1]||v[2]||v[3]))
                            fprintf(mf, "   c[%3d] = %9.4f %9.4f %9.4f %9.4f\n",
                                    s, v[0], v[1], v[2], v[3]);
                    }
                }
                shown++;
            }
        }
        fclose(mf);
    }

    /* Dump decompiled HLSL of up to 64 unique FPs in this captured frame. */
    {
        extern uint8_t* vm_base;
        extern u32 cellGcmResolveLocated(int, u32);
        u32 seen_fp[64]; int nseen = 0;
        static char cap_hlsl[RSX_FP_HLSL_BUFFER_SIZE];
        for (u32 d = 0; d < ndraws && d < MAX_DRAWS && nseen < 64; d++) {
            const D3D12DrawRecord* r = &s_d3d.draws[d];
            if (r->is_clear || !r->fp_addr) continue;
            int dup = 0;
            for (int k = 0; k < nseen; k++) if (seen_fp[k] == r->fp_addr) { dup = 1; break; }
            if (dup) continue;
            seen_fp[nseen++] = r->fp_addr;
            u32 foff = cellGcmResolveLocated((r->fp_addr & 0x3u) == 1, r->fp_addr & ~0x3u);
            if (!vm_base || foff == 0xFFFFFFFFu) continue;
            u8 gm[16] = {0}, em[16] = {0};
            rsx_fp_shadow_desc sh[16]; memset(sh, 0, sizeof sh);
            u32 cmask = 0, gu = 0, eu = 0, su = 0;
            for (int u = 0; u < 16; u++) {
                if (!r->tex[u].set) continue;
                if (r->tex[u].cube) cmask |= (1u << u);
                gm[u] = rsx_texture_gamma_mask(r->tex[u].fmt, r->tex[u].ctrl1, r->tex[u].filter, r->tex[u].addr);
                em[u] = rsx_texture_expand_mask(r->tex[u].fmt, r->tex[u].ctrl1, r->tex[u].filter, r->tex[u].addr);
                u32 bf = r->tex[u].fmt & 0x9Fu, func = (r->tex[u].addr >> 28) & 15u;
                if (!r->tex[u].cube && (bf >= 0x90u && bf <= 0x93u) && !(r->tex[u].ctrl0 & 4u) && func >= 1u && func <= 6u) {
                    u32 minf = (r->tex[u].filter >> 16) & 7u;
                    sh[u].enabled = 1; sh[u].func = (u8)func;
                    sh[u].linear = (u8)(minf == 2u || minf == 4u || minf == 6u);
                    sh[u].unnormalized = (u8)((r->tex[u].fmt & 0x40u) != 0);
                    su |= (1u << u);
                }
            }
            gu = rsx_fp_texture_gamma_units(vm_base + foff, 65536, gm);
            eu = rsx_fp_texture_expand_units(vm_base + foff, 65536, em);
            u32 nc = 0;
            int sh_fb = 0;
            int ni = rsx_fp_decompile_buffered_shadow_color_expand_ex(
                vm_base + foff, 65536, r->fp_ctrl, cmask, su ? sh : NULL,
                gu ? gm : NULL, eu ? em : NULL, cap_hlsl, sizeof cap_hlsl, &nc);
            if (ni <= 0 && su) {
                sh_fb = 1;
                ni = rsx_fp_decompile_buffered_shadow_color_expand_ex(
                    vm_base + foff, 65536, r->fp_ctrl, cmask, NULL,
                    gu ? gm : NULL, eu ? em : NULL, cap_hlsl, sizeof cap_hlsl, &nc);
            }
            snprintf(path, sizeof path, "%s/fp_%08X.hlsl", dir, r->fp_addr);
            FILE* ff = fopen(path, "w");
            if (ff) {
                fprintf(ff, "/* op%03u fp=0x%08X ctrl=0x%X instrs=%d nconsts=%u cube=0x%X gu=0x%X eu=0x%X su=0x%X sh_fb=%d nc=%d cull=0x%X db=%d sb=%.4g\n",
                        d, r->fp_addr, r->fp_ctrl, ni, nc, cmask, gu, eu, su, sh_fb,
                        r->no_color, r->cull, r->depth_bias, r->slope_bias);
                {
                    static rsx_fp_constant_block _cap_cb;
                    if (rsx_fp_collect_constants(vm_base + foff, 65536, &_cap_cb) >= 0) {
                        for (u32 _ci = 0; _ci < _cap_cb.count && _ci < 128u; _ci++) {
                            float _fv[4];
                            memcpy(_fv, _cap_cb.values[_ci], 16);
                            fprintf(ff, " * c[%u] = (%.6g, %.6g, %.6g, %.6g)\n", _ci, _fv[0], _fv[1], _fv[2], _fv[3]);
                        }
                    }
                }
                fprintf(ff, " */\n%s\n", ni > 0 ? cap_hlsl : "/* FAIL */");
                fclose(ff);
            }
        }
    }

    /* Backbuffer (in PRESENT state at capture time) + every used offscreen RT and active OffDS. */
    snprintf(path, sizeof path, "%s/backbuffer.bmp", dir);
    cap_readback_write(s_d3d.render_targets[fi], s_d3d.width, s_d3d.height,
                       DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_PRESENT, fi, path);
    for (int i = 0; i < MAX_OFF_RTS; i++) {
        OffRT* r = &s_d3d.off_rt[i];
        if (!r->res || !r->used) continue;
        snprintf(path, sizeof path, "%s/rt_%08X.bmp", dir, r->off);
        cap_readback_write(r->res, r->rw, r->rh, r->dxgi, r->st, fi, path);
    }
    for (int i = 0; i < MAX_OFF_DS; i++) {
        OffDS* z = &s_d3d.off_ds[i];
        if (!z->res || z->last_frame != s_d3d.frame_count) continue;
        snprintf(path, sizeof path, "%s/ds_%08X.bmp", dir, z->off);
        cap_readback_write(z->res, z->rw, z->rh, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, z->st, fi, path);
    }
    printf("[RSXCAP] frame %llu -> %s (%u ops)\n",
           (unsigned long long)s_d3d.frame_count, dir, ndraws);
}

/* Decompile the captured RSX vertex program to HLSL and build the VP PSO
 * (decompiled VS + atlas alpha-test PS). One-shot per program. */
static void compile_vp(void)
{
    extern int rsx_vp_decompile(const uint8_t*, u32, char*, u32);
    const rsx_state* st = s_d3d.current_rsx_state;
    if (!st || st->vp_ucode_bytes < 16 || !s_d3d.vp_root_sig) return;

    static char hlsl[64 * 1024];
    int ni = rsx_vp_decompile(st->vp_ucode, st->vp_ucode_bytes, hlsl, sizeof hlsl);
    /* Does this VP read vp_c[0..3]? Gates the garbage-projection fallback:
     * programs keeping their MVP elsewhere (gcm/cube: c[256..259]) must not
     * have c[0..3] stomped nor the viewport z-lane overridden. */
    s_d3d.vp_uses_c03 = (strstr(hlsl, "vp_c[0]") || strstr(hlsl, "vp_c[1]") ||
                         strstr(hlsl, "vp_c[2]") || strstr(hlsl, "vp_c[3]")) ? 1 : 0;
    if (ni <= 0) { printf("[VP] decompile failed (%d)\n", ni); s_d3d.vp_compiled_bytes = st->vp_ucode_bytes; return; }
    if (getenv("VP_DUMP")) {
        FILE* vf = fopen("vp_dump.hlsl", "w");
        if (vf) { fwrite(hlsl, 1, strlen(hlsl), vf); fclose(vf);
                  printf("[VP] dumped vp_dump.hlsl (%d instrs)\n", ni); }
        printf("[VPRAW] first 3 instrs (%u ucode bytes):\n", st->vp_ucode_bytes);
        for (u32 _q = 0; _q < 48 && _q < st->vp_ucode_bytes; _q += 16)
            printf("[VPRAW]  d0=%02X%02X%02X%02X d1=%02X%02X%02X%02X d2=%02X%02X%02X%02X d3=%02X%02X%02X%02X\n",
                st->vp_ucode[_q+0],st->vp_ucode[_q+1],st->vp_ucode[_q+2],st->vp_ucode[_q+3],
                st->vp_ucode[_q+4],st->vp_ucode[_q+5],st->vp_ucode[_q+6],st->vp_ucode[_q+7],
                st->vp_ucode[_q+8],st->vp_ucode[_q+9],st->vp_ucode[_q+10],st->vp_ucode[_q+11],
                st->vp_ucode[_q+12],st->vp_ucode[_q+13],st->vp_ucode[_q+14],st->vp_ucode[_q+15]);
    }

    /* Pixel shader mirrors dbgfont's FP: sample the atlas coverage at TEXCOORD0
     * (VP output o[7]), alpha-test at 0.5, output the vertex color (o[1]). */
    static const char ps[] =
        "Texture2D tex : register(t0); SamplerState smp : register(s0);\n"
        "struct PSIn{ float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1; float4 fog:FOG;\n"
        "  float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
        "  float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7; };\n"
        "float4 main(PSIn i):SV_TARGET{ float cov = tex.Sample(smp, i.t0.xy).r;\n"
        "  if (cov <= 0.5) discard; return float4(i.col0.rgb, 1); }\n";

    ID3DBlob *vb=NULL,*pb=NULL,*e=NULL;
    HRESULT hr = D3DCompile(hlsl, strlen(hlsl), "vp", NULL, NULL, "main", "vs_5_0", 0, 0, &vb, &e);
    if (FAILED(hr)) { printf("[VP] VS compile FAIL: %s\n", e?(const char*)e->lpVtbl->GetBufferPointer(e):"?"); if(e)e->lpVtbl->Release(e); s_d3d.vp_compiled_bytes=st->vp_ucode_bytes; return; }
    hr = D3DCompile(ps, sizeof(ps)-1, "vpps", NULL, NULL, "main", "ps_5_0", 0, 0, &pb, &e);
    if (FAILED(hr)) { printf("[VP] PS compile FAIL: %s\n", e?(const char*)e->lpVtbl->GetBufferPointer(e):"?"); if(e)e->lpVtbl->Release(e); if(vb)vb->lpVtbl->Release(vb); s_d3d.vp_compiled_bytes=st->vp_ucode_bytes; return; }

    /* The decompiled VS declares inputs a0:ATTR0 .. a15:ATTR15 and the HLSL
     * compiler keeps whichever the program body reads. D3D12 requires EVERY VS
     * input to have a matching input-layout element (by semantic name+index),
     * so declare all 16 ATTR slots. (The old single "POSITION" element matched
     * NO VS input once the decompiler switched to ATTR semantics -> PSO failed
     * with E_INVALIDARG for every VP, blanking cellmark's text and vkcube.)
     * The VP path uploads only attrib0 to vp_vb (one float4/vertex), so every
     * slot reads that same float4 at offset 0; attributes other than position
     * therefore alias attrib0 for now (colours/uv wrong until the VP path
     * uploads multiple attributes), but geometry is correct and the PSO is
     * valid. */
    D3D12_INPUT_ELEMENT_DESC il[16];
    for (int _e = 0; _e < 16; _e++) {
        il[_e].SemanticName = "ATTR";
        il[_e].SemanticIndex = _e;
        il[_e].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        il[_e].InputSlot = 0;
        /* 256-byte generic VP vertex: every ATTRi is a float4 slot at i*16
         * (read_vp_vertex converts each enabled RSX attrib by type; disabled
         * slots hold (0,0,0,1)). Covers tiny3d (a0/a3/a8), SDK gcm samples
         * (a0/a1/a2), dbgfont -- no aliasing. */
        il[_e].AlignedByteOffset = (UINT)(_e * 16);
        il[_e].InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
        il[_e].InstanceDataStepRate = 0;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = s_d3d.vp_root_sig;
    pd.VS.pShaderBytecode = vb->lpVtbl->GetBufferPointer(vb); pd.VS.BytecodeLength = vb->lpVtbl->GetBufferSize(vb);
    pd.PS.pShaderBytecode = pb->lpVtbl->GetBufferPointer(pb); pd.PS.BytecodeLength = pb->lpVtbl->GetBufferSize(pb);
    pd.InputLayout.pInputElementDescs = il; pd.InputLayout.NumElements = 16;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = UINT_MAX;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1; pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
    /* Depth test ON (LESS_EQUAL, matching the guest's rsxtiny_DepthTestFunc 515 /
     * CELL_GCM_LEQUAL). Without it the cube's faces drew in submission order and
     * back faces overwrote the front -> you saw through the near face to the
     * darker interior. The depth buffer is bound + cleared to 1.0 each frame. */
    pd.DepthStencilState.DepthEnable = TRUE;
    pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    pd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pd.DepthStencilState.StencilEnable = FALSE;
    pd.SampleDesc.Count = 1;
    hr = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.pipeline_state_vp);

    /* Second PSO: same VS but a COLOUR-only PS (no texture sample, no alpha
     * discard) for untextured 3D geometry (vkcube's cube). The atlas PS above
     * samples a texture and discards where coverage<=0.5, which blanks any draw
     * with no atlas bound. */
    {
        static const char ps_col[] =
            "struct PSIn{ float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1; float4 fog:FOG;\n"
            "  float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
            "  float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7; };\n"
            "float4 main(PSIn i):SV_TARGET{ return float4(i.col0.rgb, 1); }\n";
        ID3DBlob *pcb=NULL,*ec=NULL;
        if (SUCCEEDED(D3DCompile(ps_col, sizeof(ps_col)-1, "vppsc", NULL, NULL,
                                 "main", "ps_5_0", 0, 0, &pcb, &ec)) && pcb) {
            pd.PS.pShaderBytecode = pcb->lpVtbl->GetBufferPointer(pcb);
            pd.PS.BytecodeLength  = pcb->lpVtbl->GetBufferSize(pcb);
            HRESULT hr2 = s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
                s_d3d.device, &pd, &IID_ID3D12PipelineState,
                (void**)&s_d3d.pipeline_state_vp_color);
            printf(SUCCEEDED(hr2) ? "[VP] colour pipeline ready\n"
                                  : "[VP] colour PSO FAIL (0x%08lX)\n", hr2);
            pcb->lpVtbl->Release(pcb);
        }
        if (ec) ec->lpVtbl->Release(ec);
    }
    /* Keep the VS bytecode for guest-FP PSO builds (vp_get_fp_pso); bump the
     * generation so cached FP PSOs built against the old VS are rebuilt. */
    if (s_d3d.vp_vs_blob) s_d3d.vp_vs_blob->lpVtbl->Release(s_d3d.vp_vs_blob);
    s_d3d.vp_vs_blob = vb;
    s_d3d.vp_gen++;
    pb->lpVtbl->Release(pb);
    s_d3d.vp_compiled_bytes = st->vp_ucode_bytes;
    if (SUCCEEDED(hr)) { s_d3d.vp_ready = 1; printf("[VP] pipeline ready (%d instrs)\n", ni); }
    else {
        printf("[VP] PSO creation FAIL (0x%08lX)\n", hr);
        /* Drain the debug layer's message queue to get the EXACT validation
         * reason (E_INVALIDARG is otherwise opaque). One-shot. */
        ID3D12InfoQueue* iq = NULL;
        if (SUCCEEDED(s_d3d.device->lpVtbl->QueryInterface(
                s_d3d.device, &IID_ID3D12InfoQueue, (void**)&iq)) && iq) {
            UINT64 n = iq->lpVtbl->GetNumStoredMessages(iq);
            for (UINT64 mi = 0; mi < n; mi++) {
                SIZE_T len = 0;
                iq->lpVtbl->GetMessage(iq, mi, NULL, &len);
                D3D12_MESSAGE* m = (D3D12_MESSAGE*)malloc(len);
                if (m && SUCCEEDED(iq->lpVtbl->GetMessage(iq, mi, m, &len)))
                    printf("[VP][DBG] %s\n", m->pDescription);
                free(m);
            }
            iq->lpVtbl->Release(iq);
        }
    }
}

/* Build (or fetch) a PSO pairing the current decompiled VS with the guest's
 * FRAGMENT program at fp_addr: read the FP ucode from guest memory, decompile
 * to HLSL (rsx_fp_decompiler), compile, and cache. This replaces the two
 * hardcoded pixel shaders for draws whose FP we can translate -- e.g.
 * gcm/cube's plasma FP `c = tex2D(t0, uv).x; out = (c, 0, c, 1)`. */
#include "rsx_fp_decompiler.h"

/* Hash + compile the CURRENT rsx_state vertex program into the VS cache;
 * returns the cache slot (or -1). Called at draw-record time so each draw
 * carries the VP that was loaded when it was submitted. */
static u32 vp_hash_ucode(const u8* p, u32 n)
{
    u32 h = 2166136261u;
    for (u32 i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h ? h : 1u;
}

static int vp_get_vs(const rsx_state* st)
{
    if (!st || st->vp_ucode_bytes < 16) return -1;
    u32 vstart = 0;
    { static int off = -1; if (off < 0) off = getenv("VP_START_OFF") ? 1 : 0;
      if (!off) vstart = st->transform_program_start * 16u; }
    if (vstart >= st->vp_ucode_bytes) vstart = 0;

    /* Fast path: when microcode bytes did not change (rsx_vp_ucode_word tracks
     * vp_dirty), look up by vstart directly instead of scanning and FNV-hashing
     * the entire vertex program on every draw. */
    static u32 s_vs_fast_gen = 1;
    static u32 s_vs_fast_vstart[64];
    static int s_vs_fast_idx[64];
    static u32 s_vs_fast_tag[64];
    static u32 s_vs_last_bytes = 0;
    static u32 s_vs_last_bb = 0;
    if (st->vp_dirty || st->vp_ucode_bytes != s_vs_last_bytes ||
        st->transform_branch_bits != s_vs_last_bb) {
        s_vs_fast_gen++;
        if (s_vs_fast_gen == 0) { memset(s_vs_fast_tag, 0, sizeof s_vs_fast_tag); s_vs_fast_gen = 1; }
        ((rsx_state*)st)->vp_dirty = 0;
        s_vs_last_bytes = st->vp_ucode_bytes;
        s_vs_last_bb = st->transform_branch_bits;
    } else {
        u32 slot = (vstart >> 4) & 63u;
        if (s_vs_fast_tag[slot] == s_vs_fast_gen && s_vs_fast_vstart[slot] == vstart &&
            s_vs_fast_idx[slot] >= 0 && s_vs_fast_idx[slot] < s_d3d.vp_vs_n &&
            s_d3d.vp_vs[s_vs_fast_idx[slot]].vs != NULL) {
            int fidx = s_vs_fast_idx[slot];
            s_d3d.vp_vs[fidx].last_frame = s_d3d.producer_frame_count;
            return fidx;
        }
    }

    const u8* vuc = st->vp_ucode + vstart;
    u32 vlen = st->vp_ucode_bytes - vstart;
    { const u32 instrs = rsx_vp_program_size_instrs(vuc, vlen);
      if (instrs) vlen = instrs * 16u; }
    const int uses_bb = rsx_vp_uses_branch_bits(vuc, vlen);
    const u32 bb = uses_bb ? st->transform_branch_bits : 0u;
    u32 hash = vp_hash_ucode(vuc, vlen);
    if (uses_bb) hash ^= bb * 2654435761u;
    for (int i = 0; i < s_d3d.vp_vs_n; i++)
        if (s_d3d.vp_vs[i].vs && s_d3d.vp_vs[i].hash == hash && s_d3d.vp_vs[i].branch_bits == bb) {
            u32 slot = (vstart >> 4) & 63u;
            s_vs_fast_tag[slot] = s_vs_fast_gen;
            s_vs_fast_vstart[slot] = vstart;
            s_vs_fast_idx[slot] = i;
            s_d3d.vp_vs[i].last_frame = s_d3d.producer_frame_count;
            return i;
        }

    static char hlsl[262144];
    rsx_vp_set_branch_bits(bb);
    const double _tvp0 = perf_on() ? perf_now() : 0.0;
    int ni = rsx_vp_decompile(vuc, vlen, hlsl, sizeof hlsl);
    if (_tvp0 > 0.0) { s_perf_vp_dec_s += perf_now() - _tvp0; s_perf_vp_dec_n++; }
    if (ni <= 0) return -1;
    { const char* capd = getenv("RSX_CAP_DIR");
      if (capd && *capd) {
          u32 vtm = 0;
          for (int _vt = 0; _vt < RSX_MAX_VERTEX_TEXTURES; _vt++)
              if (st->vertex_textures[_vt].control0 & 0x80000000u) vtm |= (1u << _vt);
          CreateDirectoryA(capd, NULL);
          char vp_path[512];
          snprintf(vp_path, sizeof vp_path, "%s/vs_%02d.hlsl", capd, s_d3d.vp_vs_n);
          FILE* vf = fopen(vp_path, "w");
          if (vf) {
              fprintf(vf, "/* vs_idx=%d instrs=%d vstart=%u vtex_en=0x%X */\n%s\n",
                      s_d3d.vp_vs_n, ni, vstart, vtm, hlsl);
              fclose(vf);
          }
      } }
    if (getenv("VP_DUMP")) { static int _d=0; if (PS3_LOG_FIRST(_d, 4)) {
        FILE* f = fopen("vp2_dump.hlsl", _d==1 ? "w" : "a");
        if (f) { fprintf(f, "/* per-draw VS hash pending, %d instrs */%s%s", ni, hlsl, "\n"); fclose(f); } } }
    /* RSX_DBG_VP=<hex tex0 offset>: write the vertex program belonging to the draws
     * that bind that texture. vp2_dump.hlsl holds whichever four programs were
     * compiled first, which need not include the one under investigation -- and
     * reading the wrong program sends you chasing the wrong constants. */
    { static const char* dp = (const char*)1; static u32 wantp = 0; static int done = 0;
      if (dp == (const char*)1) { dp = getenv("RSX_DBG_VP");
                                  wantp = dp ? (u32)strtoul(dp, NULL, 16) : 0; }
      if (wantp && !done && s_d3d.cur_texs[0].raw == wantp) {
          done = 1;
          FILE* f = fopen("duck_vp.hlsl", "w");
          if (f) { fprintf(f, "/* duck VP, %d instrs, tex0=0x%X */%s", ni, wantp, hlsl);
                   fclose(f); }
          fprintf(stderr, "[DUCKVP] wrote duck_vp.hlsl (%d instrs)%c", ni, 10);
      } }
    /* VP_BYPASS=1: replace the guest transform with a direct map of attribute 0
     * into clip space. If geometry appears with this on, everything from the
     * input layout through raster/depth/present is sound and the fault is the
     * transform (constants or the decompiled program); if it stays blank, the
     * fault is upstream of the shader -- the attribute binding itself. Patched
     * in place, space-padded to the original length so offsets stay valid. */
    /* VP_W_ONE=1: keep the guest transform but force the clip-space w to 1.
     * Different from VP_BYPASS, which replaces the whole position: this tests
     * only the hypothesis that w is wrong. This title's VP ends
     *   { float4 _v = (float4)((vp_c[467]).xxxx); o[0].w = _v.w; }
     * with c467 = (-1, 1, 0, 0), so w = -1 and the clipper discards every
     * vertex. Patched in place, space-padded so offsets stay valid. */
    if (getenv("VP_W_ONE")) {
        static const char anchor[] = "o[0].w = _v.w;";
        static const char repl[]   = "o[0].w = 1.0;";
        char* at = hlsl;
        while ((at = strstr(at, anchor)) != NULL) {
            size_t n = sizeof(anchor) - 1, m = sizeof(repl) - 1;
            memcpy(at, repl, m);
            memset(at + m, ' ', n - m);
            at += n;
        }
    }
    if (getenv("VP_BYPASS")) {
        static const char anchor[] =
            "Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);";
        static const char repl[] = "Out.pos = float4(v[0].xy * 0.5, 0.5, 1.0);";
        char* at = hlsl;
        while ((at = strstr(at, anchor)) != NULL) {
            size_t n = sizeof(anchor) - 1, m = sizeof(repl) - 1;
            memcpy(at, repl, m);
            memset(at + m, ' ', n - m);
            at += n;
        }
    }
    ID3DBlob* vb = NULL; ID3DBlob* e = NULL;
    const double _tvpdx0 = perf_on() ? perf_now() : 0.0;
    HRESULT hr = rsx_compile_guest_shader(hlsl, "guest_vp2", "vs_5_0", &vb, &e);
    if (_tvpdx0 > 0.0) { s_perf_dxbc_s += perf_now() - _tvpdx0; s_perf_dxbc_n++; }
    if (e) e->lpVtbl->Release(e);
    if (FAILED(hr) || !vb) {
        static int _e=0; if (PS3_LOG_FIRST(_e, 4)) printf("[VP] per-draw VS compile FAIL (hash=0x%08X)\n", hash);
        return -1;
    }
    int slot;
    int publish_new_n = 0;
    if (s_d3d.vp_vs_n < VP_VS_CACHE) { slot = s_d3d.vp_vs_n; publish_new_n = 1; }
    else {  /* evict least-recently-used slot in-place (preserving recorded vs_idx!) */
        int ev = -1;
        u64 oldest = ~(u64)0;
        for (int i = 0; i < VP_VS_CACHE; i++) {
            if (s_d3d.vp_vs[i].last_frame + 1ull >= s_d3d.producer_frame_count) continue;
            if (ev < 0 || s_d3d.vp_vs[i].last_frame < oldest) {
                oldest = s_d3d.vp_vs[i].last_frame;
                ev = i;
            }
        }
        if (ev < 0) {
            for (int i = 0; i < VP_VS_CACHE; i++) {
                if (ev < 0 || s_d3d.vp_vs[i].last_frame < oldest) {
                    oldest = s_d3d.vp_vs[i].last_frame;
                    ev = i;
                }
            }
            if (ev < 0) ev = 0;
        }
        d3d12_rt_wait_idle();
        if (s_d3d.vp_vs[ev].vs) s_d3d.vp_vs[ev].vs->lpVtbl->Release(s_d3d.vp_vs[ev].vs);
        if (s_d3d.vp_vs[ev].vs_gf) s_d3d.vp_vs[ev].vs_gf->lpVtbl->Release(s_d3d.vp_vs[ev].vs_gf);
        memset(&s_d3d.vp_vs[ev], 0, sizeof(s_d3d.vp_vs[ev]));
        if (++s_vs_fast_gen == 0u) s_vs_fast_gen = 1u;
        slot = ev;
    }
    s_d3d.vp_vs[slot].hash = hash;
    s_d3d.vp_vs[slot].branch_bits = bb;
    s_d3d.vp_vs[slot].vs   = vb;
    s_d3d.vp_vs[slot].vs_gf = NULL;
    s_d3d.vp_vs[slot].last_frame = s_d3d.producer_frame_count;
    s_d3d.vp_vs[slot].uses_c03 =
        (strstr(hlsl, "vp_c[0]") || strstr(hlsl, "vp_c[1]") ||
         strstr(hlsl, "vp_c[2]") || strstr(hlsl, "vp_c[3]")) ? 1 : 0;
    {
        rsx_vp_input_analysis ana = {0};
        int ana_rc = rsx_vp_analyze_inputs(vuc, vlen, &ana);
        static int s_all_attrs = -1;
        if (s_all_attrs < 0) s_all_attrs = (getenv("VTX_ALL_ATTRS") || getenv("VP_BYPASS")) ? 1 : 0;
        s_d3d.vp_vs[slot].input_mask = (!s_all_attrs && ana_rc > 0 && ana.exact && ana.input_mask)
                                       ? (ana.input_mask & 0xFFFFu) : 0xFFFFu;
    }
    if (s_d3d.gf_enabled) {
        static char hlsl_gf[262144];
        rsx_vp_set_branch_bits(bb);
        const double _tvpgf0 = perf_on() ? perf_now() : 0.0;
        int nigf = rsx_vp_decompile_gpufetch(vuc, vlen, 0u, s_d3d.vp_vs[slot].input_mask,
                                             hlsl_gf, sizeof hlsl_gf);
        if (_tvpgf0 > 0.0) { s_perf_vp_dec_s += perf_now() - _tvpgf0; s_perf_vp_dec_n++; }
        if (nigf > 0) {
            if (getenv("VP_W_ONE")) {
                static const char anchor[] = "o[0].w = _v.w;";
                static const char repl[]   = "o[0].w = 1.0;";
                char* at = hlsl_gf;
                while ((at = strstr(at, anchor)) != NULL) {
                    size_t n = sizeof(anchor) - 1, m = sizeof(repl) - 1;
                    memcpy(at, repl, m);
                    memset(at + m, ' ', n - m);
                    at += n;
                }
            }
            ID3DBlob* vb_gf = NULL; ID3DBlob* e_gf = NULL;
            const double _tvpgfdx0 = perf_on() ? perf_now() : 0.0;
            HRESULT hrgf = rsx_compile_guest_shader(hlsl_gf, "guest_vp_gf", "vs_5_0", &vb_gf, &e_gf);
            if (_tvpgfdx0 > 0.0) { s_perf_dxbc_s += perf_now() - _tvpgfdx0; s_perf_dxbc_n++; }
            if (SUCCEEDED(hrgf) && vb_gf) {
                s_d3d.vp_vs[slot].vs_gf = vb_gf;
            } else {
                static int _egf = 0;
                if (PS3_LOG_FIRST(_egf, 4))
                    fprintf(stderr, "[VP-GF] VS compile FAIL (hash=0x%08X): %s\n", hash,
                            e_gf ? (const char*)e_gf->lpVtbl->GetBufferPointer(e_gf) : "?");
                if (vb_gf) vb_gf->lpVtbl->Release(vb_gf);
            }
            if (e_gf) e_gf->lpVtbl->Release(e_gf);
        }
    }
    { static int _n=0; if (PS3_LOG_FIRST(_n, 6)) printf("[VP] per-draw VS cached (hash=0x%08X, %d instrs, slot %d)\n", hash, ni, slot); }
    /* Build the base VP pipeline here if it does not exist yet. render_frame's
     * trigger reads s_d3d.current_rsx_state, which by frame end no longer has
     * the microcode -- so for a title that only ever compiles per-draw VS the
     * base pipeline was never built, s_d3d.vp_ready stayed 0, and the VP draw
     * pass it gates dropped every recorded is_vp draw. Here we are at RECORD
     * time with a live state that definitely has microcode. */
    if (!s_d3d.vp_ready && st && st->vp_ucode_bytes >= 16) {
        const rsx_state* prev = s_d3d.current_rsx_state;
        s_d3d.current_rsx_state = st;
        compile_vp();
        s_d3d.current_rsx_state = prev;
    }
    if (publish_new_n)
        __atomic_store_n(&s_d3d.vp_vs_n, slot + 1, __ATOMIC_RELEASE);
    return slot;
}

/* --- Guest blend state -> packed PSO key ----------------------------------
 * RSX blend factors/equation carry GL enums; each SFACTOR/DFACTOR/EQUATION
 * word packs (alpha<<16)|colour. The key packs D3D12 enums so the PSO cache
 * distinguishes real blend modes: bit0 enable, [5:1] srcC, [10:6] dstC,
 * [15:11] srcA, [20:16] dstA, [23:21] opC, [26:24] opA. DeferredShading's
 * light accumulation is additive (ONE,ONE) -- the old hardcoded straight-
 * alpha PSO turned each light pass into a screen-blanking flash. */
static u8 gl_blend_factor_d3d(u32 f, int is_alpha)
{
    switch (f & 0xFFFF) {
    case 0x0000: return D3D12_BLEND_ZERO;
    case 0x0001: return D3D12_BLEND_ONE;
    case 0x0300: return is_alpha ? D3D12_BLEND_SRC_ALPHA     : D3D12_BLEND_SRC_COLOR;
    case 0x0301: return is_alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
    case 0x0302: return D3D12_BLEND_SRC_ALPHA;
    case 0x0303: return D3D12_BLEND_INV_SRC_ALPHA;
    case 0x0304: return D3D12_BLEND_DEST_ALPHA;
    case 0x0305: return D3D12_BLEND_INV_DEST_ALPHA;
    case 0x0306: return is_alpha ? D3D12_BLEND_DEST_ALPHA     : D3D12_BLEND_DEST_COLOR;
    case 0x0307: return is_alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
    case 0x0308: return D3D12_BLEND_SRC_ALPHA_SAT;
    case 0x8001: return D3D12_BLEND_BLEND_FACTOR;       /* CONSTANT_COLOR   */
    case 0x8002: return D3D12_BLEND_INV_BLEND_FACTOR;
    case 0x8003: return D3D12_BLEND_BLEND_FACTOR;       /* CONSTANT_ALPHA ~ */
    case 0x8004: return D3D12_BLEND_INV_BLEND_FACTOR;
    default:     return D3D12_BLEND_ONE;
    }
}
static u8 gl_blend_op_d3d(u32 e)
{
    switch (e & 0xFFFF) {
    case 0x8007: return D3D12_BLEND_OP_MIN;
    case 0x8008: return D3D12_BLEND_OP_MAX;
    case 0x800A: return D3D12_BLEND_OP_SUBTRACT;
    case 0x800B: return D3D12_BLEND_OP_REV_SUBTRACT;
    default:     return D3D12_BLEND_OP_ADD;   /* 0x8006 FUNC_ADD / unset */
    }
}
/* Pack the guest's face-culling state for the PSO key.
 * bit0 = cull enabled, bit1 = cull FRONT (else BACK), bit2 = front face is CCW.
 * RSX/GL enums: CULL_FACE FRONT=0x0404 BACK=0x0405 FRONT_AND_BACK=0x0408;
 * FRONT_FACE CW=0x0900 CCW=0x0901. rsx_commands seeds cull_face/front_face with
 * plain 1/0 before any register arrives, so treat those defaults as BACK/CW. */
static u32 rsx_cull_key(const rsx_state* st)
{
    if (!st) return 0;
    /* The front face counts with culling off too: two-sided stencil picks its
     * front and back state by it (shadow volumes are drawn unculled). */
    u32 k = st->front_face == 0x0901u ? 4u : 0u;                        /* CCW */
    /* Bit 3: depth clamp (SET_ZMIN_MAX_CONTROL 0x1D78: clamp on or near/far
     * clipping off -> DepthClipEnable = FALSE). Default reset 0x1 clips. */
    if ((st->zmin_max_control & 0xF0u) != 0 || (st->zmin_max_control & 0x0Fu) == 0)
        k |= 8u;
    if (!st->cull_face_enable) return k;
    k |= 1u;
    if (st->cull_face == 0x0404u || st->cull_face == 0x0408u) k |= 2u;  /* FRONT */
    return k;
}

/* NV4097 texture wrap mode -> D3D12. */
static D3D12_TEXTURE_ADDRESS_MODE rsx_wrap(u32 w)
{
    switch (w & 0xFu) {
    case 2: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    case 3: case 5: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;    /* CLAMP_TO_EDGE, CLAMP */
    case 4: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    case 6: case 7: case 8: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE;
    default: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;            /* 1 = WRAP */
    }
}

/* Sampler from the guest's TEXTURE_ADDRESS (wrap S [3:0], T [11:8], R [19:16]),
 * TEXTURE_FILTER (LOD bias [12:0] signed x/256, min [18:16], mag [26:24]) and
 * TEXTURE_CONTROL0 (max anisotropy [6:4]) and BORDER_COLOR (ARGB). */
static void rsx_sampler_desc(const u32 k[4], D3D12_SAMPLER_DESC* s)
{
    const u32 addr = k[0], filter = k[1], ctrl0 = k[2], border = k[3];
    const u32 minf = (filter >> 16) & 7u, magf = (filter >> 24) & 7u;
    const int min_lin = minf == 2 || minf == 4 || minf == 6 || minf == 7;
    const int mip_lin = minf == 5 || minf == 6 || minf == 7;
    const int mag_lin = magf == 2 || magf == 4;
    static const u8 aniso[8] = { 1, 2, 4, 6, 8, 10, 12, 16 };
    /* NEAREST/LINEAR (1, 2) sample level 0 only; 3..7 walk the mip chain. */
    const int mip_present = minf >= 3;
    /* PS3RECOMP_ANISO=<n>: minimum anisotropy for trilinear-filtered units
     * (default 8; 0/1 = only what the guest asks for). Grass and stands are
     * seen at grazing angles, where plain trilinear turns to mush. */
    static int force_aniso = -1;
    if (force_aniso < 0) { const char* e = getenv("PS3RECOMP_ANISO"); force_aniso = e ? atoi(e) : 8;
                           if (force_aniso > 16) force_aniso = 16; }
    u32 want_aniso = aniso[(ctrl0 >> 4) & 7u];
    if (mip_present && min_lin && mag_lin && (u32)force_aniso > want_aniso) want_aniso = (u32)force_aniso;
    memset(s, 0, sizeof *s);
    if (want_aniso > 1 && min_lin && mag_lin) {
        s->Filter = D3D12_FILTER_ANISOTROPIC;
        s->MaxAnisotropy = want_aniso;
    } else {
        s->Filter = (D3D12_FILTER)((min_lin << 4) | (mag_lin << 2) | mip_lin);
        s->MaxAnisotropy = 1;
    }
    s->AddressU = rsx_wrap(addr);
    s->AddressV = rsx_wrap(addr >> 8);
    s->AddressW = rsx_wrap(addr >> 16);
    int bias = (int)(filter & 0x1FFFu);
    if (bias & 0x1000) bias -= 0x2000;
    s->MipLODBias = (float)bias / 256.0f;
    s->ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    s->BorderColor[0] = (float)((border >> 16) & 0xFFu) / 255.0f;
    s->BorderColor[1] = (float)((border >> 8) & 0xFFu) / 255.0f;
    s->BorderColor[2] = (float)(border & 0xFFu) / 255.0f;
    s->BorderColor[3] = (float)(border >> 24) / 255.0f;
    s->MinLOD = 0.0f;
    s->MaxLOD = mip_present ? D3D12_FLOAT32_MAX : 0.0f;
}

static void vp_sampler_write(u32 i, const D3D12_SAMPLER_DESC* s)
{
    D3D12_CPU_DESCRIPTOR_HANDLE h;
    s_d3d.samp_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.samp_heap, &h);
    h.ptr += (SIZE_T)i * s_d3d.samp_inc;
    s_d3d.device->lpVtbl->CreateSampler(s_d3d.device, s, h);
}

/* Descriptors 0 and 1: what the four static samplers were, for units the
 * guest gave no state (s0 point/clamp for the dbgfont atlas, else linear/wrap). */
static void vp_sampler_defaults(void)
{
    D3D12_SAMPLER_DESC s = {0};
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MaxAnisotropy = 1; s.MaxLOD = D3D12_FLOAT32_MAX;
    vp_sampler_write(0, &s);
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    vp_sampler_write(1, &s);
    s_d3d.samp_n = 2;
}

/* The descriptor index for a draw's unit: one per distinct guest state, made
 * on first use. A full heap falls back to the defaults. */
static int vp_sampler(const D3D12DrawRecord* dr, int u)
{
    if (!dr->tex[u].set) return u == 0 ? 0 : 1;
    const u32 k[4] = { dr->tex[u].addr & 0x000F0F0Fu, dr->tex[u].filter & 0x07071FFFu,
                       dr->tex[u].ctrl0 & 0x70u, dr->tex[u].border };
    static u16 s_samp_hint[256];
    const u32 hk = ((k[0] ^ (k[1] * 2654435761u) ^ (k[2] << 7) ^ k[3]) >> 4) & 255u;
    const u32 hi = s_samp_hint[hk];
    if (hi >= 2 && hi < s_d3d.samp_n && !memcmp(s_d3d.samp_key[hi], k, sizeof k))
        return (int)hi;
    for (u32 i = 2; i < s_d3d.samp_n; i++)
        if (!memcmp(s_d3d.samp_key[i], k, sizeof k)) { s_samp_hint[hk] = (u16)i; return (int)i; }
    if (s_d3d.samp_n >= 2048) return u == 0 ? 0 : 1;
    const u32 i = s_d3d.samp_n++;
    memcpy(s_d3d.samp_key[i], k, sizeof k);
    D3D12_SAMPLER_DESC s;
    rsx_sampler_desc(k, &s);
    vp_sampler_write(i, &s);
    s_samp_hint[hk] = (u16)i;
    return (int)i;
}

/* NV4097 stencil op (GL enum) -> D3D12_STENCIL_OP - 1. */
static u32 rsx_stencil_op(u32 op)
{
    switch (op) {
    case 0x0000: return 1;   /* ZERO      */
    case 0x1E01: return 2;   /* REPLACE   */
    case 0x1E02: return 3;   /* INCR (saturating) */
    case 0x1E03: return 4;   /* DECR (saturating) */
    case 0x150A: return 5;   /* INVERT    */
    case 0x8507: return 6;   /* INCR_WRAP */
    case 0x8508: return 7;   /* DECR_WRAP */
    default:     return 0;   /* KEEP      */
    }
}

/* Guest depth/stencil state, packed as a PSO key. Comparison functions are
 * GL enums 0x200 NEVER .. 0x207 ALWAYS, so the low three bits are D3D12's
 * D3D12_COMPARISON_FUNC - 1. Fields that cannot matter are left zero (no
 * depth state with the test off, no stencil state with the test off), so the
 * same pipeline is not built twice.
 *   bit 0 depth test, 1 depth write, 2-4 depth func,
 *   5 stencil test, 6-8 front func, 9-17 front fail/zfail/zpass,
 *   18-20 back func, 21-29 back fail/zfail/zpass, 32-39 read mask, 40-47 write mask */
static u64 rsx_zs_key(const rsx_state* st)
{
    if (!st) return 0;
    u64 k = 0;
    if (st->depth_test_enable) {
        k |= 1u;
        if (st->depth_mask) k |= 2u;
        k |= (u64)(st->depth_func & 7u) << 2;
    }
    if (st->stencil_test_enable) {
        const int two = st->two_sided_stencil;
        k |= 1u << 5;
        k |= (u64)(st->stencil_func & 7u) << 6;
        k |= (u64)rsx_stencil_op(st->stencil_op_fail) << 9;
        k |= (u64)rsx_stencil_op(st->stencil_op_zfail) << 12;
        k |= (u64)rsx_stencil_op(st->stencil_op_zpass) << 15;
        k |= (u64)((two ? st->back_stencil_func : st->stencil_func) & 7u) << 18;
        k |= (u64)rsx_stencil_op(two ? st->back_stencil_op_fail : st->stencil_op_fail) << 21;
        k |= (u64)rsx_stencil_op(two ? st->back_stencil_op_zfail : st->stencil_op_zfail) << 24;
        k |= (u64)rsx_stencil_op(two ? st->back_stencil_op_zpass : st->stencil_op_zpass) << 27;
        k |= (u64)(st->stencil_mask & 0xFFu) << 32;
        k |= (u64)(st->stencil_write_mask & 0xFFu) << 40;
    }
    return k;
}

static u32 rsx_blend_key(const rsx_state* st, int enable)
{
    { static int _bd = -1; if (_bd < 0) _bd = getenv("BLENDDBG") ? 1 : 0;
      if (_bd) { static u32 seen[32]; static int ns=0;
        u32 sk = (enable?0x80000000u:0u) | (st ? (st->blend_sfactor & 0xFFFFu) : 0u);
        int f=0; for (int k2=0;k2<ns;k2++) if (seen[k2]==sk) f=1;
        if (!f && ns<32) { seen[ns++]=sk;
            fprintf(stderr, "[BLEND] enable=%d sfactor=0x%X dfactor=0x%X%c", enable,
                    st?st->blend_sfactor:0, st?st->blend_dfactor:0, 10); } } }
    if (!enable) return 0;
    /* Factors never programmed: keep the legacy straight-alpha behaviour
     * (dbgfont-style text enables blending without setting factors). */
    if (!st || (st->blend_sfactor == 0 && st->blend_dfactor == 0))
        return 1u
             | ((u32)D3D12_BLEND_SRC_ALPHA     << 1)
             | ((u32)D3D12_BLEND_INV_SRC_ALPHA << 6)
             | ((u32)D3D12_BLEND_ONE           << 11)
             | ((u32)D3D12_BLEND_INV_SRC_ALPHA << 16)
             | ((u32)D3D12_BLEND_OP_ADD << 21) | ((u32)D3D12_BLEND_OP_ADD << 24);
    return 1u
         | ((u32)gl_blend_factor_d3d(st->blend_sfactor,       0) << 1)
         | ((u32)gl_blend_factor_d3d(st->blend_dfactor,       0) << 6)
         | ((u32)gl_blend_factor_d3d(st->blend_sfactor >> 16, 1) << 11)
         | ((u32)gl_blend_factor_d3d(st->blend_dfactor >> 16, 1) << 16)
         | ((u32)gl_blend_op_d3d(st->blend_equation)       << 21)
         | ((u32)gl_blend_op_d3d(st->blend_equation >> 16) << 24);
}

/* Bound colour target count for a draw record: 1 (target A) + the contiguous
 * prefix of MRT B/C/D offsets. */
static int dr_num_rts(const D3D12DrawRecord* dr)
{
    if (dr->no_color) return 0;
    int n = 1;
    while (n < 4 && dr->rt_mrt[n - 1]) n++;
    return n;
}

/* Replace every occurrence of `find` with `repl` inside a NUL-terminated buffer,
 * shifting the tail. Used to retarget generated HLSL (2D sampler -> cube). */
static void hlsl_replace_all(char* buf, size_t cap, const char* find, const char* repl)
{
    size_t fl = strlen(find), rl = strlen(repl);
    if (!fl) return;
    char* at = buf;
    while ((at = strstr(at, find)) != NULL) {
        size_t used = strlen(buf) + 1;
        if (used + rl - fl > cap) return;
        memmove(at + rl, at + fl, used - (size_t)(at - buf) - fl);
        memcpy(at, repl, rl);
        at += rl;
    }
}

/* Which of a draw's texture units are cube textures, as a 4-bit mask. */
static u32 dr_cube_mask(const D3D12DrawRecord* dr)
{
    /* ON by default (RSX_CUBE_TEX=0 to disable). This was off while the cube path
     * cost 2262 PSO misses per 20 frames and 0.38 fps -- both caused by inline
     * fragment-program constants baking into the shader source. With those
     * constants hoisted into b1 the cube path costs 0 PSO misses, and with the
     * per-face stride fixed (each face is a whole mip pyramid, not one mip-0
     * image) all six faces decode as clean environment art. */
    static int en = -1;
    if (en < 0) { const char* e = getenv("RSX_CUBE_TEX"); en = e ? atoi(e) : 1; }
    if (!en) return 0;
    u32 m = 0;
    for (int u = 0; u < 16; u++) if (dr->tex[u].set && dr->tex[u].cube) m |= 1u << u;
    return m;
}

/* Which of a draw's texture units use unnormalized coordinates, with dimensions. */
static u32 dr_unnorm_units(const D3D12DrawRecord* dr, u32 dim[16][3])
{
    u32 mask = 0;
    for (int u = 0; u < (int)(sizeof(dr->tex) / sizeof(dr->tex[0])); u++) {
        dim[u][0] = dim[u][1] = dim[u][2] = 0;
        if (!dr->tex[u].set || !(dr->tex[u].fmt & 0x40) || !dr->tex[u].w || !dr->tex[u].h)
            continue;
        mask |= 1u << u;
        dim[u][0] = dr->tex[u].w;
        dim[u][1] = dr->tex[u].h;
        dim[u][2] = 1;
    }
    return mask;
}

/* Per-FP microcode metadata cache: avoids scanning the same guest fragment
 * program 10+ times per draw (for sampled/gamma/expand units, code size,
 * code hash, and inline constant offsets). Validated via head+tail instruction
 * words so in-place shader overwrites are caught immediately; inline constant
 * values themselves are ALWAYS read fresh from vm_base at the cached offsets. */
typedef struct {
    u32 fp_addr;
    u32 off;
    u32 usz;
    u32 code_hash;
    u32 head[4];
    u32 mid[3];
    u32 tail;
    u16 sampled_units;
    u16 gamma_units;
    u16 expand_units;
    u16 nconsts;
    u16 const_offs[255];
} FpMetaEntry;
#define FP_META_CACHE 512u
static FpMetaEntry s_fp_meta[FP_META_CACHE];

static const FpMetaEntry* fp_meta_get(u32 fp_addr)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!fp_addr || !vm_base) return NULL;
    u32 off = cellGcmResolveLocated((fp_addr & 0x3u) == 1, fp_addr & ~0x3u);
    if (off == 0xFFFFFFFFu) return NULL;
    const u8* p = vm_base + off;
    u32 h0, h1, h2, h3;
    memcpy(&h0, p + 0, 4); memcpy(&h1, p + 4, 4);
    memcpy(&h2, p + 8, 4); memcpy(&h3, p + 12, 4);
    u32 slot = ((off >> 4) ^ (fp_addr * 2654435761u >> 16)) & (FP_META_CACHE - 1u);
    FpMetaEntry* e = &s_fp_meta[slot];
    if (e->usz && e->off == off && e->fp_addr == fp_addr &&
        e->head[0] == h0 && e->head[1] == h1 && e->head[2] == h2 && e->head[3] == h3) {
        u32 tl, m0, m1, m2;
        memcpy(&tl, p + e->usz - 16u, 4);
        memcpy(&m0, p + ((e->usz >> 2) & ~3u), 4);
        memcpy(&m1, p + ((e->usz >> 1) & ~3u), 4);
        memcpy(&m2, p + (((e->usz * 3u) >> 2) & ~3u), 4);
        if (tl == e->tail && m0 == e->mid[0] && m1 == e->mid[1] && m2 == e->mid[2])
            return e;
    }
    static const u8 all_ones[16] = {15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
    u32 usz = rsx_fp_program_size(p, 65536);
    if (usz < 16) usz = 16;
    e->fp_addr = fp_addr;
    e->off = off;
    e->usz = usz;
    e->code_hash = rsx_fp_code_hash(p, 65536);
    e->head[0] = h0; e->head[1] = h1; e->head[2] = h2; e->head[3] = h3;
    memcpy(&e->mid[0], p + ((usz >> 2) & ~3u), 4);
    memcpy(&e->mid[1], p + ((usz >> 1) & ~3u), 4);
    memcpy(&e->mid[2], p + (((usz * 3u) >> 2) & ~3u), 4);
    memcpy(&e->tail, p + usz - 16u, 4);
    e->sampled_units = (u16)rsx_fp_texture_units(p, 65536);
    e->gamma_units   = (u16)rsx_fp_texture_gamma_units(p, 65536, all_ones);
    e->expand_units  = (u16)rsx_fp_texture_expand_units(p, 65536, all_ones);
    /* Walk once to record inline-constant byte offsets for O(nconsts) extraction. */
    u32 nc = 0;
    for (u32 o = 0; o + 16 <= usz; ) {
        u32 w0 = rsx_fp_read_word(p + o);
        u32 w1 = rsx_fp_read_word(p + o + 4);
        u32 w2 = rsx_fp_read_word(p + o + 8);
        u32 w3 = rsx_fp_read_word(p + o + 12);
        o += 16;
        if (!(w2 & (1u << 31)) && ((w1 & 3u) == 2 || (w2 & 3u) == 2 || (w3 & 3u) == 2)) {
            if (nc < 255u && o + 16 <= 65536u) e->const_offs[nc++] = (u16)o;
            o += 16;
        }
        if (w0 & 1u) break;
    }
    e->nconsts = (u16)nc;
    return e;
}

#define PSO_HINT_SIZE 4096u
static u16 s_pso_hint[PSO_HINT_SIZE];   /* index+1 into s_d3d.vp_fp[] */

#define PSO_ASYNC_WORKERS 4
#define PSO_ASYNC_CAP     512u
#define PSO_WARM_LOAD_BUDGET_PER_FRAME 6u

typedef struct {
    int slot;
    int gpu_fetch;
    u32 fp_addr;
    u32 uhash;
    int vs_idx;
    char* hlsl;
    ID3DBlob* vsb;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd;
} PsoAsyncJob;

static CRITICAL_SECTION   s_pso_q_cs;
static CONDITION_VARIABLE s_pso_q_cv;
static CONDITION_VARIABLE s_pso_done_cv;
static PsoAsyncJob        s_pso_q[PSO_ASYNC_CAP];
static u32                s_pso_q_head = 0;
static u32                s_pso_q_tail = 0;
static u32                s_pso_q_count = 0;
static HANDLE             s_pso_workers[PSO_ASYNC_WORKERS];
static volatile LONG      s_pso_pool_started = 0;
static volatile LONG      s_pso_pool_stop = 0;
static HANDLE             s_cache_flush_thread = NULL;
static HANDLE             s_cache_flush_evt = NULL;
static volatile LONG      s_cache_flush_stop = 0;
static u32                s_frame_sync_pso_loads = 0;

static int pso_async_enabled(void)
{
    static int s_on = -1;
    if (s_on < 0) {
        const char* e = getenv("PS3RECOMP_ASYNC_PSO");
        s_on = (e && *e && atoi(e) == 0) ? 0 : 1;
    }
    return s_on;
}

static void pso_fill_input_layout(D3D12_GRAPHICS_PIPELINE_STATE_DESC* pd,
                                  D3D12_INPUT_ELEMENT_DESC il[16], int gpu_fetch)
{
    if (gpu_fetch) {
        pd->InputLayout.pInputElementDescs = NULL;
        pd->InputLayout.NumElements = 0;
    } else {
        for (int _i = 0; _i < 16; _i++) {
            il[_i].SemanticName = "ATTR";
            il[_i].SemanticIndex = _i;
            il[_i].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            il[_i].InputSlot = 0;
            il[_i].AlignedByteOffset = (UINT)(_i * 16);
            il[_i].InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
            il[_i].InstanceDataStepRate = 0;
        }
        pd->InputLayout.pInputElementDescs = il;
        pd->InputLayout.NumElements = 16;
    }
}

static DWORD WINAPI pso_async_worker(LPVOID arg)
{
    (void)arg;
    for (;;) {
        EnterCriticalSection(&s_pso_q_cs);
        while (s_pso_q_count == 0 && !__atomic_load_n(&s_pso_pool_stop, __ATOMIC_ACQUIRE))
            SleepConditionVariableCS(&s_pso_q_cv, &s_pso_q_cs, INFINITE);
        if (s_pso_q_count == 0 && __atomic_load_n(&s_pso_pool_stop, __ATOMIC_ACQUIRE)) {
            LeaveCriticalSection(&s_pso_q_cs);
            break;
        }
        PsoAsyncJob job = s_pso_q[s_pso_q_head];
        memset(&s_pso_q[s_pso_q_head], 0, sizeof(job));
        s_pso_q_head = (s_pso_q_head + 1u) % PSO_ASYNC_CAP;
        s_pso_q_count--;
        LeaveCriticalSection(&s_pso_q_cs);

        ID3DBlob* pb = NULL;
        ID3DBlob* err = NULL;
        ID3D12PipelineState* pso = NULL;
        HRESULT hr = E_FAIL;
        if (job.hlsl && job.vsb && s_d3d.device &&
            !__atomic_load_n(&s_pso_pool_stop, __ATOMIC_ACQUIRE)) {
            hr = rsx_compile_guest_shader(job.hlsl, "guest_fp", "ps_5_0", &pb, &err);
            if (err) err->lpVtbl->Release(err);
            if (SUCCEEDED(hr) && pb) {
                D3D12_INPUT_ELEMENT_DESC il[16];
                job.pd.VS.pShaderBytecode = job.vsb->lpVtbl->GetBufferPointer(job.vsb);
                job.pd.VS.BytecodeLength  = job.vsb->lpVtbl->GetBufferSize(job.vsb);
                job.pd.PS.pShaderBytecode = pb->lpVtbl->GetBufferPointer(pb);
                job.pd.PS.BytecodeLength  = pb->lpVtbl->GetBufferSize(pb);
                pso_fill_input_layout(&job.pd, il, job.gpu_fetch);
                hr = rsx_pso_cache_create_graphics(s_d3d.device, &job.pd, &pso);
                if (SUCCEEDED(hr) && pso) {
                    rdoc_name((ID3D12Object*)pso, "pso fp 0x%08X ucode %08X vs %d",
                              job.fp_addr, job.uhash, job.vs_idx);
                } else {
                    pso = NULL;
                }
            }
        }
        if (pb) pb->lpVtbl->Release(pb);
        if (job.vsb) job.vsb->lpVtbl->Release(job.vsb);
        free(job.hlsl);

        EnterCriticalSection(&s_pso_q_cs);
        if (job.slot >= 0 && job.slot < VP_FP_CACHE) {
            VPFPEntry* e = &s_d3d.vp_fp[job.slot];
            if (pso) {
                __atomic_store_n(&e->pso, pso, __ATOMIC_RELEASE);
                __atomic_store_n(&e->failed, 0, __ATOMIC_RELEASE);
            } else {
                __atomic_store_n(&e->pso, NULL, __ATOMIC_RELEASE);
                __atomic_store_n(&e->failed, 1, __ATOMIC_RELEASE);
            }
            __atomic_store_n(&e->compiling, 0, __ATOMIC_RELEASE);
        }
        WakeAllConditionVariable(&s_pso_done_cv);
        LeaveCriticalSection(&s_pso_q_cs);
    }
    return 0;
}

static DWORD WINAPI cache_flush_worker(LPVOID arg)
{
    (void)arg;
    while (!__atomic_load_n(&s_cache_flush_stop, __ATOMIC_ACQUIRE)) {
        if (WaitForSingleObject(s_cache_flush_evt, INFINITE) != WAIT_OBJECT_0)
            continue;
        if (__atomic_load_n(&s_cache_flush_stop, __ATOMIC_ACQUIRE))
            break;
        rsx_dxbc_maybe_flush();
        rsx_pso_cache_maybe_flush();
    }
    return 0;
}

static void d3d12_async_pso_start(void)
{
    if (!s_d3d.device) return;
    if (InterlockedCompareExchange(&s_pso_pool_started, 1, 0) != 0) return;
    InitializeCriticalSection(&s_pso_q_cs);
    InitializeConditionVariable(&s_pso_q_cv);
    InitializeConditionVariable(&s_pso_done_cv);
    s_pso_q_head = s_pso_q_tail = s_pso_q_count = 0;
    __atomic_store_n(&s_pso_pool_stop, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&s_cache_flush_stop, 0, __ATOMIC_RELEASE);

    if (pso_async_enabled()) {
        for (int i = 0; i < PSO_ASYNC_WORKERS; i++) {
            s_pso_workers[i] = CreateThread(NULL, 2u * 1024u * 1024u, pso_async_worker, NULL, 0, NULL);
            if (s_pso_workers[i])
                SetThreadPriority(s_pso_workers[i], THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    s_cache_flush_evt = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (s_cache_flush_evt) {
        s_cache_flush_thread = CreateThread(NULL, 1024u * 1024u, cache_flush_worker, NULL, 0, NULL);
        if (s_cache_flush_thread)
            SetThreadPriority(s_cache_flush_thread, THREAD_PRIORITY_BELOW_NORMAL);
    }
}

static void d3d12_request_cache_flush(void)
{
    if (s_cache_flush_evt)
        SetEvent(s_cache_flush_evt);
    else if (s_d3d.device) {
        rsx_dxbc_maybe_flush();
        rsx_pso_cache_maybe_flush();
    }
}

static void d3d12_async_pso_shutdown(void)
{
    if (InterlockedCompareExchange(&s_pso_pool_started, 0, 0) == 0) return;
    __atomic_store_n(&s_pso_pool_stop, 1, __ATOMIC_RELEASE);
    EnterCriticalSection(&s_pso_q_cs);
    WakeAllConditionVariable(&s_pso_q_cv);
    WakeAllConditionVariable(&s_pso_done_cv);
    LeaveCriticalSection(&s_pso_q_cs);

    for (int i = 0; i < PSO_ASYNC_WORKERS; i++) {
        if (s_pso_workers[i]) {
            WaitForSingleObject(s_pso_workers[i], INFINITE);
            CloseHandle(s_pso_workers[i]);
            s_pso_workers[i] = NULL;
        }
    }

    EnterCriticalSection(&s_pso_q_cs);
    while (s_pso_q_count > 0) {
        PsoAsyncJob job = s_pso_q[s_pso_q_head];
        memset(&s_pso_q[s_pso_q_head], 0, sizeof(job));
        s_pso_q_head = (s_pso_q_head + 1u) % PSO_ASYNC_CAP;
        s_pso_q_count--;
        if (job.vsb) job.vsb->lpVtbl->Release(job.vsb);
        free(job.hlsl);
        if (job.slot >= 0 && job.slot < VP_FP_CACHE)
            __atomic_store_n(&s_d3d.vp_fp[job.slot].compiling, 0, __ATOMIC_RELEASE);
    }
    WakeAllConditionVariable(&s_pso_done_cv);
    LeaveCriticalSection(&s_pso_q_cs);

    if (s_cache_flush_thread) {
        __atomic_store_n(&s_cache_flush_stop, 1, __ATOMIC_RELEASE);
        if (s_cache_flush_evt) SetEvent(s_cache_flush_evt);
        WaitForSingleObject(s_cache_flush_thread, INFINITE);
        CloseHandle(s_cache_flush_thread);
        s_cache_flush_thread = NULL;
    }
    if (s_cache_flush_evt) {
        CloseHandle(s_cache_flush_evt);
        s_cache_flush_evt = NULL;
    }
    DeleteCriticalSection(&s_pso_q_cs);
    InterlockedExchange(&s_pso_pool_started, 0);
}

static int vp_fp_alloc_slot(void)
{
    if (s_d3d.vp_fp_n < VP_FP_CACHE)
        return s_d3d.vp_fp_n++;

    int ev = -1;
    u64 oldest = ~(u64)0;
    for (int i = 0; i < VP_FP_CACHE; i++) {
        if (__atomic_load_n(&s_d3d.vp_fp[i].compiling, __ATOMIC_ACQUIRE)) continue;
        if (s_d3d.vp_fp[i].last_frame == s_d3d.frame_count) continue;
        if (ev < 0 || s_d3d.vp_fp[i].last_frame < oldest) {
            oldest = s_d3d.vp_fp[i].last_frame;
            ev = i;
        }
    }
    if (ev < 0) {
        for (int i = 0; i < VP_FP_CACHE; i++) {
            if (__atomic_load_n(&s_d3d.vp_fp[i].compiling, __ATOMIC_ACQUIRE)) continue;
            if (ev < 0 || s_d3d.vp_fp[i].last_frame < oldest) {
                oldest = s_d3d.vp_fp[i].last_frame;
                ev = i;
            }
        }
    }
    if (ev < 0) return -1;
    d3d12_defer_release_pso(s_d3d.vp_fp[ev].pso);
    memset(&s_d3d.vp_fp[ev], 0, sizeof(s_d3d.vp_fp[ev]));
    memset(s_pso_hint, 0, sizeof s_pso_hint);
    return ev;
}

static ID3D12PipelineState* vp_fp_resolve_entry(VPFPEntry* e, int allow_async)
{
    e->last_frame = s_d3d.frame_count;
    if (__atomic_load_n(&e->compiling, __ATOMIC_ACQUIRE)) {
        if (allow_async) return PSO_ASYNC_PENDING;
        if (InterlockedCompareExchange(&s_pso_pool_started, 0, 0) != 0) {
            EnterCriticalSection(&s_pso_q_cs);
            while (__atomic_load_n(&e->compiling, __ATOMIC_ACQUIRE))
                SleepConditionVariableCS(&s_pso_done_cv, &s_pso_q_cs, INFINITE);
            LeaveCriticalSection(&s_pso_q_cs);
        }
    }
    if (__atomic_load_n(&e->failed, __ATOMIC_ACQUIRE))
        return NULL;
    return __atomic_load_n(&e->pso, __ATOMIC_ACQUIRE);
}

static ID3D12PipelineState* vp_get_fp_pso(int vs_idx, u32 fp_addr, u32 blend, int nrt,
                                          DXGI_FORMAT rtfmt, u32 ctrl, u32 cmask, u32 cull,
                                          u32 cube_mask, u32 unnorm_mask, const u32 unnorm_dim[16][3], u64 zs,
                                          const u8 gamma_in[16], const u8 expand_in[16],
                                          const rsx_fp_shadow_desc shadow_in[16],
                                          u32 srgb_out, u32 alpha_func,
                                          int depth_bias, float slope_bias, int gpu_fetch,
                                          const FpMetaEntry* meta_opt, int allow_async)
{
    if (nrt < 0) nrt = 0; if (nrt > 4) nrt = 4;   /* 0: a depth-only pass */
    if (rtfmt == 0) rtfmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    if (slope_bias == 0.0f) slope_bias = 0.0f;
    u32 slope_bias_bits = 0;
    memcpy(&slope_bias_bits, &slope_bias, sizeof slope_bias_bits);
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveOffset(u32);
    if (!fp_addr || !vm_base) return NULL;
    { static int _off=-1; if(_off<0)_off=getenv("FP_OFF")?1:0; if(_off) return NULL; }
    /* Resolve the VS: the draw's cached per-VP blob (GPU-fetch or CPU-decoded), else the primary. */
    ID3DBlob* vsb = NULL; u32 vs_hash = 0;
    if (vs_idx >= 0 && vs_idx < __atomic_load_n(&s_d3d.vp_vs_n, __ATOMIC_ACQUIRE)) {
        vsb = gpu_fetch ? s_d3d.vp_vs[vs_idx].vs_gf : s_d3d.vp_vs[vs_idx].vs;
        vs_hash = s_d3d.vp_vs[vs_idx].hash;
    }
    if (gpu_fetch) {
        if (!vsb) return NULL;
    } else if (!vsb) {
        vsb = s_d3d.vp_vs_blob; vs_idx = -1;
    }
    if (!vsb) return NULL;

    const FpMetaEntry* meta = meta_opt ? meta_opt : fp_meta_get(fp_addr);
    if (!meta) return NULL;
    const u32 off = meta->off;
    cube_mask &= meta->sampled_units;

    /* Filter gamma, expand, and shadow masks to only units sampled by this
     * program so stale bindings on unused texture units do not fragment the PSO cache. */
    u8 gamma_masks[16] = {0};
    u8 expand_masks[16] = {0};
    rsx_fp_shadow_desc shadow[16];
    memset(shadow, 0, sizeof shadow);
    u32 gamma_units = 0, expand_units = 0, shadow_units = 0;
    if (gamma_in && meta->gamma_units) {
        u32 gm = meta->gamma_units;
        for (int _u = 0; _u < 16; _u++)
            if ((gm & (1u << _u)) && gamma_in[_u]) {
                gamma_masks[_u] = gamma_in[_u];
                gamma_units |= (1u << _u);
            }
    }
    if (expand_in && meta->expand_units) {
        u32 em = meta->expand_units;
        for (int _u = 0; _u < 16; _u++)
            if ((em & (1u << _u)) && expand_in[_u]) {
                expand_masks[_u] = expand_in[_u];
                expand_units |= (1u << _u);
            }
    }
    if (shadow_in && meta->sampled_units) {
        u32 sampled = meta->sampled_units;
        for (int _u = 0; _u < 16; _u++) {
            if ((sampled & (1u << _u)) && shadow_in[_u].enabled == 1) {
                shadow[_u] = shadow_in[_u];
                shadow_units |= (1u << _u);
            }
        }
    }

    /* Content hash: inline constants are hoisted into b1 (fp_constants[]), so
     * key on the instruction bytes only (cached in meta). */
    u32 uhash;
    {
        static int consts_inline = -1;
        if (consts_inline < 0) { const char* e = getenv("FP_CONSTBUF");
                                 consts_inline = (e && e[0] == '0') ? 1 : 0; }
        if (consts_inline) {
            u32 usz = meta->usz ? meta->usz : 64u;
            s_perf_pso_hashbytes += (int)usz;
            uhash = 2166136261u;
            const u8* up = vm_base + off;
            for (u32 i = 0; i < usz; i++) { uhash ^= up[i]; uhash *= 16777619u; }
        } else {
            uhash = meta->code_hash;
        }
    }

    s_perf_pso_calls++;
    const u32 pso_hk = (uhash ^ ((u32)vs_idx * 2654435761u) ^ blend ^ ((u32)nrt << 20)
                      ^ ((u32)rtfmt << 12) ^ (u32)zs ^ (u32)(zs >> 32) ^ (cull << 5)
                      ^ (cmask << 9) ^ (cube_mask << 16) ^ alpha_func ^ (srgb_out << 24)
                      ^ (u32)depth_bias ^ slope_bias_bits ^ ((u32)(gpu_fetch ? 1u : 0u) << 27))
                      & (PSO_HINT_SIZE - 1u);
    {
        u32 hi = s_pso_hint[pso_hk];
        if (hi > 0 && (int)(hi - 1u) < s_d3d.vp_fp_n) {
            VPFPEntry* e = &s_d3d.vp_fp[hi - 1u];
            if ((e->pso || __atomic_load_n(&e->compiling, __ATOMIC_ACQUIRE) ||
                 __atomic_load_n(&e->failed, __ATOMIC_ACQUIRE)) &&
                e->ucode_hash == uhash && e->vs_idx == vs_idx && e->vs_hash == vs_hash &&
                (vs_idx >= 0 || e->gen == s_d3d.vp_gen) &&
                e->gpu_fetch == (u8)(gpu_fetch ? 1u : 0u) &&
                e->blend == blend && e->nrt == nrt && e->rtfmt == (u32)rtfmt &&
                e->ctrl == ctrl && e->cmask == cmask && e->cull == cull &&
                e->cube_mask == cube_mask && e->zs == zs &&
                e->srgb_out == srgb_out && e->alpha_func == alpha_func &&
                e->depth_bias == depth_bias && e->slope_bias_bits == slope_bias_bits &&
                e->unnorm_mask == unnorm_mask &&
                memcmp(e->gamma_masks, gamma_masks, 16) == 0 &&
                memcmp(e->expand_masks, expand_masks, 16) == 0 &&
                memcmp(e->shadow, shadow, sizeof shadow) == 0 &&
                (!unnorm_mask || memcmp(e->unnorm_dim, unnorm_dim, sizeof(e->unnorm_dim)) == 0)) {
                return vp_fp_resolve_entry(e, allow_async);
            }
        }
    }
    for (int i = 0; i < s_d3d.vp_fp_n; i++)
        if ((!s_d3d.vp_fp[i].pso &&
             !__atomic_load_n(&s_d3d.vp_fp[i].compiling, __ATOMIC_ACQUIRE) &&
             !__atomic_load_n(&s_d3d.vp_fp[i].failed, __ATOMIC_ACQUIRE)) ||
            s_d3d.vp_fp[i].ucode_hash != uhash) continue;   /* cheap reject first */
        else if (s_d3d.vp_fp[i].vs_idx == vs_idx &&
            s_d3d.vp_fp[i].vs_hash == vs_hash &&
            (vs_idx >= 0 || s_d3d.vp_fp[i].gen == s_d3d.vp_gen) &&
            s_d3d.vp_fp[i].gpu_fetch == (u8)(gpu_fetch ? 1u : 0u) &&
            s_d3d.vp_fp[i].blend == blend && s_d3d.vp_fp[i].nrt == nrt &&
            s_d3d.vp_fp[i].rtfmt == (u32)rtfmt && s_d3d.vp_fp[i].ctrl == ctrl &&
            s_d3d.vp_fp[i].ucode_hash == uhash && s_d3d.vp_fp[i].cmask == cmask &&
            s_d3d.vp_fp[i].cull == cull &&
            s_d3d.vp_fp[i].cube_mask == cube_mask && s_d3d.vp_fp[i].zs == zs &&
            s_d3d.vp_fp[i].srgb_out == srgb_out &&
            s_d3d.vp_fp[i].alpha_func == alpha_func &&
            s_d3d.vp_fp[i].depth_bias == depth_bias &&
            s_d3d.vp_fp[i].slope_bias_bits == slope_bias_bits &&
            memcmp(s_d3d.vp_fp[i].gamma_masks, gamma_masks, 16) == 0 &&
            memcmp(s_d3d.vp_fp[i].expand_masks, expand_masks, 16) == 0 &&
            memcmp(s_d3d.vp_fp[i].shadow, shadow, sizeof shadow) == 0 &&
            s_d3d.vp_fp[i].unnorm_mask == unnorm_mask &&
            (!unnorm_mask || memcmp(s_d3d.vp_fp[i].unnorm_dim, unnorm_dim, sizeof(s_d3d.vp_fp[i].unnorm_dim)) == 0)) {
            s_pso_hint[pso_hk] = (u16)(i + 1);
            return vp_fp_resolve_entry(&s_d3d.vp_fp[i], allow_async);
        }
    s_perf_pso_miss++;      /* falls through to a full decompile + D3DCompile */
    /* PSOMISSDBG=1: on a miss, name the key field that differs from an existing
     * entry for the same program. "the cache misses" is not actionable; "it
     * misses on ucode_hash" is. */
    /* HASHDBG=1: how many DISTINCT ucode hashes each program produces. Inline
     * constants are patched into the shader bytes, so a program whose constants
     * animate yields a new hash -- and a new pipeline -- every time. */
    { static int hd = -1;
      if (hd < 0) { const char* e = getenv("HASHDBG"); hd = e ? atoi(e) : 0; }
      if (hd) { static u32 fps[32]; static u32 cnt[32]; static int nf = 0;
        int idx = -1;
        for (int i = 0; i < nf; i++) if (fps[i] == fp_addr) idx = i;
        if (idx < 0 && nf < 32) { idx = nf++; fps[idx] = fp_addr; cnt[idx] = 0; }
        if (idx >= 0) { cnt[idx]++;
          if ((cnt[idx] % 200) == 0)
            fprintf(stderr, "[HASHDBG] fp=0x%X has produced %u distinct compiles%c",
                    fp_addr, cnt[idx], 10); } } }
    { static int md = -1;
      if (md < 0) { const char* e = getenv("PSOMISSDBG"); md = e ? atoi(e) : 0; }
      if (md) { static int n = 0;
        for (int i = 0; i < s_d3d.vp_fp_n && n < 12; i++) {
            VPFPEntry* q = &s_d3d.vp_fp[i];
            if (q->fp_addr != fp_addr) continue;
            n++;
            fprintf(stderr, "[PSOMISS] fp=0x%X differs:%s%s%s%s%s%s%s%s%c", fp_addr,
                    q->vs_idx != vs_idx        ? " vs_idx"     : "",
                    q->vs_hash != vs_hash      ? " vs_hash"    : "",
                    (vs_idx < 0 && q->gen != s_d3d.vp_gen) ? " gen"        : "",
                    q->blend != blend          ? " blend"      : "",
                    q->nrt != nrt              ? " nrt"        : "",
                    q->rtfmt != (u32)rtfmt     ? " rtfmt"      : "",
                    q->ucode_hash != uhash     ? " ucode_hash" : "",
                    q->cube_mask != cube_mask  ? " cube_mask"  : "", 10);
            break;
        } } }
    /* CUBEKEYDBG=1: which (program, cube mask) pairs are being compiled. If one
     * program shows several masks, the mask is unstable and is the reason the
     * pipeline cache thrashes with cube support on. */
    { static int ck = -1;
      if (ck < 0) { const char* e = getenv("CUBEKEYDBG"); ck = e ? atoi(e) : 0; }
      if (ck) { static u32 seen[64][2]; static int ns = 0; int known = 0;
        for (int i = 0; i < ns; i++)
            if (seen[i][0] == fp_addr && seen[i][1] == cube_mask) known = 1;
        if (!known && ns < 64) { seen[ns][0] = fp_addr; seen[ns][1] = cube_mask; ns++;
            fprintf(stderr, "[CUBEKEY] fp=0x%X cube_mask=0x%X (distinct pairs=%d)%c",
                    fp_addr, cube_mask, ns, 10); } } }
    static char hlsl[RSX_FP_HLSL_BUFFER_SIZE];
    /* The third parameter is the SET_SHADER_CONTROL word; its 0x40 bit picks
     * the export registers (r0/r2/r3/r4 for 32-bit, h0/h4/h6/h8 for 16-bit).
     * Each draw records that bit (fp_ctrl, also part of the pipeline key), so
     * pass it rather than letting the decompiler guess from "was r0 written".
     * The guess fails on a program that uses r0 as a temp and exports through
     * h0: God of War HD's 2x-AA resolve computes (B-A)/2 in r0 and the average
     * in h0, and with r0 exported every 3D frame came out black. The depth
     * export bits come with it: the same resolve writes the scene depth it
     * reads from the AA depth surface into the resolved one, and without them
     * it wrote the quad's own depth there, so every depth-tested pass after it
     * (shadows, fog, rain, glows) was rejected.
     * RSX_FP_CTRL_AUTO=1 restores the guess. */
    static int ctrl_auto = -1;
    if (ctrl_auto < 0) ctrl_auto = getenv("RSX_FP_CTRL_AUTO") ? 1 : 0;
    u32 fp_ctrl = ctrl_auto ? RSX_FP_CTRL_AUTO : ctrl;
    u32 nconsts = 0;
    ID3D12PipelineState* pso = NULL;
    const double _tfp0 = perf_on() ? perf_now() : 0.0;
    int n = rsx_fp_decompile_buffered_shadow_color_expand_ex(
        vm_base + off, 65536, fp_ctrl, cube_mask,
        shadow_units ? shadow : NULL,
        gamma_units ? gamma_masks : NULL,
        expand_units ? expand_masks : NULL,
        hlsl, sizeof(hlsl), &nconsts);
    if (n <= 0 && shadow_units) {
        n = rsx_fp_decompile_buffered_shadow_color_expand_ex(
            vm_base + off, 65536, fp_ctrl, cube_mask, NULL,
            gamma_units ? gamma_masks : NULL,
            expand_units ? expand_masks : NULL,
            hlsl, sizeof(hlsl), &nconsts);
    }
    if (_tfp0 > 0.0) { s_perf_fp_dec_s += perf_now() - _tfp0; s_perf_fp_dec_n++; }
    if (n <= 0) {
        static int _e=0;
        if (PS3_LOG_FIRST(_e, 16)) printf("[FP] decompile fail (fp=0x%08X)\n", fp_addr);
        goto cache_store;
    }
    if (unnorm_mask) {
        rsx_fp_apply_unnorm_scale(hlsl, sizeof(hlsl), unnorm_mask, (const u32 (*)[3])unnorm_dim, cube_mask, 0);
    }
    if (s_d3d.res_den > 0u && s_d3d.res_num != s_d3d.res_den) {
        /* Scale WPOS back to guest pixel coordinates via fp_alpha.w (1 / scale). */
        static const char old_wpos[] =
            "#define _rsx_wpos(p) float4((p).x + fp_alpha.z, "
            "(fp_alpha.y != 0.0 ? fp_alpha.y - (p).y : (p).y) + fp_alpha.z, (p).z, (p).w)";
        static const char new_wpos[] =
            "#define _rsx_wpos(p) float4(((p).x + fp_alpha.z) * fp_alpha.w, "
            "(fp_alpha.y != 0.0 ? fp_alpha.y - (p).y * fp_alpha.w : (p).y * fp_alpha.w) + fp_alpha.z * fp_alpha.w, (p).z, (p).w)";
        char* wp = strstr(hlsl, old_wpos);
        if (wp) {
            size_t old_len = sizeof(old_wpos) - 1;
            size_t new_len = sizeof(new_wpos) - 1;
            size_t tail = strlen(wp + old_len) + 1;
            if ((size_t)(wp - hlsl) + new_len + tail <= sizeof(hlsl)) {
                memmove(wp + new_len, wp + old_len, tail);
                memcpy(wp, new_wpos, new_len);
            }
        }
        /* Unnormalized shadow samplers divide by guest dims, not scaled GetDimensions(). */
        if (shadow_units) {
            for (u32 su = 0; su < 16; su++) {
                if (!((shadow_units >> su) & 1u) || !shadow[su].enabled || !shadow[su].unnormalized) continue;
                u32 sw = unnorm_dim[su][0], sh = unnorm_dim[su][1];
                if (!rsx_should_scale_rt(sw, sh)) continue;
                char fn_hdr[48];
                snprintf(fn_hdr, sizeof(fn_hdr), "float4 _rsx_shadow%u(", su);
                char* fpos = strstr(hlsl, fn_hdr);
                if (!fpos) continue;
                static const char old_uv[] = "float2 uv = coordinate.xy / size;";
                char* uv_at = strstr(fpos, old_uv);
                if (!uv_at) continue;
                char* f_end = strstr(fpos, "\n}\n");
                if (f_end && uv_at > f_end) continue;
                char new_uv[96];
                snprintf(new_uv, sizeof(new_uv), "float2 uv = coordinate.xy / float2(%u.0, %u.0);", sw, sh);
                size_t old_len = sizeof(old_uv) - 1;
                size_t new_len = strlen(new_uv);
                size_t tail = strlen(uv_at + old_len) + 1;
                if ((size_t)(uv_at - hlsl) + new_len + tail <= sizeof(hlsl)) {
                    memmove(uv_at + new_len, uv_at + old_len, tail);
                    memcpy(uv_at, new_uv, new_len);
                }
            }
        }
    }
    if (srgb_out) {
        rsx_fp_apply_srgb_output(hlsl, sizeof(hlsl));
    }
    if (alpha_func) {
        rsx_fp_apply_alpha_test_buffered(hlsl, sizeof(hlsl), alpha_func);
    }
    /* FP_LIST=1: every program the title actually compiles, with its size. A
     * fragment program that hangs the GPU shows up here as an implausible
     * instruction count long before it shows up as a TDR. */
    { static int fl = -1; if (fl < 0) fl = getenv("FP_LIST") ? 1 : 0;
      if (fl) fprintf(stderr, "[FPLIST] fp=0x%08X instrs=%d hlsl=%u bytes%c",
                      fp_addr, n, (unsigned)strlen(hlsl), 10); }
    /* FP_DUMP=<n>: the first n compiled programs (1 = the old default of 4). */
    if (getenv("FP_DUMP")) { static int _d=0, _cap=-1;
      if (_cap < 0) { _cap = atoi(getenv("FP_DUMP")); if (_cap <= 1) _cap = 4; }
      if (PS3_LOG_FIRST(_d, _cap)) {
        FILE* f = fopen("fp_dump.hlsl", _d==1 ? "w" : "a");
        if (f) {
            const u8* uc = vm_base + off;
            fprintf(f, "/* fp_addr=0x%08X vmoff=0x%08X raw:", fp_addr, off);
            for (int _b = 0; _b < 32; _b++) fprintf(f, " %02X", uc[_b]);
            fprintf(f, " */\n%s\n", hlsl); fclose(f);
        } } }

    /* FP_PICK=<hex fp_addr>: write just that program, whatever order it compiles
     * in. fp_dump.hlsl keeps only the first four, same trap as vp2_dump.hlsl. */
    { static const char* fpk = (const char*)1; static u32 wantf = 0; static int done = 0;
      if (fpk == (const char*)1) { fpk = getenv("FP_PICK");
                                   wantf = fpk ? (u32)strtoul(fpk, NULL, 16) : 0; }
      if (wantf && !done && fp_addr == wantf) { done = 1;
          FILE* f = fopen("duck_fp.hlsl", "w");
          if (f) { fprintf(f, "/* fp_addr=0x%08X, %d instrs */%s", fp_addr, n, hlsl);
                   fclose(f); }
          fprintf(stderr, "[DUCKFP] wrote duck_fp.hlsl (fp=0x%08X, %d instrs)%c",
                  fp_addr, n, 10);
      } }

    /* Debug FP_ONE=<hex fp_addr>: force that program's colour output to
     * all-ones (e.g. wave's colour-detect -> full mask -> island borders
     * everywhere -> the water sim must visibly radiate if it works). */
    { const char* f1 = getenv("FP_ONE");
      if (f1 && (u32)strtoul(f1, NULL, 16) == fp_addr) {
          /* Match the assignment, not one exact spelling of it: the final
           * register is r[N] for some programs and h[N] for others, and the old
           * fixed "= r[0];" anchor silently did nothing for every h[] shader --
           * so this switch appeared to have no effect and was useless for
           * identifying which program draws what. Rewrite the expression with a
           * proper length-changing splice. */
          char* rp = strstr(hlsl, "_po.c0 = ");
          if (rp) {
              char* semi = strchr(rp, ';');
              if (semi) {
                  static const char rep[] = "_po.c0 = (1.0).xxxx";
                  size_t oldlen = (size_t)(semi - rp), newlen = sizeof(rep) - 1;
                  size_t tail = strlen(semi) + 1;
                  if ((rp - hlsl) + newlen + tail < sizeof(hlsl)) {
                      memmove(rp + newlen, semi, tail);
                      memcpy(rp, rep, newlen);
                  }
                  (void)oldlen;
              }
          }
      } }
    /* FP_TEX=1: make every program output its unit-0 texture sample verbatim.
     * Separates "the texture is wrong" from "the shading tints it" in one run,
     * without having to identify which program draws which surface first. */
    /* FP_SHOW=<hlsl expr>: replace a program's colour output with an arbitrary
     * expression (e.g. FP_SHOW=h[1]) so an intermediate register can be looked
     * at directly. Restrict with FP_TEX_FP=<hex>. Reading a 69-instruction
     * shader to guess which term carries a bad value is slower and less certain
     * than displaying the terms. */
    /* FP_KILL=<hex fp_addr>: make that program discard every fragment, so what
     * it covers becomes visible. Distinguishes "this surface shades black" from
     * "this surface is correct and something else is missing behind it". */
    { const char* kf = getenv("FP_KILL");
      if (kf && (u32)strtoul(kf, NULL, 16) == fp_addr) {
          char* rp = strstr(hlsl, "PSOut _po;");
          if (rp) {
              const char* ins = "discard; ";
              size_t nl = strlen(ins), tail = strlen(rp) + 1;
              if ((size_t)(rp - hlsl) + nl + tail < sizeof(hlsl)) {
                  memmove(rp + nl, rp, tail);
                  memcpy(rp, ins, nl);
                  fprintf(stderr, "[FPKILL] fp=0x%X discards%c", fp_addr, 10);
              }
          }
      } }
    { const char* sh = getenv("FP_SHOW");
      const char* only = getenv("FP_TEX_FP");
      if (sh && (!only || (u32)strtoul(only, NULL, 16) == fp_addr)) {
          char* rp = strstr(hlsl, "_po.c0 = ");
          if (rp) { char* semi = strchr(rp, ';');
            if (semi) {
                char rep[256];
                snprintf(rep, sizeof rep, "_po.c0 = float4((%s).xyz, 1.0)", sh);
                size_t newlen = strlen(rep), tail = strlen(semi) + 1;
                if ((size_t)(rp - hlsl) + newlen + tail < sizeof(hlsl)) {
                    memmove(rp + newlen, semi, tail);
                    memcpy(rp, rep, newlen);
                    fprintf(stderr, "[FPSHOW] fp=0x%X output replaced with %s%c",
                            fp_addr, sh, 10);
                }
            } }
      } }
    if (cube_mask) {
        static int _n = 0; if (PS3_LOG_FIRST(_n, 4))
            fprintf(stderr, "[CUBE] fp=0x%X compiled with cube units mask 0x%X%c",
                    fp_addr, cube_mask, 10);
    }
    /* FP_IDCOLOR=1: give every fragment program a distinct flat colour derived
     * from its address. One frame then shows which program paints which surface,
     * instead of one run per candidate to test them by elimination. */
    if (getenv("FP_IDCOLOR")) {
        char* rp = strstr(hlsl, "_po.c0 = ");
        if (rp) {
            char* semi = strchr(rp, ';');
            if (semi) {
                /* Mix properly: every fp address in a title tends to share low
                 * bits (they all end 0x01/0x81 here), so a single multiply left
                 * one channel constant across all programs and made distinct
                 * shaders look like the same colour. */
                u32 hsh = fp_addr * 2654435761u;
                hsh ^= hsh >> 13; hsh *= 0x5BD1E995u; hsh ^= hsh >> 15;
                /* Force the top bit on in each channel: a hash that happens to
                 * land near black is indistinguishable from "this surface was
                 * never painted", which is the exact question the mode exists
                 * to answer. */
                float cr = (float)(((hsh >> 16) & 0x7F) | 0x80) / 255.0f;
                float cg = (float)(((hsh >>  8) & 0x7F) | 0x80) / 255.0f;
                float cb = (float)(((hsh      ) & 0x7F) | 0x80) / 255.0f;
                char rep[128];
                snprintf(rep, sizeof rep, "_po.c0 = float4(%.3f,%.3f,%.3f,1.0)", cr, cg, cb);
                size_t newlen = strlen(rep), tail = strlen(semi) + 1;
                if ((size_t)(rp - hlsl) + newlen + tail < sizeof(hlsl)) {
                    memmove(rp + newlen, semi, tail);
                    memcpy(rp, rep, newlen);
                    fprintf(stderr, "[FPID] fp=0x%X -> rgb(%.0f,%.0f,%.0f)%c",
                            fp_addr, cr*255, cg*255, cb*255, 10);
                }
            }
        }
    }
    /* FP_TEX=<unit>: output that unit's sample verbatim. FP_TEX_FP=<hex> limits
     * it to one program, so one surface can be inspected without repainting the
     * whole scene. FP_TEX_UV=1 samples with the same texcoord the program uses
     * for that unit rather than tc0. */
    if (getenv("FP_TEX") && (!getenv("FP_TEX_FP") ||
        (u32)strtoul(getenv("FP_TEX_FP"), NULL, 16) == fp_addr)) {
        int _un = atoi(getenv("FP_TEX"));
        if (_un < 0 || _un > 3) _un = 0;
        char* rp = strstr(hlsl, "_po.c0 = ");
        if (rp) {
            char* semi = strchr(rp, ';');
            if (semi) {
                char rep[160];
                /* FP_TEX_UV=1: sample at a fixed centre UV instead of the
                 * interpolated texcoord. If the texture is populated but the
                 * texcoords never arrive, the normal path samples texel (0,0)
                 * -- usually black -- and looks exactly like an empty texture.
                 * This tells the two apart. */
                if (getenv("FP_TEX_UV"))
                    snprintf(rep, sizeof rep,
                             "_po.c0 = rsx_tex%d.Sample(rsx_samp%d, float2(0.5, 0.5))",
                             _un, _un);
                else
                snprintf(rep, sizeof rep,
                         "_po.c0 = rsx_tex%d.Sample(rsx_samp%d, input.tc0.xy * rsx_texscale[%d].xy)",
                         _un, _un, _un);
                size_t newlen = strlen(rep), tail = strlen(semi) + 1;
                fprintf(stderr, "[FP_TEX] program 0x%X rewritten to sample unit %d%c",
                        fp_addr, _un, 10);
                if ((size_t)(rp - hlsl) + newlen + tail < sizeof(hlsl)) {
                    memmove(rp + newlen, semi, tail);
                    memcpy(rp, rep, newlen);
                }
            }
        }
    }
    /* FP_FORCE=1: replace the translated body with solid magenta -- isolates
     * geometry/transform problems from texture/blend problems. */
    if (getenv("FP_FORCE")) {
        char* rp = strstr(hlsl, "return r[0];");
        if (rp) memcpy(rp, "return float4(1,0,1,1)", 23);
    }
    /* Build the scalar/descriptor fields of the graphics PSO once so warm
     * try-load, async worker enqueue, and sync fallback all share identical state. */
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = s_d3d.vp_root_sig;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    { static int _co = -1; if (_co < 0) _co = getenv("CULL_OFF") ? 1 : 0;
      pd.RasterizerState.CullMode = (!_co && (cull & 1u))
          ? ((cull & 2u) ? D3D12_CULL_MODE_FRONT : D3D12_CULL_MODE_BACK)
          : D3D12_CULL_MODE_NONE;
      static int _cfl = -1; if (_cfl < 0) _cfl = getenv("CULL_FLIP") ? 1 : 0;
      pd.RasterizerState.FrontCounterClockwise =
          (((cull & 4u) ? 1 : 0) ^ _cfl) ? TRUE : FALSE; }
    { static int _dc = -1;
      if (_dc < 0) { const char* e = getenv("PS3RECOMP_DEPTH_CLIP"); _dc = (e && *e && atoi(e) == 0) ? 0 : 1; }
      pd.RasterizerState.DepthClipEnable = (_dc && !(cull & 8u)) ? TRUE : FALSE; }
    pd.RasterizerState.DepthBias            = depth_bias;
    pd.RasterizerState.SlopeScaledDepthBias = slope_bias;
    pd.RasterizerState.DepthBiasClamp       = 0.0f;
    pd.BlendState.RenderTarget[0].BlendEnable    = (blend & 1) ? TRUE : FALSE;
    pd.BlendState.RenderTarget[0].SrcBlend       = (blend & 1) ? (D3D12_BLEND)((blend >> 1)  & 0x1F) : D3D12_BLEND_ONE;
    pd.BlendState.RenderTarget[0].DestBlend      = (blend & 1) ? (D3D12_BLEND)((blend >> 6)  & 0x1F) : D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[0].BlendOp        = (blend & 1) ? (D3D12_BLEND_OP)((blend >> 21) & 0x7) : D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].SrcBlendAlpha  = (blend & 1) ? (D3D12_BLEND)((blend >> 11) & 0x1F) : D3D12_BLEND_ONE;
    pd.BlendState.RenderTarget[0].DestBlendAlpha = (blend & 1) ? (D3D12_BLEND)((blend >> 16) & 0x1F) : D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[0].BlendOpAlpha   = (blend & 1) ? (D3D12_BLEND_OP)((blend >> 24) & 0x7) : D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = UINT_MAX;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = (UINT)nrt;
    for (int _r = 0; _r < nrt; _r++) {
        pd.RTVFormats[_r] = rtfmt;
        pd.BlendState.RenderTarget[_r] = pd.BlendState.RenderTarget[0];
    }
    { static int _cf = -1; if (_cf < 0) _cf = getenv("CMASK_FORCE") ? 1 : 0;
      if (_cf) cmask = 0xF; }
    for (int _r = 0; _r < nrt; _r++)
        pd.BlendState.RenderTarget[_r].RenderTargetWriteMask = (UINT8)(cmask & 0xF);
    pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
    {
        D3D12_DEPTH_STENCIL_DESC* ds = &pd.DepthStencilState;
        ds->DepthEnable    = (zs & 1u) ? TRUE : FALSE;
        ds->DepthWriteMask = (zs & 2u) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        ds->DepthFunc      = (D3D12_COMPARISON_FUNC)(((zs >> 2) & 7u) + 1u);
        ds->StencilEnable  = (zs & (1u << 5)) ? TRUE : FALSE;
        ds->StencilReadMask  = (UINT8)(zs >> 32);
        ds->StencilWriteMask = (UINT8)(zs >> 40);
        ds->FrontFace.StencilFunc        = (D3D12_COMPARISON_FUNC)(((zs >> 6) & 7u) + 1u);
        ds->FrontFace.StencilFailOp      = (D3D12_STENCIL_OP)(((zs >> 9) & 7u) + 1u);
        ds->FrontFace.StencilDepthFailOp = (D3D12_STENCIL_OP)(((zs >> 12) & 7u) + 1u);
        ds->FrontFace.StencilPassOp      = (D3D12_STENCIL_OP)(((zs >> 15) & 7u) + 1u);
        ds->BackFace.StencilFunc         = (D3D12_COMPARISON_FUNC)(((zs >> 18) & 7u) + 1u);
        ds->BackFace.StencilFailOp       = (D3D12_STENCIL_OP)(((zs >> 21) & 7u) + 1u);
        ds->BackFace.StencilDepthFailOp  = (D3D12_STENCIL_OP)(((zs >> 24) & 7u) + 1u);
        ds->BackFace.StencilPassOp       = (D3D12_STENCIL_OP)(((zs >> 27) & 7u) + 1u);
    }
    { static int doff = -1;
      if (doff < 0) { const char* e = getenv("DEPTH_OFF"); doff = e ? atoi(e) : 0; }
      if (doff) { pd.DepthStencilState.DepthEnable = FALSE;
                  pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO; } }
    pd.SampleDesc.Count = 1;

    D3D12_INPUT_ELEMENT_DESC il[16];
    ID3DBlob* pb = NULL; ID3DBlob* e = NULL;
    HRESULT hr = E_FAIL;

    if (allow_async && pso_async_enabled() &&
        InterlockedCompareExchange(&s_pso_pool_started, 0, 0) != 0 &&
        s_pso_workers[0] != NULL) {
        const size_t hlsl_len = strlen(hlsl);
        /* Fast path for warm cache hits (capped per frame) to avoid pop-in. */
        if (s_frame_sync_pso_loads < PSO_WARM_LOAD_BUDGET_PER_FRAME &&
            rsx_dxbc_has_cached(hlsl, hlsl_len, "ps_5_0")) {
            const double _tfpdx0 = perf_on() ? perf_now() : 0.0;
            hr = rsx_compile_guest_shader(hlsl, "guest_fp", "ps_5_0", &pb, &e);
            if (_tfpdx0 > 0.0) { s_perf_dxbc_s += perf_now() - _tfpdx0; s_perf_dxbc_n++; }
            if (e) { e->lpVtbl->Release(e); e = NULL; }
            if (SUCCEEDED(hr) && pb) {
                pd.VS.pShaderBytecode = vsb->lpVtbl->GetBufferPointer(vsb);
                pd.VS.BytecodeLength  = vsb->lpVtbl->GetBufferSize(vsb);
                pd.PS.pShaderBytecode = pb->lpVtbl->GetBufferPointer(pb);
                pd.PS.BytecodeLength  = pb->lpVtbl->GetBufferSize(pb);
                pso_fill_input_layout(&pd, il, gpu_fetch);
                const double _tpso0 = perf_on() ? perf_now() : 0.0;
                hr = rsx_pso_cache_try_load_graphics(&pd, &pso);
                if (SUCCEEDED(hr) && pso) {
                    if (_tpso0 > 0.0) { s_perf_pso_create_s += perf_now() - _tpso0; s_perf_pso_create_n++; }
                    s_frame_sync_pso_loads++;
                    pb->lpVtbl->Release(pb);
                    pb = NULL;
                    goto cache_store;
                }
                pso = NULL;
                pb->lpVtbl->Release(pb);
                pb = NULL;
            }
        }

        /* Offload cold D3DCompile / CreateGraphicsPipelineState to worker pool. */
        int slot = vp_fp_alloc_slot();
        if (slot >= 0) {
            char* hlsl_copy = (char*)malloc(hlsl_len + 1u);
            if (hlsl_copy) {
                memcpy(hlsl_copy, hlsl, hlsl_len + 1u);
                int queued = 0;
                EnterCriticalSection(&s_pso_q_cs);
                if (s_pso_q_count < PSO_ASYNC_CAP) {
                    VPFPEntry* ent = &s_d3d.vp_fp[slot];
                    ent->fp_addr = fp_addr;
                    ent->vs_idx  = vs_idx;
                    ent->vs_hash = vs_hash;
                    ent->gen     = s_d3d.vp_gen;
                    ent->blend   = blend;
                    ent->nrt     = nrt;
                    ent->rtfmt   = (u32)rtfmt;
                    ent->ctrl    = ctrl;
                    ent->ucode_hash = uhash;
                    ent->cmask   = cmask;
                    ent->cull    = cull;
                    ent->cube_mask = cube_mask;
                    ent->unnorm_mask = unnorm_mask;
                    if (unnorm_mask)
                        memcpy(ent->unnorm_dim, unnorm_dim, sizeof(ent->unnorm_dim));
                    else
                        memset(ent->unnorm_dim, 0, sizeof(ent->unnorm_dim));
                    memcpy(ent->gamma_masks, gamma_masks, 16);
                    memcpy(ent->expand_masks, expand_masks, 16);
                    memcpy(ent->shadow, shadow, sizeof shadow);
                    ent->srgb_out   = srgb_out;
                    ent->alpha_func = alpha_func;
                    ent->zs      = zs;
                    ent->depth_bias = depth_bias;
                    ent->slope_bias_bits = slope_bias_bits;
                    ent->gpu_fetch  = (u8)(gpu_fetch ? 1u : 0u);
                    ent->last_frame = s_d3d.frame_count;
                    ent->pso        = NULL;
                    ent->failed     = 0;
                    __atomic_store_n(&ent->compiling, 1, __ATOMIC_RELEASE);
                    s_pso_hint[pso_hk] = (u16)(slot + 1);

                    vsb->lpVtbl->AddRef(vsb);
                    PsoAsyncJob* job = &s_pso_q[s_pso_q_tail];
                    job->slot = slot;
                    job->gpu_fetch = gpu_fetch;
                    job->fp_addr = fp_addr;
                    job->uhash = uhash;
                    job->vs_idx = vs_idx;
                    job->hlsl = hlsl_copy;
                    job->vsb = vsb;
                    job->pd = pd;
                    job->pd.VS.pShaderBytecode = NULL;
                    job->pd.VS.BytecodeLength = 0;
                    job->pd.PS.pShaderBytecode = NULL;
                    job->pd.PS.BytecodeLength = 0;
                    job->pd.InputLayout.pInputElementDescs = NULL;
                    job->pd.InputLayout.NumElements = 0;
                    s_pso_q_tail = (s_pso_q_tail + 1u) % PSO_ASYNC_CAP;
                    s_pso_q_count++;
                    WakeConditionVariable(&s_pso_q_cv);
                    queued = 1;
                }
                LeaveCriticalSection(&s_pso_q_cs);
                if (queued) return PSO_ASYNC_PENDING;
                free(hlsl_copy);
            }
        }
    }

    const double _tfpdx0 = perf_on() ? perf_now() : 0.0;
    hr = rsx_compile_guest_shader(hlsl, "guest_fp", "ps_5_0", &pb, &e);
    if (_tfpdx0 > 0.0) { s_perf_dxbc_s += perf_now() - _tfpdx0; s_perf_dxbc_n++; }
    if (FAILED(hr) || !pb) {
        static int _e2=0; if (PS3_LOG_FIRST(_e2, 16))
            printf("[FP] PS compile FAIL (fp=0x%08X): %s\n", fp_addr,
                   e ? (const char*)e->lpVtbl->GetBufferPointer(e) : "?");
        if (e) e->lpVtbl->Release(e);
        if (pb) pb->lpVtbl->Release(pb);
        goto cache_store;
    }
    if (e) e->lpVtbl->Release(e);

    pd.VS.pShaderBytecode = vsb->lpVtbl->GetBufferPointer(vsb);
    pd.VS.BytecodeLength  = vsb->lpVtbl->GetBufferSize(vsb);
    pd.PS.pShaderBytecode = pb->lpVtbl->GetBufferPointer(pb);
    pd.PS.BytecodeLength  = pb->lpVtbl->GetBufferSize(pb);
    pso_fill_input_layout(&pd, il, gpu_fetch);

    const double _tpso0 = perf_on() ? perf_now() : 0.0;
    hr = rsx_pso_cache_create_graphics(s_d3d.device, &pd, &pso);
    if (_tpso0 > 0.0) { s_perf_pso_create_s += perf_now() - _tpso0; s_perf_pso_create_n++; }
    pb->lpVtbl->Release(pb);
    if (FAILED(hr)) {
        static int _e3=0; if (PS3_LOG_FIRST(_e3, 16)) printf("[FP] PSO FAIL (fp=0x%08X, 0x%08lX, removed=0x%08lX)\n", fp_addr, hr,
            (long)s_d3d.device->lpVtbl->GetDeviceRemovedReason(s_d3d.device));
        pso = NULL;
        goto cache_store;
    }
    { static int _ok=0; if (PS3_LOG_FIRST(_ok, 32)) printf("[FP] guest FP pipeline ready (fp=0x%08X)\n", fp_addr); }
    rdoc_name((ID3D12Object*)pso, "pso fp 0x%08X ucode %08X vs %d", fp_addr, uhash, vs_idx);

cache_store:
    {
        int slot = vp_fp_alloc_slot();
        if (slot < 0) return pso;
        VPFPEntry* e = &s_d3d.vp_fp[slot];
        e->fp_addr = fp_addr;
        e->vs_idx  = vs_idx;
        e->vs_hash = vs_hash;
        e->gen     = s_d3d.vp_gen;
        e->blend   = blend;
        e->nrt     = nrt;
        e->rtfmt   = (u32)rtfmt;
        e->ctrl    = ctrl;
        e->ucode_hash = uhash;
        e->cmask   = cmask;
        e->cull    = cull;
        e->cube_mask = cube_mask;
        e->unnorm_mask = unnorm_mask;
        if (unnorm_mask)
            memcpy(e->unnorm_dim, unnorm_dim, sizeof(e->unnorm_dim));
        else
            memset(e->unnorm_dim, 0, sizeof(e->unnorm_dim));
        memcpy(e->gamma_masks, gamma_masks, 16);
        memcpy(e->expand_masks, expand_masks, 16);
        memcpy(e->shadow, shadow, sizeof shadow);
        e->srgb_out   = srgb_out;
        e->alpha_func = alpha_func;
        e->zs      = zs;
        e->depth_bias = depth_bias;
        e->slope_bias_bits = slope_bias_bits;
        e->gpu_fetch  = (u8)(gpu_fetch ? 1u : 0u);
        e->last_frame = s_d3d.frame_count;
        e->compiling  = 0;
        e->failed     = pso ? 0 : 1;
        e->pso     = pso;
        s_pso_hint[pso_hk] = (u16)(slot + 1);
        return pso;
    }
}

static DXGI_FORMAT rsx_surface_dxgi(u32 fmt);

static ID3D12PipelineState* vp_get_fp_pso_for_dr_fast(const D3D12DrawRecord* dr,
                                                      const FpMetaEntry* fm,
                                                      u32 sampled_mask,
                                                      u32 cube_mask,
                                                      int allow_async)
{
    if (!dr || !dr->fp_addr) return NULL;
    u32 unnorm_dim[16][3];
    memset(unnorm_dim, 0, sizeof unnorm_dim);
    u32 unnorm_mask = 0;
    u8 gamma_masks[16] = {0};
    u8 expand_masks[16] = {0};
    rsx_fp_shadow_desc shadow[16];
    memset(shadow, 0, sizeof shadow);
    const u32 gamma_units = fm ? fm->gamma_units : 0xFFFFu;
    const u32 expand_units = fm ? fm->expand_units : 0xFFFFu;
    for (u32 m = sampled_mask; m; ) {
        int _u = (int)__builtin_ctz(m);
        m &= m - 1u;
        if (!dr->tex[_u].set) continue;
        const u32 bit = 1u << _u;
        const u32 fmt = dr->tex[_u].fmt;
        if ((fmt & 0x40u) && dr->tex[_u].w && dr->tex[_u].h) {
            unnorm_mask |= bit;
            unnorm_dim[_u][0] = dr->tex[_u].w;
            unnorm_dim[_u][1] = dr->tex[_u].h;
            unnorm_dim[_u][2] = 1u;
        } else {
            unnorm_dim[_u][0] = unnorm_dim[_u][1] = unnorm_dim[_u][2] = 0u;
        }
        if (gamma_units & bit) {
            gamma_masks[_u] = rsx_texture_gamma_mask(
                fmt, dr->tex[_u].ctrl1, dr->tex[_u].filter, dr->tex[_u].addr);
        }
        if (expand_units & bit) {
            expand_masks[_u] = rsx_texture_expand_mask(
                fmt, dr->tex[_u].ctrl1, dr->tex[_u].filter, dr->tex[_u].addr);
        }
        {
            u32 bf = fmt & 0x9Fu;
            u32 func = (dr->tex[_u].addr >> 28) & 15u;
            if (!dr->tex[_u].cube && (bf >= 0x90u && bf <= 0x93u) && !(dr->tex[_u].ctrl0 & 4u) && func >= 1u && func <= 6u) {
                u32 minf = (dr->tex[_u].filter >> 16) & 7u;
                shadow[_u].enabled = 1;
                shadow[_u].func = (u8)func;
                shadow[_u].linear = (u8)(minf == 2u || minf == 4u || minf == 6u);
                shadow[_u].unnormalized = (u8)((fmt & 0x40u) != 0);
            }
        }
    }
    u32 rt_color_fmt = dr->rt_off ? (dr->rt_fmt & 0x1Fu) : 0x08u;
    u32 srgb_out = (u32)rsx_fp_srgb_output_enabled(dr->shader_packer, dr->fp_ctrl, rt_color_fmt);
    u32 alpha_func = 0;
    if (!env_on("NO_ALPHATEST", &s_env_noalphatest) && ((dr->alpha_ctl >> 16) & 1u)) {
        u32 f = 0x0200u | ((dr->alpha_ctl >> 8) & 0x07u);
        if (f != 0x0207u) alpha_func = f;
    }
    return vp_get_fp_pso(
        dr->vs_idx, dr->fp_addr, dr->blend_key, dr_num_rts(dr),
        dr->rt_off ? rsx_surface_dxgi(dr->rt_fmt) : DXGI_FORMAT_R8G8B8A8_UNORM,
        dr->fp_ctrl, dr->cmask, dr->cull, cube_mask,
        unnorm_mask, unnorm_dim, dr->zs_key,
        gamma_masks, expand_masks, shadow, srgb_out, alpha_func,
        dr->depth_bias, dr->slope_bias, dr->gpu_fetch ? 1 : 0, fm, allow_async);
}

static ID3D12PipelineState* vp_get_fp_pso_for_dr(const D3D12DrawRecord* dr)
{
    if (!dr || !dr->fp_addr) return NULL;
    const FpMetaEntry* fm = fp_meta_get(dr->fp_addr);
    u32 sampled = fm ? fm->sampled_units : 0xFFFFu;
    u32 cube = sampled ? (dr_cube_mask(dr) & sampled) : 0u;
    return vp_get_fp_pso_for_dr_fast(dr, fm, sampled, cube, 0);
}

/* Upload the guest texture for a VP draw into a per-frame texture slot
 * (re-uploaded every frame: gcm/cube's plasma animates in guest memory).
 * Returns the slot index or -1. Must run while the command list is open,
 * before the draw passes. */
/* NV4097 TEXTURE_CONTROL1 component remap -> D3D12 Shader4ComponentMapping.
 * The crossbar decode itself is RSX semantics and lives in
 * rsx_texture_layout.c; all that is left here is packing the four selectors
 * into D3D12's word. Its force-zero/force-one encodings are 4 and 5, which is
 * what RSX_REMAP_ZERO/ONE already are, so the selectors pass straight through.
 *
 * out[] arrives in the crossbar's field order A,R,G,B; D3D12 wants
 * destR | destG<<3 | destB<<6 | destA<<9 | valid<<12. */
static u32 rsx_remap_to_d3d(u32 c1, u32 basef)
{
    u8 out[4];
    rsx_texture_component_remap(c1, basef, out);
    /* TEX_REMAP_ID=<n>: override the derived crossbar with a fixed mapping, to
     * test channel order directly. The resource holds the guest's A8R8G8B8
     * bytes straight through, so its components are (R=A, G=R, B=G, A=B) and
     * the shader needs destR=1, destG=2, destB=3, destA=0 to see real RGBA.
     *   1 = identity   2 = rotate (the ARGB fix)   3 = BGRA swap */
    { static int fixed = -1;
      if (fixed < 0) { const char* e = getenv("TEX_REMAP_ID"); fixed = e ? atoi(e) : 0; }
      if (fixed == 1) return 0u | (1u<<3) | (2u<<6) | (3u<<9) | (1u<<12);
      if (fixed == 2) return 1u | (2u<<3) | (3u<<6) | (0u<<9) | (1u<<12);
      if (fixed == 3) return 2u | (1u<<3) | (0u<<6) | (3u<<9) | (1u<<12); }
    /* D3D12 mapping: destR | destG<<3 | destB<<6 | destA<<9 | valid bit */
    { static int _rd = -1; if (_rd < 0) _rd = getenv("REMAPDBG") ? 1 : 0;
      if (_rd) { static u32 seen[32]; static int ns=0;
        u32 k = (basef << 16) | (c1 & 0xFFFFu); int f=0;
        for (int i2=0;i2<ns;i2++) if (seen[i2]==k) f=1;
        if (!f && ns<32) { seen[ns++]=k;
            fprintf(stderr, "[REMAP] basef=0x%02X c1=0x%04X -> destR=%u destG=%u destB=%u destA=%u%c",
                    basef, c1 & 0xFFFFu, out[1], out[2], out[3], out[0], 10); } } }
    return out[1] | (out[2] << 3) | (out[3] << 6) | (out[0] << 9) | (1u << 12);
}

/* Morton/Z-order texel offset for RSX swizzled textures (LN bit clear).
 * Interleaves x (even bit positions) and y (odd) until the smaller dimension's
 * bits run out, then the larger dimension's remaining bits ride above -- the
 * NV40 layout (matches RPCS3 convert_linear_swizzle). POT dims only, which is
 * what the hardware requires for swizzled textures. */

/* FNV-style checksum over texture source bytes. Sampling large surfaces keeps
 * checks cheap when the caller can tolerate missed changes between samples. */
static u32 tex_csum(const u8* base, u32 nbytes, int full)
{
    u64 h0 = 14695981039346656037ULL;
    if (nbytes >= 8u) {
        const u32 step = !full && nbytes > 1024u ? (nbytes / 128u) : 8u;
        const u32 step4 = step * 4u;
        u64 h1 = h0 ^ 0x9E3779B97F4A7C15ULL;
        u64 h2 = h0 ^ 0xBF58476D1CE4E5B9ULL;
        u64 h3 = h0 ^ 0x94D049BB133111EBULL;
        u32 i = 0;
        const int do_pf = (!full && nbytes > 1024u);
        while (i + step * 3u + 7u < nbytes) {
#if defined(__SSE__) || defined(_M_X64)
            if (do_pf && i + step * 7u + 7u < nbytes) {
                _mm_prefetch((const char*)(base + i + step * 4u), _MM_HINT_T0);
                _mm_prefetch((const char*)(base + i + step * 5u), _MM_HINT_T0);
                _mm_prefetch((const char*)(base + i + step * 6u), _MM_HINT_T0);
                _mm_prefetch((const char*)(base + i + step * 7u), _MM_HINT_T0);
            }
#endif
            u64 w0, w1, w2, w3;
            memcpy(&w0, base + i, 8);
            memcpy(&w1, base + i + step, 8);
            memcpy(&w2, base + i + step * 2u, 8);
            memcpy(&w3, base + i + step * 3u, 8);
            h0 = (h0 ^ w0) * 1099511628211ULL;
            h1 = (h1 ^ w1) * 1099511628211ULL;
            h2 = (h2 ^ w2) * 1099511628211ULL;
            h3 = (h3 ^ w3) * 1099511628211ULL;
            i += step4;
        }
        for (; i + 7u < nbytes; i += step) {
            u64 w64; memcpy(&w64, base + i, 8);
            h0 = (h0 ^ w64) * 1099511628211ULL;
        }
        u64 wtail; memcpy(&wtail, base + nbytes - 8u, 8);
        h0 = (h0 ^ wtail) * 1099511628211ULL;
        h0 ^= (h1 * 0x9E3779B97F4A7C15ULL) ^ (h2 * 0xBF58476D1CE4E5B9ULL) ^ (h3 * 0x94D049BB133111EBULL);
    } else {
        for (u32 i = 0; i < nbytes; i++)
            h0 = (h0 ^ base[i]) * 1099511628211ULL;
    }
    return (u32)(h0 ^ (h0 >> 32));
}

/* The DXGI format a guest texture is uploaded as -- the DECODED image's, which
 * is not always the guest's: the packed 16-bit colour formats arrive unpacked
 * to RGBA8, and DEPTH24_D8 as a float. rsx_texture_layout.h says which class
 * each format byte lands in. The SRV over the upload must name the same one. */
static DXGI_FORMAT vp_tex_dxgi(u32 fmt)
{
    switch (fmt & 0x9Fu) {
    case 0x85: case 0x9E:
    case 0x82: case 0x83: case 0x84: case 0x97: case 0x9D:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case 0x8B: case 0x8C: case 0x8D:
        return DXGI_FORMAT_R8G8_UNORM;
    case 0x86: return DXGI_FORMAT_BC1_UNORM;
    case 0x87: return DXGI_FORMAT_BC2_UNORM;
    case 0x88: return DXGI_FORMAT_BC3_UNORM;
    case 0x90: case 0x9C:
        return DXGI_FORMAT_R32_FLOAT;
    case 0x92: case 0x94:
        return DXGI_FORMAT_R16_UNORM;
    case 0x95: return DXGI_FORMAT_R16G16_UNORM;
    case 0x9F: return DXGI_FORMAT_R16G16_FLOAT;
    case 0x9A: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case 0x9B: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    default:   return DXGI_FORMAT_R8_UNORM;
    }
}

static u32 vp_clamp_vm_span(u32 ea, u64 raw_nb)
{
    extern uint8_t* vm_base;
    extern uint32_t ppu_vm_size;
    if (!vm_base || !ea || !raw_nb) return 0u;
    if (ea >= 0xC0000000u && ea < 0xD0000000u) {
        u64 rem = 0xD0000000ull - (u64)ea;
        if (raw_nb > rem) raw_nb = rem;
    } else if (ea >= 0xD0000000u) {
        return 0u;
    }
    if (ppu_vm_size) {
        if (ea >= ppu_vm_size) return 0u;
        u64 rem = (u64)ppu_vm_size - (u64)ea;
        if (raw_nb > rem) raw_nb = rem;
    } else {
        u64 rem = 0x100000000ull - (u64)ea;
        if (raw_nb > rem) raw_nb = rem;
    }
    return (raw_nb > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)raw_nb;
}

static u32 vp_tex_csum_bytes(u32 ea, u64 raw_nb, u32 fmt)
{
    extern uint8_t* vm_base;
    u32 nb = vp_clamp_vm_span(ea, raw_nb);
    if (!nb) return 0u;
    /* B8 masks can change entirely inside a uniform border. For a 256x256
     * linear mask, the sparse stride checks only the first eight pixels of
     * every other row and the tail. Hash the full source to catch those writes. */
    return tex_csum(vm_base + ea, nb, (fmt & 0x9Fu) == 0x81u);
}

static int vp_tex_source_unchanged(const VPTexSlot* slot, u64 raw_span)
{
    static int nocache = -1;
    if (nocache < 0) {
        const char* value = getenv("TEX_NOCACHE");
        nocache = value ? atoi(value) : 0;
    }
    if (nocache) return 0;
    /* A small change (e.g. a single scoreboard digit) can fall between all
     * checksum samples. A completed SPU write invalidates the texture anyway. */
    const u32 bytes = vp_clamp_vm_span(slot->off, raw_span);
    return cellGcmLocalDmaStamp(slot->off, bytes) == slot->local_dma_stamp &&
           vp_tex_csum_bytes(slot->off, raw_span, slot->fmt) == slot->csum;
}

static int vp_tex_span_nonzero(u32 ea, u64 raw_nb)
{
    extern uint8_t* vm_base;
    u32 nb = vp_clamp_vm_span(ea, raw_nb);
    if (!nb) return 1;
    if (nb >= 8u) {
        u32 step = nb > 1024u ? (nb / 128u) : 8u;
        for (u32 i = 0; i + 7u < nb; i += step) {
            u64 w64; memcpy(&w64, vm_base + ea + i, 8);
            if (w64) return 1;
        }
        u64 wtail; memcpy(&wtail, vm_base + ea + nb - 8u, 8);
        if (wtail) return 1;
    } else {
        for (u32 i = 0; i < nb; i++)
            if (vm_base[ea + i]) return 1;
    }
    if (vm_base[ea + nb - 1u]) return 1;
    return 0;
}

static int tex_guest_span_nonzero(u8 loc, u32 raw_off, u32 ea, u64 sz64)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveIO(u32 offset);
    extern u32 cellGcm_2d_write_gen(void);
    if (!vm_base || !ea || ea >= 0xD0000000u || !sz64) return 1;
    typedef struct {
        u64 frame;
        u32 gen2d;
        u32 raw_off;
        u32 ea;
        u64 sz64;
        u8  loc;
        u8  val;
    } SpanNzCacheEntry;
    static SpanNzCacheEntry s_nz_cache[64];
    const u32 gen2d = cellGcm_2d_write_gen();
    const u32 hk = (((ea >> 4) ^ (raw_off * 2654435761u >> 16) ^ (u32)(sz64 >> 4) ^ ((u32)loc << 3)) & 63u);
    SpanNzCacheEntry* ce = &s_nz_cache[hk];
    if (ce->frame == s_d3d.frame_count && ce->gen2d == gen2d && ce->loc == loc &&
        ce->raw_off == raw_off && ce->ea == ea && ce->sz64 == sz64) {
        return ce->val;
    }
    int res = 0;
    if (loc == 2u) {
        u64 rem = sz64;
        u32 cur_io = raw_off;
        while (rem > 0) {
            u32 pr = 0x100000u - (cur_io & 0xFFFFFu);
            u32 chunk = (rem > (u64)pr) ? pr : (u32)rem;
            u32 page_ea = cellGcmResolveIO(cur_io);
            if (!page_ea || page_ea == 0xFFFFFFFFu) { res = 1; break; }
            if (vp_tex_span_nonzero(page_ea, chunk)) { res = 1; break; }
            cur_io += chunk;
            rem -= chunk;
        }
    } else {
        res = vp_tex_span_nonzero(ea, sz64);
    }
    ce->frame   = s_d3d.frame_count;
    ce->gen2d   = gen2d;
    ce->loc     = loc;
    ce->raw_off = raw_off;
    ce->ea      = ea;
    ce->sz64    = sz64;
    ce->val     = (u8)(res ? 1 : 0);
    return res;
}

#define VP_TEX_HT_SIZE 8192u
#define VP_TEX_HT_MASK (VP_TEX_HT_SIZE - 1u)
static int s_tex_ht[VP_TEX_HT_SIZE];
static int s_tex_next_empty = 0;

static inline u32 vp_tex_ht_hash(u32 key, u32 w, u32 h, u32 fmt, int cube, u32 pitch, u32 raw_mips)
{
    u32 x = key * 2654435761u;
    x ^= w * 2246822519u;
    x ^= h * 3266489917u;
    x ^= fmt * 668265263u;
    x ^= (u32)cube * 374761393u;
    x ^= pitch * 1597334677u;
    x ^= raw_mips * 3812015801u;
    x ^= x >> 16;
    return x & VP_TEX_HT_MASK;
}

static inline int vp_tex_ht_find(u32 key, u32 w, u32 h, u32 fmt, int cube, u32 pitch, u32 raw_mips)
{
    u32 b = vp_tex_ht_hash(key, w, h, fmt, cube, pitch, raw_mips);
    for (u32 step = 0; step < VP_TEX_HT_SIZE; step++) {
        int e = s_tex_ht[b];
        if (!e) return -1;
        int idx = e - 1;
        const VPTexSlot* c = &s_d3d.vp_tex[idx];
        if (c->res && c->key == key && c->w == w && c->h == h && c->fmt == fmt &&
            c->cube == cube && c->pitch == pitch && c->raw_mips == raw_mips) {
            return idx;
        }
        b = (b + 1u) & VP_TEX_HT_MASK;
    }
    return -1;
}

static inline void vp_tex_ht_remove_key(int slot, u32 key, u32 w, u32 h, u32 fmt, int cube, u32 pitch, u32 raw_mips)
{
    const int target = slot + 1;
    u32 b = vp_tex_ht_hash(key, w, h, fmt, cube, pitch, raw_mips);
    for (u32 step = 0; step < VP_TEX_HT_SIZE; step++) {
        int e = s_tex_ht[b];
        if (!e) return;
        if (e == target) {
            u32 hole = b;
            for (;;) {
                b = (b + 1u) & VP_TEX_HT_MASK;
                int ne = s_tex_ht[b];
                if (!ne) {
                    s_tex_ht[hole] = 0;
                    return;
                }
                const VPTexSlot* nc = &s_d3d.vp_tex[ne - 1];
                u32 home = vp_tex_ht_hash(nc->key, nc->w, nc->h, nc->fmt, nc->cube, nc->pitch, nc->raw_mips);
                if ((hole <= b) ? (home <= hole || home > b) : (home <= hole && home > b)) {
                    s_tex_ht[hole] = ne;
                    hole = b;
                }
            }
        }
        b = (b + 1u) & VP_TEX_HT_MASK;
    }
}

static inline void vp_tex_ht_insert(int slot)
{
    const VPTexSlot* c = &s_d3d.vp_tex[slot];
    const int val = slot + 1;
    u32 b = vp_tex_ht_hash(c->key, c->w, c->h, c->fmt, c->cube, c->pitch, c->raw_mips);
    for (u32 step = 0; step < VP_TEX_HT_SIZE; step++) {
        int e = s_tex_ht[b];
        if (e == val) return;
        if (!e) {
            s_tex_ht[b] = val;
            return;
        }
        b = (b + 1u) & VP_TEX_HT_MASK;
    }
}

/* Hundreds of small UI textures arrive in a few frames. Allocate their
 * backing memory once. Never recycle a range while GPU work may reference
 * it. Large or later uploads use the normal committed resource path. */
#define STARTUP_TEX_BYTES (24ull << 20)
static int place_startup_texture(const D3D12_RESOURCE_DESC* desc,
                                 D3D12_RESOURCE_STATES state, ID3D12Resource** out)
{
    if (!s_d3d.startup_tex_heap || s_d3d.startup_tex_offset >= STARTUP_TEX_BYTES ||
        desc->DepthOrArraySize != 1 || desc->Width * desc->Height > 131072)
        return 0;
    ID3D12Device* dev = s_d3d.device;
    D3D12_RESOURCE_ALLOCATION_INFO info;
    dev->lpVtbl->GetResourceAllocationInfo(dev, &info, 0, 1, desc);
    if (!info.Alignment || !info.SizeInBytes || info.SizeInBytes > 131072) return 0;
    const u64 start = (s_d3d.startup_tex_offset + info.Alignment - 1) & ~(info.Alignment - 1);
    if (start + info.SizeInBytes > STARTUP_TEX_BYTES) return 0;
    if (FAILED(dev->lpVtbl->CreatePlacedResource(dev, s_d3d.startup_tex_heap, start,
            desc, state, NULL, &IID_ID3D12Resource, (void**)out))) return 0;
    s_d3d.startup_tex_offset = start + info.SizeInBytes;
    return 1;
}

static int vp_upload_tex_slot(u32 off, u32 w, u32 h, u32 fmt, int cube, u32 mips, u32 pitch_arg)
{
    /* TEX_BUDGET=<n>: cap texture uploads per frame. Off by default -- it was
     * tried against the TDR and does not help, because PERF shows the upload
     * path costing 0.01s for 775 calls. Kept because it is the right lever if a
     * title ever does hit an upload-bound frame. */
    { static int budget = -1;
      if (budget < 0) { const char* e = getenv("TEX_BUDGET"); budget = e ? atoi(e) : 0; }
      if (budget > 0) {
          static u64 last_frame = ~0ull; static int used = 0;
          if (last_frame != (u64)s_d3d.frame_count) { last_frame = (u64)s_d3d.frame_count; used = 0; }
          if (++used > budget) return -1;   /* try again next frame */
      } }
    extern uint8_t* vm_base;

    if (!off || !w || !h || !vm_base || !s_d3d.srv_heap) return -1;
    const u32 key_off = off;         /* lookup key: the offset as bound */
    int known_slot = vp_tex_ht_find(key_off, w, h, fmt, cube, pitch_arg, mips);
    /* Fast hit: already validated/uploaded this frame (or source unchanged) --
     * skip layout, mip chain computation, and linear slot scan entirely. */
    if (known_slot >= 0) {
        VPTexSlot* c = &s_d3d.vp_tex[known_slot];
        c->last_frame = s_d3d.frame_count;
        if (c->used) return known_slot;
        if (c->raw_span && vp_tex_source_unchanged(c, c->raw_span)) {
            c->used = 1;
            return known_slot;
        }
    }
    /* Format classes (base = fmt & 0x9F). The LBP loading screen uses:
     * 0x85 A8R8G8B8 (swizzled UI art), 0x8B G8B8 (the 1024x2048 linear FONT
     * atlas -- without it no text renders at all), 0x86/87/88 DXT1/23/45
     * (512x512 detail/LUT layers bound at t1/t3 on every draw). */
    /* Format class, row sizes and swizzling are RSX semantics: rsx_texture_
     * layout.c owns them so the Metal backend can read a guest texture without
     * re-deriving any of it. Only the DXGI mapping below is ours. */
    rsx_tex_layout tl;
    rsx_texture_layout_pitched(fmt, w, h, pitch_arg, &tl);
    int argb = (tl.fmt == RSX_TEXFMT_R8G8B8A8);
    int dxt  = tl.compressed;
    /* Compressed rows are counted in blocks, so keep bpp at 1 for the byte
     * arithmetic the diagnostics below do. */
    u32 bpp = tl.compressed ? 1u : tl.bytes_per_texel;
    /* The DECODED image's format, which is not always the guest's: the packed
     * 16-bit colour formats arrive here unpacked to RGBA8, and DEPTH24_D8 as a
     * float. rsx_texture_layout.h says which class each format byte lands in. */
    DXGI_FORMAT dxfmt = vp_tex_dxgi(fmt);
    /* DXT data is stored as linear 4x4 block rows (compressed formats are
     * never Morton-swizzled on RSX). Row of blocks = (w/4)*blocksize. */
    u32 blkrow  = dxt ? tl.row_bytes : 0;
    u32 blkrows = dxt ? tl.rows      : 0;
    /* Guest mip chain. Uploading level 0 alone left every minified texture
     * (grass, crowd, stands) sampled from full resolution with no filtering
     * down the pyramid -- the heavy shimmering "grain" across the field.
     * 2D only (cubes keep their single level); a LINEAR texture with an
     * explicit row pitch is skipped, its lower levels' stride is ambiguous.
     * PS3RECOMP_TEX_MIPS=0 restores the old single-level upload. */
    rsx_tex_level mlv[RSX_MAX_TEXTURE_LEVELS];
    u32 nmips = 1;
    { static int mip_on = -1;
      if (mip_on < 0) { const char* e = getenv("PS3RECOMP_TEX_MIPS"); mip_on = e ? atoi(e) : 1; }
      if (mip_on && !cube && mips > 1) {
          rsx_tex_layout tl_np;
          rsx_texture_layout(fmt, w, h, &tl_np);
          int lin_pitched = !tl.swizzled && !tl.compressed && tl.row_bytes != tl_np.row_bytes;
          /* BC level 0 must be whole 4x4 blocks for a mipped D3D12 resource. */
          int bc_bad = tl.compressed && ((w & 3u) || (h & 3u));
          if (!lin_pitched && !bc_bad) {
              nmips = rsx_texture_mip_chain(fmt, w, h, mips, pitch_arg, mlv);
              if (nmips < 1) nmips = 1;
          }
      } }
    int swz = tl.swizzled;
    /* The face stride is NOT one mip-0 image: RSX stores each cube face as its
     * own complete mip pyramid, so face f starts a whole pyramid (128-byte
     * aligned) in. Assuming mip-0-sized strides made face 1 land inside face 0's
     * mip chain -- which is exactly what the dumps showed, every face after the
     * first a progressively smaller copy of the first. */
    u32 _face_bytes = dxt ? (blkrow * blkrows) : (w * h * bpp);
    if (cube) {
        if (!swz && !dxt && pitch_arg > 0) {
            u32 total = 0;
            for (u32 lh = h, l = 0; l < (mips ? mips : 1u); l++) {
                total += pitch_arg * lh;
                if (lh > 1) lh >>= 1;
            }
            _face_bytes = (total + 127u) & ~127u;
        } else {
            u32 total = 0;
            for (u32 lw = w, lh = h, l = 0; l < (mips ? mips : 1u); l++) {
                total += dxt ? (((lw + 3) / 4) * (bpp == 8 ? 16u : 8u) * ((lh + 3) / 4))
                             : (lw * lh * bpp);
                if (lw > 1) lw >>= 1;
                if (lh > 1) lh >>= 1;
            }
            _face_bytes = (total + 127u) & ~127u;
        }
    }
    u64 raw_span = tl.face_bytes;
    if (cube) {
        raw_span = (u64)_face_bytes * 6ull;
    } else if (nmips > 1) {
        for (u32 l = 0; l < nmips; l++) {
            u64 end_off = (u64)mlv[l].offset + (u64)mlv[l].tl.face_bytes;
            if (end_off > raw_span) raw_span = end_off;
        }
    }
    if (!raw_span) raw_span = dxt ? ((u64)blkrow * blkrows) : ((u64)w * h * bpp);
    int slot = known_slot, freeslot = -1;
    if (slot < 0) {
        const int limit = s_tex_next_empty < VP_TEX_SLOTS ? s_tex_next_empty : VP_TEX_SLOTS;
        for (int i = 0; i < limit; i++) {
            VPTexSlot* c = &s_d3d.vp_tex[i];
            if (c->res && c->key == key_off && c->w == w && c->h == h && c->fmt == fmt
                && c->cube == cube && c->pitch == pitch_arg && c->nmips == nmips) {
                c->last_frame = s_d3d.frame_count;
                if (c->used) return i;            /* already bound this frame */
                if (vp_tex_source_unchanged(c, raw_span)) { c->used = 1; return i; }
                slot = i; break;                  /* stale: fall through and redo */
            }
            /* A new texture takes an empty slot, else the one used least
             * recently. Taking the first slot not used this frame evicted
             * textures the next frame needed again. */
            if (!c->used && (freeslot < 0 ||
                             (s_d3d.vp_tex[freeslot].res &&
                              (!c->res || c->last_frame < s_d3d.vp_tex[freeslot].last_frame))))
                freeslot = i;
        }
        if (slot < 0 && s_tex_next_empty < VP_TEX_SLOTS) {
            freeslot = s_tex_next_empty;
        }
    }
    /* TEX_OFF_BIAS=1: sample the image one whole level-0 BELOW the bound offset.
     * Measured on the Rubber Ducky demo: at the bind offset every texture reads
     * as all-zero, while [off - w*h*bpp, off) holds the image (3800-4160 of 4298
     * sampled bytes non-zero, for four different textures at three sizes). So
     * the offset the guest programs points PAST level 0 rather than at it. */
    /* TEX_OFF_BIAS: 1 = one level-0 below the bound offset, 2 = one full MIP
     * CHAIN above it. The measured upload-to-bind deltas on the Rubber Ducky
     * demo are 0x2AAB00 for a 2MB level 0 and 0x555580 for a 4MB one -- both
     * exactly the mipmap pyramid total (L0 * 4/3), which is what the guest
     * reserves per texture. */
    { static int bias = -1;
      if (bias < 0) { const char* e = getenv("TEX_OFF_BIAS"); bias = e ? atoi(e) : 0; }
      if (bias == 1) { u32 sz = w * h * bpp; if (off > sz) off -= sz; }
      else if (bias >= 2) {
          u32 chain = 0;
          for (u32 mw = w, mh = h; mw && mh; mw >>= 1, mh >>= 1) {
              chain += mw * mh * bpp;
              if (mw == 1 && mh == 1) break;
          }
          /* bias 3: only shift when the bound offset really is empty, so a
           * texture that IS bound correctly keeps its own data. Applying the
           * chain unconditionally fixes the mis-bound majority but breaks any
           * correctly-bound minority, which shows up as objects going black. */
          int shift = 1;
          if (bias >= 3) {
              u32 nz = 0, sz = w * h * bpp;
              for (u32 i = 0; i < sz && i < 0x20000u; i += 97) if (vm_base[off + i]) nz++;
              shift = (nz == 0);
          }
          if (shift) off += chain;
      } }
    /* TEX_REMAP=1: if the bound offset holds nothing, look the image up by size
     * in the VRAM upload registry (cellGcmSys). For a title whose upload address
     * and SET_TEXTURE_OFFSET disagree this puts the real bytes under the sampler
     * without guessing a delta. */
    { static int remap = -1;
      if (remap < 0) { const char* e = getenv("TEX_REMAP"); remap = e ? atoi(e) : 0; }
      if (remap) {
        u32 nz = 0, sz = w * h * bpp;
        for (u32 i = 0; i < sz && i < 0x20000u; i += 97) if (vm_base[off + i]) nz++;
        if (!nz) {
            extern u32 rsx_find_vram_upload(u32);
            u32 alt = rsx_find_vram_upload(sz);
            if (alt) {
                static int _n = 0;
                if (PS3_LOG_FIRST(_n, 8)) fprintf(stderr, "[TEXREMAP] 0x%08X (%ux%u, %u bytes) -> 0x%08X%c",
                                      off, w, h, sz, alt, 10);
                off = alt;
            }
        } } }
    /* A stale cache entry (slot >= 0) re-uses its own slot; otherwise take a
     * free one. Without this the stale path fell through to freeslot and either
     * duplicated the texture into a second slot or bailed when none was free. */
    if (slot < 0 && freeslot < 0) return -1;      /* out of slots this frame */
    /* TEX_SRCDBG=<N>: is the guest memory this slot uploads FROM actually
     * populated? An empty source and a broken sampler both render flat. */
    { static int cap = -1, n = 0;
      if (cap < 0) { const char* e = getenv("TEX_SRCDBG"); cap = e ? atoi(e) : 0; }
      if (cap && n < cap) { n++;
        u32 nz = 0, tot = 0;
        for (u32 i = 0; i < w * h * bpp && i < 0x40000u; i += 61) { tot++; if (vm_base[off + i]) nz++; }
        /* Several of this title's textures are bound at EXACTLY the end address
         * of an upload, so also sample the block immediately BELOW the bind
         * offset: if that holds the image, the bind is one whole texture high. */
        u32 nzb = 0, totb = 0;
        { u32 sz = w * h * bpp; u32 base = (off > sz) ? off - sz : 0;
          for (u32 i = 0; i < sz && i < 0x40000u; i += 61) { totb++; if (vm_base[base + i]) nzb++; } }
        long nearest = 0; u32 found = 0;
        if (!nz) {   /* empty: where IS the data? scan out from the bind offset */
            for (long d = 0x1000; d <= 0x1000000 && !found; d += 0x1000) {
                for (int s = 0; s < 2 && !found; s++) {
                    long a = (long)off + (s ? -d : d);
                    if (a < 0x1000) continue;
                    u32 c = 0;
                    for (u32 i = 0; i < 0x1000u; i += 61) if (vm_base[a + i]) c++;
                    if (c > 8) { nearest = (s ? -d : d); found = c; }
                }
            }
        }
        fprintf(stderr, "[TEXSRC] off=0x%08X %ux%u fmt=0x%02X bpp=%u nonzero=%u/%u"
                        "%s%+ld (page nonzero=%u)\n",
                off, w, h, fmt, bpp, nz, tot,
                nz ? "" : "  nearest data at ", nz ? 0L : nearest, found);
        fprintf(stderr, "[TEXSRC]    block BELOW bind (off-%u): nonzero=%u/%u%c",
                w * h * bpp, nzb, totb, 10);
        /* Walk DOWN in 4KB steps to the first populated page whose predecessor
         * is empty: that is where this texture's data actually begins, and the
         * delta from the bound offset is the rule we are missing. */
        { u32 step = 0x1000, prev_pop = 0; long start_delta = 0;
          for (long d = 0; d >= -(long)(w * h * bpp) * 2; d -= step) {
              u32 a = (u32)((long)off + d); u32 pop = 0;
              if (a < 0x1000) break;
              for (u32 i = 0; i < step; i += 53) if (vm_base[a + i]) pop++;
              if (!pop && prev_pop) { start_delta = d + step; break; }
              prev_pop = pop;
          }
          fprintf(stderr, "[TEXSRC]    data starts at off%+ld (level0=%u bytes)%c",
                  start_delta, w * h * bpp, 10); } } }
    if (slot < 0) slot = freeslot;
    if (slot < 0) {
        static int _tex_oom = 0;
        if (PS3_LOG_FIRST(_tex_oom, 4))
            fprintf(stderr, "[D3D12] WARNING: VP_TEX_SLOTS (%d) exhausted in a single frame!\n", VP_TEX_SLOTS);
        return -1;
    }
    VPTexSlot* t = &s_d3d.vp_tex[slot];
    if (t->res) {
        vp_tex_ht_remove_key(slot, t->key, t->w, t->h, t->fmt, t->cube, t->pitch, t->raw_mips);
    }
    t->last_frame = s_d3d.frame_count;
    const u64 local_dma_stamp = cellGcmLocalDmaStamp(off, vp_clamp_vm_span(off, raw_span));
    const u32 csum = vp_tex_csum_bytes(off, raw_span, fmt);
    /* The upload buffer's rows hold the DECODED image, so they are sized from
     * dst_row_bytes -- w * bpp is the source row, which is narrower for any
     * format rsx_texture_decode unpacks. */
    u32 pitch = (tl.dst_row_bytes + 255) & ~255u;
    int fresh = 0;
    /* Upload-buffer placement of levels 1..n-1 (level 0 sits at offset 0). */
    u64 mip_up_off[RSX_MAX_TEXTURE_LEVELS] = {0};
    u32 mip_up_pitch[RSX_MAX_TEXTURE_LEVELS] = {0};
    u64 mip_total = (u64)pitch * (dxt ? blkrows : h);
    for (u32 l = 1; l < nmips; l++) {
        mip_total = (mip_total + 511u) & ~(u64)511u;   /* placement alignment */
        mip_up_off[l]   = mip_total;
        mip_up_pitch[l] = (mlv[l].tl.dst_row_bytes + 255u) & ~255u;
        mip_total += (u64)mip_up_pitch[l] * mlv[l].tl.rows;
    }

    /* Also recreate when the CUBE-ness changes: a slot holding a 2D texture of
     * the same dimensions would otherwise be reused with 1 array slice while the
     * cube path copies 6 subresources and writes a 6x upload buffer -- which
     * crashes. */
    if (t->res && (t->w != w || t->h != h || t->fmt != fmt || t->cube != cube || t->pitch != pitch_arg
                   || t->nmips != nmips)) {
        d3d12_defer_release(t->res); t->res = NULL; t->uav_capable = 0;
        if (t->up) { d3d12_defer_release(t->up); t->up = NULL; }
    }
    const u32 cs_nfaces = cube ? 6u : 1u;
    const u32 cs_needed_descs = cs_nfaces + (nmips > 1u ? (nmips - 1u) : 0u);
    const u32 bf_cs = tl.base_format;
    const int cs_fmt_ok = (bf_cs == 0x85u || bf_cs == 0x9Eu || bf_cs == 0x82u || bf_cs == 0x9Du ||
                           bf_cs == 0x83u || bf_cs == 0x84u || bf_cs == 0x97u || bf_cs == 0x90u);
    const int use_gpu_cs = (d3d12_gpu_tex_decode_enabled() && !cube && !dxt && cs_fmt_ok &&
                            (tl.swizzled || ((u64)w * h >= 4096ull)) &&
                            (s_d3d.cs_desc_cursor + cs_needed_descs <= CS_DESC_PER_FRAME) &&
                            !getenv("TEX_EMPTY_RED") &&
                            !env_str("RTT_DUMP", &s_env_rtt_dump) &&
                            cs_tex_ensure_ready());
    if (use_gpu_cs && t->res && !t->uav_capable) {
        d3d12_defer_release(t->res); t->res = NULL; t->uav_capable = 0;
    }
    t->pitch = pitch_arg;
    if (!t->res) {
        D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td = {0};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = w; td.Height = h;
        td.DepthOrArraySize = cube ? 6 : 1;   /* cube = 6 array slices */
        td.MipLevels = (UINT16)nmips;
        td.Format = dxfmt; td.SampleDesc.Count = 1;
        td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        td.Flags = use_gpu_cs ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        const D3D12_RESOURCE_STATES init_st = use_gpu_cs
            ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            : D3D12_RESOURCE_STATE_COPY_DEST;
        if (!place_startup_texture(&td, init_st, &t->res) &&
            FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td, init_st, NULL,
                &IID_ID3D12Resource, (void**)&t->res)))
            return -1;
        t->uav_capable = use_gpu_cs ? 1u : 0u;
        fresh = 1;
    }
    /* Stage raw bytes (GPU CS path) or decoded image (CPU path) in the ring,
     * or in the slot's own upload buffer when the ring is full. */
    u64 cs_raw_total = 0;
    u64 cs_raw_mip_off[RSX_MAX_TEXTURE_LEVELS] = {0};
    u32 cs_raw_face_stride = 0;
    if (use_gpu_cs) {
        const u64 lvl0_bytes = (u64)tl.face_bytes;
        cs_raw_face_stride = (u32)((lvl0_bytes + 3ull) & ~3ull);
        if (nmips > 1u) {
            cs_raw_total = cs_raw_face_stride;
            for (u32 l = 1; l < nmips; l++) {
                cs_raw_mip_off[l] = cs_raw_total;
                cs_raw_total += ((u64)mlv[l].tl.face_bytes + 3ull) & ~3ull;
            }
        } else {
            cs_raw_total = (u64)cs_raw_face_stride * cs_nfaces;
        }
        if (cs_raw_total == 0) cs_raw_total = 4ull;
    }
    const u64 up_bytes = use_gpu_cs
        ? cs_raw_total
        : (nmips > 1 ? mip_total
                     : (u64)pitch * (dxt ? blkrows : h) * (cube ? 6 : 1));
    const u32 fi = s_d3d.frame_index;
    if (!s_d3d.tex_ring) {
        D3D12_HEAP_PROPERTIES hu = {0}; hu.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd = {0};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = (u64)TEX_RING_PART * FRAME_COUNT;
        bd.Height = 1; bd.DepthOrArraySize = 1;
        bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        void* rp = NULL; D3D12_RANGE nr0 = {0, 0};
        if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hu, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.tex_ring))) {
            if (SUCCEEDED(s_d3d.tex_ring->lpVtbl->Map(s_d3d.tex_ring, 0, &nr0, &rp)) && rp)
                s_d3d.tex_ring_ptr = (u8*)rp;
            else { s_d3d.tex_ring->lpVtbl->Release(s_d3d.tex_ring); s_d3d.tex_ring = NULL; }
        }
    }
    ID3D12Resource* up_res = NULL;
    u64 up_base = 0;
    const u64 ring_at = (s_d3d.tex_ring_used[fi] + 511u) & ~(u64)511u;   /* placement alignment */
    if (s_d3d.tex_ring_ptr && ring_at + up_bytes <= TEX_RING_PART) {
        up_res = s_d3d.tex_ring;
        up_base = (u64)fi * TEX_RING_PART + ring_at;
        s_d3d.tex_ring_used[fi] = ring_at + up_bytes;
    } else {
        if (t->up) {
            d3d12_defer_release(t->up);
            t->up = NULL;
        }
        {
            D3D12_HEAP_PROPERTIES hu = {0}; hu.Type = D3D12_HEAP_TYPE_UPLOAD;
            D3D12_RESOURCE_DESC bd = {0};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = up_bytes;
            bd.Height = 1; bd.DepthOrArraySize = 1;
            bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &hu, D3D12_HEAP_FLAG_NONE, &bd,
                    D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                    &IID_ID3D12Resource, (void**)&t->up))) {
                if (fresh && t->res) { d3d12_defer_release(t->res); t->res = NULL; }
                return -1;
            }
        }
        up_res = t->up;
    }
    rdoc_name((ID3D12Object*)t->res, "gtex 0x%08X fmt %02X %ux%u%s", off, fmt, w, h, cube ? " cube" : "");

    void* mapped = NULL; D3D12_RANGE nr = {0,0};
    if (up_res == s_d3d.tex_ring) mapped = s_d3d.tex_ring_ptr + up_base;
    else if (FAILED(t->up->lpVtbl->Map(t->up, 0, &nr, &mapped)) || !mapped) {
        if (t->up) { d3d12_defer_release(t->up); t->up = NULL; }
        if (fresh && t->res) { d3d12_defer_release(t->res); t->res = NULL; }
        return -1;
    }
    if (use_gpu_cs) {
        u8* dst_raw = (u8*)mapped;
        for (u32 _f = 0; _f < cs_nfaces; _f++) {
            const u32 src_ea = off + _f * _face_bytes;
            const u64 csz = vp_clamp_vm_span(src_ea, (u64)tl.face_bytes);
            if (csz) memcpy(dst_raw + (u64)_f * cs_raw_face_stride, vm_base + src_ea, (size_t)csz);
            if (csz < (u64)tl.face_bytes)
                memset(dst_raw + (u64)_f * cs_raw_face_stride + csz, 0, (size_t)((u64)tl.face_bytes - csz));
        }
        for (u32 l = 1; l < nmips; l++) {
            const u32 src_ea = off + mlv[l].offset;
            const u64 lsz = (u64)mlv[l].tl.face_bytes;
            const u64 csz = vp_clamp_vm_span(src_ea, lsz);
            if (csz) memcpy(dst_raw + cs_raw_mip_off[l], vm_base + src_ea, (size_t)csz);
            if (csz < lsz) memset(dst_raw + cs_raw_mip_off[l] + csz, 0, (size_t)(lsz - csz));
        }
        if (up_res != s_d3d.tex_ring) t->up->lpVtbl->Unmap(t->up, 0, NULL);

        if (!fresh) {
            D3D12_RESOURCE_BARRIER b = {0};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = t->res;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
        }

        cs_ensure_heaps_bound();
        s_d3d.cmd_list->lpVtbl->SetComputeRootSignature(s_d3d.cmd_list, s_d3d.cs_tex_rs);
        s_d3d.cmd_list->lpVtbl->SetPipelineState(
            s_d3d.cmd_list, (bf_cs == 0x90u) ? s_d3d.cs_tex_pso_r32f : s_d3d.cs_tex_pso_rgba8);

        const D3D12_GPU_VIRTUAL_ADDRESS up_va =
            up_res->lpVtbl->GetGPUVirtualAddress(up_res) + up_base;
        D3D12_GPU_DESCRIPTOR_HANDLE gh_base;
        s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh_base);
        const u32 argb_rgba = (u32)(rsx_texture_argb_is_rgba() ? 1 : 0);

        for (u32 _f = 0; _f < cs_nfaces; _f++) {
            const int dslot = cs_alloc_desc_slot(fi);
            D3D12_CPU_DESCRIPTOR_HANDLE ch = s_srv_cpu_start;
            ch.ptr += (SIZE_T)dslot * s_d3d.srv_inc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {0};
            ud.Format = dxfmt;
            if (cube) {
                ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                ud.Texture2DArray.MipSlice = 0;
                ud.Texture2DArray.FirstArraySlice = _f;
                ud.Texture2DArray.ArraySize = 1;
            } else {
                ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                ud.Texture2D.MipSlice = 0;
            }
            s_d3d.device->lpVtbl->CreateUnorderedAccessView(s_d3d.device, t->res, NULL, &ud, ch);

            D3D12_GPU_DESCRIPTOR_HANDLE gh = gh_base;
            gh.ptr += (UINT64)dslot * s_d3d.srv_inc;
            const u32 cbuf[10] = {
                w, h, tl.row_bytes, 0u,
                bf_cs, (u32)(tl.swizzled ? 1 : 0), rsx_log2_ceil(w), rsx_log2_ceil(h),
                argb_rgba, tl.bytes_per_texel
            };
            s_d3d.cmd_list->lpVtbl->SetComputeRoot32BitConstants(s_d3d.cmd_list, 0, 10, cbuf, 0);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(
                s_d3d.cmd_list, 1, up_va + (u64)_f * cs_raw_face_stride);
            s_d3d.cmd_list->lpVtbl->SetComputeRootDescriptorTable(s_d3d.cmd_list, 2, gh);
            s_d3d.cmd_list->lpVtbl->Dispatch(s_d3d.cmd_list, (w + 7u) / 8u, (h + 7u) / 8u, 1u);
            s_perf_cs_tex++;
        }

        for (u32 l = 1; l < nmips; l++) {
            const int dslot = cs_alloc_desc_slot(fi);
            D3D12_CPU_DESCRIPTOR_HANDLE ch = s_srv_cpu_start;
            ch.ptr += (SIZE_T)dslot * s_d3d.srv_inc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {0};
            ud.Format = dxfmt;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            ud.Texture2D.MipSlice = l;
            s_d3d.device->lpVtbl->CreateUnorderedAccessView(s_d3d.device, t->res, NULL, &ud, ch);

            D3D12_GPU_DESCRIPTOR_HANDLE gh = gh_base;
            gh.ptr += (UINT64)dslot * s_d3d.srv_inc;
            const rsx_tex_layout* mtl = &mlv[l].tl;
            const u32 lw = mlv[l].w, lh = mlv[l].h;
            const u32 cbuf[10] = {
                lw, lh, mtl->row_bytes, 0u,
                mtl->base_format, (u32)(mtl->swizzled ? 1 : 0), rsx_log2_ceil(lw), rsx_log2_ceil(lh),
                argb_rgba, mtl->bytes_per_texel
            };
            s_d3d.cmd_list->lpVtbl->SetComputeRoot32BitConstants(s_d3d.cmd_list, 0, 10, cbuf, 0);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(
                s_d3d.cmd_list, 1, up_va + cs_raw_mip_off[l]);
            s_d3d.cmd_list->lpVtbl->SetComputeRootDescriptorTable(s_d3d.cmd_list, 2, gh);
            s_d3d.cmd_list->lpVtbl->Dispatch(s_d3d.cmd_list, (lw + 7u) / 8u, (lh + 7u) / 8u, 1u);
            s_perf_cs_tex++;
        }

        D3D12_RESOURCE_BARRIER b = {0};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = t->res;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);

        t->off = off; t->key = key_off; t->w = w; t->h = h; t->fmt = fmt;
        t->pitch = pitch_arg;
        t->cube = cube; t->used = 1; t->nmips = nmips; t->raw_mips = mips;
        t->raw_span = raw_span;
        t->csum = csum;
        t->local_dma_stamp = local_dma_stamp;
        if (slot == s_tex_next_empty && s_tex_next_empty < VP_TEX_SLOTS) s_tex_next_empty++;
        vp_tex_ht_insert(slot);
        return slot;
    }
    { static int _tp=0; if (env_str("RTT_DUMP", &s_env_rtt_dump) && PS3_LOG_FIRST(_tp, 6)) {
        const u8* sp = vm_base + off;
        fprintf(stderr, "[TEXUP] off=0x%X fmt=0x%X row0:", off, fmt);
        for (int _b=0;_b<8;_b++) fprintf(stderr, " %02X", sp[_b]);
        fprintf(stderr, "  row240:");
        for (int _b=0;_b<8;_b++) fprintf(stderr, " %02X", sp[240*w*bpp+_b]);
        fprintf(stderr, "  mid:");
        for (int _b=0;_b<8;_b++) fprintf(stderr, " %02X", sp[240*w*bpp+320*bpp+_b]);
        fprintf(stderr, "%s", "\n");
    } }
    /* Swizzled (LN bit 0x20 clear): texels live in Morton/Z-order, not rows.
     * Uploading them as linear rows produced the diagonal-stripe garbage on
     * LBP's loading screen (every texture there is 0x85 swizzled). POT dims
     * only -- the hardware requires that for swizzled textures anyway. */
    /* Cube textures store their 6 faces consecutively. Convert each into its own
     * slice of the upload buffer; the conversion below is unchanged and simply
     * runs once per face with off/mapped rebased. */
    const u32 _face_rows  = dxt ? blkrows : h;
    const u32 _nfaces     = cube ? 6u : 1u;
    const u32 _off0 = off; u8* const _map0 = (u8*)mapped;
    for (u32 _f = 0; _f < _nfaces; _f++) {
    off    = _off0 + _f * _face_bytes;
    if (cube && getenv("CUBEDBG")) { u32 _s=0; const u8* _p = vm_base + off;
        for (u32 _i = 0; _i < _face_bytes; _i += 97) _s = _s*131 + _p[_i];
        fprintf(stderr, "[CUBEFACE] f=%u off=0x%X bytes=%u bpp=%u swz=%d csum=%08X%c",
                _f, off, _face_bytes, bpp, swz, _s, 10); }
    mapped = _map0 + (u64)_f * pitch * _face_rows;
    /* Pixel conversion -- deswizzle, channel order, block copy -- is RSX
     * semantics and lives in rsx_texture_layout.c, so a second backend gets
     * it by calling this rather than porting the loops again. */
    rsx_texture_decode(mapped, pitch, vm_base + off, w, h, &tl,
                       rsx_texture_argb_is_rgba());

    /* The diagnostics below only apply to the linear 8-bit case (Bink video
     * planes); they used to sit inside that branch of the conversion. */
    if (!tl.compressed && tl.bytes_per_texel == 1 && !tl.swizzled) {
        /* MOVIE_FIND=1: when a 640x360 movie plane uploads ZERO, scan a wide
         * guest window for the REAL frame (a 640-wide region with content) so
         * we learn where the video decode actually wrote vs where the texture
         * points -- ends the frame-buffer-address guessing. */
        if (getenv("MOVIE_FIND") && w == 640 && h == 360) {
            extern uint8_t* vm_base;
            const u8* here = vm_base + off;
            u32 hz = 0; for (u32 i=0;i<w*h;i+=137) if (here[i]) { hz=1; break; }
            static int _mf = 0;
            if (!hz && PS3_LOG_FIRST(_mf, 3)) {
                fprintf(stderr, "[movie-find] bound plane ea=0x%X is ZERO; full scan...\n", off);
                /* Scan FULL VRAM + main heap in 0x8000 steps for a 640x360
                 * content block -- NO early cap (the previous found<6 stopped in
                 * the low-VRAM display buffers before ever reaching the movie
                 * region ~0x40E80000). Report the near-plane hits explicitly so
                 * ring-desync (frame present at a DIFFERENT slot) is separable
                 * from decode-never-ran (region entirely zero). */
                struct { u32 lo, hi; const char* tag; } rng[] = {
                    {0x40000000u, 0x41000000u, "VRAM"}, {0x00100000u, 0x10000000u, "MAIN"},
                    {0x48000000u, 0x4A000000u, "BINK"} };  /* Bink working set (handle ~0x4849E760, SPU I/O 0x4847/0x4945) */
                u32 plane_lo = (off > 0x400000u) ? off - 0x400000u : 0;
                u32 plane_hi = off + 0x400000u;
                int found = 0, nearc = 0;
                for (int r = 0; r < (int)(sizeof(rng)/sizeof(rng[0])); r++) {
                    u32 best_a = 0, best_nz = 0; u32 best_span = 0;
                    for (u32 a = rng[r].lo; a + w*h < rng[r].hi; a += 0x8000) {
                        const u8* p = vm_base + a;
                        u32 nz = 0; u8 mn2 = 255, mx2 = 0;
                        for (u32 i = 0; i < w*h; i += 257) { u8 v = p[i]; if (v) nz++; if (v<mn2) mn2=v; if (v>mx2) mx2=v; }
                        u32 span = mx2 - mn2;
                        if (nz > best_nz) { best_nz = nz; best_a = a; best_span = span; }
                        if (nz > 400 && span > 60) {  /* looks like image content */
                            int isnear = (a >= plane_lo && a <= plane_hi);
                            if (isnear) nearc++;
                            if (found < 40)
                                fprintf(stderr, "[movie-find]   CONTENT @0x%08X (%s) nz=%u span=%u%s\n",
                                        a, rng[r].tag, nz, span, isnear ? " <== NEAR bound plane" : "");
                            found++;
                        }
                    }
                    /* Always report the densest block in this range even below the
                     * content threshold -- the MM intro fades in from black, so the
                     * real first frames are low-span and would otherwise be invisible. */
                    fprintf(stderr, "[movie-find]   %s best @0x%08X nz=%u span=%u%s\n",
                            rng[r].tag, best_a, best_nz, best_span,
                            (best_a >= plane_lo && best_a <= plane_hi) ? " <== NEAR bound plane" : "");
                    /* Dump the densest block as a 640x360 grayscale BMP so the
                     * "is this the decoded movie frame" question is answered by
                     * eye. One dump per range per process. */
                    if (best_nz > 400 && best_span > 40) {
                        static int _bd[4] = {0,0,0,0};
                        if (r < 4 && !_bd[r]) { _bd[r] = 1;
                            const u8* sp = vm_base + best_a;
                            char pn[128];
                            snprintf(pn, sizeof(pn), "binkscan_%s_%08X.bmp", rng[r].tag, best_a);
                            FILE* f = fopen(pn, "wb");
                            if (f) {
                                u32 rowb = w*3, rowp = (rowb+3)&~3u, fsz = 54 + rowp*h;
                                u8 hd[54] = {'B','M'};
                                hd[2]=(u8)fsz; hd[3]=(u8)(fsz>>8); hd[4]=(u8)(fsz>>16); hd[5]=(u8)(fsz>>24);
                                hd[10]=54; hd[14]=40;
                                hd[18]=(u8)w; hd[19]=(u8)(w>>8); hd[22]=(u8)h; hd[23]=(u8)(h>>8);
                                hd[26]=1; hd[28]=24;
                                fwrite(hd,1,54,f);
                                for (int y=(int)h-1; y>=0; y--) {
                                    const u8* srow = sp + (u64)y*w;
                                    for (u32 x=0;x<w;x++){ u8 px[3]; px[0]=px[1]=px[2]=srow[x]; fwrite(px,1,3,f); }
                                    { u8 z[3]={0,0,0}; fwrite(z,1,rowp-rowb,f); }
                                }
                                fclose(f);
                                fprintf(stderr, "[movie-find]   dumped %s\n", pn);
                            }
                        }
                    }
                }
                fprintf(stderr, "[movie-find]   total=%d near-plane=%d (window 0x%X..0x%X)\n",
                        found, nearc, plane_lo, plane_hi);
                if (!found) fprintf(stderr, "[movie-find]   no 640x360 content block (>thresh) found anywhere\n");
            }
        }
        /* TEX_SAVE=1: also dump wide B8 uploads (Bink video planes are B8 --
         * the Y plane IS the movie frame in grayscale) + a content stat, so
         * "is the decoder producing pixels" is answerable by looking at a BMP. */
        if (getenv("TEX_SAVE") && w >= 256) {
            static int _bs = 0;
            const u8* sp = vm_base + off;
            u32 nz = 0; u8 mn = 255, mx = 0;
            for (u32 i = 0; i < w * h; i += 17) {
                u8 v = sp[i]; if (v) nz++; if (v < mn) mn = v; if (v > mx) mx = v;
            }
            fprintf(stderr, "[TEXB8] off=0x%X %ux%u nz=%u/%u min=%u max=%u\n",
                    off, w, h, nz, (w * h) / 17, mn, mx);
            if (_bs < 8 && mx > mn) { _bs++;
                char pn[128];
                snprintf(pn, sizeof(pn), "texb8_%08X_%ux%u_%d.bmp", off, w, h, _bs);
                FILE* f = fopen(pn, "wb");
                if (f) {
                    u32 rowb = w * 3, rowp = (rowb + 3) & ~3u;
                    u32 fsz = 54 + rowp * h;
                    u8 hd[54] = {'B','M'};
                    hd[2]=(u8)fsz; hd[3]=(u8)(fsz>>8); hd[4]=(u8)(fsz>>16); hd[5]=(u8)(fsz>>24);
                    hd[10]=54; hd[14]=40;
                    hd[18]=(u8)w; hd[19]=(u8)(w>>8); hd[22]=(u8)h; hd[23]=(u8)(h>>8);
                    hd[26]=1; hd[28]=24;
                    fwrite(hd, 1, 54, f);
                    for (int y = (int)h - 1; y >= 0; y--) {
                        const u8* srow = sp + (u64)y * w;
                        for (u32 x = 0; x < w; x++) {
                            u8 px[3]; px[0]=px[1]=px[2]=srow[x];
                            fwrite(px, 1, 3, f);
                        }
                        { u8 z[3] = {0,0,0}; fwrite(z, 1, rowp - rowb, f); }
                    }
                    fclose(f);
                    fprintf(stderr, "[TEX_SAVE] %s\n", pn);
                }
            }
        }
    }
    /* TEX_SAVE=1: dump the first few converted ARGB uploads as BMPs (rgb +
     * alpha channel separately) -- ground-truth for "is the guest texture
     * wrong or is the sampling wrong" questions (wave's hue palette). */
    if (argb && _f + 1 == _nfaces && getenv("TEX_SAVE")) { static int _ts = 0; if (_ts < 8) { _ts++;
        /* For a cube, write every face: the point of the dump is to check the
         * assumed 6-face layout against the game's cubemap art. */
        for (u32 _face = 0; _face < _nfaces; _face++)
        for (int pass = 0; pass < 2; pass++) {
            char pn[128];
            if (_nfaces > 1)
                snprintf(pn, sizeof(pn), "cube_%08X_%ux%u_f%u_%s.bmp", _off0, w, h,
                         _face, pass ? "a" : "rgb");
            else
                snprintf(pn, sizeof(pn), "tex_%08X_%ux%u_%s.bmp", off, w, h,
                     pass ? "a" : "rgb");
            FILE* f = fopen(pn, "wb");
            if (f) {
                u32 rowb = w * 3, rowp = (rowb + 3) & ~3u;
                u32 fsz = 54 + rowp * h;
                u8 hd[54] = {'B','M'};
                hd[2]=(u8)fsz; hd[3]=(u8)(fsz>>8); hd[4]=(u8)(fsz>>16); hd[5]=(u8)(fsz>>24);
                hd[10]=54; hd[14]=40;
                hd[18]=(u8)w; hd[19]=(u8)(w>>8); hd[22]=(u8)h; hd[23]=(u8)(h>>8);
                hd[26]=1; hd[28]=24;
                fwrite(hd, 1, 54, f);
                for (int y = (int)h - 1; y >= 0; y--) {
                    const u8* srow = _map0 + (u64)_face * pitch * _face_rows
                                     + (u64)y * pitch;
                    for (u32 x = 0; x < w; x++) {
                        u8 px[3];
                        if (pass) { px[0]=px[1]=px[2]=srow[x*4+3]; }
                        else { px[0]=srow[x*4+2]; px[1]=srow[x*4+1]; px[2]=srow[x*4+0]; }
                        fwrite(px, 1, 3, f);
                    }
                    { u8 z[3] = {0,0,0}; fwrite(z, 1, rowp - rowb, f); }
                }
                fclose(f);
                fprintf(stderr, "[TEX_SAVE] %s\n", pn);
            }
        }
    } }
    /* TEX_AVGDBG=1: one line per distinct bound texture offset with its average
     * source colour. duck.tga is overwhelmingly yellow (avg ~243,191,23), so this
     * says whether the duck's image is bound at all -- and if it is, the duck is
     * being drawn somewhere and the question is where, not whether. */
    { static int avgd = -1;
      if (avgd < 0) { const char* e = getenv("TEX_AVGDBG"); avgd = e ? atoi(e) : 0; }
      if (avgd && !dxt && bpp == 4) {
        static u32 seen[64]; static int nseen = 0;
        int known = 0;
        for (int i2 = 0; i2 < nseen; i2++) if (seen[i2] == off) { known = 1; break; }
        if (!known && nseen < 64) {
            seen[nseen++] = off;
            /* Report the source as R,G,B,A -- the layout TEX_RGBA uploads (PSGL
             * writes GL_RGBA/UNSIGNED_INT_8_8_8_8, so bytes land R,G,B,A). Alpha
             * matters as much as colour here: a blended surface whose alpha is a
             * flat 255 renders opaque no matter how correct the blend state is. */
            u64 sr = 0, sg = 0, sb = 0, sa = 0; u32 cnt = 0, amin = 255, amax = 0;
            for (u32 i2 = 0; i2 + 3 < w * h * 4u; i2 += 4 * 37) {
                const u8* q = vm_base + off + i2;
                sr += q[0]; sg += q[1]; sb += q[2]; sa += q[3]; cnt++;
                if (q[3] < amin) amin = q[3];
                if (q[3] > amax) amax = q[3];
            }
            if (cnt) fprintf(stderr, "[TEXAVG] raw=0x%08X %4ux%-4u fmt=0x%02X"
                                     " avgRGBA=(%3u,%3u,%3u,%3u) alpha[%u..%u]%c",
                             key_off, w, h, fmt, (u32)(sr/cnt), (u32)(sg/cnt),
                             (u32)(sb/cnt), (u32)(sa/cnt), amin, amax, 10);
        }
      } }
    /* Content-identify the duck's texture so filters can say "duck". */
    if (!dxt && bpp == 4 && w == 512 && h == 512 && s_duck_raw != key_off) {
        u64 ar = 0, ag = 0, ab = 0; u32 n = 0;
        for (u32 i2 = 0; i2 + 3 < w * h * 4u; i2 += 4 * 211) {
            const u8* q = vm_base + off + i2;
            ar += q[0]; ag += q[1]; ab += q[2]; n++;
        }
        if (n && ar/n > 200 && ag/n > 140 && ab/n < 90) {
            s_duck_off = key_off;
            { static u32 last = 0; if (last != key_off) { last = key_off;
                fprintf(stderr, "[DUCKTEX] resolved=0x%08X identified by content%c", key_off, 10); } }
        }
    }
    /* TEX_HILITE=1: paint the duck's texture pure red. duck.tga is overwhelmingly
     * yellow (avg 243,191,23); with the R,G,B,A source order that is bytes
     * s[0] high, s[1] mid, s[2] low. Flooding it with an unmistakable colour
     * answers "where on screen is the duck drawn" directly, which neither the
     * vertex data nor a pixel count can. Diagnostic only. */
    { static int hil = -1;
      if (hil < 0) { const char* e = getenv("TEX_HILITE"); hil = e ? atoi(e) : 0; }
      if (hil && !dxt && bpp == 4 && w == 512 && h == 512) {
        u64 sr = 0, sg = 0, sb = 0; u32 cnt = 0;
        for (u32 i2 = 0; i2 + 3 < w * h * 4u; i2 += 4 * 37) {
            const u8* q = vm_base + off + i2;
            sr += q[0]; sg += q[1]; sb += q[2]; cnt++;
        }
        if (cnt) {
            u32 ar = (u32)(sr/cnt), ag = (u32)(sg/cnt), ab = (u32)(sb/cnt);
            if (ar > 200 && ag > 140 && ab < 90) {
                for (u32 y = 0; y < h; y++) {
                    u8* drow = (u8*)mapped + (u64)y * pitch;
                    for (u32 x = 0; x < w; x++) {
                        drow[x*4+0] = 0xFF; drow[x*4+1] = 0x00;
                        drow[x*4+2] = 0x00; drow[x*4+3] = 0xFF;
                    }
                }
                { static int _n = 0; if (PS3_LOG_FIRST(_n, 4))
                    fprintf(stderr, "[TEXHILITE] duck texture off=0x%08X avg=(%u,%u,%u) -> red%c",
                            off, ar, ag, ab, 10); }
            }
        }
      } }
    /* TEX_MARKEMPTY=1: paint any texture whose guest source is entirely zero a
     * flat magenta instead of uploading the empty bytes. An unresolved texture
     * and a legitimately black surface are indistinguishable on screen, so this
     * says WHICH geometry is missing its image -- diagnostic only. */
    { static int mark = -1;
      if (mark < 0) { const char* e = getenv("TEX_MARKEMPTY"); mark = e ? atoi(e) : 0; }
      if (mark && !dxt) {
        u32 nz = 0, sz = w * h * bpp;
        for (u32 i2 = 0; i2 < sz && i2 < 0x40000u; i2 += 61) if (vm_base[off + i2]) nz++;
        if (!nz) {
            for (u32 y = 0; y < h; y++) {
                u8* drow = (u8*)mapped + (u64)y * pitch;
                for (u32 x = 0; x < w; x++) {
                    /* Pure RED. Magenta collided with this title's wall tint,
                     * so the marker was indistinguishable from real geometry. */
                    drow[x*4+0] = 0xFF; drow[x*4+1] = 0x00;
                    drow[x*4+2] = 0x00; drow[x*4+3] = 0xFF;
                }
            }
            { static int _n = 0; if (PS3_LOG_FIRST(_n, 8))
                fprintf(stderr, "[TEXEMPTY] off=0x%08X %ux%u fmt=0x%02X -> magenta%c",
                        off, w, h, fmt, 10); }
        }
      } }
    }   /* end per-face conversion */
    off = _off0; mapped = _map0;
    /* The rest of the guest mip chain, packed after level 0. */
    for (u32 l = 1; l < nmips; l++)
        rsx_texture_decode(_map0 + mip_up_off[l], mip_up_pitch[l],
                           vm_base + _off0 + mlv[l].offset, mlv[l].w, mlv[l].h,
                           &mlv[l].tl, rsx_texture_argb_is_rgba());
    if (up_res != s_d3d.tex_ring) t->up->lpVtbl->Unmap(t->up, 0, NULL);

    if (!fresh) {   /* reused resource: PSR -> COPY_DEST first */
        D3D12_RESOURCE_BARRIER b = {0};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = t->res;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    }
    D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
    dst.pResource = t->res; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = up_res; src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint.Footprint.Format   = dxfmt;
    src.PlacedFootprint.Footprint.Width    = w;
    src.PlacedFootprint.Footprint.Height   = h;
    src.PlacedFootprint.Footprint.Depth    = 1;
    src.PlacedFootprint.Footprint.RowPitch = pitch;
    for (u32 _f = 0; _f < _nfaces; _f++) {
        dst.SubresourceIndex        = _f;      /* cube face = array slice */
        src.PlacedFootprint.Offset  = up_base + (u64)_f * pitch * _face_rows;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
    }
    for (u32 l = 1; l < nmips; l++) {
        u32 fw = mlv[l].w, fh = mlv[l].h;
        if (dxt) { fw = (fw + 3u) & ~3u; fh = (fh + 3u) & ~3u; }   /* whole blocks */
        dst.SubresourceIndex = l;
        src.PlacedFootprint.Footprint.Width    = fw;
        src.PlacedFootprint.Footprint.Height   = fh;
        src.PlacedFootprint.Footprint.RowPitch = mip_up_pitch[l];
        src.PlacedFootprint.Offset             = up_base + mip_up_off[l];
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
    }
    {
        D3D12_RESOURCE_BARRIER b = {0};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = t->res;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    }

    t->off = off; t->key = key_off; t->w = w; t->h = h; t->fmt = fmt;
    t->pitch = pitch_arg;
    t->cube = cube; t->used = 1; t->nmips = nmips; t->raw_mips = mips;
    t->raw_span = raw_span;
    t->csum = csum;
    t->local_dma_stamp = local_dma_stamp;
    if (slot == s_tex_next_empty && s_tex_next_empty < VP_TEX_SLOTS) s_tex_next_empty++;
    vp_tex_ht_insert(slot);
    return slot;
}

/* ---------------------------------------------------------------------------
 * Render-to-texture: offscreen RT pool.
 *
 * Draws/clears targeting a non-display surface (SET_SURFACE_COLOR_xOFFSET
 * not registered via cellGcmSetDisplayBuffer) render into a pooled RGBA8
 * texture keyed by the surface's resolved vm offset; a later draw binding a
 * texture at that offset samples the RT directly instead of guest memory.
 * RGBA8 for every RT (even half-float guest surfaces) keeps the existing
 * PSO/RTV formats -- values clamp to [0,1], which demosaic's RGB data fits.
 * -----------------------------------------------------------------------*/

static int   s_cb_prev_valid = 0;
static u32   s_cb_prev_slot = 0;
static float s_cb_prev_vzs = 0.0f, s_cb_prev_vzo = 0.0f;
static int   s_fpcb_prev_valid = 0;
static u32   s_fpcb_prev_slot = 0;
static u32   s_fpcb_prev_nc = 0;
static u32   s_fpcb_prev_data[256 * 4];

static struct {
    u32 shader_hash, constant;
    u8 signature[16];
    float gain;
} s_material_gain;

void rsx_d3d12_backend_set_material_gain(u32 shader_hash, const u8 signature[16],
                                       u32 constant, float gain)
{
    s_material_gain.shader_hash = shader_hash;
    s_material_gain.constant = constant;
    memcpy(s_material_gain.signature, signature, sizeof s_material_gain.signature);
    s_material_gain.gain = gain;
}

/* Snapshot the VP constant bank + viewport epilogue for one draw into its
 * vp_cb slot. Runs at record time so every draw keeps the constants that
 * were live when the guest issued it. */
static void vp_record_cb(u32 slot, int vs_idx, D3D12DrawRecord* dr)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    if (!s_d3d.vp_cb_mapped || !st || slot >= MAX_DRAWS) return;
    const double _tcb = perf_on() ? perf_now() : 0.0;
    if (dr) { dr->cb_slot = slot; dr->fpcb_slot = slot; }
    /* FP constants + alpha/window state (b1): extract inline constants in
     * O(nconsts) using fp_meta_get's cached offsets, and reuse the previous
     * draw's slot when the payload is byte-identical. */
    if (s_d3d.vp_fpcb_mapped) {
        u32 fpc_tmp[256 * 4];
        u32 nconsts = 0;
        if (dr && dr->fp_addr) {
            extern uint8_t* vm_base;
            const FpMetaEntry* meta = fp_meta_get(dr->fp_addr);
            if (meta && vm_base) {
                const u8* fp = vm_base + meta->off;
                nconsts = meta->nconsts;
                if (nconsts > 255u) nconsts = 255u;
                for (u32 ci = 0; ci < nconsts; ci++) {
                    const u8* cp = fp + meta->const_offs[ci];
                    fpc_tmp[ci * 4 + 0] = rsx_fp_sanitize_constant_word(rsx_fp_read_word(cp + 0));
                    fpc_tmp[ci * 4 + 1] = rsx_fp_sanitize_constant_word(rsx_fp_read_word(cp + 4));
                    fpc_tmp[ci * 4 + 2] = rsx_fp_sanitize_constant_word(rsx_fp_read_word(cp + 8));
                    fpc_tmp[ci * 4 + 3] = rsx_fp_sanitize_constant_word(rsx_fp_read_word(cp + 12));
                }
                const u32 texture = dr->tex[1].off;
                if (meta->code_hash == s_material_gain.shader_hash && s_material_gain.shader_hash &&
                    s_material_gain.constant < nconsts && dr->tex[1].set && !dr->tex[1].cube &&
                    dr->tex[1].loc == 1u && (dr->tex[1].fmt & 0x9Fu) == 0x86u &&
                    dr->tex[1].w == 512u && dr->tex[1].h == 512u &&
                    vp_clamp_vm_span(texture, sizeof s_material_gain.signature) == sizeof s_material_gain.signature &&
                    memcmp(vm_base + texture, s_material_gain.signature, sizeof s_material_gain.signature) == 0) {
                    u32* bits = &fpc_tmp[s_material_gain.constant * 4u];
                    float value;
                    memcpy(&value, bits, sizeof value);
                    value *= s_material_gain.gain;
                    memcpy(bits, &value, sizeof value);
                }
            }
        }
        if (nconsts == 0) {
            fpc_tmp[0] = 0; fpc_tmp[1] = 0; fpc_tmp[2] = 0; fpc_tmp[3] = 0;
            nconsts = 1;
        }
        float alpha_f[4];
        if (dr && !env_on("NO_ALPHATEST", &s_env_noalphatest)) {
            alpha_f[0] = (float)(dr->alpha_ctl & 0xFFu) / 255.0f;
        } else {
            alpha_f[0] = 0.0f;
        }
        const u32 win = st->shader_window;
        alpha_f[1] = ((win >> 12) & 0xFu) ? (float)(win & 0xFFFu) : 0.0f;
        alpha_f[2] = ((win >> 16) & 0xFu) ? -0.5f : 0.0f;
        if (dr && (dr->rt_off || dr->no_color)) {
            u32 gw = dr->rt_w ? dr->rt_w : s_d3d.guest_width;
            u32 gh = dr->rt_h ? dr->rt_h : s_d3d.guest_height;
            u32 rw = gw, rh = gh;
            rsx_scale_dims(gw, gh, &rw, &rh);
            alpha_f[3] = (rw > 0u) ? ((float)gw / (float)rw) : 1.0f;
        } else {
            alpha_f[3] = (s_d3d.width > 0u) ? ((float)s_d3d.guest_width / (float)s_d3d.width) : 1.0f;
        }
        memcpy(&fpc_tmp[nconsts * 4], alpha_f, 16u);
        const u32 bytes = (nconsts + 1u) * 16u;
        if (dr && s_fpcb_prev_valid && s_fpcb_prev_nc == nconsts &&
            memcmp(s_fpcb_prev_data, fpc_tmp, bytes) == 0) {
            dr->fpcb_slot = s_fpcb_prev_slot;
        } else {
            float* ts = (float*)((char*)s_d3d.vp_fpcb_mapped
                + ((u64)s_d3d.vp_parity * MAX_DRAWS + slot) * VP_FPCB_STRIDE);
            memcpy(ts, fpc_tmp, bytes);
            if (_tcb > 0.0) s_perf_fpcb_cp++;
            if (dr) dr->fpcb_slot = slot;
            s_fpcb_prev_slot = slot;
            s_fpcb_prev_nc = nconsts;
            memcpy(s_fpcb_prev_data, fpc_tmp, bytes);
            s_fpcb_prev_valid = 1;
        }
    }
    const float* vs_ = st->viewport_scale;
    const float* vo_ = st->viewport_offset;
    const float vz_s = (vs_[2] != 0.0f) ? vs_[2] : 1.0f;
    const float vz_o = (vs_[2] != 0.0f) ? vo_[2] : 0.0f;
    if (dr && s_cb_prev_valid && !st->vertex_constants_dirty &&
        vz_s == s_cb_prev_vzs && vz_o == s_cb_prev_vzo) {
        dr->cb_slot = s_cb_prev_slot;
        if (_tcb > 0.0) s_perf_cb += perf_now() - _tcb;
        return;
    }
    ((rsx_state*)st)->vertex_constants_dirty = 0;
    s_cb_prev_slot = slot;
    s_cb_prev_vzs = vz_s;
    s_cb_prev_vzo = vz_o;
    s_cb_prev_valid = 1;

    char* dst = (char*)s_d3d.vp_cb_mapped
        + ((u64)s_d3d.vp_parity * MAX_DRAWS + slot) * VP_CB_STRIDE;
    memcpy(dst, st->vertex_constants, RSX_MAX_VERTEX_CONSTANTS * 16);
    if (_tcb > 0.0) s_perf_cb_cp++;
    /* VP_MVP=<N>: the constant bank as the shader will see it, for the first N
     * draws. A snapshot taken from a stale rsx_state looks exactly like a broken
     * vertex program from the outside -- both give zero fragments. */
    { static int cap = -1, seen = 0;
      if (cap < 0) { const char* e = getenv("VP_MVP"); cap = e ? atoi(e) : 0; }
      if (cap && seen < cap) { seen++;
        const float* c = (const float*)dst;
        int last_nz = -1;
        for (int i = 0; i < RSX_MAX_VERTEX_CONSTANTS * 4; i++)
            if (c[i] > 1e-9f || c[i] < -1e-9f) last_nz = i / 4;
        fprintf(stderr, "[VPMVP] slot=%u lastNZ=c%d  c260=(%g %g %g %g) c467=(%g %g %g %g)\n",
                slot, last_nz,
                c[260*4+0], c[260*4+1], c[260*4+2], c[260*4+3],
                c[467*4+0], c[467*4+1], c[467*4+2], c[467*4+3]); } }
    /* RSX_DBG_CB=<hex tex0 offset>: the constants as they land in the per-draw
     * constant buffer for that texture's draws -- i.e. exactly what the shader
     * samples, not what the CPU-side rsx_state holds. Those two agreeing is an
     * assumption worth checking directly when a draw transforms to nothing. */
    const float* vpx_dbg = (const float*)(dst + RSX_MAX_VERTEX_CONSTANTS * 16);
    { static const char* dc = (const char*)1; static u32 wantc = 0; static int n = 0;
      if (dc == (const char*)1) { dc = getenv("RSX_DBG_CB");
                                  wantc = dc ? (u32)strtoul(dc, NULL, 16) : 0; }
      if (wantc && dr && dr->tex[0].raw == wantc && n < 4) { n++;
          const float* c = (const float*)dst;
          fprintf(stderr, "[DUCKCB] slot=%u vs_idx=%d posscale=(%g %g %g) posoffset=(%g %g %g)%c",
                  slot, vs_idx, vpx_dbg[0], vpx_dbg[1], vpx_dbg[2],
                  vpx_dbg[4], vpx_dbg[5], vpx_dbg[6], 10);
          for (int r = 256; r <= 259; r++)
              fprintf(stderr, "[DUCKCB]   c%d=(%g %g %g %g)%c", r,
                      c[r*4+0], c[r*4+1], c[r*4+2], c[r*4+3], 10);
      } }

    /* Viewport epilogue (see the render_frame notes this logic came from):
     * x/y identity, z lane remaps GL clip z when the guest programs one. */
    float* vpx = (float*)(dst + RSX_MAX_VERTEX_CONSTANTS * 16);
    vpx[0] = vpx[1] = vpx[3] = 1.0f;
    vpx[4] = vpx[5] = vpx[7] = 0.0f;
    if (vs_[2] != 0.0f) { vpx[2] = vs_[2]; vpx[6] = vo_[2]; }
    else                { vpx[2] = 1.0f;   vpx[6] = 0.0f;   }
    /* DBG_ZOOM=<k> with DBG_CENTER="cx,cy": a debug camera applied in CLIP space,
     * not a framebuffer crop -- the geometry is re-rasterized at full resolution.
     * The shader epilogue already computes
     *     pos.xyz = _p.xyz * vp_posscale + _p.w * vp_posoffset
     * so recentring NDC point c and magnifying by k is exactly
     *     pos.xy = _p.xy * k + _p.w * (-c * k).
     * Rubber Ducky frames its ducks near the bottom edge of the viewport and its
     * camera only moves from the analog sticks, so without this there is no way
     * to look at the subject of the demo. It changes the view, nothing else:
     * same draws, same transform, same textures. */
    { static int z = -1; static float k = 1.0f, cx = 0.0f, cy = 0.0f;
      if (z < 0) { const char* e = getenv("DBG_ZOOM");
                   k = e ? (float)atof(e) : 1.0f;
                   z = (e && k > 0.0f) ? 1 : 0;
                   const char* ce = getenv("DBG_CENTER");
                   if (ce) { double a = 0, b = 0; sscanf(ce, "%lf,%lf", &a, &b);
                             cx = (float)a; cy = (float)b; } }
      if (z) { float ux = cx, uy = cy;
               static int lock = -1;
               if (lock < 0) { const char* le = getenv("DBG_LOCK"); lock = le ? atoi(le) : 0; }
               if (lock && s_lock_valid) { ux = s_lock_x; uy = s_lock_y; }
               vpx[0] = k; vpx[1] = k; vpx[4] = -ux * k; vpx[5] = -uy * k; } }

    /* Fallback projection: only if explicitly requested via VP_FIXPROJ=1 or when
     * all 16 matrix elements are zero (uninitialized). Check cached guest RAM
     * (st->vertex_constants) rather than write-combined upload memory (dst), and
     * only when the shader actually uses c[0..3]. */
    int uses_c03 = (vs_idx >= 0 && vs_idx < s_d3d.vp_vs_n)
                       ? s_d3d.vp_vs[vs_idx].uses_c03 : s_d3d.vp_uses_c03;
    int garbage = 0;
    if (uses_c03 && !env_on("VP_NOFIXPROJ", &s_env_vp_nofixproj)) {
        const float* sc = (const float*)st->vertex_constants;
        int all_zero = 1;
        for (int _i = 0; _i < 16; _i++) {
            if (sc[_i] != 0.0f) { all_zero = 0; break; }
        }
        garbage = all_zero;
    }
    /* VP_FIXPROJ=1 forces fallback projection override */
    if (garbage || env_on("VP_FIXPROJ", &s_env_vp_fixproj)) {
        float* c = (float*)dst;
        { static int _fb = 0; if (PS3_LOG_FIRST(_fb, 6))
            printf("[VPFB] fallback proj on draw slot %u (c00=%g vs_idx=%d)\n",
                   slot, ((const float*)st->vertex_constants)[0], vs_idx); }
        for (int _i = 0; _i < 16; _i++) c[_i] = 0.0f;
        c[0]=1.358f; c[5]=2.414f; c[11]=1.0f;
        c[10]=1.0f/99.0f; c[14]=-1.0f/99.0f;
        vpx[2] = 1.0f; vpx[6] = 0.0f;
    }
    if (_tcb > 0.0) s_perf_cb += perf_now() - _tcb;
}

/* The SET_SHADER_CONTROL bits a guest FP's translation depends on. */
#define FP_CTRL_BITS (CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS | CELL_GCM_SHADER_CONTROL_DEPTH_EXPORT)
static u32 rec_fp_ctrl(void)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    return st ? (st->shader_control & FP_CTRL_BITS) : CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS;
}

static inline u8 rsx_dma_to_loc(u32 dma)
{
    return (dma == CELL_GCM_CONTEXT_DMA_MEMORY_HOST_BUFFER) ? 2u : 1u;
}

static inline u8 rsx_tex_loc(u32 tex_format)
{
    return ((tex_format & 3u) == 2u) ? 2u : 1u;
}

/* The draw's depth surface (none when the surface format has no depth), and
 * whether it is a depth-only pass: colour target NONE, or a surface whose
 * colour and zeta offsets alias with colour writes / clears disabled. */
static void rec_zeta(D3D12DrawRecord* dr)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    int sel = (st && st->color_target == 2) ? 1 : 0;
    dr->rt_pitch[0] = st ? st->surface_color_pitch[sel] : 0;
    for (int i = 1; i < 4; i++)
        dr->rt_pitch[i] = st ? st->surface_color_pitch[i] : 0;
    dr->rt_loc = st ? rsx_dma_to_loc(st->surface_color_dma[sel]) : 1u;
    dr->rt_mrt_loc[0] = st ? rsx_dma_to_loc(st->surface_color_dma[1]) : 1u;
    dr->rt_mrt_loc[1] = st ? rsx_dma_to_loc(st->surface_color_dma[2]) : 1u;
    dr->rt_mrt_loc[2] = st ? rsx_dma_to_loc(st->surface_color_dma[3]) : 1u;
    dr->zeta_loc = st ? rsx_dma_to_loc(st->surface_zeta_dma) : 1u;
    dr->zeta_off = 0;
    dr->no_color = 0;
    if (!st || !((st->surface_format >> 5) & 7u)) return;
    dr->zeta_off = st->surface_zeta_offset;
    if (!dr->zeta_off) return;
    if (st->color_target == 0) {
        dr->no_color = 1;
    } else if (dr->zeta_off == dr->rt_off) {
        if (dr->is_clear) {
            if ((dr->clear_mask & 0x3u) && !(dr->clear_mask & 0xF0u))
                dr->no_color = 1;
        } else if (dr->cmask == 0 && (dr->zs_key & 0x23u)) {
            dr->no_color = 1;
        }
    }
}

/* Snapshot the guest viewport and scissor rects into the draw record. */
static inline void rec_vp_scissor(D3D12DrawRecord* dr)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    if (st) {
        dr->vp_x = st->viewport_x; dr->vp_y = st->viewport_y;
        dr->vp_w = st->viewport_w; dr->vp_h = st->viewport_h;
        dr->sc_x = st->scissor_x;  dr->sc_y = st->scissor_y;
        dr->sc_w = st->scissor_w;  dr->sc_h = st->scissor_h;
        dr->vp_scale[0] = st->viewport_scale[0];
        dr->vp_scale[1] = st->viewport_scale[1];
        dr->vp_scale[2] = st->viewport_scale[2];
        dr->vp_off[0] = st->viewport_offset[0];
        dr->vp_off[1] = st->viewport_offset[1];
        dr->vp_off[2] = st->viewport_offset[2];
    } else {
        dr->vp_x = dr->vp_y = dr->vp_w = dr->vp_h = 0;
        dr->sc_x = dr->sc_y = 0; dr->sc_w = dr->sc_h = 4096;
        dr->vp_scale[0] = dr->vp_scale[1] = dr->vp_scale[2] = 0.0f;
        dr->vp_off[0] = dr->vp_off[1] = dr->vp_off[2] = 0.0f;
    }
}

/* Snapshot polygon offset (NV4097_SET_POLY_OFFSET_FILL_ENABLE + SCALE_FACTOR/BIAS)
 * and blend factor (NV4097_SET_BLEND_COLOR / _COLOR2) into the draw record. */
static inline void rec_poly_offset_and_blend(D3D12DrawRecord* dr)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    dr->depth_bias = 0;
    dr->slope_bias = 0.0f;
    dr->blend_factor[0] = 1.0f;
    dr->blend_factor[1] = 1.0f;
    dr->blend_factor[2] = 1.0f;
    dr->blend_factor[3] = 1.0f;
    if (!st) return;

    static int po_en = -1;
    if (po_en < 0) {
        const char* e = getenv("PS3RECOMP_POLY_OFFSET");
        po_en = (e && *e && atoi(e) == 0) ? 0 : 1;
    }
    if (po_en && st->poly_offset_fill) {
        float slope = st->poly_offset_factor;
        float units = st->poly_offset_bias;
        if (slope != slope || slope == 0.0f) slope = 0.0f;
        if (units != units) units = 0.0f;
        /* cellGcmSetPolygonOffset doubles `units` for NV40's half-LSB register;
         * D3D12 DepthBias is in full D24_UNORM LSBs (and Z16 LSBs are 256x D24). */
        units *= 0.5f;
        if (((st->surface_format >> 5) & 7u) == 1u) units *= 256.0f;
        if (units > 1000000.0f) units = 1000000.0f;
        else if (units < -1000000.0f) units = -1000000.0f;
        dr->depth_bias = (int)lrintf(units);
        dr->slope_bias = slope;
    }

    const u32 c = st->blend_color;
    const u32 c2 = st->blend_color2;
    if ((dr->rt_fmt & 0x1Fu) == 0x0Bu) {
        dr->blend_factor[0] = (float)(c & 0xFFFFu) / 65535.0f;
        dr->blend_factor[1] = (float)(c >> 16) / 65535.0f;
        dr->blend_factor[2] = (float)(c2 & 0xFFFFu) / 65535.0f;
        dr->blend_factor[3] = (float)(c2 >> 16) / 65535.0f;
    } else {
        dr->blend_factor[0] = (float)((c >> 16) & 0xFFu) / 255.0f;
        dr->blend_factor[1] = (float)((c >> 8) & 0xFFu) / 255.0f;
        dr->blend_factor[2] = (float)(c & 0xFFu) / 255.0f;
        dr->blend_factor[3] = (float)(c >> 24) / 255.0f;
    }
    if (dr->blend) {
        u32 sf = st->blend_sfactor & 0xFFFFu;
        u32 df = st->blend_dfactor & 0xFFFFu;
        int uses_ca = (sf == 0x8003u || sf == 0x8004u || df == 0x8003u || df == 0x8004u);
        int uses_cc = (sf == 0x8001u || sf == 0x8002u || df == 0x8001u || df == 0x8002u);
        if (uses_ca && !uses_cc) {
            float a = dr->blend_factor[3];
            dr->blend_factor[0] = a;
            dr->blend_factor[1] = a;
            dr->blend_factor[2] = a;
        }
    }
}

/* Which offscreen surface (if any) does the current RSX state render to?
 * Returns 0 for a display buffer (backbuffer), else the surface's RAW RSX
 * offset. RTs are keyed by raw offset -- a texture bound at the same raw
 * offset is the same buffer (surface and texture registers share the offset
 * space; location bits differ but one title doesn't alias local vs main at
 * one offset), which sidesteps guessing the surface's context DMA location. */
static u32 current_rt_off(u32* out_w, u32* out_h, u32 out_mrt[3])
{
    extern int cellGcmOffsetIsDisplay(u32 offset);
    const rsx_state* st = s_d3d.current_rsx_state;
    if (out_w) *out_w = 0;
    if (out_h) *out_h = 0;
    if (out_mrt) out_mrt[0] = out_mrt[1] = out_mrt[2] = 0;
    if (!st) return 0;
    /* Surface clip dims when sane; always preserve them even for depth-only
     * passes (color_target == 0) so off_ds_get receives the true shadow map size. */
    u32 w = st->surface_clip_w, h = st->surface_clip_h;
    if (w < 1 || w > 4096 || h < 1 || h > 4096) { w = 0; h = 0; }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    if (st->color_target == 0) return 0;
    /* SET_SURFACE_COLOR_TARGET: 1 = A, 2 = B, 0x13 = MRT1 (A+B),
     * 0x17 = MRT2 (A+B+C), 0x1F = MRT3 (A+B+C+D). */
    int sel = (st->color_target == 2) ? 1 : 0;
    u32 raw = st->surface_color_offset[sel];
    if (out_mrt) {
        if (st->color_target >= 0x13) out_mrt[0] = st->surface_color_offset[1];
        if (st->color_target >= 0x17) out_mrt[1] = st->surface_color_offset[2];
        if (st->color_target >= 0x1F) out_mrt[2] = st->surface_color_offset[3];
    }
    { static int _rs = -1; if (_rs < 0) _rs = getenv("RT_SEQDBG") ? 1 : 0;
      static u32 _last = 0; static int _n2 = 0;
      if (_rs && st->surface_color_offset[0] != _last && _n2 < 400000) {
          _last = st->surface_color_offset[0]; _n2++;
          fprintf(stderr, "[RTSEQ] #%d -> 0x%X%c", _n2, _last, 10); } }
    { static int _ro = -1; if (_ro < 0) _ro = getenv("RT_OFFDBG") ? 1 : 0;
      static u32 _seen[32]; static int _ns = 0;
      if (_ro) { u32 _k = st->surface_color_offset[0] ^ (st->color_target << 24)
                        ^ (st->surface_clip_w << 8) ^ st->surface_format;
        int _f = 0; for (int _i = 0; _i < _ns; _i++) if (_seen[_i] == _k) _f = 1;
        if (!_f && _ns < 32) { _seen[_ns++] = _k;
        fprintf(stderr, "[RTOFF] fmt=0x%X tgt=0x%X off[0]=0x%X off[1]=0x%X zeta=0x%X clip=%ux%u disp=%d -> 0x%X\n",
                st->surface_format, st->color_target, st->surface_color_offset[0], st->surface_color_offset[1],
                st->surface_zeta_offset, st->surface_clip_w, st->surface_clip_h,
                cellGcmOffsetIsDisplay(raw), cellGcmOffsetIsDisplay(raw) ? 0 : raw); } } }
    if (cellGcmOffsetIsDisplay(raw)) return 0;
    /* RT_DISPLAY_BY_SIZE=1: also treat a single-target surface whose clip
     * exactly matches the display resolution as the backbuffer.
     *
     * cellGcmSetDisplayBuffer only registers the buffers the FLIP may point at;
     * a guest is free to render into a different surface of the same size and
     * flip to it later (PSGL does). Matching offsets alone then classifies every
     * draw as offscreen, has_display stays 0, and render_frame() -- which is
     * what draws ALL recorded geometry -- is never called. The backbuffer shows
     * only the clear, which looks exactly like "nothing rasterizes". */
    { static int _bs = -1; if (_bs < 0) _bs = getenv("RT_DISPLAY_BY_SIZE") ? 1 : 0;
      if (_bs && st->color_target < 0x13 &&
          st->surface_clip_w == s_d3d.guest_width && st->surface_clip_h == s_d3d.guest_height)
          return 0; }
    return raw;
}

/* RSX surface colour format (SET_SURFACE_FORMAT bits [4:0]) -> DXGI. Float
 * targets matter: wave's water height maps store SIGNED values (F_W16..),
 * demosaic's differential planes likewise -- RGBA8 clamps them to zero. */
static DXGI_FORMAT rsx_surface_dxgi(u32 fmt)
{
    switch (fmt & 0x1F) {
    case 0x0B: return DXGI_FORMAT_R16G16B16A16_FLOAT; /* F_W16Z16Y16X16 */
    case 0x0C: return DXGI_FORMAT_R32G32B32A32_FLOAT; /* F_W32Z32Y32X32 */
    case 0x0D: return DXGI_FORMAT_R32_FLOAT;          /* F_X32          */
    default:   return DXGI_FORMAT_R8G8B8A8_UNORM;
    }
}

static void off_surface_capture_csum(u8 loc, u32 off, u32 nbytes,
                                     u32* out_ea, u32* out_len, u32* out_csum)
{
    extern uint8_t* vm_base;
    extern uint32_t ppu_vm_size;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    extern u32 cellGcmResolveIO(u32 offset);
    *out_ea = 0; *out_len = 0; *out_csum = 0;
    if (!vm_base || !nbytes) return;
    u32 probe = nbytes;
    u32 ea = 0;
    if (loc == 2u) {
        ea = cellGcmResolveIO(off);
        if (!ea) return;
        if (probe > 65536u) probe = 65536u;
        u32 contig = 0x100000u - (off & 0xFFFFFu);
        u32 io_page = off & ~0xFFFFFu;
        u32 ea_page = ea & ~0xFFFFFu;
        while (contig < probe) {
            if (io_page > 0xFFFFFFFFu - 0x100000u || ea_page > 0xFFFFFFFFu - 0x100000u)
                break;
            io_page += 0x100000u;
            ea_page += 0x100000u;
            if (cellGcmResolveIO(io_page) != ea_page)
                break;
            u32 rem = probe - contig;
            contig += (rem > 0x100000u) ? 0x100000u : rem;
        }
        if (probe > contig) probe = contig;
    } else {
        if (off >= 0x10000000u) return;
        u32 vram_rem = 0x10000000u - off;
        if (probe > vram_rem) probe = vram_rem;
        if (probe > 262144u) probe = 262144u;
        ea = cellGcmResolveLocated(1, off);
        if (!ea || ea == 0xFFFFFFFFu) return;
    }
    if (ppu_vm_size && (u64)ea + probe > (u64)ppu_vm_size)
        probe = (ea < ppu_vm_size) ? (ppu_vm_size - ea) : 0u;
    if (probe < 8u) return;
    *out_ea = ea;
    *out_len = probe;
    *out_csum = tex_csum(vm_base + ea, probe, 0);
}

static int off_surface_guest_changed(u32 ea, u32 len, u32 csum)
{
    extern uint8_t* vm_base;
    if (!vm_base || !ea || len < 8u) return 0;
    return tex_csum(vm_base + ea, len, 0) != csum;
}

static inline int ranges_overlap_u32(u32 a, u32 sa, u32 b, u32 sb)
{
    if (!sa || !sb) return 0;
    u64 a0 = (u64)a, a1 = a0 + (u64)sa;
    u64 b0 = (u64)b, b1 = b0 + (u64)sb;
    return (a0 < b1) && (b0 < a1);
}

static u32 s_off_rt_gen_seq = 1;
static inline u32 off_rt_next_gen(void)
{
    u32 g = s_off_rt_gen_seq++;
    if (g == 0u || g == 0xFFFFFFFFu) {
        s_off_rt_gen_seq = 2u;
        g = 1u;
    }
    return g;
}

static u64 s_off_rt_bloom[128]; /* 8192-bit 2-hash bloom filter */
static int s_off_rt_ht[4096];     /* open-addressed hash table: 0=empty, slot+1=live */
static int s_off_rt_hi = 0;

static inline u32 off_rt_bloom_bit1(u32 off)
{
    return (((off >> 8) * 2654435761u) >> 19) & 8191u;
}

static inline u32 off_rt_bloom_bit2(u32 off)
{
    return (((off >> 4) * 2246822519u) >> 19) & 8191u;
}

static inline u32 off_rt_hint_idx(u32 off)
{
    return ((off >> 8) * 2654435761u) >> 20; /* 0..4095 */
}

static inline void off_rt_ht_insert(u32 off, int slot)
{
    u32 hk = off_rt_hint_idx(off);
    for (u32 step = 0; step < 4096u; step++) {
        u32 idx = (hk + step) & 4095u;
        if (s_off_rt_ht[idx] == 0) {
            s_off_rt_ht[idx] = slot + 1;
            return;
        }
    }
}

static void off_rt_bloom_rebuild(void)
{
    memset(s_off_rt_bloom, 0, sizeof(s_off_rt_bloom));
    memset(s_off_rt_ht, 0, sizeof(s_off_rt_ht));
    int hi = 0;
    for (int i = 0; i < MAX_OFF_RTS; i++) {
        if (s_d3d.off_rt[i].res) {
            u32 off = s_d3d.off_rt[i].off;
            u32 b1 = off_rt_bloom_bit1(off);
            u32 b2 = off_rt_bloom_bit2(off);
            s_off_rt_bloom[b1 >> 6] |= (1ull << (b1 & 63u));
            s_off_rt_bloom[b2 >> 6] |= (1ull << (b2 & 63u));
            off_rt_ht_insert(off, i);
            hi = i + 1;
        }
    }
    s_off_rt_hi = hi;
}

static int off_rt_find_loc(u32 off, u8 loc)
{
    if (!off || s_off_rt_hi == 0) return -1;
    u32 b1 = off_rt_bloom_bit1(off);
    if (!(s_off_rt_bloom[b1 >> 6] & (1ull << (b1 & 63u)))) return -1;
    u32 b2 = off_rt_bloom_bit2(off);
    if (!(s_off_rt_bloom[b2 >> 6] & (1ull << (b2 & 63u)))) return -1;
    u32 hk = off_rt_hint_idx(off);
    for (u32 step = 0; step < 4096u; step++) {
        int e = s_off_rt_ht[(hk + step) & 4095u];
        if (!e) return -1;
        int i = e - 1;
        if (s_d3d.off_rt[i].res && s_d3d.off_rt[i].off == off && s_d3d.off_rt[i].loc == loc)
            return i;
    }
    return -1;
}

static int off_rt_find(u32 off)
{
    if (!off || s_off_rt_hi == 0) return -1;
    u32 b1 = off_rt_bloom_bit1(off);
    if (!(s_off_rt_bloom[b1 >> 6] & (1ull << (b1 & 63u)))) return -1;
    u32 b2 = off_rt_bloom_bit2(off);
    if (!(s_off_rt_bloom[b2 >> 6] & (1ull << (b2 & 63u)))) return -1;
    u32 hk = off_rt_hint_idx(off);
    for (u32 step = 0; step < 4096u; step++) {
        int e = s_off_rt_ht[(hk + step) & 4095u];
        if (!e) return -1;
        int i = e - 1;
        if (s_d3d.off_rt[i].res && s_d3d.off_rt[i].off == off)
            return i;
    }
    return -1;
}

static void off_cube_invalidate_for_rt(u32 off, u8 loc, u32 size)
{
    if (!off) return;
    for (int i = 0; i < MAX_OFF_CUBES; i++) {
        OffCube* c = &s_d3d.off_cube[i];
        if (!c->res || c->loc != loc) continue;
        if (c->off == off && !c->used) {
            d3d12_defer_release(c->res);
            memset(c, 0, sizeof(*c));
            continue;
        }
        u64 span = (u64)c->w * (u64)c->h * 16ull * 6ull + 0x10000ull;
        if (off >= c->off && (u64)off < (u64)c->off + span) {
            for (int f = 0; f < 6; f++) c->face_gen[f] = 0xFFFFFFFFu;
        } else if (size && ranges_overlap_u32(off, size, c->off, (span > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)span)) {
            for (int f = 0; f < 6; f++) c->face_gen[f] = 0xFFFFFFFFu;
        }
    }
}

static void off_mip_invalidate_for_rt(u32 off, u8 loc, u32 size)
{
    if (!off) return;
    for (int i = 0; i < MAX_OFF_MIPS; i++) {
        OffMip* m = &s_d3d.off_mip[i];
        if (!m->res || m->loc != loc) continue;
        if (m->off == off && !m->used) {
            d3d12_defer_release(m->res);
            memset(m, 0, sizeof(*m));
            continue;
        }
        u64 span = (u64)m->w * (u64)m->h * 16ull * 2ull;
        if (off >= m->off && (u64)off < (u64)m->off + span) {
            for (u32 l = 0; l < OFF_MIP_LEVELS; l++) m->mip_gen[l] = 0xFFFFFFFFu;
        } else if (size && ranges_overlap_u32(off, size, m->off, (span > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)span)) {
            for (u32 l = 0; l < OFF_MIP_LEVELS; l++) m->mip_gen[l] = 0xFFFFFFFFu;
        }
    }
}

static void off_rt_invalidate_slot(int slot)
{
    if (slot < 0 || slot >= MAX_OFF_RTS || !s_d3d.off_rt[slot].res) return;
    u32 old_off = s_d3d.off_rt[slot].off;
    u8  old_loc = s_d3d.off_rt[slot].loc;
    u32 old_sz  = s_d3d.off_rt[slot].byte_size;
    off_cube_invalidate_for_rt(old_off, old_loc, old_sz);
    off_mip_invalidate_for_rt(old_off, old_loc, old_sz);
    d3d12_defer_release(s_d3d.off_rt[slot].res);
    if (s_d3d.off_rt[slot].up)
        d3d12_defer_release(s_d3d.off_rt[slot].up);
    memset(&s_d3d.off_rt[slot], 0, sizeof(s_d3d.off_rt[slot]));
    off_rt_bloom_rebuild();
}

static void off_surfaces_invalidate_overlap(u8 loc, u32 off, u32 size, int keep_rt, int keep_ds, int force);

/* Ensure an RT resource exists for this surface; (re)creates the RTV at
 * rt_rtv_heap[i] and the SRV at srv_heap[RT_SRV_BASE+i]. */
static int off_rt_get(u32 off, u32 w, u32 h, u32 rsx_fmt, u8 loc, int is_ds_copy)
{
    if (!off || !s_d3d.rt_rtv_heap || !s_d3d.srv_heap) return -1;
    if (!w) w = s_d3d.guest_width;
    if (!h) h = s_d3d.guest_height;
    u32 host_w = w, host_h = h;
    rsx_scale_dims(w, h, &host_w, &host_h);
    DXGI_FORMAT want_fmt = rsx_surface_dxgi(rsx_fmt);
    /* RT_FORCE_RGBA8=1: allocate every offscreen target as R8G8B8A8 rather than
     * its native format. A title whose final composite reads a half-float
     * surface cannot be shown with a plain CopyTextureRegion, and giving it an
     * 8-bit target costs HDR precision but makes the composite a same-format
     * copy. A stopgap for looking at the frame, not a rendering fix. */
    { static int f8 = -1;
      if (f8 < 0) { const char* e = getenv("RT_FORCE_RGBA8"); f8 = e ? atoi(e) : 0; }
      if (f8) want_fmt = DXGI_FORMAT_R8G8B8A8_UNORM; }
    u32 bpp = (want_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8u :
              (want_fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16u :
              (want_fmt == DXGI_FORMAT_R32_FLOAT) ? 4u : 4u;
    u64 nb64 = (u64)w * h * bpp;
    u32 nb = (nb64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)nb64;
    int evicted = 0;
    int slot = off_rt_find_loc(off, loc);
    if (slot >= 0) {
        OffRT* r = &s_d3d.off_rt[slot];
        if (r->w == w && r->h == h && r->rw == host_w && r->rh == host_h && r->dxgi == (u32)want_fmt) {
            r->used = 1;
            r->last_used_frame = s_d3d.frame_count;
            if (!is_ds_copy) {
                r->is_ds_copy = 0;
                r->byte_size = nb;
                if (r->write_epoch != s_d3d.present_epoch) {
                    off_surface_capture_csum(loc, off, nb,
                                             &r->guest_ea, &r->guest_probe_len, &r->guest_csum);
                    r->write_epoch = s_d3d.present_epoch;
                    r->csum_checked_epoch = s_d3d.present_epoch;
                    r->csum_2d_gen = cellGcm_2d_write_gen();
                }
            } else if (!r->is_ds_copy && r->write_epoch != s_d3d.present_epoch) {
                r->is_ds_copy = 1;
                r->byte_size = nb;
            }
    return slot;
        }
        /* Defer release until after wait_for_gpu() on the next frame so the
         * currently open command list never references a freed resource. */
        off_cube_invalidate_for_rt(r->off, r->loc, r->byte_size);
        off_mip_invalidate_for_rt(r->off, r->loc, r->byte_size);
        d3d12_defer_release(r->res); r->res = NULL;   /* dims/format changed */
        if (r->up) { d3d12_defer_release(r->up); r->up = NULL; }
        evicted = 1;
    } else {
        for (int i = 0; i < MAX_OFF_RTS; i++)
            if (!s_d3d.off_rt[i].res) { slot = i; break; }
        if (slot < 0) {   /* evict LRU entry not used this frame */
            u64 best_frame = ~0ull;
            for (int i = 0; i < MAX_OFF_RTS; i++) {
                if (!s_d3d.off_rt[i].used &&
                    (slot < 0 || s_d3d.off_rt[i].last_used_frame < best_frame)) {
                    slot = i;
                    best_frame = s_d3d.off_rt[i].last_used_frame;
                }
            }
            if (slot < 0) return -1;
            off_cube_invalidate_for_rt(s_d3d.off_rt[slot].off, s_d3d.off_rt[slot].loc,
                                       s_d3d.off_rt[slot].byte_size);
            off_mip_invalidate_for_rt(s_d3d.off_rt[slot].off, s_d3d.off_rt[slot].loc,
                                      s_d3d.off_rt[slot].byte_size);
            d3d12_defer_release(s_d3d.off_rt[slot].res);
            s_d3d.off_rt[slot].res = NULL;
            if (s_d3d.off_rt[slot].up) {
                d3d12_defer_release(s_d3d.off_rt[slot].up);
                s_d3d.off_rt[slot].up = NULL;
            }
            evicted = 1;
        }
    }
    OffRT* r = &s_d3d.off_rt[slot];
    D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {0};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = host_w; td.Height = host_h; td.DepthOrArraySize = 1; td.MipLevels = 1;
    td.Format = want_fmt; td.SampleDesc.Count = 1;
    td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv = {0};
    cv.Format = td.Format;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td,
            D3D12_RESOURCE_STATE_COPY_DEST, &cv,
            &IID_ID3D12Resource, (void**)&r->res))) {
        if (evicted) off_rt_bloom_rebuild();
        return -1;
    }
    r->off = off; r->w = w; r->h = h; r->rw = host_w; r->rh = host_h; r->dxgi = (u32)want_fmt;
    r->st = D3D12_RESOURCE_STATE_COPY_DEST;
    r->write_gen = off_rt_next_gen();
    r->used = 1;
    r->last_used_frame = s_d3d.frame_count;
    r->byte_size = nb;
    r->loc = loc;
    r->is_ds_copy = is_ds_copy ? 1u : 0u;
    if (!is_ds_copy) {
        off_surface_capture_csum(loc, off, nb,
                                 &r->guest_ea, &r->guest_probe_len, &r->guest_csum);
        r->write_epoch = s_d3d.present_epoch;
        r->csum_checked_epoch = s_d3d.present_epoch;
        r->csum_2d_gen = cellGcm_2d_write_gen();
    } else {
        r->write_epoch = 0;
        r->csum_checked_epoch = 0;
        r->csum_2d_gen = 0;
        r->guest_ea = 0;
        r->guest_csum = 0;
        r->guest_probe_len = 0;
    }
    if (evicted) {
        off_rt_bloom_rebuild();
    } else {
        u32 b1 = off_rt_bloom_bit1(off);
        u32 b2 = off_rt_bloom_bit2(off);
        s_off_rt_bloom[b1 >> 6] |= (1ull << (b1 & 63u));
        s_off_rt_bloom[b2 >> 6] |= (1ull << (b2 & 63u));
        off_rt_ht_insert(off, slot);
        if (slot + 1 > s_off_rt_hi) s_off_rt_hi = slot + 1;
    }
    rdoc_name((ID3D12Object*)r->res, "rt 0x%08X %ux%u rsxfmt %02X", off, w, h, rsx_fmt);

    /* Populate the new RT from guest memory: titles CPU-initialise their
     * render-target buffers (wave fills the height fields with texels of
     * (0,0,0, 1.0f) -- the .w is 'inverse of mass'; from an all-zero GPU
     * resource the water simulation can never boot). Guest data is
     * big-endian and tightly packed. */
    {
        extern uint8_t* vm_base;
        extern u32 cellGcmResolveLocated(int local, u32 offset);
        extern u32 cellGcmResolveIO(u32 offset);
        u32 pitch = (w * bpp + 255) & ~255u;
        u64 nbytes64 = (u64)h * w * bpp;
        u32 src = 0xFFFFFFFFu;
        if (!is_ds_copy && vm_base) {
            if (loc == 2u) {
                u32 io_ea = cellGcmResolveIO(off);
                if (io_ea && ((off & 0xFFFFFu) + nbytes64 <= 0x100000ull ||
                              (nbytes64 > 0 && cellGcmResolveIO(off + (u32)nbytes64 - 1u))))
                    src = cellGcmResolveLocated(0, off);
            } else if (off < 0x10000000u && (u64)off + nbytes64 <= 0x10000000ull) {
                src = cellGcmResolveLocated(1, off);
            }
        }
        if (vm_base && src != 0 && src != 0xFFFFFFFFu) {
            D3D12_HEAP_PROPERTIES hu = {0}; hu.Type = D3D12_HEAP_TYPE_UPLOAD;
            D3D12_RESOURCE_DESC bd = {0};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = (u64)pitch * h; bd.Height = 1; bd.DepthOrArraySize = 1;
            bd.MipLevels = 1; bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            ID3D12Resource* init_up = NULL;
            if (SUCCEEDED(s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &hu, D3D12_HEAP_FLAG_NONE, &bd,
                    D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                    &IID_ID3D12Resource, (void**)&init_up))) {
                void* mp = NULL; D3D12_RANGE nr = {0,0};
                if (SUCCEEDED(init_up->lpVtbl->Map(init_up, 0, &nr, &mp)) && mp) {
                    const u8* sp = vm_base + src;
                    for (u32 y = 0; y < h; y++) {
                        const u8* srow = sp + (u64)y * w * bpp;
                        u8* drow = (u8*)mp + (u64)y * pitch;
                        if (want_fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
                            /* guest A8R8G8B8 (bytes A,R,G,B) -> R,G,B,A */
                            for (u32 x = 0; x < w; x++) {
                                drow[x*4+0] = srow[x*4+1];
                                drow[x*4+1] = srow[x*4+2];
                                drow[x*4+2] = srow[x*4+3];
                                drow[x*4+3] = srow[x*4+0];
                            }
                        } else if (want_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                            for (u32 x = 0; x < w * 4; x++) {   /* u16 halves, BE */
                                drow[x*2+0] = srow[x*2+1];
                                drow[x*2+1] = srow[x*2+0];
                            }
                        } else {                                 /* u32 floats, BE */
                            u32 nw = (w * bpp) / 4;
                            for (u32 x = 0; x < nw; x++) {
                                drow[x*4+0] = srow[x*4+3];
                                drow[x*4+1] = srow[x*4+2];
                                drow[x*4+2] = srow[x*4+1];
                                drow[x*4+3] = srow[x*4+0];
                            }
                        }
                    }
                    init_up->lpVtbl->Unmap(init_up, 0, NULL);
                    D3D12_TEXTURE_COPY_LOCATION cdst = {0}, csrc = {0};
                    cdst.pResource = r->res;
                    cdst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    csrc.pResource = init_up;
                    csrc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    csrc.PlacedFootprint.Footprint.Format   = want_fmt;
                    csrc.PlacedFootprint.Footprint.Width    = w;
                    csrc.PlacedFootprint.Footprint.Height   = h;
                    csrc.PlacedFootprint.Footprint.Depth    = 1;
                    csrc.PlacedFootprint.Footprint.RowPitch = pitch;
                    s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &cdst, 0, 0, 0, &csrc, NULL);
                }
                d3d12_defer_release(init_up);
            }
        }
        {
            D3D12_RESOURCE_BARRIER b = {0};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource   = r->res;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
            r->st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        }
    }

    D3D12_CPU_DESCRIPTOR_HANDLE rh;
    s_d3d.rt_rtv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.rt_rtv_heap, &rh);
    rh.ptr += (u64)slot * s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
        s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    s_d3d.device->lpVtbl->CreateRenderTargetView(s_d3d.device, r->res, NULL, rh);

    D3D12_SHADER_RESOURCE_VIEW_DESC sv = {0};
    sv.Format = td.Format;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE sh;
    s_d3d.srv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &sh);
    sh.ptr += (u64)(RT_SRV_BASE + slot) * s_d3d.srv_inc;
    s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, r->res, &sv, sh);

    static int _log = 0;
    if (PS3_LOG_FIRST(_log, 8))
        printf("[D3D12] offscreen RT %d: off=0x%X %ux%u (host %ux%u, render-to-texture)\n",
               slot, off, w, h, host_w, host_h);
    return slot;
}

static D3D12_CPU_DESCRIPTOR_HANDLE off_rt_rtv(int slot)
{
    D3D12_CPU_DESCRIPTOR_HANDLE rh;
    s_d3d.rt_rtv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.rt_rtv_heap, &rh);
    rh.ptr += (u64)slot * s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
        s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    return rh;
}

/* Write a texture SRV (or a null SRV when res == NULL) at an absolute SRV
 * heap slot. Used to fill per-draw t0-t3 descriptor windows. */
static void srv_write_ex(u32 heap_slot, ID3D12Resource* res, DXGI_FORMAT fmt,
                         UINT mapping, int cube)
{
    u8 cb = cube ? 1u : 0u;
    if (heap_slot < SRV_HEAP_SIZE) {
        SrvCacheEntry* ce = &s_srv_cache[heap_slot];
        if (ce->res == res && ce->fmt == (u32)fmt && ce->mapping == mapping && ce->cube == cb &&
            (res == NULL || ce->gen == s_srv_cache_gen))
            return;
        ce->res     = res;
        ce->fmt     = (u32)fmt;
        ce->mapping = mapping;
        ce->gen     = s_srv_cache_gen;
        ce->cube    = cb;
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC sv = {0};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = mapping;
    sv.Texture2D.MipLevels = (UINT)-1;   /* every level the resource has */
    if (cube) {   /* must match the TextureCube declaration in the HLSL */
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = (UINT)-1;
        sv.TextureCube.MostDetailedMip = 0;
        sv.TextureCube.ResourceMinLODClamp = 0.0f;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE h = s_srv_cpu_start;
    h.ptr += (u64)heap_slot * s_d3d.srv_inc;
    s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, res, &sv, h);
}

static void srv_write(u32 heap_slot, ID3D12Resource* res, DXGI_FORMAT fmt, UINT mapping)
{
    srv_write_ex(heap_slot, res, fmt, mapping, 0);
}

static void off_rt_transition(int slot, D3D12_RESOURCE_STATES to)
{
    OffRT* r = &s_d3d.off_rt[slot];
    if (!r->res || r->st == to) return;
    D3D12_RESOURCE_BARRIER b = {0};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource   = r->res;
    b.Transition.StateBefore = r->st;
    b.Transition.StateAfter  = to;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    r->st = to;
}

static void off_cube_transition(int slot, D3D12_RESOURCE_STATES to)
{
    OffCube* c = &s_d3d.off_cube[slot];
    if (!c->res || c->st == to) return;
    D3D12_RESOURCE_BARRIER b = {0};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource   = c->res;
    b.Transition.StateBefore = c->st;
    b.Transition.StateAfter  = to;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    c->st = to;
}

static int off_cube_get(u32 off, u8 loc, u32 w, u32 h, DXGI_FORMAT fmt)
{
    if (!off || !w || !h || !s_d3d.device) return -1;
    int slot = -1;
    for (int i = 0; i < MAX_OFF_CUBES; i++) {
        if (s_d3d.off_cube[i].res && s_d3d.off_cube[i].off == off && s_d3d.off_cube[i].loc == loc) {
            slot = i;
            break;
        }
    }
    if (slot >= 0) {
        OffCube* c = &s_d3d.off_cube[slot];
        if (c->w == w && c->h == h && c->dxgi == (u32)fmt) {
            c->used = 1;
            c->last_used_frame = s_d3d.frame_count;
    return slot;
        }
        d3d12_defer_release(c->res);
        c->res = NULL;
    } else {
        for (int i = 0; i < MAX_OFF_CUBES; i++)
            if (!s_d3d.off_cube[i].res) { slot = i; break; }
        if (slot < 0) {
            u64 best_frame = ~0ull;
            for (int i = 0; i < MAX_OFF_CUBES; i++) {
                if (!s_d3d.off_cube[i].used &&
                    (slot < 0 || s_d3d.off_cube[i].last_used_frame < best_frame)) {
                    slot = i;
                    best_frame = s_d3d.off_cube[i].last_used_frame;
                }
            }
            if (slot < 0) return -1;
            d3d12_defer_release(s_d3d.off_cube[slot].res);
            s_d3d.off_cube[slot].res = NULL;
        }
    }
    OffCube* c = &s_d3d.off_cube[slot];
    D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {0};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w; td.Height = h; td.DepthOrArraySize = 6; td.MipLevels = 1;
    td.Format = fmt; td.SampleDesc.Count = 1;
    td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, NULL,
            &IID_ID3D12Resource, (void**)&c->res)))
        return -1;
    c->off = off; c->w = w; c->h = h; c->dxgi = (u32)fmt; c->loc = loc;
    c->st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for (int f = 0; f < 6; f++) c->face_gen[f] = 0xFFFFFFFFu;
    c->used = 1;
    c->last_used_frame = s_d3d.frame_count;
    rdoc_name((ID3D12Object*)c->res, "offcube 0x%08X %ux%u", off, w, h);
    return slot;
}

static void off_mip_transition(int slot, D3D12_RESOURCE_STATES to)
{
    OffMip* m = &s_d3d.off_mip[slot];
    if (!m->res || m->st == to) return;
    D3D12_RESOURCE_BARRIER b = {0};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource   = m->res;
    b.Transition.StateBefore = m->st;
    b.Transition.StateAfter  = to;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
    m->st = to;
}

/* Discover contiguous half-size OffRTs forming a GPU-rendered mip chain at
 * `base_off`. Returns the number of contiguous levels found (>= 2 to use). */
static u32 off_mip_find_chain(u32 base_off, u32 w, u32 h, u32 dxgi, u32 max_mips,
                              u8 loc, int out_rts[OFF_MIP_LEVELS])
{
    int rt0 = off_rt_find_loc(base_off, loc);
    if (rt0 < 0 || !w || !h || s_d3d.off_rt[rt0].is_ds_copy) return 0;
    if (s_d3d.off_rt[rt0].w != w || s_d3d.off_rt[rt0].h != h || s_d3d.off_rt[rt0].dxgi != dxgi)
        return 0;
    u32 bpp = (dxgi == (u32)DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8u :
              (dxgi == (u32)DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16u : 4u;
    u32 lim = (max_mips >= 2 && max_mips <= OFF_MIP_LEVELS) ? max_mips : OFF_MIP_LEVELS;
    out_rts[0] = rt0;
    u32 lvls = 1;
    u32 off = base_off, mw = w, mh = h;
    u32 rmw = s_d3d.off_rt[rt0].rw, rmh = s_d3d.off_rt[rt0].rh;
    while (lvls < lim && (mw > 1 || mh > 1) && (rmw > 1 || rmh > 1)) {
        off += mw * mh * bpp;
        mw = (mw > 1) ? (mw >> 1) : 1u;
        mh = (mh > 1) ? (mh >> 1) : 1u;
        rmw = (rmw > 1) ? (rmw >> 1) : 1u;
        rmh = (rmh > 1) ? (rmh >> 1) : 1u;
        int mrt = off_rt_find_loc(off, loc);
        if (mrt < 0 || s_d3d.off_rt[mrt].is_ds_copy) break;
        if (s_d3d.off_rt[mrt].w != mw || s_d3d.off_rt[mrt].h != mh ||
            s_d3d.off_rt[mrt].rw != rmw || s_d3d.off_rt[mrt].rh != rmh ||
            s_d3d.off_rt[mrt].dxgi != dxgi)
            break;
        out_rts[lvls++] = mrt;
    }
    return lvls;
}

static int off_mip_get(u32 off, u8 loc, u32 gw, u32 gh, u32 w, u32 h, DXGI_FORMAT fmt, u32 levels)
{
    if (!off || !w || !h || levels < 2 || levels > OFF_MIP_LEVELS || !s_d3d.device) return -1;
    int slot = -1;
    for (int i = 0; i < MAX_OFF_MIPS; i++) {
        if (s_d3d.off_mip[i].res && s_d3d.off_mip[i].off == off && s_d3d.off_mip[i].loc == loc) {
            slot = i;
            break;
        }
    }
    if (slot >= 0) {
        OffMip* m = &s_d3d.off_mip[slot];
        if (m->w == w && m->h == h && m->gw == gw && m->gh == gh &&
            m->dxgi == (u32)fmt && m->levels == levels) {
            m->used = 1;
            m->last_used_frame = s_d3d.frame_count;
    return slot;
        }
        d3d12_defer_release(m->res);
        m->res = NULL;
    } else {
        for (int i = 0; i < MAX_OFF_MIPS; i++)
            if (!s_d3d.off_mip[i].res) { slot = i; break; }
        if (slot < 0) {
            u64 best_frame = ~0ull;
            for (int i = 0; i < MAX_OFF_MIPS; i++) {
                if (!s_d3d.off_mip[i].used &&
                    (slot < 0 || s_d3d.off_mip[i].last_used_frame < best_frame)) {
                    slot = i;
                    best_frame = s_d3d.off_mip[i].last_used_frame;
                }
            }
            if (slot < 0) return -1;
            d3d12_defer_release(s_d3d.off_mip[slot].res);
            s_d3d.off_mip[slot].res = NULL;
        }
    }
    OffMip* m = &s_d3d.off_mip[slot];
    D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {0};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w; td.Height = h; td.DepthOrArraySize = 1; td.MipLevels = (UINT16)levels;
    td.Format = fmt; td.SampleDesc.Count = 1;
    td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, NULL,
            &IID_ID3D12Resource, (void**)&m->res)))
        return -1;
    m->off = off; m->w = w; m->h = h; m->gw = gw; m->gh = gh; m->dxgi = (u32)fmt; m->levels = levels; m->loc = loc;
    m->st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for (u32 l = 0; l < OFF_MIP_LEVELS; l++) m->mip_gen[l] = 0xFFFFFFFFu;
    m->used = 1;
    m->last_used_frame = s_d3d.frame_count;
    rdoc_name((ID3D12Object*)m->res, "offmip 0x%08X %ux%u mips=%u", off, w, h, levels);
    return slot;
}

static u64 s_off_ds_bloom[4];
static int s_off_ds_hi = 0;
static inline u32 off_ds_bloom_bit(u32 off)
{
    return ((off >> 8) * 2654435761u) >> 24;
}

static void off_ds_bloom_rebuild(void)
{
    memset(s_off_ds_bloom, 0, sizeof(s_off_ds_bloom));
    int hi = 0;
    for (int i = 0; i < MAX_OFF_DS; i++) {
        if (s_d3d.off_ds[i].res) {
            u32 b = off_ds_bloom_bit(s_d3d.off_ds[i].off);
            s_off_ds_bloom[b >> 6] |= (1ull << (b & 63u));
            hi = i + 1;
        }
    }
    s_off_ds_hi = hi;
}

static int off_ds_find_loc(u32 off, u8 loc)
{
    if (!off || s_off_ds_hi == 0) return -1;
    u32 b = off_ds_bloom_bit(off);
    if (!(s_off_ds_bloom[b >> 6] & (1ull << (b & 63u)))) return -1;
    for (int i = 0; i < s_off_ds_hi; i++)
        if (s_d3d.off_ds[i].res && s_d3d.off_ds[i].off == off && s_d3d.off_ds[i].loc == loc) return i;
    return -1;
}

static void off_ds_invalidate_slot(int idx)
{
    if (idx < 0 || idx >= MAX_OFF_DS || !s_d3d.off_ds[idx].res) return;
    OffDS* z = &s_d3d.off_ds[idx];
    u32 old_off = z->off;
    u8 old_loc = z->loc;
    d3d12_defer_release(z->res);
    memset(z, 0, sizeof(*z));
    off_ds_bloom_rebuild();
    int crt = off_rt_find_loc(old_off, old_loc);
    if (crt >= 0 && s_d3d.off_rt[crt].is_ds_copy)
        off_rt_invalidate_slot(crt);
}

static D3D12_CPU_DESCRIPTOR_HANDLE off_ds_dsv(int i)
{
    D3D12_CPU_DESCRIPTOR_HANDLE h;
    s_d3d.ds_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.ds_heap, &h);
    h.ptr += (u64)i * s_d3d.device->lpVtbl->GetDescriptorHandleIncrementSize(
        s_d3d.device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    return h;
}

static void off_ds_transition(int i, D3D12_RESOURCE_STATES to)
{
    OffDS* z = &s_d3d.off_ds[i];
    if (!z->res || z->st == to) return;
    D3D12_RESOURCE_BARRIER br = {0};
    br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    br.Transition.pResource   = z->res;
    br.Transition.StateBefore = z->st;
    br.Transition.StateAfter  = to;
    br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &br);
    z->st = to;
}

static void off_surfaces_invalidate_overlap(u8 loc, u32 off, u32 size, int keep_rt, int keep_ds, int force)
{
    if (!off || !size) return;
    for (int i = 0; i < MAX_OFF_RTS; i++) {
        if (i == keep_rt) continue;
        OffRT* r = &s_d3d.off_rt[i];
        if (!r->res || r->loc != loc) continue;
        if (!force && (r->used || r->write_epoch == s_d3d.present_epoch)) continue;
        u32 rsz = r->byte_size ? r->byte_size : 1u;
        if (ranges_overlap_u32(r->off, rsz, off, size))
            off_rt_invalidate_slot(i);
    }
    for (int i = 0; i < MAX_OFF_DS; i++) {
        if (i == keep_ds) continue;
        OffDS* z = &s_d3d.off_ds[i];
        if (!z->res || z->loc != loc) continue;
        if (!force && (z->last_frame == s_d3d.frame_count || z->write_epoch == s_d3d.present_epoch)) continue;
        u32 zsz = z->byte_size ? z->byte_size : 1u;
        if (ranges_overlap_u32(z->off, zsz, off, size))
            off_ds_invalidate_slot(i);
    }
}

/* The depth surface at this zeta offset, made on first use at the size of the
 * pass that binds it. A larger pass on the same offset grows it (contents
 * lost); a smaller one uses it as it is, so passes of two sizes sharing one
 * depth surface do not recreate it every frame. With the pool full, an entry
 * no pass bound this frame makes way. */
static int off_ds_get(u32 off, u32 w, u32 h, u8 loc)
{
    if (!off || !w || !h) {
        int i = off_ds_find_loc(off, loc);
        if (i >= 0) {
            OffDS* z = &s_d3d.off_ds[i];
            z->last_frame = s_d3d.frame_count;
            if (z->write_epoch != s_d3d.present_epoch) {
                u64 nb64 = (u64)z->w * z->h * 4u;
                u32 nb = (nb64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)nb64;
                z->byte_size = nb;
                off_surface_capture_csum(loc, off, nb,
                                         &z->guest_ea, &z->guest_probe_len, &z->guest_csum);
                z->write_epoch = s_d3d.present_epoch;
                z->csum_checked_epoch = s_d3d.present_epoch;
                z->csum_2d_gen = cellGcm_2d_write_gen();
            }
        }
        return i;
    }
    int evicted = 0;
    int i = off_ds_find_loc(off, loc);
    if (i >= 0) {
        OffDS* z = &s_d3d.off_ds[i];
        z->last_frame = s_d3d.frame_count;
        if (z->write_epoch != s_d3d.present_epoch) {
            u64 nb64 = (u64)z->w * z->h * 4u;
            u32 nb = (nb64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)nb64;
            z->byte_size = nb;
            off_surface_capture_csum(loc, off, nb,
                                     &z->guest_ea, &z->guest_probe_len, &z->guest_csum);
            z->write_epoch = s_d3d.present_epoch;
            z->csum_checked_epoch = s_d3d.present_epoch;
            z->csum_2d_gen = cellGcm_2d_write_gen();
        }
        if (w <= z->w && h <= z->h) return i;
        if (z->w > w) w = z->w;
        if (z->h > h) h = z->h;
    } else {
        for (i = 0; i < MAX_OFF_DS && s_d3d.off_ds[i].res; i++) {}
        if (i >= MAX_OFF_DS) {
            int best = -1;
            u64 best_frame = ~0ull;
            for (int j = 0; j < MAX_OFF_DS; j++) {
                if (s_d3d.off_ds[j].last_frame != s_d3d.frame_count &&
                    (best < 0 || s_d3d.off_ds[j].last_frame < best_frame)) {
                    best = j;
                    best_frame = s_d3d.off_ds[j].last_frame;
                }
            }
            if (best < 0) return -1;
            i = best;
            evicted = 1;
        }
    }
    if (s_d3d.off_ds[i].res) {
        int crt = off_rt_find_loc(s_d3d.off_ds[i].off, s_d3d.off_ds[i].loc);
        if (crt >= 0 && s_d3d.off_rt[crt].is_ds_copy)
            off_rt_invalidate_slot(crt);
        d3d12_defer_release(s_d3d.off_ds[i].res);
        s_d3d.off_ds[i].res = NULL;
    }
    if (!s_d3d.ds_heap) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {0};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        hd.NumDescriptors = MAX_OFF_DS;
        if (FAILED(s_d3d.device->lpVtbl->CreateDescriptorHeap(
                s_d3d.device, &hd, &IID_ID3D12DescriptorHeap, (void**)&s_d3d.ds_heap))) {
            if (evicted) off_ds_bloom_rebuild();
            return -1;
        }
    }
    u32 host_w = w, host_h = h;
    rsx_scale_dims(w, h, &host_w, &host_h);
    D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {0};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = host_w; td.Height = host_h; td.DepthOrArraySize = 1; td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R24G8_TYPELESS; td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv = {0};
    cv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    cv.DepthStencil.Depth = 1.0f;
    OffDS* z = &s_d3d.off_ds[i];
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv,
            &IID_ID3D12Resource, (void**)&z->res))) {
        if (evicted) off_ds_bloom_rebuild();
        return -1;
    }
    z->off = off; z->w = w; z->h = h; z->rw = host_w; z->rh = host_h; z->loc = loc;
    if (evicted) {
        off_ds_bloom_rebuild();
    } else {
        u32 b = off_ds_bloom_bit(off); s_off_ds_bloom[b >> 6] |= (1ull << (b & 63u));
        if (i + 1 > s_off_ds_hi) s_off_ds_hi = i + 1;
    }
    z->st = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    z->cleared = 0; z->gen = 0; z->conv_gen = 0xFFFFFFFFu;
    z->last_frame = s_d3d.frame_count;
    z->write_epoch = s_d3d.present_epoch;
    z->csum_checked_epoch = s_d3d.present_epoch;
    z->csum_2d_gen = cellGcm_2d_write_gen();
    {
        u64 nb64 = (u64)w * h * 4u;
        u32 nb = (nb64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (u32)nb64;
        z->byte_size = nb;
        off_surface_capture_csum(loc, off, nb,
                                 &z->guest_ea, &z->guest_probe_len, &z->guest_csum);
    }
    D3D12_DEPTH_STENCIL_VIEW_DESC dv = {0};
    dv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    s_d3d.device->lpVtbl->CreateDepthStencilView(s_d3d.device, z->res, &dv, off_ds_dsv(i));
    D3D12_SHADER_RESOURCE_VIEW_DESC sv = {0};
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE sh;
    s_d3d.srv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &sh);
    sh.ptr += (u64)(DS_SRV_BASE + i * 2) * s_d3d.srv_inc;
    sv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, z->res, &sv, sh);
    sh.ptr += s_d3d.srv_inc;
    sv.Format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
    sv.Texture2D.PlaneSlice = 1;
    s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, z->res, &sv, sh);
    return i;
}

static int off_ds_match_for_tex(const D3D12DrawRecord* dr, int u)
{
    if (!dr->tex[u].set || dr->tex[u].cube) return -1;
    int ds = off_ds_find_loc(dr->tex[u].raw, dr->tex[u].loc);
    if (ds < 0) return -1;
    OffDS* z = &s_d3d.off_ds[ds];
    u32 bf = dr->tex[u].fmt & 0x9Fu;
    int is_depth_fmt = (bf >= 0x90u && bf <= 0x93u);
    int is_packed_argb = (bf == 0x85u);
    if (!is_depth_fmt && !is_packed_argb) {
        if (z->write_epoch != s_d3d.present_epoch && z->last_frame != s_d3d.frame_count)
            off_ds_invalidate_slot(ds);
        return -1;
    }
    if (z->write_epoch != s_d3d.present_epoch) {
        if (z->loc == 2u && dr->tex[u].off && z->guest_ea && dr->tex[u].off != z->guest_ea) {
            if (z->last_frame != s_d3d.frame_count)
                off_ds_invalidate_slot(ds);
            return -1;
        }
        u32 cur_2d_gen = cellGcm_2d_write_gen();
        if (z->csum_checked_epoch != s_d3d.present_epoch || z->csum_2d_gen != cur_2d_gen) {
            z->csum_checked_epoch = s_d3d.present_epoch;
            z->csum_2d_gen = cur_2d_gen;
            if (off_surface_guest_changed(z->guest_ea, z->guest_probe_len, z->guest_csum)) {
                if (z->last_frame != s_d3d.frame_count)
                    off_ds_invalidate_slot(ds);
                return -1;
            }
        }
        if (is_packed_argb)
            return -1;
    }
    if (is_packed_argb) {
        int rt = off_rt_find_loc(dr->tex[u].raw, dr->tex[u].loc);
        if (rt >= 0 && !s_d3d.off_rt[rt].is_ds_copy &&
            s_d3d.off_rt[rt].write_epoch == s_d3d.present_epoch)
            return -1;
    }
    return ds;
}

/* Pipeline for the colour copy of a depth surface: what a guest sampling the
 * surface as A8R8G8B8 reads. The D24S8 word sits big-endian in memory, depth in
 * the top 24 bits, so the bytes are A = depth[23:16], R = depth[15:8],
 * G = depth[7:0], B = stencil. */
static int dsconv_init(void)
{
    if (s_d3d.dsconv_pso) return 1;
    static int failed = 0;
    if (failed) return 0;
    failed = 1;
    static const char vs[] =
        "float4 main(uint id : SV_VertexID) : SV_Position {\n"
        "    float2 p = float2((id << 1) & 2, id & 2);\n"
        "    return float4(p * float2(2, -2) + float2(-1, 1), 0, 1);\n"
        "}\n";
    static const char ps[] =
        "Texture2D<float> dz : register(t0);\n"
        "Texture2D<uint2> dst : register(t1);\n"
        "float4 main(float4 pos : SV_Position) : SV_Target {\n"
        "    int3 p = int3(pos.xy, 0);\n"
        "    uint d = (uint)round(saturate(dz.Load(p)) * 16777215.0);\n"
        "    uint s = dst.Load(p).y;\n"
        "    return float4((d >> 8) & 255u, d & 255u, s & 255u, d >> 16) / 255.0;\n"
        "}\n";
    ID3DBlob *vb = NULL, *pb = NULL, *err = NULL;
    if (FAILED(D3DCompile(vs, sizeof vs - 1, "dsconv_vs", NULL, NULL, "main", "vs_5_0", 0, 0, &vb, &err)) ||
        FAILED(D3DCompile(ps, sizeof ps - 1, "dsconv_ps", NULL, NULL, "main", "ps_5_0", 0, 0, &pb, &err))) {
        printf("[D3D12] depth copy shader: %s%c", err ? (const char*)err->lpVtbl->GetBufferPointer(err) : "?", 10);
        return 0;
    }
    D3D12_DESCRIPTOR_RANGE rg = {0};
    rg.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rg.NumDescriptors = 2;
    D3D12_ROOT_PARAMETER rp = {0};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 1;
    rp.DescriptorTable.pDescriptorRanges = &rg;
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_ROOT_SIGNATURE_DESC rd = {0};
    rd.NumParameters = 1; rd.pParameters = &rp;
    ID3DBlob* sig = NULL;
    if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err)) ||
        FAILED(s_d3d.device->lpVtbl->CreateRootSignature(s_d3d.device, 0, sig->lpVtbl->GetBufferPointer(sig),
               sig->lpVtbl->GetBufferSize(sig), &IID_ID3D12RootSignature, (void**)&s_d3d.dsconv_rs)))
        return 0;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = s_d3d.dsconv_rs;
    pd.VS.pShaderBytecode = vb->lpVtbl->GetBufferPointer(vb);
    pd.VS.BytecodeLength  = vb->lpVtbl->GetBufferSize(vb);
    pd.PS.pShaderBytecode = pb->lpVtbl->GetBufferPointer(pb);
    pd.PS.BytecodeLength  = pb->lpVtbl->GetBufferSize(pb);
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = UINT_MAX;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pd.SampleDesc.Count = 1;
    if (FAILED(s_d3d.device->lpVtbl->CreateGraphicsPipelineState(
            s_d3d.device, &pd, &IID_ID3D12PipelineState, (void**)&s_d3d.dsconv_pso)))
        return 0;
    failed = 0;
    return 1;
}

/* Refresh the colour copy (offscreen RT `rt`) of depth surface `i`. Leaves
 * the guest path's root signature, heaps and targets unbound. */
static void ds_convert(int i, int rt)
{
    if (rt < 0 || !dsconv_init()) return;
    ID3D12GraphicsCommandList* cl = s_d3d.cmd_list;
    OffRT* r = &s_d3d.off_rt[rt];
    off_ds_transition(i, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    off_rt_transition(rt, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = off_rt_rtv(rt);
    cl->lpVtbl->OMSetRenderTargets(cl, 1, &rh, FALSE, NULL);
    D3D12_VIEWPORT vp = {0, 0, (float)r->rw, (float)r->rh, 0.0f, 1.0f};
    D3D12_RECT sc = {0, 0, (LONG)r->rw, (LONG)r->rh};
    cl->lpVtbl->RSSetViewports(cl, 1, &vp);
    cl->lpVtbl->RSSetScissorRects(cl, 1, &sc);
    cl->lpVtbl->SetGraphicsRootSignature(cl, s_d3d.dsconv_rs);
    cl->lpVtbl->SetPipelineState(cl, s_d3d.dsconv_pso);
    ID3D12DescriptorHeap* hp[] = { s_d3d.srv_heap };
    cl->lpVtbl->SetDescriptorHeaps(cl, 1, hp);
    D3D12_GPU_DESCRIPTOR_HANDLE gh;
    s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh);
    gh.ptr += (u64)(DS_SRV_BASE + i * 2) * s_d3d.srv_inc;
    cl->lpVtbl->SetGraphicsRootDescriptorTable(cl, 0, gh);
    cl->lpVtbl->IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl->lpVtbl->DrawInstanced(cl, 3, 1, 0, 0);
    off_ds_transition(i, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    s_d3d.off_ds[i].conv_gen = s_d3d.off_ds[i].gen;
}

/* Set by the present entry point: 1 = this batch ends with a swapchain
 * Present, 0 = execute the recorded draws only. An OFFSCREEN-only batch (a
 * render-to-texture pass) must still run -- it is what fills the texture a
 * later batch samples -- but presenting it would show a half-built frame. */
static int s_present_this_frame = 1;

/* Resolve a DRAW_*_TEX value: a hex raw offset, or the literal "duck" for the
 * content-identified duck texture. */
static u32 draw_filter_tex(const char* e)
{
    if (!e) return 0;
    if (e[0] == 'd' && e[1] == 'u') return s_duck_raw;
    return (u32)strtoul(e, NULL, 16);
}

/* Copy the current backbuffer into s_screen_copy. Called mid-frame the moment
 * the reduced-viewport passes finish -- this title renders its reflection into
 * the TOP-LEFT REGION of the render target and the main scene then overwrites
 * it, so a snapshot taken at end of frame contains the scene, not the
 * reflection. Also called at end of frame as a fallback for frames with no
 * reduced-viewport pass. */
static void screen_copy_capture(u32 fi)
{
    static int en = -1;
    if (en < 0) { const char* e = getenv("SCREEN_AS_TEX"); en = e ? atoi(e) : 1; }
    if (!en || !s_d3d.device) return;
            if (!s_screen_copy) {
                D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
                D3D12_RESOURCE_DESC td = {0};
                td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                td.Width = s_d3d.width; td.Height = s_d3d.height;
                td.DepthOrArraySize = 1; td.MipLevels = 1;
                td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
                td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
                if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                        s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &td,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, NULL,
                        &IID_ID3D12Resource, (void**)&s_screen_copy)))
                    s_screen_copy = NULL;
            }
            if (s_screen_copy) {
                D3D12_RESOURCE_BARRIER bb[2] = {0};
                bb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                bb[0].Transition.pResource   = s_d3d.render_targets[fi];
                bb[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
                bb[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
                bb[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                bb[1] = bb[0];
                bb[1].Transition.pResource   = s_screen_copy;
                bb[1].Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                bb[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
                s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, bb);

                s_d3d.cmd_list->lpVtbl->CopyResource(s_d3d.cmd_list,
                    s_screen_copy, s_d3d.render_targets[fi]);

                bb[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
                bb[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
                bb[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                bb[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, bb);

                /* SCREENCOPY_DUMP=1: stage the captured image into the readback
                 * buffer so it can be written out and LOOKED AT. Claiming a
                 * capture happened is not the same as showing what is in it. */
                { static int sd = -1;
                  if (sd < 0) { const char* e = getenv("SCREENCOPY_DUMP"); sd = e ? atoi(e) : 0; }
                  if (sd && s_d3d.readback_buf) {
                      D3D12_RESOURCE_BARRIER t = {0};
                      t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                      t.Transition.pResource   = s_screen_copy;
                      t.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                      t.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
                      t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                      s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &t);

                      D3D12_TEXTURE_COPY_LOCATION cd = {0}, cs = {0};
                      cd.pResource = s_d3d.readback_buf;
                      cd.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                      cd.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8G8B8A8_UNORM;
                      cd.PlacedFootprint.Footprint.Width    = s_d3d.width;
                      cd.PlacedFootprint.Footprint.Height   = s_d3d.height;
                      cd.PlacedFootprint.Footprint.Depth    = 1;
                      cd.PlacedFootprint.Footprint.RowPitch = s_d3d.readback_pitch;
                      cs.pResource = s_screen_copy;
                      cs.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                      s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &cd, 0, 0, 0, &cs, NULL);

                      t.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
                      t.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                      s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &t);
                      s_sc_dump_pending = 1;
                  } }
            }

}

/* rsx_topology -> D3D_PRIMITIVE_TOPOLOGY. Spelled out rather than relying on
 * the two enums happening to agree: the draw record carries the neutral value
 * so a second backend can read it, and this is the one place it becomes a D3D
 * one. */
static D3D12_PRIMITIVE_TOPOLOGY topo_to_d3d(u32 t)
{
    switch (t) {
    case RSX_TOPOLOGY_POINTS:         return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
    case RSX_TOPOLOGY_LINES:          return D3D_PRIMITIVE_TOPOLOGY_LINELIST;
    case RSX_TOPOLOGY_LINE_STRIP:     return D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
    case RSX_TOPOLOGY_TRIANGLE_STRIP: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    case RSX_TOPOLOGY_TRIANGLES:      return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    default:                          return D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    }
}

/* GCM_GUEST_FB=<off>,<w>,<h>,<pitch> -- present the guest display buffer.
 *
 * A title that composites its final image with the RSX 2D engine assembles it
 * in GUEST memory: nv3089_blit is a CPU copy and never touches D3D12, and the
 * draw pass below only runs when a recorded draw targets the display surface,
 * which for such a title never happens. The frame is finished, in the wrong
 * memory, and the swapchain shows only the clear. Copy it across.
 *
 * Off unless the offset and geometry are given, so nothing else changes. */
/* GPU-side composite of an offscreen RT onto the backbuffer.
 *
 * A title that finishes its frame with the RSX 2D engine blits a rendered
 * surface into the display buffer. That surface lives in guest RAM, which the
 * D3D12 path never writes -- the scene is on the GPU -- so the CPU copy in
 * nv3089_blit faithfully moves zeros. The backend already holds the same
 * surface as a texture, so do the composite here instead. Triggered from
 * cellGcmSys under GCM_COMPOSITE_RT. */
static u32 s_composite_src = 0;
static int s_last_drawn_slot = -1;
static u32 s_last_drawn_off  = 0;

void rsx_d3d12_composite_from_offscreen(u32 raw_off) { s_composite_src = raw_off; }

static void composite_present(u32 fi)
{
    u32 want = s_composite_src;
    s_composite_src = 0;
    if (!want) return;
    /* want == 2 means "whatever this frame's draws targeted" -- the one thing
     * guaranteed to hold geometry, and immune to the offset collision above. */
    int i;
    if (want == 2u) { i = s_last_drawn_slot; want = s_last_drawn_off; }
    else            { i = off_rt_find(want); }
    if (i < 0 || !s_d3d.off_rt[i].res) return;
    OffRT* r = &s_d3d.off_rt[i];
    /* Same-format copy only; a half-float source would need a converting draw. */
    if (r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM) {
        static int w1 = 0;
        if (PS3_LOG_FIRST(w1, 2))
            fprintf(stderr, "[COMPOSITE] RT 0x%08X is dxgi=%u, not R8G8B8A8 -- needs a draw%c",
                    want, r->dxgi, 10);
        return;
    }
    u32 cw = r->rw < s_d3d.width  ? r->rw : s_d3d.width;
    u32 ch = r->rh < s_d3d.height ? r->rh : s_d3d.height;
    if (!cw || !ch) return;
    { static int n = 0;
      if (PS3_LOG_FIRST(n, 3)) fprintf(stderr, "[COMPOSITE] RT 0x%08X %ux%u -> backbuffer%c",
                           want, cw, ch, 10); }

    D3D12_RESOURCE_BARRIER b[2] = {0};
    b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[0].Transition.pResource   = r->res;
    b[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b[0].Transition.StateBefore = r->st;
    b[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b[1] = b[0];
    b[1].Transition.pResource   = s_d3d.render_targets[fi];
    b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    b[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, b);

    D3D12_TEXTURE_COPY_LOCATION dl = {0}, sl = {0};
    dl.pResource = s_d3d.render_targets[fi];
    dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dl.SubresourceIndex = 0;
    sl.pResource = r->res;
    sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; sl.SubresourceIndex = 0;
    D3D12_BOX box = {0};
    box.left = 0; box.top = 0; box.front = 0;
    box.right = cw; box.bottom = ch; box.back = 1;
    s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dl, 0, 0, 0, &sl, &box);

    b[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b[0].Transition.StateAfter  = r->st;
    b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, b);
}


static void guest_fb_present(u32 fi)
{
    static int inited = 0;
    static u32 off, gw, gh, gpitch, up_pitch;
    static ID3D12Resource* up = NULL;
    if (!inited) {
        inited = 1;
        const char* e = getenv("GCM_GUEST_FB");
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!e || sscanf(e, "%i,%u,%u,%u", &a, &b, &c, &d) != 4 || !b || !c) return;
        off = a; gw = b; gh = c; gpitch = d;
        up_pitch = (gw * 4u + 255u) & ~255u;      /* D3D12 wants 256-byte rows */
        D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd = {0};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width  = (u64)up_pitch * gh; bd.Height = 1;
        bd.DepthOrArraySize = 1; bd.MipLevels = 1;
        bd.Format = DXGI_FORMAT_UNKNOWN; bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&up)))
            up = NULL;
        fprintf(stderr, "[GUESTFB] presenting guest 0x%08X %ux%u pitch %u -> backbuffer%c",
                off, gw, gh, gpitch, 10);
    }
    if (!up) return;
    { extern u8* vm_base;
      if (!vm_base) return;
      /* RSX local memory is mapped at guest 0xC0000000. */
      const u8* srow = vm_base + 0xC0000000u + off;
      void* m = NULL; D3D12_RANGE nr = {0, 0};
      if (FAILED(up->lpVtbl->Map(up, 0, &nr, &m)) || !m) return;
      for (u32 y = 0; y < gh; y++) {
          const u8* s = srow + (size_t)y * gpitch;
          u8* dp = (u8*)m + (size_t)y * up_pitch;
          for (u32 x = 0; x < gw; x++) {   /* guest B,G,R,A -> backbuffer R,G,B,A */
              dp[x*4+0] = s[x*4+2]; dp[x*4+1] = s[x*4+1];
              dp[x*4+2] = s[x*4+0]; dp[x*4+3] = 0xFF;
          }
      }
      D3D12_RANGE wr = {0, (SIZE_T)up_pitch * gh};
      up->lpVtbl->Unmap(up, 0, &wr); }

    D3D12_RESOURCE_BARRIER gb = {0};
    gb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    gb.Transition.pResource   = s_d3d.render_targets[fi];
    gb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    gb.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    gb.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &gb);

    D3D12_TEXTURE_COPY_LOCATION dl = {0}, sl = {0};
    dl.pResource = s_d3d.render_targets[fi];
    dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dl.SubresourceIndex = 0;
    sl.pResource = up; sl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    sl.PlacedFootprint.Offset = 0;
    sl.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8G8B8A8_UNORM;
    sl.PlacedFootprint.Footprint.Width    = gw;
    sl.PlacedFootprint.Footprint.Height   = gh;
    sl.PlacedFootprint.Footprint.Depth    = 1;
    sl.PlacedFootprint.Footprint.RowPitch = up_pitch;
    s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dl, 0, 0, 0, &sl, NULL);

    gb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    gb.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &gb);
}

/* SCANOUT_FB=0 disables. Automatic CPU-blit scanout fallback: when the frame
 * recorded no RSX work at all (s_dbg_last_draws == 0) but the flip names a
 * registered VRAM display buffer, the title renders on the CPU and writes its
 * display buffer straight into guest VRAM (TanakaDOOM-cGcm: software 320x200
 * renderer, zero RSX commands, ever). The normal path presents a never-rendered
 * surface = black. Copy the guest bytes to the backbuffer instead,
 * A,R,G,B -> R,G,B,A (the guest is big-endian; its 32-bit pixels land as
 * A,R,G,B bytes -- verified against RPCS3 on TanakaDOOM: byte-as-is reads
 * alpha as red, R/B swap reads blue as red). Skipped when
 * GCM_GUEST_FB is set (that debug path pins its own fixed offset). */
static void scanout_auto_present(u32 fi)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("SCANOUT_FB");
        on = !(e && e[0] == '0') && !getenv("GCM_GUEST_FB");
    }
    if (!on || s_dbg_last_draws != 0) return;
    /* The display-buffer registry that matters is cellGcmSys's own: the
     * ticker-driven backend path never brings the draw engine up, so the
     * engine's table stays empty. cellGcm tracks the buffer the current flip
     * names (updated on every SetFlip path). */
    extern int cellGcm_current_scanout(u32*, u32*, u32*, u32*);
    u32 off = 0, gpitch = 0, gw = 0, gh = 0;
    const int got = cellGcm_current_scanout(&off, &gpitch, &gw, &gh);
    { static int dbg = -1;
      if (dbg < 0) dbg = getenv("SCANOUT_FB_DBG") ? 1 : 0;
      if (dbg) { static int n = 0;
                 if (n < 12) { n++;
                     fprintf(stderr, "[scanout-fb] last_draws=%u got=%d "
                                     "off=0x%X pitch=%u %ux%u\n",
                             s_dbg_last_draws, got, off, gpitch, gw, gh); } } }
    if (!got || !gpitch || !gw || !gh)
        return;
    extern u8* vm_base;
    if (!vm_base) return;
    const u32 up_pitch = (gw * 4u + 255u) & ~255u;   /* 256-byte rows */
    static ID3D12Resource* up = NULL;
    static u32 up_w = 0, up_h = 0;
    if (!up || up_w != gw || up_h != gh) {
        if (up) { up->lpVtbl->Release(up); up = NULL; }
        D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd = {0};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width  = (u64)up_pitch * gh; bd.Height = 1;
        bd.DepthOrArraySize = 1; bd.MipLevels = 1;
        bd.Format = DXGI_FORMAT_UNKNOWN; bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&up)))
            return;
        up_w = gw; up_h = gh;
    }
    /* RSX local memory is mapped at guest 0xC0000000. The guest is a
     * big-endian PPC title: its 32-bit pixels land as A,R,G,B bytes, so
     * route R,G,B to the backbuffer and force alpha (verified against
     * RPCS3: byte-as-is copy reads alpha as red; a R/B swap reads blue
     * as red -- TanakaDOOM title screen). */
    { const u8* srow = vm_base + 0xC0000000u + off;
      void* m = NULL; D3D12_RANGE nr = {0, 0};
      if (FAILED(up->lpVtbl->Map(up, 0, &nr, &m)) || !m) return;
      for (u32 y = 0; y < gh; y++) {
          const u8* s = srow + (size_t)y * gpitch;
          u8* dp = (u8*)m + (size_t)y * up_pitch;
          for (u32 x = 0; x < gw; x++) {
              dp[x*4+0] = s[x*4+1];
              dp[x*4+1] = s[x*4+2];
              dp[x*4+2] = s[x*4+3];
              dp[x*4+3] = 0xFF;
          }
      }
      D3D12_RANGE wr = {0, (SIZE_T)up_pitch * gh};
      up->lpVtbl->Unmap(up, 0, &wr); }

    D3D12_RESOURCE_BARRIER gb = {0};
    gb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    gb.Transition.pResource   = s_d3d.render_targets[fi];
    gb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    gb.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    gb.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &gb);

    D3D12_TEXTURE_COPY_LOCATION dl = {0}, sl = {0};
    dl.pResource = s_d3d.render_targets[fi];
    dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dl.SubresourceIndex = 0;
    sl.pResource = up; sl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    sl.PlacedFootprint.Offset = 0;
    sl.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8G8B8A8_UNORM;
    sl.PlacedFootprint.Footprint.Width    = gw;
    sl.PlacedFootprint.Footprint.Height   = gh;
    sl.PlacedFootprint.Footprint.Depth    = 1;
    sl.PlacedFootprint.Footprint.RowPitch = up_pitch;
    s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dl, 0, 0, 0, &sl, NULL);

    gb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    gb.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &gb);
}

/* Draw accounting for the vtable path (diagnostic, opt-in). Every draw the
 * backend is handed and does not record, and every flip that does not render,
 * is counted by reason. D3D12_DROP_STATS_EVERY=<n> prints one line every n
 * flips when any count is nonzero, so unsupported input is visible instead of
 * silently skipped. Unset or 0: nothing is printed. */
enum { D3D12_DROP_NOT_READY, D3D12_DROP_BAD_COUNT, D3D12_DROP_NO_VP_RESOURCES,
       D3D12_DROP_PRIM_UNWIRED, D3D12_DROP_UPLOAD_EMPTY, D3D12_DROP_RECORDS_FULL,
       D3D12_DROP_REASONS };
static const char* const s_d3d12_drop_names[D3D12_DROP_REASONS] = {
    "not_ready", "bad_count", "no_vp_resources", "prim_unwired", "upload_empty", "records_full" };
static struct {
    u64 calls, drop[D3D12_DROP_REASONS];
    u64 vp_guest_fp, vp_fallback_ps;           /* VP-pass draws issued, by pixel shader */
    u64 flips, flips_rendered, flips_deferred; /* deferred: no draw targeted offset 0 */
    u64 deferred_with_display_draw;            /* ...although one targeted the flipped buffer */
    u32 last_display_offset;
} s_d3d12_stats;
#define D3D12_DROP(reason) do { s_d3d12_stats.drop[reason]++; return; } while (0)
static void d3d12_count_record(u32 emitted)
{
    if (!emitted) s_d3d12_stats.drop[D3D12_DROP_UPLOAD_EMPTY]++;
    else if (s_d3d.draw_count >= MAX_DRAWS) s_d3d12_stats.drop[D3D12_DROP_RECORDS_FULL]++;
}
static void d3d12_print_stats(void)
{
    static long every = -1;
    if (every < 0) { const char* e = getenv("D3D12_DROP_STATS_EVERY"); every = e ? atol(e) : 0; }
    if (every <= 0 || s_d3d12_stats.flips % (u64)every) return;
    u64 dropped = 0;
    for (int i = 0; i < D3D12_DROP_REASONS; i++) dropped += s_d3d12_stats.drop[i];
    if (!dropped && !s_d3d12_stats.flips_deferred && !s_d3d12_stats.vp_fallback_ps) return;
    printf("[D3D12 drops] flips=%llu rendered=%llu deferred_no_offset0_draw=%llu"
           " (with_draw_to_flipped_buffer=%llu last_display_offset=0x%X) draw_calls=%llu",
           (unsigned long long)s_d3d12_stats.flips, (unsigned long long)s_d3d12_stats.flips_rendered,
           (unsigned long long)s_d3d12_stats.flips_deferred,
           (unsigned long long)s_d3d12_stats.deferred_with_display_draw,
           s_d3d12_stats.last_display_offset, (unsigned long long)s_d3d12_stats.calls);
    for (int i = 0; i < D3D12_DROP_REASONS; i++)
        printf(" %s=%llu", s_d3d12_drop_names[i], (unsigned long long)s_d3d12_stats.drop[i]);
    printf(" vp_guest_fp=%llu vp_fallback_ps=%llu\n", (unsigned long long)s_d3d12_stats.vp_guest_fp,
           (unsigned long long)s_d3d12_stats.vp_fallback_ps);
    fflush(stdout);
}

typedef struct {
    u32 off, ea, w, h, rw, rh, guest_pitch, byte_size;
    int rt;
    u8  packed_argb;
    u64 packed_offset;
    u32 packed_bytes;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
} MainRTReadback;

static int s_sync_main_rts_flush = 0;
static u32 s_pending_async_rb_pitch[MAX_OFF_RTS];

static u32 s_main_rt_readback_first;
static u64 s_main_rt_readback_end;
static u32 s_main_rt_sync_first;
static u64 s_main_rt_sync_end;
static u8  s_has_main_rt_draw = 0;
static u8  s_has_sync_rt_draw = 0;
static u32 s_dirty_sync_rt_off = 0;
static volatile u64 s_main_rt_sync_ignore_mask[4];

void rsx_d3d12_backend_ignore_main_rt_sync_label(u32 sem_offset)
{
    const u32 idx = (sem_offset >> 4) & 0xFFu;
    __atomic_fetch_or(&s_main_rt_sync_ignore_mask[idx >> 6],
                      1ull << (idx & 63u), __ATOMIC_RELAXED);
}

static inline int d3d12_main_rt_sync_label_ignored(u32 sem_offset)
{
    const u32 idx = (sem_offset >> 4) & 0xFFu;
    return (int)((__atomic_load_n(&s_main_rt_sync_ignore_mask[idx >> 6], __ATOMIC_RELAXED) >>
                  (idx & 63u)) & 1ull);
}

static inline int d3d12_current_rt_matches_sync(u32 off)
{
    const rsx_state* st = s_d3d.current_rsx_state;
    if (!st || st->color_target == 0) return 0;
    const int sel = (st->color_target == 2) ? 1 : 0;
    return rsx_dma_to_loc(st->surface_color_dma[sel]) == 2u &&
           st->surface_color_offset[sel] == off;
}

static inline int d3d12_pso_async_rt_allowed(const D3D12DrawRecord* dr)
{
    if (!dr || dr->no_color) return 0;
    if (dr->rt_loc == 2u || dr->rt_mrt_loc[0] == 2u ||
        dr->rt_mrt_loc[1] == 2u || dr->rt_mrt_loc[2] == 2u)
        return 0;
    if (dr->rt_off == 0u) return 1;
    return (dr->rt_loc == 1u &&
            s_d3d.guest_width >= 640u && s_d3d.guest_height >= 360u &&
            dr->rt_w == s_d3d.guest_width && dr->rt_h == s_d3d.guest_height) ? 1 : 0;
}

static inline void d3d12_note_main_rt_draw(const D3D12DrawRecord* dr)
{
    const int color_write = !dr->no_color &&
                            (dr->is_clear ? (dr->clear_mask & 0xF0u) : dr->cmask);
    if (!color_write) return;
    if (dr->rt_loc == 2u || dr->rt_mrt_loc[0] == 2u ||
        dr->rt_mrt_loc[1] == 2u || dr->rt_mrt_loc[2] == 2u)
        s_has_main_rt_draw = 1;
    if (dr->rt_loc == 2u && s_main_rt_sync_first < s_main_rt_sync_end &&
        dr->rt_off >= s_main_rt_sync_first && dr->rt_off < s_main_rt_sync_end) {
        s_has_sync_rt_draw = 1;
        s_dirty_sync_rt_off = dr->rt_off;
    }
}

void rsx_d3d12_backend_set_main_rt_readback_range(u32 io_offset, u32 bytes)
{
    s_main_rt_readback_first = io_offset;
    s_main_rt_readback_end = (u64)io_offset + bytes;
    cellGcmEnableLocalDmaTracking(bytes != 0 || s_main_rt_sync_end > s_main_rt_sync_first);
}

void rsx_d3d12_backend_set_main_rt_sync_range(u32 io_offset, u32 bytes)
{
    s_main_rt_sync_first = io_offset;
    s_main_rt_sync_end = (u64)io_offset + bytes;
    cellGcmEnableLocalDmaTracking(bytes != 0 || s_main_rt_readback_end > s_main_rt_readback_first);
}

static int main_rt_mapping_is_contiguous(u32 offset, u32 ea, u64 span)
{
    if (vp_clamp_vm_span(ea, span) != span || offset + span - 1u > UINT32_MAX)
        return 0;
    const u64 end = (u64)offset + span;
    for (u64 page = ((u64)offset & ~0xFFFFFull) + 0x100000u;
         page < end; page += 0x100000u) {
        if (cellGcmResolveIO((u32)page) != ea + page - offset)
            return 0;
    }
    return 1;
}

typedef struct {
    int rt;
    u32 off, ea, w, h, rw, rh, guest_pitch, byte_size;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
} SmallMainRTReadback;

#define SMALL_MAIN_RB_MAX_COPIES 16
#define SMALL_MAIN_RB_MAX_SPAN   4096u
static ID3D12Resource* s_small_main_rb[FRAME_COUNT];
static u64 s_small_main_rb_cap[FRAME_COUNT];
static SmallMainRTReadback s_small_main_rb_copies[FRAME_COUNT][SMALL_MAIN_RB_MAX_COPIES];
static unsigned s_small_main_rb_count[FRAME_COUNT];

/* Reusable synchronous readback buffer for MAIN-RAM RT sync_range. */
static ID3D12Resource* s_main_rb_buf = NULL;
static u64 s_main_rb_cap = 0;

/* Double-buffered 1-frame async readback pool for MAIN-RAM RT readback_range (video boards). */
static ID3D12Resource* s_async_main_rb[FRAME_COUNT];
static u64 s_async_main_rb_cap[FRAME_COUNT];
static MainRTReadback s_async_main_rb_copies[FRAME_COUNT][MAX_OFF_RTS];
static unsigned s_async_main_rb_count[FRAME_COUNT];

static int main_rt_force_sync(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("PS3RECOMP_MAIN_RB_SYNC");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static inline void d3d12_rgba_to_argb_row(u8* dst, const u8* src, u32 w)
{
    u32 x = 0;
#if defined(__AVX2__)
    const __m256i shuf = _mm256_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14,
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; x + 8u <= w; x += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + (size_t)x * 4u));
        v = _mm256_shuffle_epi8(v, shuf);
        _mm256_storeu_si256((__m256i*)(dst + (size_t)x * 4u), v);
    }
#elif defined(__SSSE3__)
    const __m128i shuf = _mm_setr_epi8(
        3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9, 10,  15, 12, 13, 14);
    for (; x + 4u <= w; x += 4u) {
        __m128i v = _mm_loadu_si128((const __m128i*)(src + (size_t)x * 4u));
        v = _mm_shuffle_epi8(v, shuf);
        _mm_storeu_si128((__m128i*)(dst + (size_t)x * 4u), v);
    }
#endif
    for (; x < w; x++) {
        const u8* px = src + (size_t)x * 4u;
        dst[(size_t)x * 4u + 0] = px[3];
        dst[(size_t)x * 4u + 1] = px[0];
        dst[(size_t)x * 4u + 2] = px[1];
        dst[(size_t)x * 4u + 3] = px[2];
    }
}

static void d3d12_copy_main_rb_surface(const u8* src, const MainRTReadback* copy)
{
    if (copy->w == 0u || copy->h == 0u || copy->w > 4096u) return;
    const u64 span = (u64)copy->guest_pitch * (copy->h - 1u) + (u64)copy->w * 4u;
    if (cellGcmResolveIO(copy->off) != copy->ea ||
        !main_rt_mapping_is_contiguous(copy->off, copy->ea, span))
        return;
    u8 guest_row[4096 * 4];
    if (copy->packed_argb) {
        for (u32 y = 0; y < copy->h; y++) {
            const u8* row = src + (size_t)y * copy->w * 4u;
            cellGcmWriteRenderTargetRow(copy->ea + y * copy->guest_pitch, row, copy->w * 4u);
        }
    } else if (copy->rw == copy->w && copy->rh == copy->h) {
        for (u32 y = 0; y < copy->h; y++) {
            const u8* row = src + (size_t)y * copy->layout.Footprint.RowPitch;
            d3d12_rgba_to_argb_row(guest_row, row, copy->w);
            cellGcmWriteRenderTargetRow(copy->ea + y * copy->guest_pitch, guest_row, copy->w * 4u);
        }
    } else {
        u32 source_x[4096];
        for (u32 x = 0; x < copy->w; x++)
            source_x[x] = (x * copy->rw + copy->rw / 2u) / copy->w;
        for (u32 y = 0; y < copy->h; y++) {
            const u32 sy = (y * copy->rh + copy->rh / 2u) / copy->h;
            const u8* row = src + (size_t)sy * copy->layout.Footprint.RowPitch;
            for (u32 x = 0; x < copy->w; x++) {
                const u8* px = row + source_x[x] * 4u;
                guest_row[x * 4u + 0] = px[3];
                guest_row[x * 4u + 1] = px[0];
                guest_row[x * 4u + 2] = px[1];
                guest_row[x * 4u + 3] = px[2];
            }
            cellGcmWriteRenderTargetRow(copy->ea + y * copy->guest_pitch, guest_row, copy->w * 4u);
        }
    }
    if (copy->rt >= 0 && copy->rt < MAX_OFF_RTS) {
        OffRT* r = &s_d3d.off_rt[copy->rt];
        if (r->res && r->loc == 2u && r->off == copy->off)
            off_surface_capture_csum(2u, copy->off, copy->byte_size,
                                     &r->guest_ea, &r->guest_probe_len, &r->guest_csum);
    }
}

static int d3d12_ensure_readback_buf(ID3D12Resource** slot_buf, u64* slot_cap, u64 bytes)
{
    if (*slot_buf && *slot_cap >= bytes) return 1;
    if (*slot_buf) {
        (*slot_buf)->lpVtbl->Release(*slot_buf);
        *slot_buf = NULL;
        *slot_cap = 0;
    }
    D3D12_HEAP_PROPERTIES heap = {0};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc = {0};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = (bytes + 65535ull) & ~65535ull;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL,
            &IID_ID3D12Resource, (void**)slot_buf)))
        return 0;
    *slot_cap = desc.Width;
    return 1;
}

static int d3d12_emit_main_rb_pack_cs(ID3D12Resource* rb_buf, MainRTReadback* copies,
                                      unsigned count, u64 bytes, u32 fi)
{
    if (!d3d12_gpu_main_rb_enabled() || !cs_main_rb_ensure_ready()) return 0;
    if (!rb_buf || !count || !bytes) return 0;
    if (s_d3d.cs_desc_cursor + count > CS_DESC_PER_FRAME) return 0;
    if (!d3d12_ensure_uav_buf(&s_main_rb_pack_gpu, &s_main_rb_pack_cap, &s_main_rb_pack_st, bytes))
        return 0;

    if (s_main_rb_pack_st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        D3D12_RESOURCE_BARRIER b = {0};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = s_main_rb_pack_gpu;
        b.Transition.StateBefore = s_main_rb_pack_st;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &b);
        s_main_rb_pack_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }

    if (s_d3d.srv_heap) {
        ID3D12DescriptorHeap* heaps[] = { s_d3d.srv_heap, s_d3d.samp_heap };
        s_d3d.cmd_list->lpVtbl->SetDescriptorHeaps(s_d3d.cmd_list, s_d3d.samp_heap ? 2 : 1, heaps);
        s_d3d.cs_heaps_bound = 1;
    }
    s_d3d.cmd_list->lpVtbl->SetComputeRootSignature(s_d3d.cmd_list, s_d3d.cs_main_rb_rs);
    s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, s_d3d.cs_main_rb_pso);
    s_d3d.cmd_list->lpVtbl->SetComputeRootUnorderedAccessView(
        s_d3d.cmd_list, 2, s_main_rb_pack_gpu->lpVtbl->GetGPUVirtualAddress(s_main_rb_pack_gpu));

    D3D12_GPU_DESCRIPTOR_HANDLE gh_base;
    s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh_base);

    for (unsigned i = 0; i < count; i++) {
        const MainRTReadback* copy = &copies[i];
        const OffRT* r = &s_d3d.off_rt[copy->rt];
        const D3D12_RESOURCE_STATES previous = r->st;
        off_rt_transition(copy->rt, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        const int dslot = cs_alloc_desc_slot(fi);
        D3D12_CPU_DESCRIPTOR_HANDLE ch = s_srv_cpu_start;
        ch.ptr += (SIZE_T)dslot * s_d3d.srv_inc;
        D3D12_SHADER_RESOURCE_VIEW_DESC sd = {0};
        sd.Format = r->dxgi;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D.MipLevels = 1;
        s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, r->res, &sd, ch);

        D3D12_GPU_DESCRIPTOR_HANDLE gh = gh_base;
        gh.ptr += (UINT64)dslot * s_d3d.srv_inc;
        const u32 cbuf[8] = { r->w, r->h, r->rw, r->rh, (u32)copy->packed_offset, 0u, 0u, 0u };
        s_d3d.cmd_list->lpVtbl->SetComputeRoot32BitConstants(s_d3d.cmd_list, 0, 8, cbuf, 0);
        s_d3d.cmd_list->lpVtbl->SetComputeRootDescriptorTable(s_d3d.cmd_list, 1, gh);
        s_d3d.cmd_list->lpVtbl->Dispatch(s_d3d.cmd_list, (r->w + 7u) / 8u, (r->h + 7u) / 8u, 1u);

        off_rt_transition(copy->rt, previous);
        s_perf_cs_rb++;
    }

    D3D12_RESOURCE_BARRIER bars[2];
    memset(bars, 0, sizeof(bars));
    bars[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    bars[0].UAV.pResource = s_main_rb_pack_gpu;
    bars[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bars[1].Transition.pResource = s_main_rb_pack_gpu;
    bars[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bars[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    bars[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, bars);

    s_d3d.cmd_list->lpVtbl->CopyBufferRegion(s_d3d.cmd_list, rb_buf, 0, s_main_rb_pack_gpu, 0, bytes);

    D3D12_RESOURCE_BARRIER back = {0};
    back.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    back.Transition.pResource = s_main_rb_pack_gpu;
    back.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    back.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    back.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &back);
    s_main_rb_pack_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    return 1;
}

static void complete_async_main_rt_readbacks(u32 slot)
{
    const unsigned count = s_async_main_rb_count[slot];
    ID3D12Resource* buffer = s_async_main_rb[slot];
    if (!buffer || !count) return;

    const double rb_p0 = perf_on() ? perf_now() : 0.0;
    const uint64_t rb_ft0 = PS3_FT_ON() ? ps3_ft_now() : 0;
    const MainRTReadback* last = &s_async_main_rb_copies[slot][count - 1u];
    const SIZE_T read_end = last->packed_argb
        ? (SIZE_T)(last->packed_offset + last->packed_bytes)
        : (SIZE_T)(last->layout.Offset +
                   (u64)last->layout.Footprint.RowPitch * last->layout.Footprint.Height);
    const D3D12_RANGE read = {0, read_end};
    void* mapped = NULL;
    if (SUCCEEDED(buffer->lpVtbl->Map(buffer, 0, &read, &mapped)) && mapped) {
        for (unsigned i = 0; i < count; i++) {
            const MainRTReadback* copy = &s_async_main_rb_copies[slot][i];
            const u64 off = copy->packed_argb ? copy->packed_offset : copy->layout.Offset;
            d3d12_copy_main_rb_surface((const u8*)mapped + off, copy);
        }
        const D3D12_RANGE written = {0, 0};
        buffer->lpVtbl->Unmap(buffer, 0, &written);
    }
    s_async_main_rb_count[slot] = 0;
    if (rb_p0 > 0.0) { s_perf_readback_s += perf_now() - rb_p0; s_perf_readback_n++; }
    if (rb_ft0) {
        const uint64_t rb_ft1 = ps3_ft_now();
        if (rb_ft1 - rb_ft0 >= ps3_ft_min_ns()) {
            const u32 rw = count ? s_async_main_rb_copies[slot][0].w : 0u;
            const u32 rh = count ? s_async_main_rb_copies[slot][0].h : 0u;
            ps3_ft_span(PS3_FT_READBACK, count, rw, rh, rb_ft0, rb_ft1);
        }
    }
}

static void queue_async_main_rt_readbacks(u32 slot, const u32* pitches)
{
    if (!s_present_this_frame || main_rt_force_sync()) return;
    unsigned count = 0;
    u64 bytes = 0;
    u64 packed_bytes = 0;
    for (int i = 0; i < MAX_OFF_RTS; i++) {
        const OffRT* r = &s_d3d.off_rt[i];
        const u32 pitch = pitches[i];
        if (!pitch || !r->res || r->loc != 2u || r->is_ds_copy ||
            (r->w == 1u && r->h == 1u) || r->w > 4096u ||
            r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM || pitch < r->w * 4u)
            continue;
        const u32 ea = cellGcmResolveIO(r->off);
        const u64 span = (u64)pitch * (r->h - 1u) + r->w * 4u;
        const u64 end = (u64)r->off + span;
        const int in_readback_range = r->off >= s_main_rt_readback_first && end <= s_main_rt_readback_end;
        const int in_sync_range = r->off >= s_main_rt_sync_first && end <= s_main_rt_sync_end;
        if (!in_readback_range || in_sync_range || !main_rt_mapping_is_contiguous(r->off, ea, span))
            continue;

        MainRTReadback* copy = &s_async_main_rb_copies[slot][count++];
        copy->rt = i;
        copy->off = r->off;
        copy->ea = ea;
        copy->w = r->w;
        copy->h = r->h;
        copy->rw = r->rw;
        copy->rh = r->rh;
        copy->guest_pitch = pitch;
        copy->byte_size = r->byte_size;
        copy->packed_argb = 0;
        copy->packed_offset = (packed_bytes + 255u) & ~255ull;
        copy->packed_bytes = r->w * r->h * 4u;
        packed_bytes = copy->packed_offset + copy->packed_bytes;
        copy->layout.Offset = (bytes + 511u) & ~511ull;
        copy->layout.Footprint = (D3D12_SUBRESOURCE_FOOTPRINT){
            DXGI_FORMAT_R8G8B8A8_UNORM, r->rw, r->rh, 1, (r->rw * 4u + 255u) & ~255u
        };
        bytes = copy->layout.Offset + (u64)copy->layout.Footprint.RowPitch * r->rh;
    }
    if (!count) return;
    if (d3d12_gpu_main_rb_enabled() &&
        d3d12_ensure_readback_buf(&s_async_main_rb[slot], &s_async_main_rb_cap[slot], packed_bytes) &&
        d3d12_emit_main_rb_pack_cs(s_async_main_rb[slot], s_async_main_rb_copies[slot],
                                   count, packed_bytes, slot)) {
        for (unsigned i = 0; i < count; i++) s_async_main_rb_copies[slot][i].packed_argb = 1u;
        s_async_main_rb_count[slot] = count;
        return;
    }
    if (!d3d12_ensure_readback_buf(&s_async_main_rb[slot], &s_async_main_rb_cap[slot], bytes))
        return;

    for (unsigned i = 0; i < count; i++) {
        const MainRTReadback* copy = &s_async_main_rb_copies[slot][i];
        const OffRT* r = &s_d3d.off_rt[copy->rt];
        const D3D12_RESOURCE_STATES previous = r->st;
        off_rt_transition(copy->rt, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
        dst.pResource = s_async_main_rb[slot];
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = copy->layout;
        src.pResource = r->res;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
        off_rt_transition(copy->rt, previous);
    }
    s_async_main_rb_count[slot] = count;
}

static void complete_small_main_rt_readbacks(u32 slot)
{
    const unsigned count = s_small_main_rb_count[slot];
    ID3D12Resource* buffer = s_small_main_rb[slot];
    if (!buffer || !count) return;

    const SmallMainRTReadback* last = &s_small_main_rb_copies[slot][count - 1u];
    const D3D12_RANGE read = {0, (SIZE_T)(last->layout.Offset +
        (u64)last->layout.Footprint.RowPitch * last->layout.Footprint.Height)};
    void* mapped = NULL;
    if (SUCCEEDED(buffer->lpVtbl->Map(buffer, 0, &read, &mapped)) && mapped) {
        for (unsigned i = 0; i < count; i++) {
            const SmallMainRTReadback* copy = &s_small_main_rb_copies[slot][i];
            const u64 span = (u64)copy->guest_pitch * (copy->h - 1u) + (u64)copy->w * 4u;
            if (cellGcmResolveIO(copy->off) != copy->ea ||
                !main_rt_mapping_is_contiguous(copy->off, copy->ea, span))
                continue;
            const u8* src = (const u8*)mapped + copy->layout.Offset;
            u8 guest_row[64 * 4];
            if (copy->rw == copy->w && copy->rh == copy->h) {
                for (u32 y = 0; y < copy->h; y++) {
                    const u8* row = src + (size_t)y * copy->layout.Footprint.RowPitch;
                    d3d12_rgba_to_argb_row(guest_row, row, copy->w);
                    cellGcmWriteRenderTargetRow(copy->ea + y * copy->guest_pitch,
                                                guest_row, copy->w * 4u);
                }
            } else {
                u32 source_x[64];
                for (u32 x = 0; x < copy->w; x++)
                    source_x[x] = (x * copy->rw + copy->rw / 2u) / copy->w;
                for (u32 y = 0; y < copy->h; y++) {
                    const u32 sy = (y * copy->rh + copy->rh / 2u) / copy->h;
                    const u8* row = src + (size_t)sy * copy->layout.Footprint.RowPitch;
                    for (u32 x = 0; x < copy->w; x++) {
                        const u8* px = row + source_x[x] * 4u;
                        guest_row[x * 4u + 0] = px[3];
                        guest_row[x * 4u + 1] = px[0];
                        guest_row[x * 4u + 2] = px[1];
                        guest_row[x * 4u + 3] = px[2];
                    }
                    cellGcmWriteRenderTargetRow(copy->ea + y * copy->guest_pitch,
                                                guest_row, copy->w * 4u);
                }
            }
            if (copy->rt >= 0 && copy->rt < MAX_OFF_RTS) {
                OffRT* r = &s_d3d.off_rt[copy->rt];
                if (r->res && r->loc == 2u && r->off == copy->off)
                    off_surface_capture_csum(2u, copy->off, copy->byte_size,
                                             &r->guest_ea, &r->guest_probe_len,
                                             &r->guest_csum);
            }
        }
        const D3D12_RANGE written = {0, 0};
        buffer->lpVtbl->Unmap(buffer, 0, &written);
    }
    s_small_main_rb_count[slot] = 0;
}

static void queue_small_main_rt_readbacks(u32 slot, const u32* pitches)
{
    unsigned count = 0;
    u64 bytes = 0;
    for (int i = 0; i < MAX_OFF_RTS && count < SMALL_MAIN_RB_MAX_COPIES; i++) {
        const OffRT* r = &s_d3d.off_rt[i];
        const u32 pitch = pitches[i];
        if (!pitch || !r->res || r->loc != 2u || r->is_ds_copy ||
            (r->w == 1u && r->h == 1u) ||
            r->w == 0u || r->h == 0u || r->w > 64u || r->h > 64u ||
            r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM || pitch < r->w * 4u)
            continue;
        const u64 span = (u64)pitch * (r->h - 1u) + (u64)r->w * 4u;
        if (span > SMALL_MAIN_RB_MAX_SPAN)
            continue;
        const u64 end = (u64)r->off + span;
        if ((r->off >= s_main_rt_readback_first && end <= s_main_rt_readback_end) ||
            (r->off >= s_main_rt_sync_first && end <= s_main_rt_sync_end))
            continue;
        const u32 ea = cellGcmResolveIO(r->off);
        if (!ea || !main_rt_mapping_is_contiguous(r->off, ea, span))
            continue;

        SmallMainRTReadback* copy = &s_small_main_rb_copies[slot][count++];
        copy->rt = i;
        copy->off = r->off;
        copy->ea = ea;
        copy->w = r->w;
        copy->h = r->h;
        copy->rw = r->rw;
        copy->rh = r->rh;
        copy->guest_pitch = pitch;
        copy->byte_size = r->byte_size;
        copy->layout.Offset = (bytes + 511u) & ~511ull;
        copy->layout.Footprint = (D3D12_SUBRESOURCE_FOOTPRINT){
            DXGI_FORMAT_R8G8B8A8_UNORM, r->rw, r->rh, 1, (r->rw * 4u + 255u) & ~255u
        };
        bytes = copy->layout.Offset + (u64)copy->layout.Footprint.RowPitch * r->rh;
    }
    if (!count) return;

    if (!s_small_main_rb[slot] || s_small_main_rb_cap[slot] < bytes) {
        if (s_small_main_rb[slot]) {
            s_small_main_rb[slot]->lpVtbl->Release(s_small_main_rb[slot]);
            s_small_main_rb[slot] = NULL;
            s_small_main_rb_cap[slot] = 0;
        }
        D3D12_HEAP_PROPERTIES heap = {0};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = {0};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &heap, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                &IID_ID3D12Resource, (void**)&s_small_main_rb[slot])))
            return;
        s_small_main_rb_cap[slot] = bytes;
    }

    for (unsigned i = 0; i < count; i++) {
        const SmallMainRTReadback* copy = &s_small_main_rb_copies[slot][i];
        const OffRT* r = &s_d3d.off_rt[copy->rt];
        const D3D12_RESOURCE_STATES previous = r->st;
        off_rt_transition(copy->rt, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
        dst.pResource = s_small_main_rb[slot];
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = copy->layout;
        src.pResource = r->res;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
        off_rt_transition(copy->rt, previous);
    }
    s_small_main_rb_count[slot] = count;
}

/* Some guest jobs consume a rendered image through CPU/SPU memory rather than
 * sampling its RSX texture. Publish pitched A8R8G8B8 surfaces in guest byte
 * order before returning from the submission that rendered them. */
static ID3D12Resource* queue_main_rt_readbacks(const u32* pitches, int sync_only, u32 fi,
                                               MainRTReadback* copies, unsigned* count)
{
    const int include_readback_range = ((!s_present_this_frame && !sync_only) || main_rt_force_sync());
    u64 bytes = 0;
    u64 packed_bytes = 0;
    for (int i = 0; i < MAX_OFF_RTS; i++) {
        const OffRT* r = &s_d3d.off_rt[i];
        const u32 pitch = pitches[i];
        if (!pitch || !r->res || r->loc != 2u || r->is_ds_copy ||
            (r->w == 1u && r->h == 1u) || r->w > 4096u ||
            r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM || pitch < r->w * 4u)
            continue;
        const u32 ea = cellGcmResolveIO(r->off);
        const u64 span = (u64)pitch * (r->h - 1u) + r->w * 4u;
        const u64 end = (u64)r->off + span;
        const int in_readback_range = include_readback_range &&
            r->off >= s_main_rt_readback_first && end <= s_main_rt_readback_end;
        const int in_sync_range = r->off >= s_main_rt_sync_first && end <= s_main_rt_sync_end;
        if ((!in_readback_range && !in_sync_range) || !main_rt_mapping_is_contiguous(r->off, ea, span))
            continue;

        MainRTReadback* copy = &copies[(*count)++];
        copy->rt = i;
        copy->off = r->off;
        copy->ea = ea;
        copy->w = r->w;
        copy->h = r->h;
        copy->rw = r->rw;
        copy->rh = r->rh;
        copy->guest_pitch = pitch;
        copy->byte_size = r->byte_size;
        copy->packed_argb = 0;
        copy->packed_offset = (packed_bytes + 255u) & ~255ull;
        copy->packed_bytes = r->w * r->h * 4u;
        packed_bytes = copy->packed_offset + copy->packed_bytes;
        copy->layout.Offset = (bytes + 511u) & ~511ull;
        copy->layout.Footprint = (D3D12_SUBRESOURCE_FOOTPRINT){
            DXGI_FORMAT_R8G8B8A8_UNORM, r->rw, r->rh, 1, (r->rw * 4u + 255u) & ~255u
        };
        bytes = copy->layout.Offset + (u64)copy->layout.Footprint.RowPitch * r->rh;
    }
    if (!*count) return NULL;
    if (d3d12_gpu_main_rb_enabled() &&
        d3d12_ensure_readback_buf(&s_main_rb_buf, &s_main_rb_cap, packed_bytes) &&
        d3d12_emit_main_rb_pack_cs(s_main_rb_buf, copies, *count, packed_bytes, fi)) {
        for (unsigned i = 0; i < *count; i++) copies[i].packed_argb = 1u;
        return s_main_rb_buf;
    }
    if (!d3d12_ensure_readback_buf(&s_main_rb_buf, &s_main_rb_cap, bytes))
        return NULL;
    ID3D12Resource* buffer = s_main_rb_buf;

    for (unsigned i = 0; i < *count; i++) {
        const MainRTReadback* copy = &copies[i];
        const OffRT* r = &s_d3d.off_rt[copy->rt];
        const D3D12_RESOURCE_STATES previous = r->st;
        off_rt_transition(copy->rt, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
        dst.pResource = buffer;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = copy->layout;
        src.pResource = r->res;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);
        off_rt_transition(copy->rt, previous);
    }
    return buffer;
}

static void finish_main_rt_readbacks(ID3D12Resource* buffer, const MainRTReadback* copies,
                                      unsigned count)
{
    const double rb_p0 = perf_on() ? perf_now() : 0.0;
    const uint64_t rb_ft0 = PS3_FT_ON() ? ps3_ft_now() : 0;
    const MainRTReadback* last = &copies[count - 1u];
    const SIZE_T read_end = last->packed_argb
        ? (SIZE_T)(last->packed_offset + last->packed_bytes)
        : (SIZE_T)(last->layout.Offset +
                   (u64)last->layout.Footprint.RowPitch * last->layout.Footprint.Height);
    const D3D12_RANGE read = {0, read_end};
    wait_for_gpu();
    void* mapped = NULL;
    if (SUCCEEDED(buffer->lpVtbl->Map(buffer, 0, &read, &mapped)) && mapped) {
        for (unsigned i = 0; i < count; i++) {
            const MainRTReadback* copy = &copies[i];
            const u64 off = copy->packed_argb ? copy->packed_offset : copy->layout.Offset;
            d3d12_copy_main_rb_surface((const u8*)mapped + off, copy);
        }
        const D3D12_RANGE written = {0, 0};
        buffer->lpVtbl->Unmap(buffer, 0, &written);
    }
    if (rb_p0 > 0.0) { s_perf_readback_s += perf_now() - rb_p0; s_perf_readback_n++; }
    if (rb_ft0) {
        const u32 rw = count ? copies[0].w : 0u;
        const u32 rh = count ? copies[0].h : 0u;
        ps3_ft_span(PS3_FT_READBACK, count, rw, rh, rb_ft0, ps3_ft_now());
    }
}

static void d3d12_harvest_gpu_timestamp(u32 slot)
{
    if (slot >= FRAME_COUNT || !s_d3d.ts_pending[slot]) return;
    s_d3d.ts_pending[slot] = 0;
    if (!s_d3d.ts_readback_buf || !s_d3d.ts_freq) return;
    const SIZE_T off = (SIZE_T)slot * 2u * sizeof(u64);
    D3D12_RANGE rr = {off, off + 2u * sizeof(u64)};
    void* mp = NULL;
    if (FAILED(s_d3d.ts_readback_buf->lpVtbl->Map(s_d3d.ts_readback_buf, 0, &rr, &mp)) || !mp)
        return;
    const u64* q = (const u64*)mp;
    const u64 t0 = q[slot * 2u];
    const u64 t1 = q[slot * 2u + 1u];
    const D3D12_RANGE wr = {0, 0};
    s_d3d.ts_readback_buf->lpVtbl->Unmap(s_d3d.ts_readback_buf, 0, &wr);
    if (t1 <= t0) return;
    const double gpu_s = (double)(t1 - t0) / (double)s_d3d.ts_freq;
    if (gpu_s <= 0.0 || gpu_s >= 10.0) return;
    if (perf_on()) {
        s_perf_gpu_exec_s += gpu_s;
        s_perf_gpu_exec_n++;
        s_perf_gpu_passes += s_d3d.ts_meta_passes[slot];
        if (gpu_s * 1000.0 > s_perf_gpu_exec_max_ms)
            s_perf_gpu_exec_max_ms = gpu_s * 1000.0;
    }
    if (PS3_FT_ON()) {
        static uint64_t s_ft_gpu_tail_ns = 0;
        const uint64_t end_ns = ps3_ft_now();
        const uint64_t dur_ns = (uint64_t)(gpu_s * 1e9);
        const uint64_t sub_ns = s_d3d.ts_submit_ns[slot];
        uint64_t g0 = (sub_ns > s_ft_gpu_tail_ns) ? sub_ns : s_ft_gpu_tail_ns;
        if (g0 == 0 || g0 + dur_ns > end_ns) g0 = (end_ns > dur_ns) ? (end_ns - dur_ns) : 0;
        uint64_t g1 = g0 + dur_ns;
        if (g1 > end_ns) g1 = end_ns;
        s_ft_gpu_tail_ns = g1;
        ps3_ft_span(PS3_FT_GPU_EXEC, s_d3d.ts_meta_passes[slot],
                    s_d3d.ts_meta_draws[slot] & 0xFFFFu,
                    s_d3d.ts_meta_present[slot], g0, g1);
    }
}


/* ---------------------------------------------------------------------------
 * Dedicated Render Thread (D3D12_RENDER_THREAD=1 default, 0=sync fallback)
 * Overlaps RSX FIFO drain on rsx_thread with render_frame_exec + Present.
 * -----------------------------------------------------------------------*/

typedef struct {
    int   parity;
    u32   draw_count;
    u32   vp_vb_offset;
    u32   vp_ib_offset;
    u32   gf_raw_offset;
    u32   gf_desc_count;
    u32   vb_offset;
    u32   static_promote_n;
    u32   edge_job_count;
    u32   edge_dec_groups;
    u32   edge_cull_groups;
    int   present;
    int   sync_main_rts_only;
    float clear_color[4];
    int   has_legacy_mvp;
    float legacy_mvp[16];
    /* Snapshot of producer-side perf counters (accumulated on render thread) */
    double p_vtx;
    u64    p_nverts;
    u32    p_sc_hit, p_sc_miss, p_sc_prom;
    u32    p_gf_draws, p_gf_fb;
    u64    p_gf_bytes;
    double p_key, p_cb;
    u32    p_cb_cp, p_fpcb_cp;
} D3D12RenderJob;

static CRITICAL_SECTION   s_rt_cs;
static CONDITION_VARIABLE s_rt_cv_work;
static CONDITION_VARIABLE s_rt_cv_done;
static HANDLE             s_rt_thread = NULL;
static int                s_rt_inited = 0;
static int                s_rt_running = 0;
static int                s_rt_stop = 0;
static int                s_rt_busy = 0;
static int                s_rt_prepass_done = 0;
static D3D12RenderJob     s_rt_job;

static char               s_pending_title[256];
static volatile LONG      s_title_dirty = 0;
static volatile LONG      s_title_lock = 0;

static void d3d12_queue_window_title(const char* tb)
{
    if (!tb) return;
    while (InterlockedExchange(&s_title_lock, 1) != 0) YieldProcessor();
    strncpy(s_pending_title, tb, sizeof(s_pending_title) - 1);
    s_pending_title[sizeof(s_pending_title) - 1] = '\0';
    InterlockedExchange(&s_title_dirty, 1);
    InterlockedExchange(&s_title_lock, 0);
}

static void d3d12_flush_pending_title(void)
{
    if (!InterlockedCompareExchange(&s_title_dirty, 0, 1)) return;
    if (!s_d3d.hwnd) return;
    char buf[256];
    while (InterlockedExchange(&s_title_lock, 1) != 0) YieldProcessor();
    memcpy(buf, s_pending_title, sizeof(buf));
    InterlockedExchange(&s_title_lock, 0);
    SetWindowTextA(s_d3d.hwnd, buf);
}

static int d3d12_rt_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("D3D12_RENDER_THREAD");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on;
}

static void render_frame_exec(const D3D12RenderJob* job);

static DWORD WINAPI d3d12_render_thread_proc(LPVOID param)
{
    (void)param;
    for (;;) {
        D3D12RenderJob job;
        EnterCriticalSection(&s_rt_cs);
        if (!s_rt_busy && !s_rt_stop) {
            const uint64_t rtw0 = PS3_FT_ON() ? ps3_ft_now() : 0;
            while (!s_rt_busy && !s_rt_stop)
                SleepConditionVariableCS(&s_rt_cv_work, &s_rt_cs, INFINITE);
            if (rtw0) {
                const uint64_t rtw1 = ps3_ft_now();
                if (rtw1 - rtw0 >= ps3_ft_min_ns())
                    ps3_ft_span(PS3_FT_RT_WAIT_RSX, 0, 0, 0, rtw0, rtw1);
            }
        }
        if (s_rt_stop && !s_rt_busy) {
            LeaveCriticalSection(&s_rt_cs);
            return 0;
        }
        job = s_rt_job;
        LeaveCriticalSection(&s_rt_cs);

        render_frame_exec(&job);

        EnterCriticalSection(&s_rt_cs);
        s_rt_prepass_done = 1;
        s_rt_busy = 0;
        WakeAllConditionVariable(&s_rt_cv_done);
        LeaveCriticalSection(&s_rt_cs);
    }
}

static void d3d12_rt_signal_prepass_done(void)
{
    if (!s_rt_running) return;
    EnterCriticalSection(&s_rt_cs);
    if (!s_rt_prepass_done) {
        s_rt_prepass_done = 1;
        WakeAllConditionVariable(&s_rt_cv_done);
    }
    LeaveCriticalSection(&s_rt_cs);
}

static void d3d12_rt_wait_prepass(void)
{
    if (!s_rt_running) return;
    EnterCriticalSection(&s_rt_cs);
    if (s_rt_busy && !s_rt_prepass_done) {
        const uint64_t rwi0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        while (s_rt_busy && !s_rt_prepass_done)
            SleepConditionVariableCS(&s_rt_cv_done, &s_rt_cs, INFINITE);
        if (rwi0) {
            const uint64_t rwi1 = ps3_ft_now();
            if (rwi1 - rwi0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_RSX_WAIT_RT, 0, 1u, 0, rwi0, rwi1);
        }
    }
    LeaveCriticalSection(&s_rt_cs);
}

static void d3d12_rt_start(void)
{
    if (!d3d12_rt_enabled() || s_rt_running) return;
    if (!s_rt_inited) {
        InitializeCriticalSection(&s_rt_cs);
        InitializeConditionVariable(&s_rt_cv_work);
        InitializeConditionVariable(&s_rt_cv_done);
        s_rt_inited = 1;
    }
    s_rt_stop = 0;
    s_rt_busy = 0;
    s_rt_prepass_done = 0;
    s_rt_thread = CreateThread(NULL, 0, d3d12_render_thread_proc, NULL, 0, NULL);
    if (s_rt_thread) {
        s_rt_running = 1;
        printf("[D3D12] Dedicated render thread started (D3D12_RENDER_THREAD=1)\n");
        fflush(stdout);
    } else {
        fprintf(stderr, "[D3D12] WARNING: failed to create render thread; running inline\n");
    }
}

static void d3d12_rt_wait_idle(void)
{
    if (!s_rt_running) return;
    EnterCriticalSection(&s_rt_cs);
    if (s_rt_busy) {
        const uint64_t rwi0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        while (s_rt_busy)
            SleepConditionVariableCS(&s_rt_cv_done, &s_rt_cs, INFINITE);
        if (rwi0) {
            const uint64_t rwi1 = ps3_ft_now();
            if (rwi1 - rwi0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_RSX_WAIT_RT, 0, 0, 0, rwi0, rwi1);
        }
    }
    LeaveCriticalSection(&s_rt_cs);
}

static void d3d12_rt_shutdown(void)
{
    if (!s_rt_running) return;
    d3d12_rt_wait_idle();
    EnterCriticalSection(&s_rt_cs);
    s_rt_stop = 1;
    WakeAllConditionVariable(&s_rt_cv_work);
    LeaveCriticalSection(&s_rt_cs);
    if (s_rt_thread) {
        WaitForSingleObject(s_rt_thread, INFINITE);
        CloseHandle(s_rt_thread);
        s_rt_thread = NULL;
    }
    s_rt_running = 0;
}

/* Consumer-only accumulators (written and read exclusively by render_frame_exec). */
static double s_rt_perf_vtx = 0.0, s_rt_perf_cb = 0.0, s_rt_perf_key = 0.0;
static u64    s_rt_perf_nverts = 0, s_rt_perf_gf_bytes = 0;
static u32    s_rt_perf_sc_hit = 0, s_rt_perf_sc_miss = 0, s_rt_perf_sc_prom = 0;
static u32    s_rt_perf_gf_draws = 0, s_rt_perf_gf_fb = 0;
static u32    s_rt_perf_cb_cp = 0, s_rt_perf_fpcb_cp = 0;
static u64    s_bb_cleared_epoch = ~(u64)0;

static void render_frame_exec(const D3D12RenderJob* job)
{
    const int rf_parity = job->parity;
    D3D12DrawRecord* const rf_draws = s_d3d.draws_buf[rf_parity];
    u32 rf_draw_count = job->draw_count;
    const u32 rf_vp_vb_off = job->vp_vb_offset;
    const u32 rf_vp_ib_off = job->vp_ib_offset;
    const u32 rf_gf_raw_off = job->gf_raw_offset;
    const u32 rf_vb_off = job->vb_offset;
    const u32 rf_static_promote_n = job->static_promote_n;
    const u32 rf_edge_job_count = job->edge_job_count;
    const u32 rf_edge_dec_groups = job->edge_dec_groups;
    const u32 rf_edge_cull_groups = job->edge_cull_groups;
    const StaticPromoteCopy* rf_static_promotes = s_static_promotes[rf_parity];
    const float* rf_clear_color = job->clear_color;
    s_present_this_frame = job->present;
    s_d3d.cs_desc_cursor = 0;
    s_d3d.cs_heaps_bound = 0;
    if (perf_on()) {
        s_rt_perf_vtx      += job->p_vtx;
        s_rt_perf_nverts   += job->p_nverts;
        s_rt_perf_sc_hit   += job->p_sc_hit;
        s_rt_perf_sc_miss  += job->p_sc_miss;
        s_rt_perf_sc_prom  += job->p_sc_prom;
        s_rt_perf_gf_draws += job->p_gf_draws;
        s_rt_perf_gf_bytes += job->p_gf_bytes;
        s_rt_perf_gf_fb    += job->p_gf_fb;
        s_rt_perf_key      += job->p_key;
        s_rt_perf_cb       += job->p_cb;
        s_rt_perf_cb_cp    += job->p_cb_cp;
        s_rt_perf_fpcb_cp  += job->p_fpcb_cp;
    }
    double _rf0 = perf_on() ? perf_now() : 0.0;
    const uint64_t ft_pres_t0 = (s_present_this_frame && PS3_FT_ON()) ? ps3_ft_now() : 0;
    u32 fi = s_d3d.frame_index;
    if (s_d3d.present_epoch == 0) s_d3d.present_epoch = 1;

    /* Double-buffered pipelining: move_to_next_frame() already waited for
     * frame_index `fi`'s previous submission to complete, so cmd_allocators[fi],
     * tex_ring[fi], draw SRV region [fi], and defer_rel[fi] are all idle.
     * Only drain synchronously on a mid-frame flush (!s_present_this_frame). */
    if (!s_present_this_frame || getenv("VP_SYNC")) {
        const double fw_p0 = perf_on() ? perf_now() : 0.0;
        const uint64_t fw_ft0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        wait_for_gpu();
        if (fw_p0 > 0.0) s_perf_gpu_wait_s += perf_now() - fw_p0;
        if (fw_ft0) {
            const uint64_t fw_ft1 = ps3_ft_now();
            if (fw_ft1 - fw_ft0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_GPU_WAIT, 0, 0u, 0u, fw_ft0, fw_ft1);
        }
        d3d12_flush_deferred_releases();
    } else {
        d3d12_flush_deferred_releases_slot(fi);
    }
    d3d12_harvest_gpu_timestamp(fi % FRAME_COUNT);
    const u32 draw_srv_base = DRAW_SRV_BASE + (fi % FRAME_COUNT) * DRAW_SRV_PER_FRAME;
    /* Complete any 1x1 MAIN-RAM offscreen RT readbacks queued for this frame
     * slot (e.g. GPU-downsampled 1x1 auto-exposure luminance read by CPU). */
    static ID3D12Resource* s_tiny_rb[FRAME_COUNT];
    static u32 s_tiny_rb_ea[FRAME_COUNT][4];
    static int s_tiny_rb_n[FRAME_COUNT];
    {
        u32 slot = fi % FRAME_COUNT;
        if (s_tiny_rb[slot] && s_tiny_rb_n[slot] > 0) {
            extern uint8_t* vm_base;
            if (vm_base) {
                void* mp = NULL;
                D3D12_RANGE rr = {0, (SIZE_T)(s_tiny_rb_n[slot] * 256)};
                if (SUCCEEDED(s_tiny_rb[slot]->lpVtbl->Map(s_tiny_rb[slot], 0, &rr, &mp)) && mp) {
                    const u8* base = (const u8*)mp;
                    for (int k = 0; k < s_tiny_rb_n[slot]; k++) {
                        u32 ea = s_tiny_rb_ea[slot][k];
                        const u8* px = base + k * 256;
                        if (ea && ea + 4u < 0xE0000000u) {
                            /* RSX A8R8G8B8 big-endian byte order: [A, R, G, B]. */
                            vm_base[ea + 0] = px[3];
                            vm_base[ea + 1] = px[0];
                            vm_base[ea + 2] = px[1];
                            vm_base[ea + 3] = px[2];
                        }
                    }
                    D3D12_RANGE wr = {0, 0};
                    s_tiny_rb[slot]->lpVtbl->Unmap(s_tiny_rb[slot], 0, &wr);
                }
            }
            s_tiny_rb_n[slot] = 0;
        }
        complete_small_main_rt_readbacks(slot);
        complete_async_main_rt_readbacks(slot);
    }
    rdoc_frame_begin(rf_draw_count);

    /* Compile the real vertex program once its microcode is captured, and keep
     * the constant bank uploaded for the VS. */
    /* The base VP pipeline gates the ENTIRE vertex-program draw pass below
     * (`if (s_d3d.vp_ready ...)`). The old trigger also required the microcode
     * size to differ from the last compile, so a title whose first captured
     * program has the same byte count as vp_compiled_bytes never built the base
     * pipeline -- and then every is_vp draw record was silently dropped: draws
     * recorded, constants uploaded, per-draw VS compiled and cached, and not one
     * of them submitted. While !vp_ready there is nothing to be stale against,
     * so only the "have microcode" test belongs here. */
    if (s_d3d.current_rsx_state && !s_d3d.vp_ready &&
        s_d3d.current_rsx_state->vp_ucode_bytes >= 16)
        compile_vp();
    /* Per-draw VP constants are snapshotted at record time (vp_record_cb). */

    /* Lazily create the readback buffer the first time a dump is requested. */
    if (s_d3d.dump_frames_left > 0 && !s_d3d.readback_buf) {
        s_d3d.readback_pitch = (s_d3d.width * 4 + 255) & ~255u;
        D3D12_HEAP_PROPERTIES hp = {0};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = {0};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = (u64)s_d3d.readback_pitch * s_d3d.height;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.readback_buf);
    }

    /* Reset command allocator and list */
    s_d3d.cmd_allocators[fi]->lpVtbl->Reset(s_d3d.cmd_allocators[fi]);
    s_d3d.cmd_list->lpVtbl->Reset(s_d3d.cmd_list, s_d3d.cmd_allocators[fi], NULL);
    s_d3d.tex_ring_used[fi] = 0;   /* this frame index's copies are done */
    const uint64_t ft_enc_t0 = PS3_FT_ON() ? ps3_ft_now() : 0;
    const u32 ft_nrec = rf_draw_count;
    u32 ft_passes = 1u;
    const u32 ts_slot = fi % FRAME_COUNT;
    const int ts_active = (s_d3d.ts_query_heap && s_d3d.ts_readback_buf && s_d3d.ts_freq &&
                           (perf_on() || PS3_FT_ON())) ? 1 : 0;
    if (ts_active)
        s_d3d.cmd_list->lpVtbl->EndQuery(s_d3d.cmd_list, s_d3d.ts_query_heap,
                                         D3D12_QUERY_TYPE_TIMESTAMP, ts_slot * 2u);

    /* Upload the bound font atlas into an R8_UNORM texture and create its SRV.
     * The atlas is a linear 8-bit coverage map, so a straight row copy (no
     * deswizzle) suffices. It is a DYNAMIC glyph cache -- the game rasterizes
     * new glyphs into it over time -- so re-upload whenever it is dirty (set on
     * every bind), not just once. Uploading only on first bind left every glyph
     * added after frame 1 sampling stale texels -> torn text. The backend is
     * synchronous (wait_for_gpu each frame), so recreating the resource per
     * dirty frame is safe. */
    if (rf_vb_off > 0 && s_d3d.tex_bound && (!s_d3d.tex_ready || s_d3d.tex_dirty) && s_d3d.srv_heap && s_d3d.pipeline_state_tex) {
        extern uint8_t* vm_base;
        u32 w = s_d3d.tex_w, h = s_d3d.tex_h;
        u32 pitch = (w + 255) & ~255u;   /* D3D12 requires 256-byte row pitch */

        if (s_d3d.tex_resource) { d3d12_defer_release(s_d3d.tex_resource); s_d3d.tex_resource = NULL; }
        if (s_d3d.tex_upload)   { d3d12_defer_release(s_d3d.tex_upload);   s_d3d.tex_upload = NULL; }

        D3D12_HEAP_PROPERTIES hp_def = {0}; hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td = {0};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = w; td.Height = h; td.DepthOrArraySize = 1; td.MipLevels = 1;
        td.Format = DXGI_FORMAT_R8_UNORM; td.SampleDesc.Count = 1;
        td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        HRESULT thr = s_d3d.device->lpVtbl->CreateCommittedResource(
            s_d3d.device, &hp_def, D3D12_HEAP_FLAG_NONE, &td,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL,
            &IID_ID3D12Resource, (void**)&s_d3d.tex_resource);

        D3D12_HEAP_PROPERTIES hp_up = {0}; hp_up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC ud = {0};
        ud.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        ud.Width = (u64)pitch * h; ud.Height = 1; ud.DepthOrArraySize = 1; ud.MipLevels = 1;
        ud.SampleDesc.Count = 1; ud.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (SUCCEEDED(thr))
            thr = s_d3d.device->lpVtbl->CreateCommittedResource(
                s_d3d.device, &hp_up, D3D12_HEAP_FLAG_NONE, &ud,
                D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                &IID_ID3D12Resource, (void**)&s_d3d.tex_upload);

        if (SUCCEEDED(thr) && vm_base) {
            void* mapped = NULL;
            D3D12_RANGE nr = {0, 0};
            if (SUCCEEDED(s_d3d.tex_upload->lpVtbl->Map(s_d3d.tex_upload, 0, &nr, &mapped)) && mapped) {
                const u8* srcbase = vm_base + s_d3d.tex_src_offset;
                for (u32 y = 0; y < h; y++)
                    memcpy((u8*)mapped + (u64)y * pitch, srcbase + (u64)y * w, w);
                s_d3d.tex_upload->lpVtbl->Unmap(s_d3d.tex_upload, 0, NULL);

                D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
                dst.pResource = s_d3d.tex_resource;
                dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                dst.SubresourceIndex = 0;
                src.pResource = s_d3d.tex_upload;
                src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                src.PlacedFootprint.Offset = 0;
                src.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8_UNORM;
                src.PlacedFootprint.Footprint.Width    = w;
                src.PlacedFootprint.Footprint.Height   = h;
                src.PlacedFootprint.Footprint.Depth    = 1;
                src.PlacedFootprint.Footprint.RowPitch = pitch;
                s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);

                D3D12_RESOURCE_BARRIER tb = {0};
                tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                tb.Transition.pResource   = s_d3d.tex_resource;
                tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                tb.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                tb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &tb);

                D3D12_SHADER_RESOURCE_VIEW_DESC sv = {0};
                sv.Format = DXGI_FORMAT_R8_UNORM;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                sv.Texture2D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE sh;
                s_d3d.srv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &sh);
                s_d3d.device->lpVtbl->CreateShaderResourceView(s_d3d.device, s_d3d.tex_resource, &sv, sh);

                s_d3d.tex_ready = 1;
                s_d3d.tex_dirty = 0;   /* content now in sync with guest atlas */
                { static int _au = 0; if (PS3_LOG_FIRST(_au, 3))
                    printf("[D3D12] atlas uploaded (%ux%u R8) -> textured\n", w, h); }
            }
        }
    }

    /* Frames with no ops (init/boot presents) don't count against the cap --
     * PNG-decode-heavy titles burn hundreds of empty presents before the first
     * real draw. */
    if (env_str("RTT_DUMP", &s_env_rtt_dump) && rf_draw_count > 0) { static int _f=0; int _cap = atoi(s_env_rtt_dump); if (_cap < 2) _cap = 14; if (PS3_LOG_FIRST(_f, _cap)) {
        fprintf(stderr, "[RTT] frame %d: %u ops\n", _f, rf_draw_count);
        for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
            D3D12DrawRecord* r = &rf_draws[_d];
            fprintf(stderr, "[RTT]  op%02u %s rt=0x%X mrt=0x%X/0x%X/0x%X t0=0x%X fp=0x%X n=%u cmask=%X vp=%u,%u %ux%u blend=%d\n",
                _d, r->is_clear?"CLR ":(r->is_vp?"draw":"leg "), r->rt_off,
                r->rt_mrt[0], r->rt_mrt[1], r->rt_mrt[2],
                r->tex[0].raw, r->fp_addr, r->vertex_count,
                r->cmask, r->vp_x, r->vp_y, r->vp_w, r->vp_h, r->blend);
        }
    } }

    /* Debug: RTT_PASS=N shows pass N's output directly on screen (drops later
     * ops, retargets pass N to the backbuffer). */
    { const char* rp = env_str("RTT_PASS", &s_env_rtt_pass);
      if (rp) {
        int keep = atoi(rp), seen = 0; u32 cut = rf_draw_count;
        int viewrt = getenv("RTT_VIEWRT") != NULL;
        for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
            D3D12DrawRecord* r = &rf_draws[_d];
            if (r->is_clear || !r->is_vp) continue;
            if (seen == keep) {
                /* Alone: retarget op N to the backbuffer. With RTT_VIEWRT:
                 * keep op N intact and pull the display composite forward so
                 * the chosen RT is shown as of this point in the chain. */
                if (!viewrt) { r->rt_off = 0; r->rt_mrt[0] = r->rt_mrt[1] = r->rt_mrt[2] = 0; }
                cut = _d + 1;
                break;
            }
            seen++;
        }
        if (viewrt) {
            for (u32 _j = cut; _j < rf_draw_count && _j < MAX_DRAWS; _j++) {
                D3D12DrawRecord* r = &rf_draws[_j];
                if (r->is_vp && !r->is_clear && r->rt_off == 0) {
                    if (cut < MAX_DRAWS) rf_draws[cut++] = *r;
                    break;
                }
            }
        }
        rf_draw_count = (cut < rf_draw_count) ? cut : rf_draw_count;
      } }

    /* DRAW_LIMIT=<N>: keep only the first N recorded ops this frame. The duck's
     * draws are ops 00..~03 of every frame, so a small limit shows the ducks
     * alone -- separating "the ducks never rasterize" from "later geometry is
     * painted over them". Diagnostic only. */
    { static int lim = -1;
      if (lim < 0) { const char* e = getenv("DRAW_LIMIT"); lim = e ? atoi(e) : 0; }
      if (lim > 0 && rf_draw_count > (u32)lim) rf_draw_count = (u32)lim; }

    /* DRAW_SKIP_TEX=<hex raw offset>: drop every op binding that texture on
     * unit 0. The ducks sit behind the water's slab geometry, so removing the
     * occluder is the way to see whether the duck itself renders. Diagnostic. */
    { static const char* sk = (const char*)1; static u32 want = 0;
      if (sk == (const char*)1) sk = getenv("DRAW_SKIP_TEX");
      want = draw_filter_tex(sk);
      if (want) {
        u32 keep = 0;
        for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
            if (!rf_draws[_d].is_clear && rf_draws[_d].tex[0].raw == want) continue;
            if (keep != _d) rf_draws[keep] = rf_draws[_d];
            keep++;
        }
        rf_draw_count = keep;
      } }

    /* DRAW_KEEP_TEX=<hex raw offset>: the inverse -- keep only the ops binding
     * that texture (plus clears). Isolates one object from everything drawn over
     * it, which is what finally shows the duck on its own. Diagnostic. */
    { static const char* kp = (const char*)1; static u32 want = 0;
      if (kp == (const char*)1) kp = getenv("DRAW_KEEP_TEX");
      want = draw_filter_tex(kp);
      /* DRAW_KEEP_NOCLEAR=1: also drop the clears. Keeping them preserves their
       * ORIGINAL position in the batch, so a clear that originally ran after the
       * kept draws still runs after them -- and wipes the very geometry being
       * isolated. That makes an object that renders fine look like it renders
       * nothing. */
      static int noclr = -1;
      if (noclr < 0) { const char* e = getenv("DRAW_KEEP_NOCLEAR"); noclr = e ? atoi(e) : 0; }
      /* DRAW_KEEP_BLEND=0|1: further restrict DRAW_KEEP_TEX to draws with that
       * blend flag. A mesh drawn twice -- once opaque, once blended -- is two
       * different passes (body vs reflection shell) that a texture filter alone
       * cannot separate. */
      static int kblend = -2;
      if (kblend == -2) { const char* e = getenv("DRAW_KEEP_BLEND");
                          kblend = e ? atoi(e) : -1; }
      if (want) {
        /* Emit the CLEARS FIRST, then the kept draws. Preserving the original
         * order means a clear that ran after them still runs after them and
         * wipes the isolated geometry; dropping the clears entirely (noclr)
         * leaves stale DEPTH that rejects most of its fragments. Neither shows
         * the object properly -- clear, then draw, does. */
        static D3D12DrawRecord kept[MAX_DRAWS];
        u32 nk = 0;
        if (!noclr)
            for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++)
                if (rf_draws[_d].is_clear && nk < MAX_DRAWS) kept[nk++] = rf_draws[_d];
        for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++)
            if (!rf_draws[_d].is_clear && rf_draws[_d].tex[0].raw == want
                && (kblend < 0 || rf_draws[_d].blend == kblend)
                && nk < MAX_DRAWS)
                kept[nk++] = rf_draws[_d];
        for (u32 _k = 0; _k < nk; _k++) rf_draws[_k] = kept[_k];
        rf_draw_count = nk;
      } }

    /* DRAW_LAST_TEX=<hex raw offset>: move the ops binding that texture to the
     * END of the batch so nothing is drawn over them. The duck's draws are ops
     * 00..03 of every frame and the tub wall is drawn afterwards across the same
     * screen area, so anything that defeats the depth sort hides the duck
     * completely. Reordering separates "occluded" from "not rendered". */
    { static const char* lt = (const char*)1; static u32 want = 0;
      if (lt == (const char*)1) lt = getenv("DRAW_LAST_TEX");
      want = draw_filter_tex(lt);
      if (want && rf_draw_count > 1) {
        static D3D12DrawRecord moved[MAX_DRAWS];
        u32 nm = 0, keep = 0;
        for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
            if (!rf_draws[_d].is_clear && rf_draws[_d].tex[0].raw == want) {
                if (nm < MAX_DRAWS) moved[nm++] = rf_draws[_d];
                continue;
            }
            if (keep != _d) rf_draws[keep] = rf_draws[_d];
            keep++;
        }
        for (u32 _m = 0; _m < nm && keep < MAX_DRAWS; _m++)
            rf_draws[keep++] = moved[_m];
        rf_draw_count = keep;
      } }

    /* Render-to-texture pre-pass: make sure an offscreen RT resource exists for
     * every non-display surface targeted this frame (so draws binding it as a
     * texture can resolve to it below, whatever the op order). Depth surfaces
     * too, and the colour copy of each one a draw samples: both settle their
     * size here, before any draw's SRV window points at them. */
    for (int _i = 0; _i < MAX_OFF_RTS; _i++) s_d3d.off_rt[_i].used = 0;
    for (int _i = 0; _i < MAX_OFF_CUBES; _i++) s_d3d.off_cube[_i].used = 0;
    for (int _i = 0; _i < MAX_OFF_MIPS; _i++) s_d3d.off_mip[_i].used = 0;
    {
        u8 iloc = 0; u32 ioff = 0, isz = 0;
        while (cellGcm_pop_surface_inval(&iloc, &ioff, &isz))
            off_surfaces_invalidate_overlap(iloc, ioff, isz, -1, -1, 1);
    }
    for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
        D3D12DrawRecord* dr = &rf_draws[_d];
        if (dr->is_vp && dr->zeta_off && (dr->no_color || (dr->zeta_off != dr->rt_off && (dr->is_clear || (dr->zs_key & 0x23u)))))
            off_ds_get(dr->zeta_off, dr->rt_w, dr->rt_h, dr->zeta_loc);
        for (int _u = 0; _u < 16; _u++) dr->tex_ds[_u] = -1;   /* set below for draws */
    }
    u32 main_rt_pitches[MAX_OFF_RTS] = {0};
    for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
        D3D12DrawRecord* dr = &rf_draws[_d];
        if (!dr->is_vp || dr->no_color) continue;
        int color_writes = dr->is_clear ? ((dr->clear_mask & 0xF0u) != 0) : (dr->cmask != 0);
        const int pitched_argb = ((dr->rt_fmt >> 8) & 0xFu) == 1u &&
                                  (dr->rt_fmt & 0x1Fu) == CELL_GCM_SURFACE_A8R8G8B8;
        if (dr->rt_off) {
            int rt = off_rt_get(dr->rt_off, dr->rt_w, dr->rt_h, dr->rt_fmt, dr->rt_loc, 0);
            if (rt >= 0 && color_writes) {
                main_rt_pitches[rt] = pitched_argb && dr->rt_loc == 2u ? dr->rt_pitch[0] : 0;
            }
            if (color_writes) {
                int ds = off_ds_find_loc(dr->rt_off, dr->rt_loc);
                if (ds >= 0 && s_d3d.off_ds[ds].write_epoch != s_d3d.present_epoch &&
                    s_d3d.off_ds[ds].last_frame != s_d3d.frame_count)
                    off_ds_invalidate_slot(ds);
            }
        }
        for (int _m = 0; _m < 3; _m++) {
            if (dr->rt_mrt[_m]) {
                int rt = off_rt_get(dr->rt_mrt[_m], dr->rt_w, dr->rt_h, dr->rt_fmt, dr->rt_mrt_loc[_m], 0);
                if (rt >= 0 && color_writes) {
                    main_rt_pitches[rt] = pitched_argb && dr->rt_mrt_loc[_m] == 2u ? dr->rt_pitch[_m + 1] : 0;
                }
                if (color_writes) {
                    int ds = off_ds_find_loc(dr->rt_mrt[_m], dr->rt_mrt_loc[_m]);
                    if (ds >= 0 && s_d3d.off_ds[ds].write_epoch != s_d3d.present_epoch &&
                        s_d3d.off_ds[ds].last_frame != s_d3d.frame_count)
                        off_ds_invalidate_slot(ds);
                }
            }
        }
    }
    for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
        const D3D12DrawRecord* dr = &rf_draws[_d];
        for (int _u = 0; _u < 16 && dr->is_vp && !dr->is_clear; _u++) {
            const int ds = off_ds_match_for_tex(dr, _u);
            if (ds < 0) continue;
            s_d3d.off_ds[ds].last_frame = s_d3d.frame_count;
            u32 _bf = dr->tex[_u].fmt & 0x9Fu;
            /* Only allocate an A8R8G8B8 packed colour copy when the guest reads
             * the depth surface as A8R8G8B8 (e.g. GoW HD). Depth formats
             * (0x90..0x93) sample the depth resource directly as R24_UNORM_X8. */
            if (_bf == 0x85u)
                off_rt_get(dr->tex[_u].raw, s_d3d.off_ds[ds].w, s_d3d.off_ds[ds].h, 0x08u, dr->tex[_u].loc, 1);
        }
    }

    /* Per-frame VP textures + guest-FP pipelines: for each VP draw, upload the
     * texture it had bound at submit time into a slot (plasma animates, so
     * contents re-upload every frame) and pre-build its FP PSO.
     * A texture whose offset matches an offscreen RT samples the RT directly
     * (tex_slot 1000+idx) -- no guest-memory upload. */
    double _pre0 = perf_on() ? perf_now() : 0.0;
    for (int _i = 0; _i < VP_TEX_SLOTS; _i++) s_d3d.vp_tex[_i].used = 0;
    typedef struct {
        u64 frame;
        u64 hash;
        u32 draw_idx;
        u32 srv_gen;
        u32 sampled_mask;
        u32 cube_mask;
        u32 rt_off;
        u32 rt_mrt[3];
    } SrvWinCacheEntry;
    static SrvWinCacheEntry s_srv_win_cache[4096];
    const D3D12DrawRecord* prev_pso_dr = NULL;
    s_frame_sync_pso_loads = 0u;
    for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
        D3D12DrawRecord* dr = &rf_draws[_d];
        if (!dr->is_vp || dr->is_clear) continue;
        /* Debug: RTT_VIEWRT=<hex raw offset> makes display draws sample that
         * offscreen RT at t0 (the composite blit then shows it fullscreen). */
        { static const char* vr = (const char*)1;     /* hoisted: this runs per DRAW */
          if (vr == (const char*)1) vr = getenv("RTT_VIEWRT");
          if (vr && dr->rt_off == 0) {
              dr->tex[0].raw = (u32)strtoul(vr, NULL, 16);
              dr->tex[0].off = 0;
              dr->tex[0].set = 1;
          } }
        /* SCREENTEX=1: report draws that sample a DISPLAY-SIZED texture. On RSX
         * a title renders a reflection/refraction into a surface and then
         * samples it; our backend renders into a D3D backbuffer, so the guest
         * memory that sampler reads is never written and the texture comes back
         * empty. Finding which geometry does it is the first step to feeding it
         * the rendered image instead. */
        /* EMPTYTEX=1: which geometry binds a texture whose source is all zero.
         * An unresolved texture renders untextured, so this names the surfaces
         * affected instead of leaving it to guesswork. */
        { static int ed = -1;
          if (ed < 0) { const char* e = getenv("EMPTYTEX"); ed = e ? atoi(e) : 0; }
          extern uint8_t* vm_base;
          if (ed && vm_base) for (int _u = 0; _u < 16; _u++) {
              if (!dr->tex[_u].set || !dr->tex[_u].off) continue;
              u32 nz = 0, sz = dr->tex[_u].w * dr->tex[_u].h * 4u;
              for (u32 i2 = 0; i2 < sz && i2 < 0x20000u; i2 += 997)
                  if (vm_base[dr->tex[_u].off + i2]) { nz = 1; break; }
              if (!nz) {
                  static u32 seen[24]; static int ns = 0; int known = 0;
                  for (int k = 0; k < ns; k++) if (seen[k] == dr->fp_addr) known = 1;
                  if (!known && ns < 24) { seen[ns++] = dr->fp_addr;
                      /* Scan a window around the resolved address: if the pass
                       * that fills this surface ran but landed elsewhere, the
                       * data is nearby; if the whole window is zero it was never
                       * produced. */
                      /* Same offset through BOTH context DMAs: a texture the
                       * guest put in main memory but that we resolve as LOCAL
                       * reads as untouched VRAM, i.e. all zeros. */
                      { extern u32 cellGcmResolveLocated(int, u32);
                        u32 la = cellGcmResolveLocated(1, dr->tex[_u].raw);
                        u32 ma = cellGcmResolveLocated(0, dr->tex[_u].raw);
                        u32 ln = 0, mn = 0;
                        for (u32 i4 = 0; i4 < 0x20000u; i4 += 997) {
                            if (vm_base[la + i4]) ln++;
                            if (vm_base[ma + i4]) mn++;
                        }
                        fprintf(stderr, "[TEXLOC] raw=0x%08X LOCAL@0x%08X nz=%u  MAIN@0x%08X nz=%u%c",
                                dr->tex[_u].raw, la, ln, ma, mn, 10); }
                      { u32 base = dr->tex[_u].off & ~0xFFFFFu;
                        for (u32 w = 0; w < 0x400000u; w += 0x100000u) {
                            u32 nzc = 0;
                            for (u32 i3 = 0; i3 < 0x100000u; i3 += 1021)
                                if (vm_base[base + w + i3]) nzc++;
                            fprintf(stderr, "[EMPTYSCAN] 0x%08X..+1MB nonzero %u/1027%c",
                                    base + w, nzc, 10);
                        } }
                      fprintf(stderr, "[EMPTYTEX] fp=0x%X unit=%d raw=0x%08X res=0x%08X %ux%u"
                                      " fmt=0x%02X verts=%u vp=%u,%u %ux%u%c",
                              dr->fp_addr, _u, dr->tex[_u].raw, dr->tex[_u].off, dr->tex[_u].w,
                              dr->tex[_u].h, dr->tex[_u].fmt, dr->vertex_count,
                              dr->vp_x, dr->vp_y, dr->vp_w, dr->vp_h, 10); }
              }
          } }
        { static int sd = -1;
          if (sd < 0) { const char* e = getenv("SCREENTEX"); sd = e ? atoi(e) : 0; }
          if (sd) for (int _u = 0; _u < 16; _u++)
              if (dr->tex[_u].set && dr->tex[_u].w == s_d3d.guest_width &&
                  dr->tex[_u].h == s_d3d.guest_height) {
                  static u32 seen[16]; static int ns = 0; int known = 0;
                  for (int k = 0; k < ns; k++) if (seen[k] == dr->fp_addr) known = 1;
                  if (!known && ns < 16) { seen[ns++] = dr->fp_addr;
                      fprintf(stderr, "[SCREENTEX] unit=%d raw=0x%08X %ux%u fmt=0x%02X"
                                      " fp=0x%X verts=%u vp=%u,%u %ux%u%c",
                              _u, dr->tex[_u].raw, dr->tex[_u].w, dr->tex[_u].h,
                              dr->tex[_u].fmt, dr->fp_addr, dr->vertex_count,
                              dr->vp_x, dr->vp_y, dr->vp_w, dr->vp_h, 10); }
              } }
        /* Fill this draw's t0-t15 SRV window (draw_srv_base + d*DRAW_SRV_STRIDE):
         * only process texture units actually sampled by this draw's FP so stale
         * bindings on unused units don't cause redundant texture lookups & SRV writes. */
        double _sv0 = perf_on() ? perf_now() : 0.0;
        u32 sampled_mask = 0xFFFFu;
        const FpMetaEntry* fm = NULL;
        if (dr->fp_addr) {
            fm = fp_meta_get(dr->fp_addr);
            if (fm) sampled_mask = fm->sampled_units;
        }
        dr->fp_sampled_mask = (u16)sampled_mask;
        dr->srv_draw_idx = _d;
        const u32 cube_mask = sampled_mask ? (dr_cube_mask(dr) & sampled_mask) : 0u;
        int srv_hit = 0;
        u64 wk = 0;
        if (sampled_mask) {
            wk = 14695981039346656037ull;
            #define _FNV_U32(val) do { wk ^= (u32)(val); wk *= 1099511628211ull; } while (0)
            _FNV_U32(sampled_mask);
            _FNV_U32(cube_mask);
            _FNV_U32(dr->rt_off);
            _FNV_U32(dr->rt_mrt[0]);
            _FNV_U32(dr->rt_mrt[1]);
            _FNV_U32(dr->rt_mrt[2]);
            for (u32 _m = sampled_mask; _m; ) {
                int _u = (int)__builtin_ctz(_m);
                _m &= _m - 1u;
                _FNV_U32(dr->tex[_u].set);
                _FNV_U32(dr->tex[_u].raw);
                _FNV_U32(dr->tex[_u].off);
                _FNV_U32(dr->tex[_u].w);
                _FNV_U32(dr->tex[_u].h);
                _FNV_U32(dr->tex[_u].fmt);
                _FNV_U32(dr->tex[_u].ctrl1);
                _FNV_U32(dr->tex[_u].loc);
                _FNV_U32(dr->tex[_u].mips);
                _FNV_U32(dr->tex[_u].pitch);
                _FNV_U32(dr->tex[_u].cube);
                _FNV_U32(dr->tex[_u].filter);
            }
            #undef _FNV_U32
            SrvWinCacheEntry* sw = &s_srv_win_cache[wk & 4095u];
            if (sw->frame == s_d3d.frame_count && sw->srv_gen == s_srv_cache_gen &&
                sw->hash == wk && sw->sampled_mask == sampled_mask &&
                sw->cube_mask == cube_mask && sw->rt_off == dr->rt_off &&
                sw->rt_mrt[0] == dr->rt_mrt[0] && sw->rt_mrt[1] == dr->rt_mrt[1] &&
                sw->rt_mrt[2] == dr->rt_mrt[2] && sw->draw_idx < _d) {
                const D3D12DrawRecord* src_dr = &rf_draws[sw->draw_idx];
                int eq = 1;
                for (u32 _m = sampled_mask; _m; ) {
                    int _u = (int)__builtin_ctz(_m);
                    _m &= _m - 1u;
                    if (dr->tex[_u].set    != src_dr->tex[_u].set    ||
                        dr->tex[_u].raw    != src_dr->tex[_u].raw    ||
                        dr->tex[_u].off    != src_dr->tex[_u].off    ||
                        dr->tex[_u].w      != src_dr->tex[_u].w      ||
                        dr->tex[_u].h      != src_dr->tex[_u].h      ||
                        dr->tex[_u].fmt    != src_dr->tex[_u].fmt    ||
                        dr->tex[_u].ctrl1  != src_dr->tex[_u].ctrl1  ||
                        dr->tex[_u].loc    != src_dr->tex[_u].loc    ||
                        dr->tex[_u].mips   != src_dr->tex[_u].mips   ||
                        dr->tex[_u].pitch  != src_dr->tex[_u].pitch  ||
                        dr->tex[_u].cube   != src_dr->tex[_u].cube   ||
                        dr->tex[_u].filter != src_dr->tex[_u].filter) {
                        eq = 0; break;
                    }
                }
                if (eq) {
                    srv_hit = 1;
                    dr->srv_draw_idx = sw->draw_idx;
                    memcpy(dr->tex_rt, src_dr->tex_rt, sizeof(dr->tex_rt));
                    memcpy(dr->tex_ds, src_dr->tex_ds, sizeof(dr->tex_ds));
                    memcpy(dr->tex_cube, src_dr->tex_cube, sizeof(dr->tex_cube));
                    memcpy(dr->tex_cube_stride, src_dr->tex_cube_stride, sizeof(dr->tex_cube_stride));
                    memcpy(dr->tex_mip, src_dr->tex_mip, sizeof(dr->tex_mip));
                }
            }
        }
        if (!srv_hit) {
        for (int _u = 0; _u < DRAW_SRV_STRIDE; _u++) {
            dr->tex_rt[_u] = -1;
            dr->tex_ds[_u] = -1;
            dr->tex_cube[_u] = -1;
            dr->tex_cube_stride[_u] = 0;
            dr->tex_mip[_u] = -1;
            if (!(sampled_mask & (1u << _u))) continue;
            u32 wslot = draw_srv_base + _d * DRAW_SRV_STRIDE + (u32)_u;
            int _want_cube = dr->tex[_u].set && dr->tex[_u].cube && (cube_mask & (1u << _u));
            /* A depth surface read as a texture: its colour copy (made in the
             * RT pre-pass), refreshed from the depth buffer just before this
             * draw (ds_convert). */
            if (dr->tex[_u].set) {
                u32 _bf = dr->tex[_u].fmt & 0x9Fu;
                const int ds = _want_cube ? -1 : off_ds_match_for_tex(dr, _u);
                if (ds >= 0) {
                    if (_bf >= 0x90u && _bf <= 0x93u) {
                        /* Direct float depth SRV (shadow maps, SSAO, DoF). */
                        s_d3d.off_ds[ds].last_frame = s_d3d.frame_count;
                        dr->tex_ds[_u] = ds;
                        srv_write(wslot, s_d3d.off_ds[ds].res, DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
                                  rsx_remap_to_d3d(dr->tex[_u].ctrl1, _bf));
                        continue;
                    }
                    const int crt = off_rt_find_loc(dr->tex[_u].raw, dr->tex[_u].loc);
                    if (crt >= 0 && s_d3d.off_rt[crt].is_ds_copy) {
                        s_d3d.off_rt[crt].used = 1;
                        s_d3d.off_rt[crt].last_used_frame = s_d3d.frame_count;
                        s_d3d.off_ds[ds].last_frame = s_d3d.frame_count;
                        dr->tex_rt[_u] = crt;
                        dr->tex_ds[_u] = ds;
                        srv_write(wslot, s_d3d.off_rt[crt].res, (DXGI_FORMAT)s_d3d.off_rt[crt].dxgi,
                                  dr->tex[_u].ctrl1 ? rsx_remap_to_d3d(dr->tex[_u].ctrl1, 0x85u)
                                                    : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                        continue;
                    }
                }
                /* Check tracked offscreen render targets BEFORE s_screen_copy so
                 * 1280x720 G-buffer / HDR / post-process RTs are never hijacked by
                 * the previous frame's backbuffer copy. */
                int rt = off_rt_find_loc(dr->tex[_u].raw, dr->tex[_u].loc);
                if (rt >= 0) {
                    OffRT* r = &s_d3d.off_rt[rt];
                    if (r->is_ds_copy) {
                        rt = -1;
                    } else if (_bf >= 0x86u && _bf <= 0x88u) {
                        if (r->write_epoch != s_d3d.present_epoch && !r->used)
                            off_rt_invalidate_slot(rt);
                        rt = -1;
                    } else if (r->write_epoch != s_d3d.present_epoch) {
                        if (r->loc == 2u && dr->tex[_u].off && r->guest_ea &&
                            dr->tex[_u].off != r->guest_ea) {
                            if (!r->used)
                                off_rt_invalidate_slot(rt);
                            rt = -1;
                        } else {
                            u32 cur_2d_gen = cellGcm_2d_write_gen();
                            const int repeat = rf_draw_count == 1 &&
                                is_display_resolve(dr, _u) && r->display_epoch &&
                                r->display_epoch + 1 == s_d3d.present_epoch;
                            if (!repeat && (r->csum_checked_epoch != s_d3d.present_epoch ||
                                r->csum_2d_gen != cur_2d_gen)) {
                                r->csum_checked_epoch = s_d3d.present_epoch;
                                r->csum_2d_gen = cur_2d_gen;
                                if (off_surface_guest_changed(r->guest_ea,
                                                              r->guest_probe_len,
                                                              r->guest_csum)) {
                                    if (!r->used)
                                        off_rt_invalidate_slot(rt);
                                    rt = -1;
                                }
                            }
                        }
                    }
                }
                if (rt >= 0) {
                    s_d3d.off_rt[rt].used = 1;
                    s_d3d.off_rt[rt].last_used_frame = s_d3d.frame_count;
                    if (is_display_resolve(dr, _u) && s_d3d.off_rt[rt].w == dr->vp_w &&
                        s_d3d.off_rt[rt].h == dr->vp_h)
                        s_d3d.off_rt[rt].display_epoch = s_d3d.present_epoch;
                    if (_want_cube) {
                        u32 gw = dr->tex[_u].w ? dr->tex[_u].w : s_d3d.off_rt[rt].w;
                        u32 gh = dr->tex[_u].h ? dr->tex[_u].h : s_d3d.off_rt[rt].h;
                        u32 cw = s_d3d.off_rt[rt].rw;
                        u32 ch = s_d3d.off_rt[rt].rh;
                        DXGI_FORMAT cf = (DXGI_FORMAT)s_d3d.off_rt[rt].dxgi;
                        int ci = off_cube_get(dr->tex[_u].raw, dr->tex[_u].loc, cw, ch, cf);
                        if (ci >= 0) {
                            u32 bpp = (cf == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8u :
                                      (cf == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16u : 4u;
                            u32 aligned_stride = ((gw * bpp + 63u) & ~63u) * gh;
                            u32 fstride = dr->tex[_u].pitch ? (dr->tex[_u].pitch * gh) : aligned_stride;
                            if (off_rt_find_loc(dr->tex[_u].raw + fstride, dr->tex[_u].loc) < 0) {
                                u32 mip_stride = (dr->tex[_u].mips > 1)
                                    ? rsx_texture_cube_face_stride(dr->tex[_u].fmt, gw, gh,
                                                                   dr->tex[_u].mips, dr->tex[_u].pitch)
                                    : 0u;
                                if (mip_stride && off_rt_find_loc(dr->tex[_u].raw + mip_stride, dr->tex[_u].loc) >= 0) fstride = mip_stride;
                                else if (off_rt_find_loc(dr->tex[_u].raw + aligned_stride, dr->tex[_u].loc) >= 0) fstride = aligned_stride;
                                else if (off_rt_find_loc(dr->tex[_u].raw + gw * gh * bpp, dr->tex[_u].loc) >= 0) fstride = gw * gh * bpp;
                            }
                            for (int _f = 1; _f < 6; _f++) {
                                int frt = off_rt_find_loc(dr->tex[_u].raw + (u32)_f * fstride, dr->tex[_u].loc);
                                if (frt >= 0) {
                                    s_d3d.off_rt[frt].used = 1;
                                    s_d3d.off_rt[frt].last_used_frame = s_d3d.frame_count;
                                }
                            }
                            dr->tex_cube[_u] = ci;
                            dr->tex_cube_stride[_u] = fstride;
                            u32 rt_remap_fmt = (cf == DXGI_FORMAT_R32_FLOAT) ? 0x90u : 0x85u;
                            srv_write_ex(wslot, s_d3d.off_cube[ci].res, cf,
                                         dr->tex[_u].ctrl1 ? rsx_remap_to_d3d(dr->tex[_u].ctrl1, rt_remap_fmt)
                                                           : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                         1);
                            continue;
                        }
                    }
                    /* Check for a GPU-rendered contiguous mip chain (e.g. crowd
                     * billboard atlas downsampled into half-size OffRTs) when the
                     * sampler enables mipmapping and this draw isn't itself writing
                     * one of those mip levels. */
                    u32 _minf = (dr->tex[_u].filter >> 16) & 7u;
                    if (_minf >= 3u) {
                        u32 mw = s_d3d.off_rt[rt].w, mh = s_d3d.off_rt[rt].h;
                        u32 rmw = s_d3d.off_rt[rt].rw, rmh = s_d3d.off_rt[rt].rh;
                        u32 mfmt = s_d3d.off_rt[rt].dxgi;
                        int mchain[OFF_MIP_LEVELS];
                        u32 mlvls = off_mip_find_chain(dr->tex[_u].raw, mw, mh, mfmt,
                                                       dr->tex[_u].mips, dr->tex[_u].loc, mchain);
                        if (mlvls >= 2) {
                            int self_target = 0;
                            for (u32 _l = 0; _l < mlvls; _l++) {
                                u32 loff = s_d3d.off_rt[mchain[_l]].off;
                                if (dr->rt_off == loff || dr->rt_mrt[0] == loff ||
                                    dr->rt_mrt[1] == loff || dr->rt_mrt[2] == loff) {
                                    self_target = 1; break;
                                }
                            }
                            if (!self_target) {
                                int mi = off_mip_get(dr->tex[_u].raw, dr->tex[_u].loc, mw, mh, rmw, rmh, (DXGI_FORMAT)mfmt, mlvls);
                                if (mi >= 0) {
                                    for (u32 _l = 0; _l < mlvls; _l++) {
                                        s_d3d.off_rt[mchain[_l]].used = 1;
                                        s_d3d.off_rt[mchain[_l]].last_used_frame = s_d3d.frame_count;
                                    }
                                    dr->tex_mip[_u] = mi;
                                    u32 rt_remap_fmt = ((DXGI_FORMAT)mfmt == DXGI_FORMAT_R32_FLOAT) ? 0x90u : 0x85u;
                                    srv_write(wslot, s_d3d.off_mip[mi].res, (DXGI_FORMAT)mfmt,
                                              dr->tex[_u].ctrl1 ? rsx_remap_to_d3d(dr->tex[_u].ctrl1, rt_remap_fmt)
                                                                : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                                    continue;
                                }
                            }
                        }
                    }
                    dr->tex_rt[_u] = rt;
                    u32 rt_remap_fmt = ((DXGI_FORMAT)s_d3d.off_rt[rt].dxgi == DXGI_FORMAT_R32_FLOAT) ? 0x90u : 0x85u;
                    srv_write(wslot, s_d3d.off_rt[rt].res, (DXGI_FORMAT)s_d3d.off_rt[rt].dxgi,
                              dr->tex[_u].ctrl1 ? rsx_remap_to_d3d(dr->tex[_u].ctrl1, rt_remap_fmt)
                                                : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                    continue;
                }
            }
            /* Never reinterpret recycled local memory as the MLB loading
             * framebuffer if its GPU surface was already evicted. */
            if (rf_draw_count == 1 && dr->tex[_u].set && is_display_resolve(dr, _u) &&
                dr->fp_addr == 0x81u && dr->tex[0].raw == 0x1110000u) {
                srv_write(wslot, NULL, DXGI_FORMAT_R8G8B8A8_UNORM,
                          D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                continue;
            }
            /* Display-sized sampler source -> the rendered frame (fallback only
             * when the offset does not match a tracked offscreen RT). */
            if (dr->tex[_u].set && s_screen_copy &&
                dr->tex[_u].w == s_d3d.guest_width && dr->tex[_u].h == s_d3d.guest_height &&
                (dr->tex[_u].fmt & 0x9Fu) == 0x85u) {
                extern int cellGcmOffsetIsDisplay(u32 offset);
                extern uint8_t* vm_base;
                int allow_sc = cellGcmOffsetIsDisplay(dr->tex[_u].raw) ? 1 : 0;
                if (!allow_sc && vm_base && dr->tex[_u].off && dr->tex[_u].off < 0xD0000000u) {
                    u32 row_stride = (dr->tex[_u].pitch > dr->tex[_u].w * 4u)
                                     ? dr->tex[_u].pitch : (dr->tex[_u].w * 4u);
                    u64 sz64 = (dr->tex[_u].h > 1u)
                               ? ((u64)(dr->tex[_u].h - 1u) * row_stride + (u64)dr->tex[_u].w * 4u)
                               : ((u64)dr->tex[_u].w * 4u);
                    if (!tex_guest_span_nonzero(dr->tex[_u].loc, dr->tex[_u].raw,
                                                dr->tex[_u].off, sz64))
                        allow_sc = 1;
                }
                if (allow_sc) {
                    static int en = -1;
                    if (en < 0) { const char* e = getenv("SCREEN_AS_TEX"); en = e ? atoi(e) : 1; }
                    if (en) {
                        { static int _n = 0; if (PS3_LOG_FIRST(_n, 3))
                            fprintf(stderr, "[SCREENTEX] bound frame copy at unit %d for"
                                            " fp=0x%X (%ux%u)%c", _u, dr->fp_addr,
                                    dr->tex[_u].w, dr->tex[_u].h, 10); }
                        srv_write(wslot, s_screen_copy, DXGI_FORMAT_R8G8B8A8_UNORM,
                                  D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                        continue;
                    }
                }
            }
            /* A sampler whose guest buffer was never written, at the size of a
             * reduced-viewport pass we captured: that pass IS its producer. */
            if (dr->tex[_u].set && dr->tex[_u].off && s_subvp_n &&
                (dr->tex[_u].fmt & 0x9Fu) == 0x85u) {
                int hit = -1;
                for (int i = 0; i < s_subvp_n; i++)
                    if (s_subvp[i].res &&
                        s_subvp[i].last_frame + 1ull >= s_d3d.frame_count &&
                        s_subvp[i].w == dr->tex[_u].w &&
                        s_subvp[i].h == dr->tex[_u].h) { hit = i; break; }
                if (hit >= 0) {
                    u32 row_stride = (dr->tex[_u].pitch > dr->tex[_u].w * 4u)
                                     ? dr->tex[_u].pitch : (dr->tex[_u].w * 4u);
                    u64 sz64 = (dr->tex[_u].h > 1u)
                               ? ((u64)(dr->tex[_u].h - 1u) * row_stride + (u64)dr->tex[_u].w * 4u)
                               : ((u64)dr->tex[_u].w * 4u);
                    if (!tex_guest_span_nonzero(dr->tex[_u].loc, dr->tex[_u].raw,
                                                dr->tex[_u].off, sz64)) {
                        { static int _n = 0; if (getenv("SUBVP_DBG") && PS3_LOG_FIRST(_n, 8))
                            fprintf(stderr, "[SUBVP] unit %d fp=0x%X <- captured %ux%u%c",
                                    _u, dr->fp_addr, dr->tex[_u].w, dr->tex[_u].h, 10); }
                        srv_write(wslot, s_subvp[hit].res, DXGI_FORMAT_R8G8B8A8_UNORM,
                                  D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
                        continue;
                    }
                }
            }
            if (dr->tex[_u].set) {
                u32 _bf = dr->tex[_u].fmt & 0x9F;
                /* The formats d3d12_bind_texture records. A half-float one
                 * that is not a render target found above is guest data too. */
                if (dr->tex[_u].off &&
                    (_bf == 0x81 || _bf == 0x85 || _bf == 0x8B ||
                     (_bf >= 0x86 && _bf <= 0x88) ||
                     _bf == 0x90 || _bf == 0x92 || _bf == 0x9A ||
                     _bf == 0x94 || _bf == 0x95 || _bf == 0x9C || _bf == 0x9F)) {
                    double _tt = perf_on() ? perf_now() : 0.0;
                    int _cube = dr->tex[_u].cube && (cube_mask & (1u << _u));
                    const int slide = mlb_license_slide(dr, _u);
                    int ts = -1;
                    if (slide) {
                        int prev = vp_tex_ht_find(dr->tex[_u].off, dr->tex[_u].w,
                            dr->tex[_u].h, dr->tex[_u].fmt, _cube,
                            dr->tex[_u].pitch, dr->tex[_u].mips);
                        if (prev >= 0) {
                            VPTexSlot* cached = &s_d3d.vp_tex[prev];
                            if (cached->slide_epoch && s_d3d.present_epoch - cached->slide_epoch <= 2) {
                                cached->used = 1;
                                cached->last_frame = s_d3d.frame_count;
                                ts = prev;
                            }
                        }
                    }
                    if (ts < 0) ts = vp_upload_tex_slot(dr->tex[_u].off, dr->tex[_u].w,
                                                dr->tex[_u].h, dr->tex[_u].fmt,
                                                _cube, dr->tex[_u].mips, dr->tex[_u].pitch);
                    if (perf_on()) { s_perf_tex += perf_now() - _tt; s_perf_ntex++;
                        s_perf_texbytes += (u64)dr->tex[_u].w * dr->tex[_u].h * 4u; }
                    /* Both forms of the offset are in hand here; the filters
                     * compare the BOUND one. */
                    if (s_duck_off && dr->tex[_u].off == s_duck_off)
                        s_duck_raw = dr->tex[_u].raw;
                    if (ts >= 0) {
                        s_d3d.vp_tex[ts].slide_epoch = slide ? s_d3d.present_epoch : 0;
                        /* The upload's own format: an X16 font atlas bound
                         * as R8 over an R16 resource sampled nothing. */
                        DXGI_FORMAT sf = vp_tex_dxgi(dr->tex[_u].fmt);
                        srv_write_ex(wslot, s_d3d.vp_tex[ts].res, sf,
                                  (_bf == 0x81) ? 0x1000
                                                : rsx_remap_to_d3d(dr->tex[_u].ctrl1, _bf),
                                  _cube);
                        continue;
                    }
                }
            }
            /* TEX_BINDDBG=<N>: a unit that ends up with a NULL SRV. The draw is
             * still recorded, lit and transformed -- it just samples nothing,
             * which renders as a solid black object. */
            { static int cap = -1, n = 0;
              if (cap < 0) { const char* e = getenv("TEX_BINDDBG"); cap = e ? atoi(e) : 0; }
              if (cap && n < cap && dr->tex[_u].set) { n++;
                fprintf(stderr, "[TEXBIND] null SRV unit=%d raw=0x%X off=0x%X %ux%u fmt=0x%02X%c",
                        _u, dr->tex[_u].raw, dr->tex[_u].off, dr->tex[_u].w,
                        dr->tex[_u].h, dr->tex[_u].fmt, 10); } }
            srv_write_ex(wslot, NULL, DXGI_FORMAT_R8G8B8A8_UNORM,
                         D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, _want_cube);
        }
        if (sampled_mask) {
            SrvWinCacheEntry* sw = &s_srv_win_cache[wk & 4095u];
            sw->frame = s_d3d.frame_count;
            sw->hash = wk;
            sw->draw_idx = _d;
            sw->srv_gen = s_srv_cache_gen;
            sw->sampled_mask = sampled_mask;
            sw->cube_mask = cube_mask;
            sw->rt_off = dr->rt_off;
            sw->rt_mrt[0] = dr->rt_mrt[0];
            sw->rt_mrt[1] = dr->rt_mrt[1];
            sw->rt_mrt[2] = dr->rt_mrt[2];
        }
        }
        if (perf_on()) s_perf_srv += perf_now() - _sv0;
        double _ps0 = perf_on() ? perf_now() : 0.0;
        dr->pso = NULL;
        if (dr->fp_addr) {
            const int allow_async = (pso_async_enabled() && s_present_this_frame &&
                                     s_d3d.frame_count >= 120u &&
                                     d3d12_pso_async_rt_allowed(dr)) ? 1 : 0;
            int pso_same = 0;
            if (prev_pso_dr && prev_pso_dr->pso &&
                !(prev_pso_dr->pso == PSO_ASYNC_PENDING && !allow_async) &&
                dr->rt_loc == prev_pso_dr->rt_loc &&
                dr->fp_addr == prev_pso_dr->fp_addr &&
                dr->vs_idx == prev_pso_dr->vs_idx &&
                dr->blend_key == prev_pso_dr->blend_key &&
                dr->zs_key == prev_pso_dr->zs_key &&
                dr->rt_off == prev_pso_dr->rt_off &&
                dr->rt_fmt == prev_pso_dr->rt_fmt &&
                dr->rt_mrt[0] == prev_pso_dr->rt_mrt[0] &&
                dr->rt_mrt[1] == prev_pso_dr->rt_mrt[1] &&
                dr->rt_mrt[2] == prev_pso_dr->rt_mrt[2] &&
                dr->no_color == prev_pso_dr->no_color &&
                dr->fp_ctrl == prev_pso_dr->fp_ctrl &&
                dr->cmask == prev_pso_dr->cmask &&
                dr->cull == prev_pso_dr->cull &&
                dr->shader_packer == prev_pso_dr->shader_packer &&
                dr->alpha_ctl == prev_pso_dr->alpha_ctl &&
                dr->depth_bias == prev_pso_dr->depth_bias &&
                dr->slope_bias == prev_pso_dr->slope_bias &&
                dr->gpu_fetch == prev_pso_dr->gpu_fetch &&
                dr->fp_sampled_mask == prev_pso_dr->fp_sampled_mask) {
                pso_same = 1;
                for (u32 m = sampled_mask; m; ) {
                    int _u = (int)__builtin_ctz(m);
                    m &= m - 1u;
                    if (dr->tex[_u].set != prev_pso_dr->tex[_u].set ||
                        dr->tex[_u].fmt != prev_pso_dr->tex[_u].fmt ||
                        dr->tex[_u].ctrl1 != prev_pso_dr->tex[_u].ctrl1 ||
                        dr->tex[_u].ctrl0 != prev_pso_dr->tex[_u].ctrl0 ||
                        dr->tex[_u].filter != prev_pso_dr->tex[_u].filter ||
                        dr->tex[_u].addr != prev_pso_dr->tex[_u].addr ||
                        dr->tex[_u].cube != prev_pso_dr->tex[_u].cube ||
                        ((dr->tex[_u].fmt & 0x40u) &&
                         (dr->tex[_u].w != prev_pso_dr->tex[_u].w ||
                          dr->tex[_u].h != prev_pso_dr->tex[_u].h))) {
                        pso_same = 0;
                        break;
                    }
                }
            }
            if (pso_same) {
                dr->pso = prev_pso_dr->pso;
            } else {
                dr->pso = vp_get_fp_pso_for_dr_fast(dr, fm, sampled_mask, cube_mask, allow_async);
            }
            if (dr->pso) prev_pso_dr = dr;
        }
        if (perf_on()) s_perf_pso += perf_now() - _ps0;
    }
    /* All guest vm_base / surface-inval / FP / texture reads for this frame are
     * complete; wake the FIFO walker so it can drain the next frame in parallel
     * with D3D12 command encoding, Edge compute dispatch, and Present. */
    d3d12_rt_signal_prepass_done();

    /* Stage used vp_vb, vp_ib, gf_raw_vb, and static promotions into
     * DEFAULT-heap GDDR6 VRAM with batched pre/post ResourceBarriers. */
    {
        const int do_vp_vb = (s_d3d.vp_vb_gpu && s_d3d.vp_vb && rf_vp_vb_off > 0);
        const int do_vp_ib = (s_d3d.vp_ib_gpu && s_d3d.vp_ib && rf_vp_ib_off > 0);
        const int do_gf_vb = (s_d3d.gf_raw_vb_gpu && s_d3d.gf_raw_vb && rf_gf_raw_off > 0);
        const int do_static = (rf_static_promote_n > 0 && s_d3d.static_vb_gpu &&
                               s_d3d.static_ib_gpu && s_d3d.vp_vb && s_d3d.vp_ib);
        if (do_vp_vb || do_vp_ib || do_gf_vb || do_static) {
            D3D12_RESOURCE_BARRIER pre_b[5];
            D3D12_RESOURCE_BARRIER post_b[5];
            UINT n_pre = 0, n_post = 0;

            #define _PUSH_BAR(arr, cnt, res, before, after) do { \
                D3D12_RESOURCE_BARRIER* _b = &(arr)[(cnt)++]; \
                memset(_b, 0, sizeof(*_b)); \
                _b->Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; \
                _b->Transition.pResource   = (res); \
                _b->Transition.StateBefore = (before); \
                _b->Transition.StateAfter  = (after); \
                _b->Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; \
            } while (0)

            if (do_vp_vb && s_d3d.vp_vb_gpu_st != D3D12_RESOURCE_STATE_COPY_DEST) {
                _PUSH_BAR(pre_b, n_pre, s_d3d.vp_vb_gpu, s_d3d.vp_vb_gpu_st, D3D12_RESOURCE_STATE_COPY_DEST);
                s_d3d.vp_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            if (do_vp_ib && s_d3d.vp_ib_gpu_st != D3D12_RESOURCE_STATE_COPY_DEST) {
                _PUSH_BAR(pre_b, n_pre, s_d3d.vp_ib_gpu, s_d3d.vp_ib_gpu_st, D3D12_RESOURCE_STATE_COPY_DEST);
                s_d3d.vp_ib_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            if (do_gf_vb && s_d3d.gf_raw_vb_gpu_st != D3D12_RESOURCE_STATE_COPY_DEST) {
                _PUSH_BAR(pre_b, n_pre, s_d3d.gf_raw_vb_gpu, s_d3d.gf_raw_vb_gpu_st, D3D12_RESOURCE_STATE_COPY_DEST);
                s_d3d.gf_raw_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            if (do_static && s_d3d.static_vb_gpu_st != D3D12_RESOURCE_STATE_COPY_DEST) {
                _PUSH_BAR(pre_b, n_pre, s_d3d.static_vb_gpu, s_d3d.static_vb_gpu_st, D3D12_RESOURCE_STATE_COPY_DEST);
                s_d3d.static_vb_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            if (do_static && s_d3d.static_ib_gpu_st != D3D12_RESOURCE_STATE_COPY_DEST) {
                _PUSH_BAR(pre_b, n_pre, s_d3d.static_ib_gpu, s_d3d.static_ib_gpu_st, D3D12_RESOURCE_STATE_COPY_DEST);
                s_d3d.static_ib_gpu_st = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            if (n_pre) s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, n_pre, pre_b);

            if (do_vp_vb) {
                s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
                    s_d3d.cmd_list, s_d3d.vp_vb_gpu, 0, s_d3d.vp_vb,
                    (u64)rf_parity * s_d3d.vp_vb_max_verts * 256u, rf_vp_vb_off);
                _PUSH_BAR(post_b, n_post, s_d3d.vp_vb_gpu,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                s_d3d.vp_vb_gpu_st = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
            }
            if (do_vp_ib) {
                s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
                    s_d3d.cmd_list, s_d3d.vp_ib_gpu, 0, s_d3d.vp_ib,
                    (u64)rf_parity * VP_MAX_INDICES * 4u, (u64)rf_vp_ib_off * 4u);
                _PUSH_BAR(post_b, n_post, s_d3d.vp_ib_gpu,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER);
                s_d3d.vp_ib_gpu_st = D3D12_RESOURCE_STATE_INDEX_BUFFER;
            }
            if (do_gf_vb) {
                s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
                    s_d3d.cmd_list, s_d3d.gf_raw_vb_gpu, 0, s_d3d.gf_raw_vb,
                    (u64)rf_parity * GF_RAW_MAX_BYTES, rf_gf_raw_off);
                _PUSH_BAR(post_b, n_post, s_d3d.gf_raw_vb_gpu,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                s_d3d.gf_raw_vb_gpu_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }
            if (do_static) {
                const u64 src_vb_base = (u64)rf_parity * s_d3d.vp_vb_max_verts * 256u;
                const u64 src_ib_base = (u64)rf_parity * VP_MAX_INDICES * 4u;
                for (u32 pi = 0; pi < rf_static_promote_n; pi++) {
                    const StaticPromoteCopy* pr = &rf_static_promotes[pi];
                    s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
                        s_d3d.cmd_list, s_d3d.static_vb_gpu, pr->dst_vb_byte,
                        s_d3d.vp_vb, src_vb_base + pr->src_vb_byte, pr->vb_bytes);
                    s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
                        s_d3d.cmd_list, s_d3d.static_ib_gpu, (u64)pr->dst_ib_off * 4u,
                        s_d3d.vp_ib, src_ib_base + (u64)pr->src_ib_off * 4u, (u64)pr->ib_count * 4u);
                }
                _PUSH_BAR(post_b, n_post, s_d3d.static_vb_gpu,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                s_d3d.static_vb_gpu_st = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
                _PUSH_BAR(post_b, n_post, s_d3d.static_ib_gpu,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER);
                s_d3d.static_ib_gpu_st = D3D12_RESOURCE_STATE_INDEX_BUFFER;
            }
            #undef _PUSH_BAR

            if (n_post) s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, n_post, post_b);
        }
    }

    /* Zero-Readback GPU Edge Geometry: decompress + cull + indirect args */
    if (rf_edge_job_count > 0 && s_d3d.edge_gpu_ready && s_d3d.gf_raw_vb_gpu) {
        D3D12_RESOURCE_BARRIER eb[4];
        UINT neb = 0;
        if (s_d3d.gf_raw_vb_gpu_st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            memset(&eb[neb], 0, sizeof(eb[neb]));
            eb[neb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            eb[neb].Transition.pResource = s_d3d.gf_raw_vb_gpu;
            eb[neb].Transition.StateBefore = s_d3d.gf_raw_vb_gpu_st;
            eb[neb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            eb[neb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.gf_raw_vb_gpu_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            neb++;
        }
        if (s_d3d.edge_gpu_ib_st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            memset(&eb[neb], 0, sizeof(eb[neb]));
            eb[neb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            eb[neb].Transition.pResource = s_d3d.edge_gpu_ib;
            eb[neb].Transition.StateBefore = s_d3d.edge_gpu_ib_st;
            eb[neb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            eb[neb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.edge_gpu_ib_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            neb++;
        }
        if (s_d3d.edge_cull_verts_st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            memset(&eb[neb], 0, sizeof(eb[neb]));
            eb[neb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            eb[neb].Transition.pResource = s_d3d.edge_cull_verts;
            eb[neb].Transition.StateBefore = s_d3d.edge_cull_verts_st;
            eb[neb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            eb[neb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.edge_cull_verts_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            neb++;
        }
        if (s_d3d.edge_gpu_args_st != D3D12_RESOURCE_STATE_COPY_DEST) {
            memset(&eb[neb], 0, sizeof(eb[neb]));
            eb[neb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            eb[neb].Transition.pResource = s_d3d.edge_gpu_args;
            eb[neb].Transition.StateBefore = s_d3d.edge_gpu_args_st;
            eb[neb].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            eb[neb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            s_d3d.edge_gpu_args_st = D3D12_RESOURCE_STATE_COPY_DEST;
            neb++;
        }
        if (neb) s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, neb, eb);

        s_d3d.cmd_list->lpVtbl->CopyBufferRegion(
            s_d3d.cmd_list, s_d3d.edge_gpu_args, 0,
            s_d3d.edge_args_up,
            (u64)rf_parity * EDGE_GPU_MAX_JOBS_PER_FRAME * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS),
            (u64)rf_edge_job_count * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS));

        D3D12_RESOURCE_BARRIER ab = {0};
        ab.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ab.Transition.pResource = s_d3d.edge_gpu_args;
        ab.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        ab.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ab.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &ab);
        s_d3d.edge_gpu_args_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

        const D3D12_GPU_VIRTUAL_ADDRESS in_va =
            s_d3d.edge_in_buf->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_in_buf) +
            (u64)rf_parity * EDGE_GPU_IN_MAX_BYTES;
        const D3D12_GPU_VIRTUAL_ADDRESS tiles_base_va =
            s_d3d.edge_tiles_up->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_tiles_up) +
            (u64)rf_parity * EDGE_GPU_TILES_PARITY_BYTES;
        const D3D12_GPU_VIRTUAL_ADDRESS dec_tiles_va      = tiles_base_va;
        const D3D12_GPU_VIRTUAL_ADDRESS cull_tiles_va     = dec_tiles_va + (u64)EDGE_GPU_MAX_DEC_GROUPS * 8ull;

        /* Pass 1: CS_EdgeDecompress (mega-dispatch) */
        if (rf_edge_dec_groups > 0u) {
            s_d3d.cmd_list->lpVtbl->SetComputeRootSignature(s_d3d.cmd_list, s_d3d.cs_edge_dec_rs);
            s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, s_d3d.cs_edge_dec_pso);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(s_d3d.cmd_list, 0, in_va);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(s_d3d.cmd_list, 1, dec_tiles_va);
            s_d3d.cmd_list->lpVtbl->SetComputeRootUnorderedAccessView(
                s_d3d.cmd_list, 2, s_d3d.gf_raw_vb_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.gf_raw_vb_gpu));
            s_d3d.cmd_list->lpVtbl->SetComputeRootUnorderedAccessView(
                s_d3d.cmd_list, 3, s_d3d.edge_cull_verts->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_cull_verts));
            s_d3d.cmd_list->lpVtbl->Dispatch(s_d3d.cmd_list, rf_edge_dec_groups, 1u, 1u);
        }

        /* Barrier: cull_verts UAV -> NON_PIXEL_SHADER_RESOURCE */
        D3D12_RESOURCE_BARRIER cvb[2];
        memset(cvb, 0, sizeof(cvb));
        cvb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cvb[0].UAV.pResource = s_d3d.edge_cull_verts;
        cvb[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        cvb[1].Transition.pResource = s_d3d.edge_cull_verts;
        cvb[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        cvb[1].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cvb[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 2, cvb);
        s_d3d.edge_cull_verts_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        /* Pass 2: CS_EdgeCull (mega-dispatch) */
        if (rf_edge_cull_groups > 0u) {
            s_d3d.cmd_list->lpVtbl->SetComputeRootSignature(s_d3d.cmd_list, s_d3d.cs_edge_cull_rs);
            s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, s_d3d.cs_edge_cull_pso);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(s_d3d.cmd_list, 0, in_va);
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(
                s_d3d.cmd_list, 1, s_d3d.edge_cull_verts->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_cull_verts));
            s_d3d.cmd_list->lpVtbl->SetComputeRootShaderResourceView(s_d3d.cmd_list, 2, cull_tiles_va);
            s_d3d.cmd_list->lpVtbl->SetComputeRootUnorderedAccessView(
                s_d3d.cmd_list, 3, s_d3d.edge_gpu_ib->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_gpu_ib));
            s_d3d.cmd_list->lpVtbl->SetComputeRootUnorderedAccessView(
                s_d3d.cmd_list, 4, s_d3d.edge_gpu_args->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_gpu_args));
            s_d3d.cmd_list->lpVtbl->Dispatch(s_d3d.cmd_list, rf_edge_cull_groups, 1u, 1u);
        }

        /* Final batched barrier -> graphics readable states */
        D3D12_RESOURCE_BARRIER fb[6];
        memset(fb, 0, sizeof(fb));
        fb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; fb[0].UAV.pResource = s_d3d.gf_raw_vb_gpu;
        fb[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; fb[1].UAV.pResource = s_d3d.edge_gpu_ib;
        fb[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; fb[2].UAV.pResource = s_d3d.edge_gpu_args;
        fb[3].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        fb[3].Transition.pResource = s_d3d.gf_raw_vb_gpu;
        fb[3].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        fb[3].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        fb[3].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        fb[4].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        fb[4].Transition.pResource = s_d3d.edge_gpu_ib;
        fb[4].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        fb[4].Transition.StateAfter = D3D12_RESOURCE_STATE_INDEX_BUFFER;
        fb[4].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        fb[5].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        fb[5].Transition.pResource = s_d3d.edge_gpu_args;
        fb[5].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        fb[5].Transition.StateAfter = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        fb[5].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 6, fb);
        s_d3d.gf_raw_vb_gpu_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        s_d3d.edge_gpu_ib_st   = D3D12_RESOURCE_STATE_INDEX_BUFFER;
        s_d3d.edge_gpu_args_st = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        s_perf_cs_edge_jobs += rf_edge_job_count;
    }

    /* Transition render target to RENDER_TARGET state */
    D3D12_RESOURCE_BARRIER barrier = {0};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = s_d3d.render_targets[fi];
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &barrier);

    /* Get RTV handle for current frame */
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handle;
    s_d3d.rtv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.rtv_heap, &rtv_handle);
    rtv_handle.ptr += fi * s_d3d.rtv_descriptor_size;

    /* Get DSV handle (single depth buffer shared across frames) */
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_handle;
    s_d3d.dsv_heap->lpVtbl->GetCPUDescriptorHandleForHeapStart(s_d3d.dsv_heap, &dsv_handle);

    if (perf_on()) s_perf_pre += perf_now() - _pre0;
    /* Set render target + depth */
    s_d3d.cmd_list->lpVtbl->OMSetRenderTargets(s_d3d.cmd_list, 1, &rtv_handle, FALSE, &dsv_handle);

    /* Clear color and depth once per present_epoch: if a mid-frame flush
     * already targeted the backbuffer, preserve its pixels on the final batch. */
    {
        int need_bb_clear = 0;
        if (s_bb_cleared_epoch != s_d3d.present_epoch) {
            if (s_present_this_frame) {
                need_bb_clear = 1;
            } else {
                for (u32 _d = 0; _d < rf_draw_count && _d < MAX_DRAWS; _d++) {
                    if (!rf_draws[_d].is_clear && rf_draws[_d].rt_off == 0) {
                        need_bb_clear = 1;
                        break;
                    }
                }
            }
        }
        if (need_bb_clear) {
            s_d3d.cmd_list->lpVtbl->ClearRenderTargetView(
                s_d3d.cmd_list, rtv_handle, rf_clear_color, 0, NULL);
            s_d3d.cmd_list->lpVtbl->ClearDepthStencilView(
                s_d3d.cmd_list, dsv_handle,
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                1.0f, 0, 0, NULL);
            s_bb_cleared_epoch = s_d3d.present_epoch;
        }
    }

    /* Set viewport and scissor */
    D3D12_VIEWPORT viewport = {0, 0, (float)s_d3d.width, (float)s_d3d.height, 0.0f, 1.0f};
    D3D12_RECT scissor = {0, 0, (LONG)s_d3d.width, (LONG)s_d3d.height};
    s_d3d.cmd_list->lpVtbl->RSSetViewports(s_d3d.cmd_list, 1, &viewport);
    s_d3d.cmd_list->lpVtbl->RSSetScissorRects(s_d3d.cmd_list, 1, &scissor);

    /* Bind pipeline state and push MVP if anything to draw */
    if (s_d3d.pipeline_ready && s_d3d.vertex_buffer && rf_draw_count > 0) {
        s_d3d.cmd_list->lpVtbl->SetGraphicsRootSignature(s_d3d.cmd_list, s_d3d.root_signature);
        s_d3d.cmd_list->lpVtbl->IASetVertexBuffers(s_d3d.cmd_list, 0, 1, &s_d3d.vb_view);

        /* Make the atlas SRV heap current and bind its table (t0) for textured
         * draws. Safe to set even if no draw is textured. */
        if (s_d3d.tex_ready && s_d3d.srv_heap) {
            ID3D12DescriptorHeap* heaps[] = { s_d3d.srv_heap };
            s_d3d.cmd_list->lpVtbl->SetDescriptorHeaps(s_d3d.cmd_list, 1, heaps);
            D3D12_GPU_DESCRIPTOR_HANDLE gh;
            s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh);
            s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 1, gh);
        }

        /* Push the MVP matrix from RSX vertex constants slots 0..3.
         * If the game hasn't written any constants (e.g. placeholder data
         * already in clip space), fall back to identity. */
        float mvp[16];
        int have_mvp = job->has_legacy_mvp;
        if (have_mvp) memcpy(mvp, job->legacy_mvp, sizeof(mvp));
        if (!have_mvp) {
            memset(mvp, 0, sizeof(mvp));
            mvp[0] = mvp[5] = mvp[10] = mvp[15] = 1.0f; /* identity */
        }
        s_d3d.cmd_list->lpVtbl->SetGraphicsRoot32BitConstants(
            s_d3d.cmd_list, 0 /*root param 0*/, 16, mvp, 0);

        /* D3D12_IQ=1: dump exactly what the GPU is about to see -- the MVP root
         * constants and the first uploaded host vertices. The legacy path draws
         * with no validation errors yet produces zero pixels, so the geometry
         * must be degenerate/off-screen post-VS. */
        { static int _vd = -1;
          if (_vd < 0) { const char* e = getenv("D3D12_IQ"); _vd = e ? 1 : 0; }
          static int _n = 0;
          if (_vd && _n < 3) {
            _n++;
            fprintf(stderr, "[D3D12-DBG] have_mvp=%d draw_count=%u vb_offset=%u\n",
                    have_mvp, rf_draw_count, rf_vb_off);
            fprintf(stderr, "[D3D12-DBG] mvp rows: [%.2f %.2f %.2f %.2f][%.2f %.2f %.2f %.2f]"
                            "[%.2f %.2f %.2f %.2f][%.2f %.2f %.2f %.2f]\n",
                    mvp[0],mvp[1],mvp[2],mvp[3], mvp[4],mvp[5],mvp[6],mvp[7],
                    mvp[8],mvp[9],mvp[10],mvp[11], mvp[12],mvp[13],mvp[14],mvp[15]);
            if (s_d3d.vb_mapped) {
                /* host vertex = 9 floats (pos3 + col4 + uv2), VERTEX_STRIDE=36 */
                const float* bv = (const float*)s_d3d.vb_mapped;
                for (int k = 0; k < 3; k++) {
                    const float* v = bv + k * 9;
                    fprintf(stderr, "[D3D12-DBG]  hostvert[%d] pos=(%.3f,%.3f,%.3f) col=(%.2f,%.2f,%.2f,%.2f)\n",
                            k, v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
                }
            }
            for (u32 d = 0; d < rf_draw_count && d < 3; d++) {
                const D3D12DrawRecord* dr = &rf_draws[d];
                fprintf(stderr, "[D3D12-DBG]  draw[%u] is_vp=%d is_clear=%d topo=%u cnt=%u vbofs=%u startv=%u rt=%u\n",
                        d, dr->is_vp, dr->is_clear, dr->topology, dr->vertex_count,
                        dr->vb_byte_offset, dr->vb_byte_offset / VERTEX_STRIDE, dr->rt_off);
            }
            fflush(stderr);
          } }

        /* Replay each recorded draw with its own primitive topology and
         * the matching PSO class (triangle / line / point). The PSO class
         * must match the topology or D3D12 rejects the draw. */
        u32 last_topo = 0xFFFFFFFFu;
        ID3D12PipelineState* last_pso = NULL;
        u32 ldraws = rf_draw_count;
        if (ldraws > MAX_DRAWS) ldraws = MAX_DRAWS;
        for (u32 d = 0; d < ldraws; d++) {
            const D3D12DrawRecord* dr = &rf_draws[d];
            if (dr->is_vp) continue; /* drawn by the VP pass below */

            /* Select PSO: textured triangles (dbgfont) use the atlas PSO;
             * otherwise pick by topology class. */
            ID3D12PipelineState* target_pso = s_d3d.pipeline_state; /* default triangle */
            if (dr->textured && s_d3d.tex_ready && s_d3d.pipeline_state_tex) {
                target_pso = s_d3d.pipeline_state_tex;
            } else if (dr->topology == RSX_TOPOLOGY_POINTS) {
                target_pso = s_d3d.pipeline_state_points
                             ? s_d3d.pipeline_state_points : s_d3d.pipeline_state;
            } else if (dr->topology == RSX_TOPOLOGY_LINES ||
                       dr->topology == RSX_TOPOLOGY_LINE_STRIP) {
                target_pso = s_d3d.pipeline_state_lines
                             ? s_d3d.pipeline_state_lines : s_d3d.pipeline_state;
            }
            if (target_pso != last_pso) {
                s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, target_pso);
                last_pso = target_pso;
            }
            if (dr->topology != last_topo) {
                s_d3d.cmd_list->lpVtbl->IASetPrimitiveTopology(s_d3d.cmd_list, topo_to_d3d(dr->topology));
                last_topo = dr->topology;
            }
            u32 start_vert = dr->vb_byte_offset / VERTEX_STRIDE;
            s_d3d.cmd_list->lpVtbl->DrawInstanced(
                s_d3d.cmd_list, dr->vertex_count, 1, start_vert, 0);
        }
    }

    /* VP pass: real decompiled vertex program + atlas alpha-test PS. Feeds raw
     * float4 attrib0 from vp_vb and the vp_c[] constant bank. */
    if (s_d3d.vp_ready && rf_draw_count > 0) {
        int any = 0;
        for (u32 d = 0; d < rf_draw_count && d < MAX_DRAWS; d++)
            if (rf_draws[d].is_vp) { any = 1; break; }
        /* Textured geometry (dbgfont atlas) uses the sampling PS; untextured 3D
         * (vkcube) uses the colour-only PS. Fall back to whichever exists. */
        ID3D12PipelineState* vpso =
            (s_d3d.tex_ready && s_d3d.pipeline_state_vp) ? s_d3d.pipeline_state_vp
                                                         : s_d3d.pipeline_state_vp_color;
        if (!vpso) vpso = s_d3d.pipeline_state_vp;
        { static int cap = -1, n = 0;
          if (cap < 0) { const char* e = getenv("VP_SUBMIT"); cap = e ? atoi(e) : 0; }
          if (cap && n < cap) { n++;
            u32 nvp = 0, nclr = 0;
            for (u32 d2 = 0; d2 < rf_draw_count && d2 < MAX_DRAWS; d2++) {
                if (rf_draws[d2].is_vp)    nvp++;
                if (rf_draws[d2].is_clear) nclr++;
            }
            fprintf(stderr, "[VPPASS] records=%u is_vp=%u clears=%u any=%d vpso=%p rootsig=%p\n",
                    rf_draw_count, nvp, nclr, any,
                    (void*)vpso, (void*)s_d3d.vp_root_sig); } }
        if (any && vpso) {
            s_d3d.cmd_list->lpVtbl->SetGraphicsRootSignature(s_d3d.cmd_list, s_d3d.vp_root_sig);
            s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, vpso);
            s_d3d.cmd_list->lpVtbl->IASetPrimitiveTopology(s_d3d.cmd_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 0,
                s_d3d.vp_cb->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_cb));
            ID3D12DescriptorHeap* heaps[] = { s_d3d.srv_heap, s_d3d.samp_heap };
            s_d3d.cmd_list->lpVtbl->SetDescriptorHeaps(s_d3d.cmd_list, s_d3d.samp_heap ? 2 : 1, heaps);
            D3D12_GPU_DESCRIPTOR_HANDLE gh;
            s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh);
            s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 1, gh);
            int samp_bound[16];
            for (int _s = 0; _s < 16; _s++) samp_bound[_s] = -1;
            D3D12_VERTEX_BUFFER_VIEW vbv;
            if (s_d3d.vp_vb_gpu) {
                vbv.BufferLocation = s_d3d.vp_vb_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_vb_gpu);
            } else {
                vbv.BufferLocation = s_d3d.vp_vb->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_vb)
                                   + (u64)rf_parity * s_d3d.vp_vb_max_verts * 256u;
            }
            vbv.SizeInBytes    = s_d3d.vp_vb_max_verts * 256u;
            vbv.StrideInBytes  = 256;   /* 16 float4 attrib slots */
            s_d3d.cmd_list->lpVtbl->IASetVertexBuffers(s_d3d.cmd_list, 0, 1, &vbv);
            D3D12_GPU_DESCRIPTOR_HANDLE gh_base;
            s_d3d.srv_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.srv_heap, &gh_base);
            D3D12_GPU_DESCRIPTOR_HANDLE samp_base = {0};
            if (s_d3d.samp_heap)
                s_d3d.samp_heap->lpVtbl->GetGPUDescriptorHandleForHeapStart(s_d3d.samp_heap, &samp_base);
            const D3D12_GPU_VIRTUAL_ADDRESS vp_cb_base =
                s_d3d.vp_cb->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_cb)
                + (u64)rf_parity * MAX_DRAWS * VP_CB_STRIDE;
            const D3D12_GPU_VIRTUAL_ADDRESS vp_fpcb_base = s_d3d.vp_fpcb
                ? (s_d3d.vp_fpcb->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_fpcb)
                   + (u64)rf_parity * MAX_DRAWS * VP_FPCB_STRIDE)
                : 0;
            if (vp_fpcb_base)
                s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 2, vp_fpcb_base);
            const D3D12_GPU_VIRTUAL_ADDRESS gf_raw_va = s_d3d.gf_raw_vb_gpu
                ? s_d3d.gf_raw_vb_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.gf_raw_vb_gpu)
                : (s_d3d.gf_raw_vb
                   ? (s_d3d.gf_raw_vb->lpVtbl->GetGPUVirtualAddress(s_d3d.gf_raw_vb)
                      + (u64)rf_parity * GF_RAW_MAX_BYTES)
                   : 0);
            const D3D12_GPU_VIRTUAL_ADDRESS gf_desc_base = s_d3d.gf_desc_cb
                ? (s_d3d.gf_desc_cb->lpVtbl->GetGPUVirtualAddress(s_d3d.gf_desc_cb)
                   + (u64)rf_parity * MAX_DRAWS * GF_DESC_STRIDE)
                : 0;
            if (gf_raw_va)
                s_d3d.cmd_list->lpVtbl->SetGraphicsRootShaderResourceView(s_d3d.cmd_list, 19, gf_raw_va);
            if (gf_desc_base)
                s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 20, gf_desc_base);
            /* Bind all 16 default samplers once so no root descriptor table
             * (params 3..18) is ever left unbound for shaders or fallback PSO. */
            if (s_d3d.samp_heap) {
                for (int _s = 0; _s < 16; _s++) {
                    const int def_si = (_s == 0) ? 0 : 1;
                    samp_bound[_s] = def_si;
                    D3D12_GPU_DESCRIPTOR_HANDLE sh = samp_base;
                    sh.ptr += (u64)def_si * s_d3d.samp_inc;
                    s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 3 + _s, sh);
                }
            }
            ID3D12PipelineState* cur_pso = vpso;
            u32 cur_sref = 0xFFFFFFFFu;
            int cur_bf_valid = 0;
            float cur_bf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            u32 cur_cb_slot = 0xFFFFFFFFu, cur_fpcb_slot = 0xFFFFFFFFu;
            u32 cur_gf_desc_slot = 0xFFFFFFFFu;
            u32 cur_srv_slot = 0xFFFFFFFFu;
            int cur_vp_valid = 0;
            int cur_sc_valid = 0;
            LONG dsc_l = 0, dsc_t = 0, dsc_r = 0, dsc_b = 0;
            int cur_rt = -1;                       /* target A: -1 = backbuffer */
            int cur_vb_static = 0;                 /* 0 = dynamic vp_vb, 1 = static_vb_gpu */
            int cur_ib_mode = -1;                  /* -1 = unbound, 0 = dynamic R32, 1 = static R32, 2 = dynamic R16 */
            float vp_last_w = 0, vp_last_h = 0;    /* for DRAWARGS */
            float dvp_x = 0, dvp_y = 0, dvp_w = 0, dvp_h = 0;  /* per-draw, for DRAWARGS */
            int cur_m[3] = {-1, -1, -1};           /* MRT B/C/D: -1 = unbound   */
            int cur_z = -1, cur_nc = 0, force_rebind = 0;   /* OffDS bound (-1 = shared buffer) */
            D3D12_CPU_DESCRIPTOR_HANDLE cur_dsv = dsv_handle;
            double _rec0 = perf_on() ? perf_now() : 0.0;
            int seen_small_vp = 0, captured = 0;
            for (u32 d = 0; d < rf_draw_count && d < MAX_DRAWS; d++) {
                const D3D12DrawRecord* dr = &rf_draws[d];
                if (!dr->is_vp) continue;
                for (int _u = 0; _u < 16; _u++) {
                    const int ds = dr->tex_ds[_u];
                    if (ds < 0 || dr->tex_rt[_u] < 0 || ds == cur_z ||
                        s_d3d.off_ds[ds].conv_gen == s_d3d.off_ds[ds].gen)
                        continue;
                    ds_convert(ds, dr->tex_rt[_u]);
                    s_d3d.cmd_list->lpVtbl->SetGraphicsRootSignature(s_d3d.cmd_list, s_d3d.vp_root_sig);
                    { ID3D12DescriptorHeap* hp2[] = { s_d3d.srv_heap, s_d3d.samp_heap };
                      s_d3d.cmd_list->lpVtbl->SetDescriptorHeaps(s_d3d.cmd_list, s_d3d.samp_heap ? 2 : 1, hp2); }
                    s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 1, gh_base);
                    if (vp_fpcb_base)
                        s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 2, vp_fpcb_base);
                    if (gf_raw_va)
                        s_d3d.cmd_list->lpVtbl->SetGraphicsRootShaderResourceView(s_d3d.cmd_list, 19, gf_raw_va);
                    if (gf_desc_base)
                        s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 20, gf_desc_base);
                    if (s_d3d.samp_heap) {
                        for (int _s = 0; _s < 16; _s++) {
                            const int def_si = (_s == 0) ? 0 : 1;
                            samp_bound[_s] = def_si;
                            D3D12_GPU_DESCRIPTOR_HANDLE sh = samp_base;
                            sh.ptr += (u64)def_si * s_d3d.samp_inc;
                            s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 3 + _s, sh);
                        }
                    }
                    cur_pso = NULL; cur_sref = 0xFFFFFFFFu;
                    cur_bf_valid = 0;
                    cur_cb_slot = 0xFFFFFFFFu; cur_fpcb_slot = 0xFFFFFFFFu;
                    cur_gf_desc_slot = 0xFFFFFFFFu;
                    cur_srv_slot = 0xFFFFFFFFu;
                    cur_vp_valid = 0;
                    cur_sc_valid = 0;
                    force_rebind = 1;
                }
                /* The reduced-viewport passes (this title's reflection, drawn
                 * into a region of the same target) finish here -- snapshot
                 * before the full-screen scene overwrites them. */
                if (!dr->is_clear) {
                    if (dr->vp_w && dr->vp_w < s_d3d.guest_width) {
                        seen_small_vp = 1;
                        subvp_note(dr->vp_x, dr->vp_y, dr->vp_w, dr->vp_h);
                    }
                    else if (seen_small_vp && !captured &&
                             dr->vp_w == s_d3d.guest_width && dr->rt_off == 0) {
                        captured = 1;
                        screen_copy_capture(fi);
                        subvp_capture(fi);
                        s_d3d.cmd_list->lpVtbl->OMSetRenderTargets(
                            s_d3d.cmd_list, 1, &rtv_handle, FALSE, &dsv_handle);
                        ft_passes++;
                    }
                }
                /* Render-to-texture: retarget when this op's surfaces differ.
                 * A pass with a depth surface binds its OffDS; one without
                 * shares a single depth buffer, cleared per switch. */
                int want  = (dr->rt_off && !dr->no_color) ? off_rt_find_loc(dr->rt_off, dr->rt_loc) : -1;
                /* Remember where geometry actually went: off_rt_find_loc() matches
                 * on (offset, location) and slots share offsets at different sizes,
                 * so the composite cannot just look the source up by address. */
                if (want >= 0) { s_last_drawn_slot = want; s_last_drawn_off = dr->rt_off; }
                int wantm[3];
                for (int _m = 0; _m < 3; _m++)
                    wantm[_m] = (dr->rt_mrt[_m] && !dr->no_color) ? off_rt_find_loc(dr->rt_mrt[_m], dr->rt_mrt_loc[_m]) : -1;
                /* The draw's own depth surface, or the shared buffer for a pass
                 * without one (and for display targets, as before). If this draw
                 * directly samples its own depth surface as an SRV with depth
                 * test/write off (e.g. SSAO/DoF), unbind the DSV to avoid a
                 * D3D12 DSV+SRV state hazard. */
                int wantz = (dr->zeta_off && (want >= 0 || dr->no_color))
                                ? off_ds_find_loc(dr->zeta_off, dr->zeta_loc) : -1;
                if (wantz >= 0 && !(dr->zs_key & 3u)) {
                    for (int _u = 0; _u < 16; _u++)
                        if (dr->tex_ds[_u] == wantz && dr->tex_rt[_u] < 0) { wantz = -1; break; }
                }
                if (want != cur_rt || wantm[0] != cur_m[0] ||
                    wantm[1] != cur_m[1] || wantm[2] != cur_m[2] ||
                    wantz != cur_z || dr->no_color != cur_nc || force_rebind) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rh[4];
                    UINT nrt = 1;
                    rh[0] = rtv_handle;
                    D3D12_VIEWPORT vp = {0, 0, (float)s_d3d.width, (float)s_d3d.height, 0.0f, 1.0f};
                    if (want >= 0) {
                        off_rt_transition(want, D3D12_RESOURCE_STATE_RENDER_TARGET);
                        rh[0] = off_rt_rtv(want);
                        vp.Width  = (float)s_d3d.off_rt[want].rw;
                        vp.Height = (float)s_d3d.off_rt[want].rh;
                    }
                    for (int _m = 0; _m < 3 && wantm[_m] >= 0; _m++) {
                        off_rt_transition(wantm[_m], D3D12_RESOURCE_STATE_RENDER_TARGET);
                        rh[nrt++] = off_rt_rtv(wantm[_m]);
                    }
                    cur_dsv = dsv_handle;
                    if (wantz >= 0) {
                        off_ds_transition(wantz, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                        cur_dsv = off_ds_dsv(wantz);
                        if (dr->no_color) {
                            vp.Width  = (float)s_d3d.off_ds[wantz].rw;
                            vp.Height = (float)s_d3d.off_ds[wantz].rh;
                        }
                    }
                    D3D12_RECT sc = {0, 0, (LONG)vp.Width, (LONG)vp.Height};
                    vp_last_w = vp.Width; vp_last_h = vp.Height;
                    s_d3d.cmd_list->lpVtbl->OMSetRenderTargets(s_d3d.cmd_list, dr->no_color ? 0 : nrt,
                                                               dr->no_color ? NULL : rh, FALSE, &cur_dsv);
                    ft_passes++;
                    s_d3d.cmd_list->lpVtbl->RSSetViewports(s_d3d.cmd_list, 1, &vp);
                    s_d3d.cmd_list->lpVtbl->RSSetScissorRects(s_d3d.cmd_list, 1, &sc);
                    dvp_x = vp.TopLeftX; dvp_y = vp.TopLeftY;
                    dvp_w = vp.Width;    dvp_h = vp.Height;
                    cur_vp_valid = 1;
                    dsc_l = sc.left; dsc_t = sc.top; dsc_r = sc.right; dsc_b = sc.bottom;
                    cur_sc_valid = 1;
                    if (wantz >= 0) {
                        /* A depth surface keeps its contents across passes; the
                         * guest clears it when it wants it cleared. */
                        if (!s_d3d.off_ds[wantz].cleared) {
                            s_d3d.cmd_list->lpVtbl->ClearDepthStencilView(s_d3d.cmd_list, cur_dsv,
                                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, NULL);
                            s_d3d.off_ds[wantz].cleared = 1;
                            s_d3d.off_ds[wantz].gen++;
                        }
                    } else if (!force_rebind) {
                        s_d3d.cmd_list->lpVtbl->ClearDepthStencilView(s_d3d.cmd_list, dsv_handle,
                            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, NULL);
                    }
                    cur_z = wantz; cur_nc = dr->no_color; force_rebind = 0;
                    /* RT_CLEARDBG=2: magenta-clear the surface the DRAWS bind,
                     * at the moment they bind it. The guest's own clears may go
                     * to a different surface entirely (they do here: clears to
                     * 0xAB0000, draws to 0x1BE0000), so clearing on the clear
                     * path tests the wrong target. Anything not magenta
                     * afterwards was rasterised. */
                    { static int cd2 = -1;
                      if (cd2 < 0) { const char* e = getenv("RT_CLEARDBG"); cd2 = e ? atoi(e) : 0; }
                      if (cd2 >= 2 && want >= 0) {
                          const float mag[4] = {1.0f, 0.0f, 1.0f, 1.0f};
                          s_d3d.cmd_list->lpVtbl->ClearRenderTargetView(
                              s_d3d.cmd_list, off_rt_rtv(want), mag, 0, NULL);
                      } }
                    /* VP_TESTTRI=1: our own triangle, through the game's exact
                     * pipeline -- same vpso, same root signature, same vertex
                     * buffer, same RTV just bound. Written at vertex 1000 so it
                     * cannot collide with the guest's data. Pair with
                     * VP_BYPASS=1 so the shader is a trivial passthrough.
                     *
                     * If this renders, the GPU does read vp_vb and the fault is
                     * in the guest draws' own state. If it does not, nothing
                     * this backend draws reaches a render target at all. */
                    { static int tt = -1;
                      if (tt < 0) { const char* e = getenv("VP_TESTTRI"); tt = e ? atoi(e) : 0; }
                      if (tt && want >= 0 && s_d3d.vp_vb_mapped) {
                          float* vtx = (float*)((char*)s_d3d.vp_vb_mapped
                              + (u64)rf_parity * s_d3d.vp_vb_max_verts * 256u
                              + (u64)1000 * 256u);
                          static const float tri[3][4] = {
                              {-2.0f, -2.0f, 0.0f, 1.0f},
                              { 2.0f, -2.0f, 0.0f, 1.0f},
                              { 0.0f,  2.0f, 0.0f, 1.0f} };
                          for (int _v = 0; _v < 3; _v++) {
                              float* dstv = vtx + (size_t)_v * (256u / 4u);
                              dstv[0] = tri[_v][0]; dstv[1] = tri[_v][1];
                              dstv[2] = tri[_v][2]; dstv[3] = tri[_v][3];
                          }
                          s_d3d.cmd_list->lpVtbl->DrawInstanced(s_d3d.cmd_list, 3, 1, 1000, 0);
                          { static int _n = 0;
                            if (PS3_LOG_FIRST(_n, 3)) fprintf(stderr, "[TESTTRI] issued on rt=%d off=0x%08X%c",
                                                  want, s_d3d.off_rt[want].off, 10); }
                      } }
                    cur_rt = want;
                    for (int _m = 0; _m < 3; _m++) cur_m[_m] = wantm[_m];
                }
                if (dr->is_clear) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rh =
                        (cur_rt >= 0) ? off_rt_rtv(cur_rt) : rtv_handle;
                    /* RT_CLEARDBG=1: clear offscreen targets to magenta rather
                     * than the guest colour. "0.000% nonzero" cannot tell an
                     * untouched surface from one written black, and that
                     * ambiguity invalidates every read of an offscreen target.
                     * If the surface comes back magenta the clears land and the
                     * draws are writing black; if it stays black, nothing
                     * reaches it at all. */
                    /* Depth/stencil part: one depth buffer serves every
                     * target, and it is reset whenever the pass switches
                     * targets; a clear inside a pass has to land here. */
                    if (dr->clear_mask & 0x3u) {
                        D3D12_CLEAR_FLAGS zf = (D3D12_CLEAR_FLAGS)
                            (((dr->clear_mask & 0x1u) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                             ((dr->clear_mask & 0x2u) ? D3D12_CLEAR_FLAG_STENCIL : 0));
                        s_d3d.cmd_list->lpVtbl->ClearDepthStencilView(s_d3d.cmd_list, cur_dsv,
                            zf, dr->clear_z, dr->clear_s, 0, NULL);
                        if (cur_z >= 0) { s_d3d.off_ds[cur_z].cleared = 1; s_d3d.off_ds[cur_z].gen++; }
                    }
                    if (!(dr->clear_mask & 0xF0u) || dr->no_color)
                        continue;
                    { static int cd = -1;
                      if (cd < 0) { const char* e = getenv("RT_CLEARDBG"); cd = e ? atoi(e) : 0; }
                      if (cd && cur_rt >= 0) {
                          const float mag[4] = {1.0f, 0.0f, 1.0f, 1.0f};
                          s_d3d.cmd_list->lpVtbl->ClearRenderTargetView(s_d3d.cmd_list, rh, mag, 0, NULL);
                      } else
                          s_d3d.cmd_list->lpVtbl->ClearRenderTargetView(s_d3d.cmd_list, rh, dr->cc, 0, NULL); }
                    if (cur_rt >= 0) s_d3d.off_rt[cur_rt].write_gen = off_rt_next_gen();
                    for (int _m = 0; _m < 3; _m++)
                        if (cur_m[_m] >= 0) {
                            D3D12_CPU_DESCRIPTOR_HANDLE rhm = off_rt_rtv(cur_m[_m]);
                            s_d3d.cmd_list->lpVtbl->ClearRenderTargetView(s_d3d.cmd_list, rhm, dr->cc, 0, NULL);
                            s_d3d.off_rt[cur_m[_m]].write_gen = off_rt_next_gen();
                        }
                    continue;
                }
                /* Per-draw pipeline: reuse PSO resolved in prepass; skip
                 * redundant SetPipelineState / OMSetStencilRef / viewport calls. */
                ID3D12PipelineState* dpso = dr->pso;
                if (dpso == PSO_ASYNC_PENDING) continue;
                if (dpso) s_d3d12_stats.vp_guest_fp++;
                else s_d3d12_stats.vp_fallback_ps++;
                ID3D12PipelineState* want_pso = dpso ? dpso : vpso;
                if (want_pso != cur_pso) {
                    s_d3d.cmd_list->lpVtbl->SetPipelineState(s_d3d.cmd_list, want_pso);
                    cur_pso = want_pso;
                }
                const u32 want_sref = dr->stencil_ref & 0xFFu;
                if (want_sref != cur_sref) {
                    s_d3d.cmd_list->lpVtbl->OMSetStencilRef(s_d3d.cmd_list, want_sref);
                    cur_sref = want_sref;
                }
                if (dr->blend && (!cur_bf_valid || memcmp(cur_bf, dr->blend_factor, sizeof cur_bf) != 0)) {
                    s_d3d.cmd_list->lpVtbl->OMSetBlendFactor(s_d3d.cmd_list, dr->blend_factor);
                    memcpy(cur_bf, dr->blend_factor, sizeof cur_bf);
                    cur_bf_valid = 1;
                }
                if (cur_z >= 0 && (dr->zs_key & (2u | (1u << 5)))) s_d3d.off_ds[cur_z].gen++;
                /* Per-draw viewport and scissor: viewport uses the guest rect
                 * when sane else the full target; scissor intersects that rect
                 * with NV4097_SET_SCISSOR_HORIZONTAL/VERTICAL. */
                {
                    float tw = (cur_rt >= 0) ? (float)s_d3d.off_rt[cur_rt].rw : (float)s_d3d.width;
                    float th = (cur_rt >= 0) ? (float)s_d3d.off_rt[cur_rt].rh : (float)s_d3d.height;
                    float gw = (cur_rt >= 0) ? (float)s_d3d.off_rt[cur_rt].w  : (float)s_d3d.guest_width;
                    float gh = (cur_rt >= 0) ? (float)s_d3d.off_rt[cur_rt].h  : (float)s_d3d.guest_height;
                    if (cur_nc && cur_z >= 0) {
                        tw = (float)s_d3d.off_ds[cur_z].rw;
                        th = (float)s_d3d.off_ds[cur_z].rh;
                        gw = (float)s_d3d.off_ds[cur_z].w;
                        gh = (float)s_d3d.off_ds[cur_z].h;
                    }
                    float sx = (gw > 0.0f) ? (tw / gw) : 1.0f;
                    float sy = (gh > 0.0f) ? (th / gh) : 1.0f;
                    D3D12_VIEWPORT dvp = {0, 0, tw, th, 0.0f, 1.0f};
                    if (dr->vp_w >= 1 && dr->vp_h >= 1 &&
                        (float)dr->vp_x < gw && (float)dr->vp_y < gh &&
                        dr->vp_w <= 4096 && dr->vp_h <= 4096) {
                        dvp.TopLeftX = (float)dr->vp_x * sx;
                        dvp.TopLeftY = (float)dr->vp_y * sy;
                        dvp.Width    = (float)dr->vp_w * sx;
                        dvp.Height   = (float)dr->vp_h * sy;
                    }
                    if (!cur_vp_valid || dvp.TopLeftX != dvp_x || dvp.TopLeftY != dvp_y ||
                        dvp.Width != dvp_w || dvp.Height != dvp_h) {
                        dvp_x = dvp.TopLeftX; dvp_y = dvp.TopLeftY;
                        dvp_w = dvp.Width;    dvp_h = dvp.Height;
                        cur_vp_valid = 1;
                        s_d3d.cmd_list->lpVtbl->RSSetViewports(s_d3d.cmd_list, 1, &dvp);
                    }
                    LONG sl = (LONG)dvp.TopLeftX;
                    LONG st = (LONG)dvp.TopLeftY;
                    LONG sr = (LONG)(dvp.TopLeftX + dvp.Width);
                    LONG sb = (LONG)(dvp.TopLeftY + dvp.Height);
                    if (sl < 0) sl = 0;
                    if (st < 0) st = 0;
                    if (sr < 0) sr = 0;
                    if (sb < 0) sb = 0;
                    if (sr > (LONG)tw) sr = (LONG)tw;
                    if (sb > (LONG)th) sb = (LONG)th;
                    {
                        LONG gsx = (LONG)floorf((float)dr->sc_x * sx);
                        LONG gsy = (LONG)floorf((float)dr->sc_y * sy);
                        LONG gsr = (LONG)ceilf((float)((u64)dr->sc_x + (u64)dr->sc_w) * sx);
                        LONG gsb = (LONG)ceilf((float)((u64)dr->sc_y + (u64)dr->sc_h) * sy);
                        if (gsx > sl) sl = (gsx > sr) ? sr : gsx;
                        if (gsy > st) st = (gsy > sb) ? sb : gsy;
                        if (gsr < sr) sr = gsr;
                        if (gsb < sb) sb = gsb;
                    }
                    if (sl >= sr || st >= sb) sl = st = sr = sb = 0;
                    if (!cur_sc_valid || sl != dsc_l || st != dsc_t || sr != dsc_r || sb != dsc_b) {
                        D3D12_RECT dsc = {sl, st, sr, sb};
                        dsc_l = sl; dsc_t = st; dsc_r = sr; dsc_b = sb;
                        cur_sc_valid = 1;
                        s_d3d.cmd_list->lpVtbl->RSSetScissorRects(s_d3d.cmd_list, 1, &dsc);
                    }
                }
                /* Per-draw textures: bind this draw's t0-t15 SRV window.
                 * Only visit units actually sampled by this draw's FP. */
                const u32 smask = dr->fp_sampled_mask;
                for (int _u = 0; _u < 16; _u++) {
                    if (!(smask & (1u << _u))) continue;
                    int rt = dr->tex_rt[_u];
                    if (rt >= 0 && rt != cur_rt &&
                        rt != cur_m[0] && rt != cur_m[1] && rt != cur_m[2])
                        off_rt_transition(rt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    int ds = dr->tex_ds[_u];
                    if (ds >= 0 && rt < 0 && ds != cur_z)
                        off_ds_transition(ds, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    int ci = dr->tex_cube[_u];
                    if (ci >= 0) {
                        OffCube* oc = &s_d3d.off_cube[ci];
                        int faces[6];
                        int f0 = off_rt_find_loc(dr->tex[_u].raw, dr->tex[_u].loc);
                        int dirty = 0;
                        for (int _f = 0; _f < 6; _f++) {
                            int frt = dr->tex_cube_stride[_u]
                                ? off_rt_find_loc(dr->tex[_u].raw + (u32)_f * dr->tex_cube_stride[_u], dr->tex[_u].loc)
                                : f0;
                            if (frt < 0) frt = f0;
                            faces[_f] = frt;
                            if (frt >= 0 && s_d3d.off_rt[frt].write_gen != oc->face_gen[_f])
                                dirty = 1;
                        }
                        if (dirty) {
                            off_cube_transition(ci, D3D12_RESOURCE_STATE_COPY_DEST);
                            for (int _f = 0; _f < 6; _f++) {
                                int frt = faces[_f];
                                if (frt < 0 || frt == cur_rt ||
                                    frt == cur_m[0] || frt == cur_m[1] || frt == cur_m[2])
                                    continue;
                                OffRT* srt = &s_d3d.off_rt[frt];
                                if (srt->dxgi != oc->dxgi) continue;
                                off_rt_transition(frt, D3D12_RESOURCE_STATE_COPY_SOURCE);
                                D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
                                dst.pResource = oc->res;
                                dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                                dst.SubresourceIndex = (UINT)_f;
                                src.pResource = srt->res;
                                src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                                src.SubresourceIndex = 0;
                                D3D12_BOX box = {0, 0, 0,
                                    (srt->rw < oc->w) ? srt->rw : oc->w,
                                    (srt->rh < oc->h) ? srt->rh : oc->h, 1};
                                s_d3d.cmd_list->lpVtbl->CopyTextureRegion(
                                    s_d3d.cmd_list, &dst, 0, 0, 0, &src, &box);
                                off_rt_transition(frt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                                oc->face_gen[_f] = srt->write_gen;
                            }
                            off_cube_transition(ci, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                        }
                    }
                    int mi = dr->tex_mip[_u];
                    if (mi >= 0) {
                        OffMip* om = &s_d3d.off_mip[mi];
                        int mchain[OFF_MIP_LEVELS];
                        u32 mlvls = off_mip_find_chain(om->off, om->gw, om->gh, om->dxgi, om->levels,
                                                       dr->tex[_u].loc, mchain);
                        int dirty = 0;
                        for (u32 _l = 0; _l < mlvls && _l < om->levels; _l++) {
                            int mrt = mchain[_l];
                            if (mrt >= 0 && s_d3d.off_rt[mrt].write_gen != om->mip_gen[_l])
                                { dirty = 1; break; }
                        }
                        if (dirty) {
                            off_mip_transition(mi, D3D12_RESOURCE_STATE_COPY_DEST);
                            u32 lw = om->w, lh = om->h;
                            for (u32 _l = 0; _l < mlvls && _l < om->levels; _l++) {
                                int mrt = mchain[_l];
                                if (mrt >= 0 && mrt != cur_rt &&
                                    mrt != cur_m[0] && mrt != cur_m[1] && mrt != cur_m[2]) {
                                    OffRT* srt = &s_d3d.off_rt[mrt];
                                    if (srt->dxgi == om->dxgi && srt->write_gen != om->mip_gen[_l]) {
                                        off_rt_transition(mrt, D3D12_RESOURCE_STATE_COPY_SOURCE);
                                        D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
                                        dst.pResource = om->res;
                                        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                                        dst.SubresourceIndex = (UINT)_l;
                                        src.pResource = srt->res;
                                        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                                        src.SubresourceIndex = 0;
                                        D3D12_BOX box = {0, 0, 0,
                                            (srt->rw < lw) ? srt->rw : lw,
                                            (srt->rh < lh) ? srt->rh : lh, 1};
                                        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(
                                            s_d3d.cmd_list, &dst, 0, 0, 0, &src, &box);
                                        off_rt_transition(mrt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                                        om->mip_gen[_l] = srt->write_gen;
                                    }
                                }
                                lw = (lw > 1) ? (lw >> 1) : 1u;
                                lh = (lh > 1) ? (lh >> 1) : 1u;
                            }
                            off_mip_transition(mi, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                        }
                    }
                }
                if (smask || !dpso) {
                    const u32 srv_idx = dr->srv_draw_idx;
                    if (srv_idx != cur_srv_slot) {
                        D3D12_GPU_DESCRIPTOR_HANDLE gh = gh_base;
                        gh.ptr += (u64)(draw_srv_base + srv_idx * DRAW_SRV_STRIDE) * s_d3d.srv_inc;
                        s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 1, gh);
                        cur_srv_slot = srv_idx;
                    }
                    if (s_d3d.samp_heap) {
                        const u32 bind_smask = smask | (!dpso ? 1u : 0u);
                        for (int _u = 0; _u < 16; _u++) {
                            if (!(bind_smask & (1u << _u))) continue;
                            const int si = vp_sampler(dr, _u);
                            if (si == samp_bound[_u]) continue;
                            samp_bound[_u] = si;
                            D3D12_GPU_DESCRIPTOR_HANDLE sh = samp_base;
                            sh.ptr += (u64)si * s_d3d.samp_inc;
                            s_d3d.cmd_list->lpVtbl->SetGraphicsRootDescriptorTable(s_d3d.cmd_list, 3 + _u, sh);
                        }
                    }
                }
                /* Per-draw constants: bind only when slot changed. */
                if (dr->cb_slot != cur_cb_slot) {
                    s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 0,
                        vp_cb_base + (u64)dr->cb_slot * VP_CB_STRIDE);
                    cur_cb_slot = dr->cb_slot;
                }
                if (vp_fpcb_base && dr->fpcb_slot != cur_fpcb_slot) {
                    s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(s_d3d.cmd_list, 2,
                        vp_fpcb_base + (u64)dr->fpcb_slot * VP_FPCB_STRIDE);
                    cur_fpcb_slot = dr->fpcb_slot;
                }
                /* DRAWARGS=<N>: the arguments actually handed to the GPU, plus
                 * the target they are aimed at. A zero vertex count, or a start
                 * vertex past the buffer, rasterises nothing while every other
                 * check upstream still says the draw is fine. */
                { static int dcap = -1, dn = 0;
                  if (dcap < 0) { const char* e = getenv("DRAWARGS"); dcap = e ? atoi(e) : 0; }
                  if (dcap && dn < dcap) { dn++;
                      D3D12_CPU_DESCRIPTOR_HANDLE _rh =
                          (cur_rt >= 0) ? off_rt_rtv(cur_rt) : rtv_handle;
                      fprintf(stderr, "[DRAWARGS] verts=%u start=%u rt=%d rec=0x%08X bound=0x%08X"
                              " tex0=0x%08X texrt=%d dvp=%.0f,%.0f %.0fx%.0f%c",
                              dr->vertex_count, dr->vb_byte_offset / 256, cur_rt,
                              dr->rt_off,
                              (cur_rt >= 0) ? s_d3d.off_rt[cur_rt].off : 0u,
                              dr->tex[0].raw, dr->tex_rt[0],
                              (double)dvp_x, (double)dvp_y,
                              (double)dvp_w, (double)dvp_h, 10); } }
                /* RT_REBIND=1: re-issue OMSetRenderTargets immediately before
                 * every draw instead of only when the target changes. A clear
                 * proves the RTV descriptor is good but not that the binding is
                 * still live at draw time -- ClearRenderTargetView writes
                 * through the descriptor and never consults the OM. If anything
                 * between the retarget and here drops the binding, this restores
                 * it. */
                { static int rb = -1;
                  if (rb < 0) { const char* e = getenv("RT_REBIND"); rb = e ? atoi(e) : 0; }
                  if (rb) {
                      D3D12_CPU_DESCRIPTOR_HANDLE brh[4];
                      UINT bn = 1;
                      brh[0] = (cur_rt >= 0) ? off_rt_rtv(cur_rt) : rtv_handle;
                      for (int _m = 0; _m < 3; _m++)
                          if (cur_m[_m] >= 0) brh[bn++] = off_rt_rtv(cur_m[_m]);
                      s_d3d.cmd_list->lpVtbl->OMSetRenderTargets(
                          s_d3d.cmd_list, bn, brh, FALSE, &cur_dsv);
                  } }
                {
                    if (dr->gpu_fetch && dpso) {
                        if (gf_desc_base && dr->gf_desc_slot != cur_gf_desc_slot) {
                            s_d3d.cmd_list->lpVtbl->SetGraphicsRootConstantBufferView(
                                s_d3d.cmd_list, 20, gf_desc_base + (u64)dr->gf_desc_slot * GF_DESC_STRIDE);
                            cur_gf_desc_slot = dr->gf_desc_slot;
                        }
                        if (dr->indexed) {
                            if (dr->edge_gpu_slot >= 0 && s_d3d.edge_gpu_ready) {
                                if (cur_ib_mode != 3) {
                                    D3D12_INDEX_BUFFER_VIEW ibv;
                                    ibv.BufferLocation = s_d3d.edge_gpu_ib->lpVtbl->GetGPUVirtualAddress(s_d3d.edge_gpu_ib);
                                    ibv.SizeInBytes    = EDGE_GPU_IB_MAX_INDICES * 4u;
                                    ibv.Format         = DXGI_FORMAT_R32_UINT;
                                    s_d3d.cmd_list->lpVtbl->IASetIndexBuffer(s_d3d.cmd_list, &ibv);
                                    cur_ib_mode = 3;
                                }
                                s_d3d.cmd_list->lpVtbl->ExecuteIndirect(
                                    s_d3d.cmd_list, s_d3d.edge_cmd_sig, 1,
                                    s_d3d.edge_gpu_args,
                                    (u64)dr->edge_gpu_slot * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS),
                                    NULL, 0);
                            } else {
                                const int want_ib = dr->ib_16bit ? 2 : 0;
                                if (cur_ib_mode != want_ib) {
                                    D3D12_INDEX_BUFFER_VIEW ibv;
                                    if (s_d3d.vp_ib_gpu) {
                                        ibv.BufferLocation = s_d3d.vp_ib_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_ib_gpu);
                                        ibv.SizeInBytes    = VP_MAX_INDICES * 4u;
                                    } else {
                                        ibv.BufferLocation = s_d3d.vp_ib->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_ib)
                                                           + (u64)rf_parity * VP_MAX_INDICES * 4u;
                                        ibv.SizeInBytes    = VP_MAX_INDICES * 4u;
                                    }
                                    ibv.Format = dr->ib_16bit ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
                                    s_d3d.cmd_list->lpVtbl->IASetIndexBuffer(s_d3d.cmd_list, &ibv);
                                    cur_ib_mode = want_ib;
                                }
                                s_d3d.cmd_list->lpVtbl->DrawIndexedInstanced(
                                    s_d3d.cmd_list, dr->index_count, 1, dr->ib_first, 0, 0);
                            }
                        } else {
                            s_d3d.cmd_list->lpVtbl->DrawInstanced(
                                s_d3d.cmd_list, dr->vertex_count, 1, dr->gf_start_vtx, 0);
                        }
                    } else if (!dr->gpu_fetch) {
                        const int want_static = (dr->static_geom && s_d3d.static_vb_gpu && s_d3d.static_ib_gpu) ? 1 : 0;
                        if (want_static != cur_vb_static) {
                            D3D12_VERTEX_BUFFER_VIEW svbv;
                            if (want_static) {
                                svbv.BufferLocation = s_d3d.static_vb_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.static_vb_gpu);
                                svbv.SizeInBytes    = VP_STATIC_MAX_VERTS * 256u;
                            } else if (s_d3d.vp_vb_gpu) {
                                svbv.BufferLocation = s_d3d.vp_vb_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_vb_gpu);
                                svbv.SizeInBytes    = s_d3d.vp_vb_max_verts * 256u;
                            } else {
                                svbv.BufferLocation = s_d3d.vp_vb->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_vb)
                                                    + (u64)rf_parity * s_d3d.vp_vb_max_verts * 256u;
                                svbv.SizeInBytes    = s_d3d.vp_vb_max_verts * 256u;
                            }
                            svbv.StrideInBytes = 256u;
                            s_d3d.cmd_list->lpVtbl->IASetVertexBuffers(s_d3d.cmd_list, 0, 1, &svbv);
                            cur_vb_static = want_static;
                        }
                        if (dr->indexed) {
                            const int want_ib = want_static ? 1 : 0;
                            if (want_ib != cur_ib_mode) {
                                D3D12_INDEX_BUFFER_VIEW ibv;
                                if (want_static) {
                                    ibv.BufferLocation = s_d3d.static_ib_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.static_ib_gpu);
                                    ibv.SizeInBytes    = VP_STATIC_MAX_INDICES * 4u;
                                } else if (s_d3d.vp_ib_gpu) {
                                    ibv.BufferLocation = s_d3d.vp_ib_gpu->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_ib_gpu);
                                    ibv.SizeInBytes    = VP_MAX_INDICES * 4u;
                                } else {
                                    ibv.BufferLocation = s_d3d.vp_ib->lpVtbl->GetGPUVirtualAddress(s_d3d.vp_ib)
                                                       + (u64)rf_parity * VP_MAX_INDICES * 4u;
                                    ibv.SizeInBytes    = VP_MAX_INDICES * 4u;
                                }
                                ibv.Format = DXGI_FORMAT_R32_UINT;
                                s_d3d.cmd_list->lpVtbl->IASetIndexBuffer(s_d3d.cmd_list, &ibv);
                                cur_ib_mode = want_ib;
                            }
                            s_d3d.cmd_list->lpVtbl->DrawIndexedInstanced(s_d3d.cmd_list,
                                dr->index_count, 1, dr->ib_first, (INT)(dr->vb_byte_offset / 256), 0);
                        } else {
                            s_d3d.cmd_list->lpVtbl->DrawInstanced(s_d3d.cmd_list,
                                dr->vertex_count, 1, dr->vb_byte_offset / 256, 0);
                        }
                    }
                }
                if (!dr->no_color) {
                    if (cur_rt >= 0) s_d3d.off_rt[cur_rt].write_gen = off_rt_next_gen();
                    for (int _m = 0; _m < 3; _m++)
                        if (cur_m[_m] >= 0) s_d3d.off_rt[cur_m[_m]].write_gen = off_rt_next_gen();
                }
                /* VP_SUBMIT=<N>: prove the VP pass actually reaches the GPU.
                 * "records exist" and "draws were submitted" are different
                 * claims, and every blank-output investigation conflates them. */
                { static int cap = -1, n = 0;
                  if (cap < 0) { const char* e = getenv("VP_SUBMIT"); cap = e ? atoi(e) : 0; }
                  if (cap && n < cap) { n++;
                    fprintf(stderr, "[VPSUBMIT] draw[%u] verts=%u pso=%s vp=%ux%u tex0=0x%X(set=%d) tex1=0x%X slot=%d fp=0x%X%c",
                            d, dr->vertex_count, dpso ? "guest-fp" : "fallback",
                            dr->vp_w, dr->vp_h, dr->tex[0].raw, dr->tex[0].set,
                            dr->tex[1].raw, dr->tex_slot, dr->fp_addr, 10);
                    fprintf(stderr, "            vs_idx=%d cb_slot=%u vbofs=%u cull=%u blend=%d%c",
                            dr->vs_idx, dr->cb_slot, dr->vb_byte_offset / 256,
                            dr->cull, dr->blend, 10); } }
            }
            if (perf_on()) s_perf_gpu += perf_now() - _rec0;   /* reuse: record time */
            /* Leave the backbuffer bound for the dump/present epilogue. */
            if (cur_rt >= 0 || cur_nc) {
                s_d3d.cmd_list->lpVtbl->OMSetRenderTargets(s_d3d.cmd_list, 1, &rtv_handle, FALSE, &dsv_handle);
                D3D12_VIEWPORT vp = {0, 0, (float)s_d3d.width, (float)s_d3d.height, 0.0f, 1.0f};
                D3D12_RECT sc = {0, 0, (LONG)s_d3d.width, (LONG)s_d3d.height};
                s_d3d.cmd_list->lpVtbl->RSSetViewports(s_d3d.cmd_list, 1, &vp);
                s_d3d.cmd_list->lpVtbl->RSSetScissorRects(s_d3d.cmd_list, 1, &sc);
            }
        }
    }

    if (perf_on()) s_perf_rf += perf_now() - _rf0;
    /* MEMPEEK=<hex addr>:<n>: n big-endian floats at a guest address each frame,
     * with a min/max so a buffer of constants is distinguishable from real data. */
    { const char* mp = env_str("MEMPEEK", &s_env_mempeek);
      if (mp) { extern uint8_t* vm_base; static int _n = 0;
        u32 addr = 0; int cnt = 8; sscanf(mp, "%x:%d", &addr, &cnt);
        if (vm_base && addr && PS3_LOG_FIRST(_n, 6)) {
            float lo = 1e30f, hi = -1e30f; u32 nz = 0;
            for (int i = 0; i < cnt; i++) {
                const u8* q = vm_base + addr + i * 4;
                u32 bits = ((u32)q[0]<<24)|((u32)q[1]<<16)|((u32)q[2]<<8)|q[3];
                float f; memcpy(&f, &bits, 4);
                if (f == f && f < 1e30f && f > -1e30f) { if (f < lo) lo = f; if (f > hi) hi = f; }
                if (bits) nz++;
            }
            fprintf(stderr, "[MEMPEEK] 0x%08X n=%d nonzero=%u range[%g..%g]%c",
                    addr, cnt, nz, lo, hi, 10);
        } } }
    /* VRAMSCAN=1: which 64 KB blocks of guest memory change between frames.
     * "nothing writes the buffer we read" is only half an answer -- this says
     * where the producer IS writing, so the two can be matched up. */
    { static int vs = -1; if (vs < 0) vs = getenv("VRAMSCAN") ? 1 : 0;
      if (vs) { extern uint8_t* vm_base;
        static u32 prev[512]; static int have = 0; static int reported = 0;
        u32 base = 0xC6000000u; u32 nblk = 512;          /* 32 MB window */
        const char* bs = getenv("VRAMSCAN_BASE");
        if (bs) base = (u32)strtoul(bs, NULL, 0);
        if (vm_base && reported < 6) {
            u32 changed = 0; char list[512]; int ln = 0;
            for (u32 b = 0; b < nblk; b++) {
                const u8* p = vm_base + base + b * 0x10000u;
                u32 h = 2166136261u;
                for (u32 i = 0; i < 0x10000u; i += 61) h = (h ^ p[i]) * 16777619u;
                if (have && h != prev[b]) { changed++;
                    if (ln < 400) ln += snprintf(list + ln, sizeof(list) - ln,
                                                 " +0x%X", b * 0x10000u); }
                prev[b] = h;
            }
            if (have && changed) { reported++;
                fprintf(stderr, "[VRAMSCAN] base=0x%08X %u/512 blocks changed:%s%c",
                        base, changed, list, 10); }
            have = 1;
        } } }
    /* FRAME_BUDGET=1: geometry a frame asked for vs what the batch can hold.
     * Reported from render_frame so it works under RSX_ACCUM_FRAME too -- it
     * used to live in the clear-boundary present path, which accum bypasses, so
     * it silently produced nothing in exactly the configuration being used. */
    { static int fb = -1;
      if (fb < 0) { const char* e = getenv("FRAME_BUDGET"); fb = e ? atoi(e) : 0; }
      if (fb && s_req_draws) { static int n = 0; if (PS3_LOG_FIRST(n, 40))
        fprintf(stderr, "[BUDGET] frame: requested %llu verts / %llu draws, "
                        "buffer holds %u verts, %llu draws truncated%c",
                (unsigned long long)s_req_verts, (unsigned long long)s_req_draws,
                s_d3d.vp_vb_max_verts, (unsigned long long)s_drop_draws, 10); }
      s_req_verts = 0; s_req_draws = 0; s_drop_draws = 0; }
    if (perf_on()) {
        static double s_t_prev = 0.0; static int s_n = 0;
        double now = perf_now();
        if (s_t_prev > 0.0) s_perf_frame += now - s_t_prev;
        s_t_prev = now;
        if (++s_n % 20 == 0) {
            rsx_dxbc_report();
            rsx_pso_cache_report();
            d3d12_request_cache_flush();
            double fr = s_perf_frame > 0 ? s_perf_frame : 1;
            fprintf(stderr, "[PERF] %.2f fps (%.2f ms/f) | tex %.2fs (%.0f%%, %d calls) | vtx %.2fs"
                            " (%.0f%%, %.0fk verts) | sc hit=%u miss=%u prom=%u (vb=%.1fMB) | gf=%u (%.1fMB, fb=%u) | render_frame %.2fs (%.0f%%)"
                            " | prepass %.2fs (%.0f%%) [srv %.2fs %.0f%% | pso %.2fs %.0f%% %d calls %d MISS %dKB hashed] | guest %.2fs (%.0f%%)%c",
                    20.0 / fr, fr * 1000.0 / 20.0,
                    s_perf_tex, 100.0 * s_perf_tex / fr, s_perf_ntex,
                    s_rt_perf_vtx, 100.0 * s_rt_perf_vtx / fr,
                    (double)s_rt_perf_nverts / 1000.0,
                    s_rt_perf_sc_hit, s_rt_perf_sc_miss, s_rt_perf_sc_prom,
                    (double)s_static_vb_used * 256.0 / (1024.0 * 1024.0),
                    s_rt_perf_gf_draws, (double)s_rt_perf_gf_bytes / (1024.0 * 1024.0), s_rt_perf_gf_fb,
                    s_perf_rf, 100.0 * s_perf_rf / fr,
                    s_perf_pre, 100.0 * s_perf_pre / fr,
                    s_perf_srv, 100.0 * s_perf_srv / fr,
                    s_perf_pso, 100.0 * s_perf_pso / fr,
                    s_perf_pso_calls, s_perf_pso_miss, s_perf_pso_hashbytes / 1024,
                    fr - s_perf_rf, 100.0 * (fr - s_perf_rf) / fr, 10);

            {
                extern void cellGcm_gprof_take(u64* drain_ns, u64* wait_ns, u32* drain_calls,
                                               u32* vblank_now, u32* flip_wait, u32* flip_notdue, u32* flips_done);
                extern void spu_coh_gprof_take(unsigned long long* calls, unsigned long long* cont,
                                               unsigned long long* sleeps, double* wait_sec);
                extern void cellSpurs_gprof_take(double* busy_sec, unsigned long long* runs,
                                                 unsigned long long* idle_wakes);
                u64 g_drain_ns = 0, g_wait_ns = 0;
                u32 g_drain_calls = 0, vb_now = 0, g_flip_wait = 0, g_flip_notdue = 0, g_flips_done = 0;
                cellGcm_gprof_take(&g_drain_ns, &g_wait_ns, &g_drain_calls,
                                   &vb_now, &g_flip_wait, &g_flip_notdue, &g_flips_done);
                unsigned long long llar_calls = 0, llar_cont = 0, llar_sleeps = 0;
                double llar_wait = 0.0;
                spu_coh_gprof_take(&llar_calls, &llar_cont, &llar_sleeps, &llar_wait);
                double spu_busy = 0.0;
                unsigned long long spu_runs = 0, spu_iw = 0;
                cellSpurs_gprof_take(&spu_busy, &spu_runs, &spu_iw);

                static u32 s_prev_vb = 0;
                static u64 s_prev_proc_cpu100 = 0, s_prev_rsx_cpu100 = 0;
                static int s_gprof_init = 0;
                u32 vb_delta = (s_gprof_init && vb_now >= s_prev_vb) ? (vb_now - s_prev_vb) : 0u;
                s_prev_vb = vb_now;

                FILETIME ft_c, ft_e, ft_k, ft_u;
                u64 proc_cpu100 = s_prev_proc_cpu100;
                if (GetProcessTimes(GetCurrentProcess(), &ft_c, &ft_e, &ft_k, &ft_u)) {
                    proc_cpu100 = (((u64)ft_k.dwHighDateTime << 32) | (u64)ft_k.dwLowDateTime)
                                + (((u64)ft_u.dwHighDateTime << 32) | (u64)ft_u.dwLowDateTime);
                }
                u64 rsx_cpu100 = s_prev_rsx_cpu100;
                if (GetThreadTimes(GetCurrentThread(), &ft_c, &ft_e, &ft_k, &ft_u)) {
                    rsx_cpu100 = (((u64)ft_k.dwHighDateTime << 32) | (u64)ft_k.dwLowDateTime)
                               + (((u64)ft_u.dwHighDateTime << 32) | (u64)ft_u.dwLowDateTime);
                }
                double proc_cpu = s_gprof_init ? (double)(proc_cpu100 - s_prev_proc_cpu100) * 1e-7 : 0.0;
                double rsx_cpu  = s_gprof_init ? (double)(rsx_cpu100  - s_prev_rsx_cpu100)  * 1e-7 : 0.0;
                s_prev_proc_cpu100 = proc_cpu100;
                s_prev_rsx_cpu100  = rsx_cpu100;
                s_gprof_init = 1;

                fprintf(stderr, "[GPROF] drain %.2fs (%u calls, cb %.2fs [%ucp/%ufp], key %.2fs) | wait %.2fs | vb=%u flips=%u (fw=%u nd=%u) | spu %.2fs (%llu runs, iw=%llu) | llar %lluk (cont %lluk, slp %llu, %.3fs) | cpu proc=%.2fs (%.1f cores) rsx=%.2fs%c",
                        (double)g_drain_ns * 1e-9, g_drain_calls,
                        s_rt_perf_cb, s_rt_perf_cb_cp, s_rt_perf_fpcb_cp, s_rt_perf_key,
                        (double)g_wait_ns * 1e-9,
                        vb_delta, g_flips_done, g_flip_wait, g_flip_notdue,
                        spu_busy, spu_runs, spu_iw,
                        llar_calls / 1000ull, llar_cont / 1000ull, llar_sleeps, llar_wait,
                        proc_cpu, proc_cpu / fr, rsx_cpu, 10);
                fprintf(stderr, "[D3D12-GPU] exec %.3fs (avg %.2fms, max %.2fms, n=%u, passes=%u) | fence_wait %.3fs | main_rb %.3fs (%u calls) | cs_tex=%u cs_rb=%u edge=%u%c",
                        s_perf_gpu_exec_s,
                        s_perf_gpu_exec_n ? (s_perf_gpu_exec_s * 1000.0 / (double)s_perf_gpu_exec_n) : 0.0,
                        s_perf_gpu_exec_max_ms, s_perf_gpu_exec_n, s_perf_gpu_passes,
                        s_perf_gpu_wait_s, s_perf_readback_s, s_perf_readback_n,
                        s_perf_cs_tex, s_perf_cs_rb, s_perf_cs_edge_jobs, 10);
                fprintf(stderr, "[D3D12-SHADER] vp_dec %.2fms (%u) | fp_dec %.2fms (%u) | dxbc %.2fms (%u) | pso_create %.2fms (%u) | caches vs=%d/%d fp=%d/%d%c",
                        s_perf_vp_dec_s * 1000.0, s_perf_vp_dec_n,
                        s_perf_fp_dec_s * 1000.0, s_perf_fp_dec_n,
                        s_perf_dxbc_s * 1000.0, s_perf_dxbc_n,
                        s_perf_pso_create_s * 1000.0, s_perf_pso_create_n,
                        s_d3d.vp_vs_n, VP_VS_CACHE, s_d3d.vp_fp_n, VP_FP_CACHE, 10);
                {
                    u32 n_rt = 0, n_cube = 0, n_mip = 0, n_ds = 0, n_tex = 0;
                    u64 rt_bytes = 0, defer_n = 0;
                    for (int _mi = 0; _mi < MAX_OFF_RTS; _mi++) {
                        const OffRT* _r = &s_d3d.off_rt[_mi];
                        if (!_r->res) continue;
                        n_rt++;
                        u64 bpp = (_r->dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8ull :
                                  (_r->dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16ull : 4ull;
                        rt_bytes += (u64)_r->rw * (u64)_r->rh * bpp;
                    }
                    for (int _mi = 0; _mi < MAX_OFF_CUBES; _mi++) if (s_d3d.off_cube[_mi].res) n_cube++;
                    for (int _mi = 0; _mi < MAX_OFF_MIPS; _mi++)  if (s_d3d.off_mip[_mi].res)  n_mip++;
                    for (int _mi = 0; _mi < MAX_OFF_DS; _mi++)    if (s_d3d.off_ds[_mi].res)   n_ds++;
                    for (int _mi = 0; _mi < VP_TEX_SLOTS; _mi++)  if (s_d3d.vp_tex[_mi].res)   n_tex++;
                    for (u32 _ms = 0; _ms < FRAME_COUNT; _ms++)
                        defer_n += (u64)s_d3d.defer_rel_count[_ms] + (u64)s_d3d.defer_rel_pso_count[_ms];
                    fprintf(stderr, "[D3D12-MEM] offrt=%u (%.1fMB) cube=%u mip=%u ds=%u | tex=%u/%d | static_vb=%.1fMB ib=%.1fMB | tex_ring=%.1fMB | defer=%llu%c",
                            n_rt, (double)rt_bytes / (1024.0 * 1024.0), n_cube, n_mip, n_ds,
                            n_tex, VP_TEX_SLOTS,
                            (double)s_static_vb_used * 256.0 / (1024.0 * 1024.0),
                            (double)s_static_ib_used * 4.0 / (1024.0 * 1024.0),
                            (double)s_d3d.tex_ring_used[fi] / (1024.0 * 1024.0),
                            (unsigned long long)defer_n, 10);
                    extern void spu_dma_gprof_take(unsigned long long* gets, unsigned long long* get_bytes,
                                                   unsigned long long* puts, unsigned long long* put_bytes,
                                                   unsigned long long* lists);
                    unsigned long long d_gets = 0, d_gb = 0, d_puts = 0, d_pb = 0, d_lists = 0;
                    spu_dma_gprof_take(&d_gets, &d_gb, &d_puts, &d_pb, &d_lists);
                    fprintf(stderr, "[SPU-DMA] gets=%llu (%.1fMB) | puts=%llu (%.1fMB) | lists=%llu%c",
                            d_gets, (double)d_gb / (1024.0 * 1024.0),
                            d_puts, (double)d_pb / (1024.0 * 1024.0),
                            d_lists, 10);
                }
                {
                    extern volatile int g_spu_edge_probe_enabled;
                    extern void spu_edge_probe_report_window(u32 frames, double wall_s, double spu_busy_s);
                    if (g_spu_edge_probe_enabled) {
                        spu_edge_probe_report_window(g_flips_done, fr, spu_busy);
                    }
                }
            }

            s_perf_frame = 0.0; s_perf_tex = 0.0; s_rt_perf_vtx = 0.0; s_perf_rf = 0.0;
            s_perf_gpu = 0.0; s_perf_pre = 0.0; s_perf_srv = 0.0; s_perf_pso = 0.0;
            s_perf_pso_calls = 0; s_perf_pso_miss = 0; s_perf_pso_hashbytes = 0;
            s_perf_ntex = 0; s_perf_texbytes = 0; s_rt_perf_nverts = 0;
            s_rt_perf_sc_hit = 0; s_rt_perf_sc_miss = 0; s_rt_perf_sc_prom = 0;
            s_rt_perf_gf_draws = 0; s_rt_perf_gf_fb = 0; s_rt_perf_gf_bytes = 0;
            s_rt_perf_cb = 0.0; s_rt_perf_key = 0.0; s_rt_perf_cb_cp = 0; s_rt_perf_fpcb_cp = 0;
            s_perf_gpu_exec_s = 0.0; s_perf_gpu_exec_max_ms = 0.0;
            s_perf_gpu_exec_n = 0; s_perf_gpu_passes = 0;
            s_perf_gpu_wait_s = 0.0; s_perf_readback_s = 0.0; s_perf_readback_n = 0;
            s_perf_cs_tex = 0; s_perf_cs_rb = 0; s_perf_cs_edge_jobs = 0;
            s_perf_vp_dec_s = 0.0; s_perf_fp_dec_s = 0.0; s_perf_dxbc_s = 0.0; s_perf_pso_create_s = 0.0;
            s_perf_vp_dec_n = 0; s_perf_fp_dec_n = 0; s_perf_dxbc_n = 0; s_perf_pso_create_n = 0;
        }
    } else {
        extern volatile int g_spu_edge_probe_enabled;
        extern void spu_edge_probe_on_flip(void);
        if (g_spu_edge_probe_enabled) {
            spu_edge_probe_on_flip();
        }
    }
    { static int dt = -1;
      if (dt < 0) { const char* e = getenv("RSX_DBG_TRACK"); dt = e ? atoi(e) : 0; }
      if (dt) { static int fr = 0; fr++;
        if (s_lock_n)
            fprintf(stderr, "[RSX_DBG_TRACK] frame %d: %u duck draws, ndc=(%.3f,%.3f)%c",
                    fr, s_lock_n, (float)(s_lock_sx/s_lock_n), (float)(s_lock_sy/s_lock_n), 10);
        else if (fr % 20 == 0)
            fprintf(stderr, "[RSX_DBG_TRACK] frame %d: NO duck draws%c", fr, 10);
      } }
    if (s_lock_n) {                       /* publish this frame's centroid */
        s_lock_x = (float)(s_lock_sx / s_lock_n);
        s_lock_y = (float)(s_lock_sy / s_lock_n);
        s_lock_valid = 1;
        s_lock_sx = s_lock_sy = 0.0; s_lock_n = 0;
    }
    s_dbg_last_draws = rf_draw_count;
    for (u32 _i = 0; _i < rf_draw_count && _i < MAX_DRAWS; _i++) {
        rf_draws[_i].indexed = 0;
        rf_draws[_i].static_geom = 0;
        rf_draws[_i].gpu_fetch = 0;
        rf_draws[_i].ib_16bit = 0;
        rf_draws[_i].edge_gpu_slot = -1;
    }
    const int submitted_parity = rf_parity;

    /* Debug: RTT_SAVERT=<hex raw offset>[:frame] copies that offscreen RT
     * into a readback buffer this frame and writes rt_save.bmp (half-float
     * RTs are tonemapped |v| -> byte). */
    static ID3D12Resource* s_rtsave_buf = NULL;
    static u32 s_rtsave_state = 0;   /* 1 = copy queued this frame */
    static u32 s_rtsave_w, s_rtsave_h, s_rtsave_pitch, s_rtsave_dxgi;
    { const char* sv = env_str("RTT_SAVERT", &s_env_rtt_savert);
      static int _done = 0;
      static u32 _skip = 0xFFFFFFFFu;
      if (_skip == 0xFFFFFFFFu) { const char* sk = getenv("RTT_SAVERT_SKIP");
          _skip = sk ? (u32)strtoul(sk, NULL, 0) : 0; }   /* frame 60 is far too
          early for a title that takes a minute to reach its menu */
      /* RTT_SAVERT_AFTER=<seconds> triggers on wall time instead of a frame
       * count. This title runs its menu at a few frames a second, so a frame
       * number is not a usable way to say "once it has settled". */
      static u32 _after = 0xFFFFFFFFu;
      if (_after == 0xFFFFFFFFu) { const char* sa = getenv("RTT_SAVERT_AFTER");
          _after = sa ? (u32)strtoul(sa, NULL, 0) : 0; }
      static clock_t _t0 = 0;
      if (!_t0) _t0 = clock();
      const int _due = _after
          ? ((u32)((clock() - _t0) / CLOCKS_PER_SEC) >= _after)
          : (s_d3d.frame_count > 60 + _skip);
      { static int _p1 = 0;
        if (sv && _due && !_p1) { _p1 = 1;
            printf("[RTT_SAVERT] due: want=0x%lX found_rt=%d frame=%u\n",
                   strtoul(sv, NULL, 16), off_rt_find((u32)strtoul(sv, NULL, 16)),
                   (unsigned)s_d3d.frame_count); fflush(stdout); } }
      if (sv && !_done && _due) {
        int rt = off_rt_find((u32)strtoul(sv, NULL, 16));
        fprintf(stderr, "[RTT_SAVERT] rt=%d res=%p\n", rt, rt >= 0 ? (void*)s_d3d.off_rt[rt].res : NULL);
        if (rt >= 0 && s_d3d.off_rt[rt].res) {
            OffRT* r = &s_d3d.off_rt[rt];
            u32 bpp = (r->dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8 :
                      (r->dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16 : 4;
            u32 pitch = (r->rw * bpp + 255) & ~255u;
            fprintf(stderr, "[RTT_SAVERT] rt=%d w=%u h=%u bpp=%u pitch=%u dxgi=%d bytes=%llu\n",
                    rt, r->rw, r->rh, bpp, pitch, (int)r->dxgi,
                    (unsigned long long)((u64)pitch * r->rh));
            if (!s_rtsave_buf) {
                D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_READBACK;
                D3D12_RESOURCE_DESC rd = {0};
                rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                rd.Width = (u64)pitch * r->rh; rd.Height = 1; rd.DepthOrArraySize = 1;
                rd.MipLevels = 1; rd.SampleDesc.Count = 1;
                rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &rd,
                    D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                    &IID_ID3D12Resource, (void**)&s_rtsave_buf);
            }
            if (!s_rtsave_buf) fprintf(stderr, "[RTT_SAVERT] readback buffer alloc FAILED\n");
            if (s_rtsave_buf) {
                off_rt_transition(rt, D3D12_RESOURCE_STATE_COPY_SOURCE);
                D3D12_TEXTURE_COPY_LOCATION cdst = {0}, csrc = {0};
                cdst.pResource = s_rtsave_buf;
                cdst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                cdst.PlacedFootprint.Footprint.Format   = (DXGI_FORMAT)r->dxgi;
                cdst.PlacedFootprint.Footprint.Width    = r->rw;
                cdst.PlacedFootprint.Footprint.Height   = r->rh;
                cdst.PlacedFootprint.Footprint.Depth    = 1;
                cdst.PlacedFootprint.Footprint.RowPitch = pitch;
                csrc.pResource = r->res;
                csrc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &cdst, 0, 0, 0, &csrc, NULL);
                off_rt_transition(rt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                s_rtsave_state = 1;
                s_rtsave_w = r->rw; s_rtsave_h = r->rh;
                s_rtsave_pitch = pitch; s_rtsave_dxgi = r->dxgi;
                fprintf(stderr, "[RTT_SAVERT] copy queued: rt=%d %ux%u pitch=%u\n",
                        rt, r->rw, r->rh, pitch);
                _done = 1;
            }
        }
      } }

    /* CELLMARK_DUMP_MINDRAWS=<N>: only consider frames carrying at least N draw
     * records. Most render_frame calls come from the guest flip with a batch the
     * clear boundary already drained, so they present an empty backbuffer -- and
     * sampling those wastes every dump on a black image while the frames that do
     * hold the scene go uncaptured. */
    { static int mind = -1;
      if (mind < 0) { const char* e = getenv("CELLMARK_DUMP_MINDRAWS");
                      mind = e ? atoi(e) : 0; }
      /* draw_count is already reset by here; s_dbg_last_draws holds the
       * count this frame actually rendered. */
      if (mind > 0 && s_dbg_last_draws < (u32)mind) goto skip_dump_consider; }
    if (s_d3d.dump_skip_left > 0 && s_d3d.dump_frames_left > 0) s_d3d.dump_skip_left--;
skip_dump_consider: ;
    guest_fb_present(fi);
    scanout_auto_present(fi);
    composite_present(fi);
    int dumping = (s_d3d.dump_frames_left > 0 && s_d3d.readback_buf
                   && s_d3d.dump_skip_left == 0);
    { static int mind2 = -1;
      if (mind2 < 0) { const char* e = getenv("CELLMARK_DUMP_MINDRAWS");
                       mind2 = e ? atoi(e) : 0; }
      if (mind2 > 0 && s_dbg_last_draws < (u32)mind2) dumping = 0; }
    /* CELLMARK_DUMP_EVERY=N: after each dump, skip N-1 frames -- samples the whole
     * run instead of one contiguous window, so a short burst of real content
     * can't fall between the dumped frames. */
    if (dumping) {
        static int s_every = -1;
        if (s_every < 0) { const char* e = getenv("CELLMARK_DUMP_EVERY");
                           s_every = e ? atoi(e) : 0; }
        if (s_every > 1) s_d3d.dump_skip_left = s_every - 1;
        rdoc_request();
    }
    if (dumping) {
        /* RT -> COPY_SOURCE, copy into the readback buffer, then -> PRESENT. */
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &barrier);

        D3D12_TEXTURE_COPY_LOCATION dst = {0}, src = {0};
        dst.pResource = s_d3d.readback_buf;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 0;
        dst.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8G8B8A8_UNORM;
        dst.PlacedFootprint.Footprint.Width    = s_d3d.width;
        dst.PlacedFootprint.Footprint.Height   = s_d3d.height;
        dst.PlacedFootprint.Footprint.Depth    = 1;
        dst.PlacedFootprint.Footprint.RowPitch = s_d3d.readback_pitch;
        src.pResource = s_d3d.render_targets[fi];
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &dst, 0, 0, 0, &src, NULL);

        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PRESENT;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &barrier);
    } else {
        /* End-of-frame fallback snapshot: used when the frame never contained a
         * reduced-viewport pass to capture mid-frame. */
        screen_copy_capture(fi);
        /* Transition render target to PRESENT state */
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        s_d3d.cmd_list->lpVtbl->ResourceBarrier(s_d3d.cmd_list, 1, &barrier);
    }

    /* Queue zero-stall readbacks for any 1x1 RGBA8 OffRT backed by MAIN RAM
     * (IO-mapped), so CPU-side auto-exposure / luminance queries read live data. */
    {
        extern u32 cellGcmResolveIO(u32);
        u32 slot = fi % FRAME_COUNT;
        s_tiny_rb_n[slot] = 0;
        for (int _i = 0; _i < MAX_OFF_RTS && s_tiny_rb_n[slot] < 4; _i++) {
            OffRT* r = &s_d3d.off_rt[_i];
            if (!r->res || !r->used || r->w != 1 || r->h != 1 ||
                r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM)
                continue;
            u32 ea = cellGcmResolveIO(r->off);
            if (!ea) continue;
            if (!s_tiny_rb[slot]) {
                D3D12_HEAP_PROPERTIES hp = {0}; hp.Type = D3D12_HEAP_TYPE_READBACK;
                D3D12_RESOURCE_DESC rd = {0};
                rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                rd.Width = 4 * 256; rd.Height = 1; rd.DepthOrArraySize = 1;
                rd.MipLevels = 1; rd.SampleDesc.Count = 1;
                rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                s_d3d.device->lpVtbl->CreateCommittedResource(
                    s_d3d.device, &hp, D3D12_HEAP_FLAG_NONE, &rd,
                    D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                    &IID_ID3D12Resource, (void**)&s_tiny_rb[slot]);
            }
            if (!s_tiny_rb[slot]) break;
            int k = s_tiny_rb_n[slot]++;
            s_tiny_rb_ea[slot][k] = ea;
            off_rt_transition(_i, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION cdst = {0}, csrc = {0};
            cdst.pResource = s_tiny_rb[slot];
            cdst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            cdst.PlacedFootprint.Offset = (UINT64)(k * 256);
            cdst.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R8G8B8A8_UNORM;
            cdst.PlacedFootprint.Footprint.Width    = 1;
            cdst.PlacedFootprint.Footprint.Height   = 1;
            cdst.PlacedFootprint.Footprint.Depth    = 1;
            cdst.PlacedFootprint.Footprint.RowPitch = 256;
            csrc.pResource = r->res;
            csrc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            s_d3d.cmd_list->lpVtbl->CopyTextureRegion(s_d3d.cmd_list, &cdst, 0, 0, 0, &csrc, NULL);
            off_rt_transition(_i, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }
    }

    const int sync_only = (job->sync_main_rts_only && !main_rt_force_sync()) ? 1 : 0;
    if (s_present_this_frame) {
        for (int _pi = 0; _pi < MAX_OFF_RTS; _pi++) {
            if (s_pending_async_rb_pitch[_pi]) {
                if (!main_rt_pitches[_pi]) main_rt_pitches[_pi] = s_pending_async_rb_pitch[_pi];
                s_pending_async_rb_pitch[_pi] = 0;
            }
        }
    } else if (sync_only) {
        for (int _pi = 0; _pi < MAX_OFF_RTS; _pi++) {
            const u32 pp = main_rt_pitches[_pi];
            if (!pp) continue;
            const OffRT* r = &s_d3d.off_rt[_pi];
            if (!r->res || r->loc != 2u || r->is_ds_copy || (r->w == 1u && r->h == 1u) ||
                r->dxgi != DXGI_FORMAT_R8G8B8A8_UNORM || pp < r->w * 4u)
                continue;
            const u64 span = (u64)pp * (r->h - 1u) + (u64)r->w * 4u;
            const u64 end = (u64)r->off + span;
            const int in_sync = (r->off >= s_main_rt_sync_first && end <= s_main_rt_sync_end);
            const int in_rb   = (r->off >= s_main_rt_readback_first && end <= s_main_rt_readback_end);
            if (!in_sync && in_rb)
                s_pending_async_rb_pitch[_pi] = pp;
        }
    }
    /* Always run small MAIN-RAM readbacks synchronously on flush (0.4.3 fix 787b905e)
     * so the stadium sky-lighting SPU compressor never reads stale memory. */
    queue_small_main_rt_readbacks(fi % FRAME_COUNT, main_rt_pitches);
    if (!sync_only)
        queue_async_main_rt_readbacks(fi % FRAME_COUNT, main_rt_pitches);

    MainRTReadback main_rt_copies[MAX_OFF_RTS];
    unsigned main_rt_count = 0;
    ID3D12Resource* main_rt_buffer =
        queue_main_rt_readbacks(main_rt_pitches, sync_only, fi % FRAME_COUNT,
                                main_rt_copies, &main_rt_count);

    /* Close and execute */
    if (ts_active) {
        s_d3d.cmd_list->lpVtbl->EndQuery(s_d3d.cmd_list, s_d3d.ts_query_heap,
                                         D3D12_QUERY_TYPE_TIMESTAMP, ts_slot * 2u + 1u);
        s_d3d.cmd_list->lpVtbl->ResolveQueryData(s_d3d.cmd_list, s_d3d.ts_query_heap,
                                                 D3D12_QUERY_TYPE_TIMESTAMP, ts_slot * 2u, 2u,
                                                 s_d3d.ts_readback_buf,
                                                 (u64)ts_slot * 2u * sizeof(u64));
        s_d3d.ts_pending[ts_slot] = 1;
        s_d3d.ts_meta_draws[ts_slot] = ft_nrec;
        s_d3d.ts_meta_passes[ts_slot] = ft_passes;
        s_d3d.ts_meta_present[ts_slot] = s_present_this_frame ? 1u : 0u;
    }
    {
        HRESULT hr_close = s_d3d.cmd_list->lpVtbl->Close(s_d3d.cmd_list);
        if (FAILED(hr_close)) {
            static int _cl_err = 0;
            if (PS3_LOG_FIRST(_cl_err, 4))
                fprintf(stderr, "[D3D12] ERROR: cmd_list->Close failed 0x%08lX (removed=0x%08lX)\n",
                        (unsigned long)hr_close,
                        (unsigned long)s_d3d.device->lpVtbl->GetDeviceRemovedReason(s_d3d.device));
        }
    }
    if (ft_enc_t0)
        ps3_ft_span(PS3_FT_GPU_ENCODE, 0, s_present_this_frame ? 1u : 0u, ft_nrec, ft_enc_t0, ps3_ft_now());
    const uint64_t sub_ns = PS3_FT_ON() ? ps3_ft_now() : 0;
    if (ts_active) s_d3d.ts_submit_ns[ts_slot] = sub_ns;
    if (sub_ns)
        ps3_ft_span(PS3_FT_GPU_SUBMIT, (u32)rf_parity, ts_slot, s_present_this_frame ? 1u : 0u, sub_ns, sub_ns);
    ID3D12CommandList* cmd_lists[] = {(ID3D12CommandList*)s_d3d.cmd_list};
    s_d3d.cmd_queue->lpVtbl->ExecuteCommandLists(s_d3d.cmd_queue, 1, cmd_lists);
    if (main_rt_buffer)
        finish_main_rt_readbacks(main_rt_buffer, main_rt_copies, main_rt_count);
    if (!s_present_this_frame &&
        (s_small_main_rb_count[fi % FRAME_COUNT] > 0 || s_async_main_rb_count[fi % FRAME_COUNT] > 0)) {
        if (!main_rt_buffer) wait_for_gpu();
        complete_small_main_rt_readbacks(fi % FRAME_COUNT);
        complete_async_main_rt_readbacks(fi % FRAME_COUNT);
    }

    /* D3D12_IQ=1: drain the debug layer's message queue after submitting the
     * frame. The legacy (is_vp=0) DrawInstanced path silently produced ZERO
     * pixels in flOw's render injection while ClearRenderTargetView worked, and
     * every input (verts, offsets, layout, MVP, PSO, root sig, depth, cull) was
     * verified correct -- so the only remaining explanation is a validation
     * error the debug layer is swallowing. Off unless the env var is set. */
    { static int _iq = -1;
      if (_iq < 0) { const char* e = getenv("D3D12_IQ"); _iq = e ? 1 : 0; }
      if (_iq && s_d3d.device) {
        ID3D12InfoQueue* iq = NULL;
        if (SUCCEEDED(s_d3d.device->lpVtbl->QueryInterface(
                s_d3d.device, &IID_ID3D12InfoQueue, (void**)&iq)) && iq) {
            UINT64 n = iq->lpVtbl->GetNumStoredMessages(iq);
            static int _printed = 0;
            for (UINT64 mi = 0; mi < n && _printed < 80; mi++) {
                SIZE_T len = 0;
                iq->lpVtbl->GetMessage(iq, mi, NULL, &len);
                D3D12_MESSAGE* m = (D3D12_MESSAGE*)malloc(len);
                if (m && SUCCEEDED(iq->lpVtbl->GetMessage(iq, mi, m, &len))) {
                    fprintf(stderr, "[D3D12-IQ][sev=%d id=%d] %s\n",
                            (int)m->Severity, (int)m->ID, m->pDescription);
                    _printed++;
                }
                free(m);
            }
            if (n) iq->lpVtbl->ClearStoredMessages(iq);
            iq->lpVtbl->Release(iq);
            fflush(stderr);
        }
      } }

    if (s_sc_dump_pending) {
        s_sc_dump_pending = 0;
        wait_for_gpu();
        s_dump_name = "screencopy";
        dump_backbuffer_bmp();
        s_dump_name = NULL;
    }
    if (dumping) {
        wait_for_gpu();            /* ensure the copy finished before mapping */
        dump_backbuffer_bmp();
        s_d3d.dump_frames_left--;
    }

    if (s_rtsave_state) {
        fprintf(stderr, "[RTT_SAVERT] writing rt_save.bmp %ux%u\n", s_rtsave_w, s_rtsave_h);
        if (!dumping) { double _g = perf_on() ? perf_now() : 0.0;
                        wait_for_gpu();
                        if (perf_on()) s_perf_gpu += perf_now() - _g; }
        void* mp = NULL; D3D12_RANGE rr = {0, (SIZE_T)s_rtsave_pitch * s_rtsave_h};
        if (SUCCEEDED(s_rtsave_buf->lpVtbl->Map(s_rtsave_buf, 0, &rr, &mp)) && mp) {
            FILE* f = fopen("rt_save.bmp", "wb");
            if (f) {
                u32 w = s_rtsave_w, h = s_rtsave_h;
                u32 rowb = (w * 3 + 3) & ~3u;
                u32 datasz = rowb * h;
                u8 hdr[54] = {0};
                hdr[0]='B'; hdr[1]='M';
                *(u32*)(hdr+2) = 54 + datasz; *(u32*)(hdr+10) = 54;
                *(u32*)(hdr+14) = 40; *(int*)(hdr+18) = (int)w; *(int*)(hdr+22) = (int)h;
                *(u16*)(hdr+26) = 1; *(u16*)(hdr+28) = 24; *(u32*)(hdr+34) = datasz;
                fwrite(hdr, 1, 54, f);
                u8* line = (u8*)malloc(rowb);
                for (int y = (int)h - 1; y >= 0; y--) {
                    const u8* srow = (const u8*)mp + (u64)y * s_rtsave_pitch;
                    memset(line, 0, rowb);
                    for (u32 x = 0; x < w; x++) {
                        float rv, gv, bv;
                        if (s_rtsave_dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                            const u16* hp16 = (const u16*)(srow + (u64)x * 8);
                            /* crude half->float: sign|exp|mant */
                            float v[3];
                            for (int c2 = 0; c2 < 3; c2++) {
                                u16 hv = hp16[c2];
                                u32 sign = (hv >> 15) & 1, exp = (hv >> 10) & 0x1F, man = hv & 0x3FF;
                                float fv;
                                if (exp == 0) fv = (float)man / 16777216.0f;
                                else { u32 fb = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
                                       memcpy(&fv, &fb, 4); }
                                v[c2] = fv;
                            }
                            rv = v[0]; gv = v[1]; bv = v[2];
                        } else if (s_rtsave_dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) {
                            const float* fp32 = (const float*)(srow + (u64)x * 16);
                            rv = fp32[0]; gv = fp32[1]; bv = fp32[2];
                        } else {
                            const u8* p8 = srow + (u64)x * 4;
                            rv = p8[0] / 255.0f; gv = p8[1] / 255.0f; bv = p8[2] / 255.0f;
                        }
                        /* RTT_SAVEA=1: show the alpha lane in RED (gates
                         * like wave's mask.w live there). */
                        if (getenv("RTT_SAVEA")) {
                            float av;
                            if (s_rtsave_dxgi == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                                const u16* hp16 = (const u16*)(srow + (u64)x * 8);
                                u16 hv = hp16[3];
                                u32 sign = (hv >> 15) & 1, exp = (hv >> 10) & 0x1F, man = hv & 0x3FF;
                                if (exp == 0) av = (float)man / 16777216.0f;
                                else { u32 fb = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
                                       memcpy(&av, &fb, 4); }
                            } else if (s_rtsave_dxgi == DXGI_FORMAT_R32G32B32A32_FLOAT) {
                                av = ((const float*)(srow + (u64)x * 16))[3];
                            } else {
                                av = (srow + (u64)x * 4)[3] / 255.0f;
                            }
                            rv = av;
                        }
                        /* |v| tonemap so signed heights are visible */
                        float ar = rv < 0 ? -rv : rv, ag = gv < 0 ? -gv : gv, ab = bv < 0 ? -bv : bv;
                        if (ar > 1) ar = 1; if (ag > 1) ag = 1; if (ab > 1) ab = 1;
                        line[x*3+0] = (u8)(ab * 255.0f);
                        line[x*3+1] = (u8)(ag * 255.0f);
                        line[x*3+2] = (u8)(ar * 255.0f);
                    }
                    fwrite(line, 1, rowb, f);
                }
                free(line);
                fclose(f);
                printf("[D3D12] wrote rt_save.bmp (%ux%u dxgi=%u)\n", w, h, s_rtsave_dxgi);
            }
            s_rtsave_buf->lpVtbl->Unmap(s_rtsave_buf, 0, NULL);
        }
        s_rtsave_state = 0;
    }

    /* rsxcap: snapshot whole frames (backbuffer + every offscreen RT + a draw
     * manifest) at RSX_CAP=start[:count[:stride]] frame_counts. Runs before the
     * present transition would matter -- the backbuffer is in PRESENT here and
     * is restored to PRESENT after each readback. */
    { const char* cap = env_str("RSX_CAP", &s_env_rsx_cap);
      if (cap) {
        static int s_cap_parsed = 0;
        static u32 s_cap_start = 0, s_cap_count = 1, s_cap_stride = 1, s_cap_done = 0;
        if (!s_cap_parsed) {
            s_cap_parsed = 1;
            u32 a = 0, b = 1, c = 1;
            int n = sscanf(cap, "%u:%u:%u", &a, &b, &c);
            s_cap_start  = (n >= 1 && a) ? a : 200;
            s_cap_count  = (n >= 2 && b) ? b : 1;
            s_cap_stride = (n >= 3 && c) ? c : 1;
        }
        if (s_cap_done < s_cap_count) {
            u32 target = s_cap_start + s_cap_done * s_cap_stride;
            if (s_d3d.frame_count >= target && s_dbg_last_draws > 0) {
                rsx_capture_frame(fi, s_dbg_last_draws, s_cap_done);
                s_cap_done++;
            }
        }
      } }
    { static const char* s_trig = (const char*)1; static u32 s_trig_n = 0;
      if (s_trig == (const char*)1) s_trig = getenv("RSX_CAP_TRIG");
      if (s_trig && *s_trig && s_dbg_last_draws >= 50 &&
          GetFileAttributesA(s_trig) != INVALID_FILE_ATTRIBUTES) {
          DeleteFileA(s_trig);
          rsx_capture_frame(fi, s_dbg_last_draws, s_trig_n++);
      } }

    /* Present, on the vblank unless D3D12_VSYNC=0: that one is for measuring a
     * title past the display's rate. Skipped for an offscreen-only batch. */
    if (s_present_this_frame) {
        const uint64_t pres_w0 = PS3_FT_ON() ? ps3_ft_now() : 0;
        HRESULT hr_pres;
        if (!d3d12_vsync_off())
            hr_pres = s_d3d.swap_chain->lpVtbl->Present(s_d3d.swap_chain, 1, 0);
        else
            hr_pres = s_d3d.swap_chain->lpVtbl->Present(s_d3d.swap_chain, 0,
                                              s_d3d.tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
        if (pres_w0) {
            const uint64_t pres_w1 = ps3_ft_now();
            if (pres_w1 - pres_w0 >= ps3_ft_min_ns())
                ps3_ft_span(PS3_FT_GPU_WAIT, 0, 1u, 0u, pres_w0, pres_w1);
        }
        if (FAILED(hr_pres)) {
            static int _pr_err = 0;
            if (PS3_LOG_FIRST(_pr_err, 4))
                fprintf(stderr, "[D3D12] ERROR: Present failed 0x%08lX (removed=0x%08lX)\n",
                        (unsigned long)hr_pres,
                        (unsigned long)s_d3d.device->lpVtbl->GetDeviceRemovedReason(s_d3d.device));
        }
    }
    rdoc_frame_end();

    __atomic_store_n(&s_d3d.vp_parity_fence[submitted_parity], s_d3d.fence_values[fi], __ATOMIC_RELEASE);
    move_to_next_frame();
    if (ft_pres_t0)
        ps3_ft_span(PS3_FT_PRESENT, 0, 0, 0, ft_pres_t0, ps3_ft_now());

    s_d3d.frame_count++;
    if (s_present_this_frame) {
        s_d3d.present_epoch++;
        if ((s_d3d.frame_count % 120u) == 0u) {
            d3d12_request_cache_flush();
        }
    }

    /* RPCS3-style titlebar stats, refreshed once a second: presented FPS,
     * draw count of the last frame, and the backbuffer size. */
    {
        static ULONGLONG s_tt0 = 0;
        static u64 s_tframes = 0;
        s_tframes++;
        ULONGLONG tnow = GetTickCount64();
        if (s_tt0 == 0) s_tt0 = tnow;
        if (tnow - s_tt0 >= 1000 && s_d3d.hwnd) {
            extern char g_rsx_title_base[128];
            char tb[256];
            double dt_ms = (double)(tnow - s_tt0);
            double fps = s_tframes * 1000.0 / dt_ms;
            double frame_ms = s_tframes ? (dt_ms / (double)s_tframes) : 0.0;
            snprintf(tb, sizeof(tb), "%s | FPS: %.2f (%.2f ms) | draws: %u | %ux%u",
                     g_rsx_title_base,
                     fps, frame_ms,
                     s_dbg_last_draws, s_d3d.width, s_d3d.height);
            d3d12_queue_window_title(tb);
            s_tframes = 0;
            s_tt0 = tnow;
        }
    }
}

/* ---------------------------------------------------------------------------
 * RSX backend callbacks
 * -----------------------------------------------------------------------*/


static void submit_render_frame(int present, int allow_async)
{
    d3d12_flush_pending_title();
    /* Wait for previous render_frame_exec to finish (releases parity^1 fence & caches). */
    d3d12_rt_wait_idle();

    /* Keep rare debug/capture/reset/upload paths synchronous. */
    static int s_has_cap_env = -1;
    if (s_has_cap_env < 0)
        s_has_cap_env = (getenv("RTT_SAVERT") || getenv("RSX_CAP_TRIG") || getenv("VP_SYNC")) ? 1 : 0;
    const int legacy_tex_dirty = (s_d3d.vb_offset > 0 && s_d3d.tex_bound && s_d3d.tex_dirty);
    const int dump_sync = (s_d3d.dump_frames_left > 0 && s_d3d.dump_skip_left <= 1);
    const int sync_main_rt_pending = (s_has_main_rt_draw &&
        (s_main_rt_sync_first < s_main_rt_sync_end ||
         (main_rt_force_sync() && s_main_rt_readback_first < s_main_rt_readback_end)));
    const int need_sync = (!allow_async || !present || !d3d12_rt_enabled() || !s_rt_running ||
                           !s_d3d.vp_ready || s_static_need_reset || legacy_tex_dirty ||
                           dump_sync || s_has_cap_env || sync_main_rt_pending);

    /* Snapshot current producer batch. */
    D3D12RenderJob job;
    memset(&job, 0, sizeof(job));
    const int p = s_d3d.vp_parity;
    job.parity           = p;
    job.draw_count       = s_d3d.draw_count;
    job.vp_vb_offset     = s_d3d.vp_vb_offset;
    job.vp_ib_offset     = s_d3d.vp_ib_offset;
    job.gf_raw_offset    = s_d3d.gf_raw_offset;
    job.gf_desc_count    = s_d3d.gf_desc_count;
    job.vb_offset        = s_d3d.vb_offset;
    job.static_promote_n = s_static_promote_n[p];
    job.edge_job_count       = s_d3d.edge_job_count;
    job.edge_dec_groups      = s_d3d.edge_dec_groups;
    job.edge_cull_groups     = s_d3d.edge_cull_groups;
    job.present          = present;
    job.sync_main_rts_only = s_sync_main_rts_flush;
    memcpy(job.clear_color, s_d3d.clear_color, sizeof(job.clear_color));
    if (s_d3d.current_rsx_state && s_d3d.vb_offset > 0) {
        int have_mvp = 0;
        for (u32 r = 0; r < 4; r++) {
            for (u32 c = 0; c < 4; c++) {
                float v = s_d3d.current_rsx_state->vertex_constants[r][c];
                job.legacy_mvp[r * 4 + c] = v;
                if (v != 0.0f) have_mvp = 1;
            }
        }
        job.has_legacy_mvp = have_mvp;
    }
    if (perf_on()) {
        job.p_vtx      = s_perf_vtx;      s_perf_vtx = 0.0;
        job.p_nverts   = s_perf_nverts;   s_perf_nverts = 0;
        job.p_sc_hit   = s_perf_sc_hit;   s_perf_sc_hit = 0;
        job.p_sc_miss  = s_perf_sc_miss;  s_perf_sc_miss = 0;
        job.p_sc_prom  = s_perf_sc_prom;  s_perf_sc_prom = 0;
        job.p_gf_draws = s_perf_gf_draws; s_perf_gf_draws = 0;
        job.p_gf_bytes = s_perf_gf_bytes; s_perf_gf_bytes = 0;
        job.p_gf_fb    = s_perf_gf_fb;    s_perf_gf_fb = 0;
        job.p_key      = s_perf_key;      s_perf_key = 0.0;
        job.p_cb       = s_perf_cb;       s_perf_cb = 0.0;
        job.p_cb_cp    = s_perf_cb_cp;    s_perf_cb_cp = 0;
        job.p_fpcb_cp  = s_perf_fpcb_cp;  s_perf_fpcb_cp = 0;
    }

    /* Reset producer state & flip to next parity immediately. */
    s_d3d.vb_offset       = 0;
    s_d3d.vp_vb_offset    = 0;
    s_d3d.vp_ib_offset    = 0;
    s_d3d.gf_raw_offset   = 0;
    s_d3d.gf_desc_count   = 0;
    s_d3d.edge_job_count       = 0;
    s_d3d.edge_dec_groups      = 0;
    s_d3d.edge_cull_groups     = 0;
    s_d3d.edge_in_offset       = 0;
    s_d3d.edge_vb_offset       = 0;
    s_d3d.edge_ib_offset       = 0;
    s_d3d.edge_cull_voff       = 0;
    s_static_promote_n[p] = 0;
    s_d3d.draw_count      = 0;
    s_has_main_rt_draw    = 0;
    s_has_sync_rt_draw    = 0;
    s_dirty_sync_rt_off   = 0;
    s_ix_run_valid        = 0;
    s_cb_prev_valid       = 0;
    s_fpcb_prev_valid     = 0;
    ix_dc_reset();
    s_d3d.producer_frame_count++;
    const int next_p = p ^ 1;
    s_d3d.vp_parity = next_p;
    s_d3d.draws = s_d3d.draws_buf[next_p];

    if (!need_sync) {
        static int s_rt_async_logged = 0;
        if (!s_rt_async_logged) {
            s_rt_async_logged = 1;
            fprintf(stderr, "[D3D12-RT] Async render thread overlap active (need_sync=0)\n");
        }
        EnterCriticalSection(&s_rt_cs);
        s_rt_job = job;
        s_rt_prepass_done = 0;
        s_rt_busy = 1;
        WakeConditionVariable(&s_rt_cv_work);
        LeaveCriticalSection(&s_rt_cs);
        /* Wait for Phase-1 pre-pass (vm_base/surface-inval/texture/FP reads)
         * to finish and for the GPU to release next_p upload buffers before
         * letting the FIFO walker drain Frame N+1. */
        d3d12_rt_wait_prepass();
        const u64 need_fence = __atomic_load_n(&s_d3d.vp_parity_fence[next_p], __ATOMIC_ACQUIRE);
        if (need_fence)
            wait_for_fence_val_ev("vp_parity", need_fence, s_d3d.vp_parity_fence_event);
        return;
    }

    if (s_rt_running) {
        EnterCriticalSection(&s_rt_cs);
        s_rt_job = job;
        s_rt_prepass_done = 0;
        s_rt_busy = 1;
        WakeConditionVariable(&s_rt_cv_work);
        LeaveCriticalSection(&s_rt_cs);
        d3d12_rt_wait_idle();
    } else {
        render_frame_exec(&job);
    }

    if (s_static_need_reset) {
        const u64 f0 = __atomic_load_n(&s_d3d.vp_parity_fence[0], __ATOMIC_ACQUIRE);
        const u64 f1 = __atomic_load_n(&s_d3d.vp_parity_fence[1], __ATOMIC_ACQUIRE);
        const u64 fmax = (f0 > f1) ? f0 : f1;
        if (fmax) wait_for_fence_val_ev("static_reset", fmax, s_d3d.vp_parity_fence_event);
        s_static_vb_used = 0;
        s_static_ib_used = 0;
        s_static_promote_n[0] = 0;
        s_static_promote_n[1] = 0;
        s_static_need_reset = 0;
        if (++s_sc_gen == 0u) {
            memset(s_sc_table, 0, sizeof(s_sc_table));
            s_sc_gen = 1u;
        }
    }

    const u64 need_fence = __atomic_load_n(&s_d3d.vp_parity_fence[next_p], __ATOMIC_ACQUIRE);
    if (need_fence)
        wait_for_fence_val_ev("vp_parity", need_fence, s_d3d.vp_parity_fence_event);
}

static int d3d12_init(void* ud, u32 width, u32 height)
{
    (void)ud;
    printf("[D3D12] Backend init(%ux%u)\n", width, height);
    return 0;
}

static void d3d12_shutdown(void* ud)
{
    (void)ud;
    printf("[D3D12] Backend shutdown\n");
}

static void d3d12_begin_frame(void* ud)
{
    (void)ud;
}

static void d3d12_end_frame(void* ud)
{
    (void)ud;
}

static u32 s_dbg_clears_since_present = 0;   /* CELLMARK_BLINKDBG */
static u32 s_clear_presents = 0;   /* presents issued at clear (frame boundary) */
static unsigned s_last_clear_boundary_flip = 0;
static unsigned s_last_clear_presented_flip = 0;
/* FRAME_BUDGET=1: how much geometry a guest frame actually asks for, versus
 * what the per-frame vertex buffer can hold. A frame that overflows is silently
 * truncated -- the tail of the scene never renders -- which reads as "the object
 * is missing" rather than "the batch is too small". */

static int blink_dbg(void)
{
    static int v = -1;
    if (v < 0) v = getenv("CELLMARK_BLINKDBG") ? 1 : 0;
    return v;
}

static void d3d12_present(void* ud, u32 buffer_id)
{
    (void)ud;
    s_d3d.present_buffer_id = buffer_id & 7u;

    if (blink_dbg())
        printf("[PRESENT] draws=%u clears_since_last=%u\n",
               s_d3d.draw_count, s_dbg_clears_since_present);
    s_dbg_clears_since_present = 0;

    /* An accumulated batch with draws but NONE targeting a display buffer is
     * offscreen pass work only (demosaic flips once per effect pass): showing
     * it would strobe the bare backbuffer clear. Keep accumulating -- the
     * composite draw that targets the display presents the whole chain, in
     * order, in one command list. Empty batches still present (boot/idle). */
    int flip_has_display = (s_d3d.draw_count == 0);
    for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++)
        if (!s_d3d.draws[_i].is_clear && s_d3d.draws[_i].rt_off == 0) {
            flip_has_display = 1;
            break;
        }

    s_d3d12_stats.flips++;
    {
        const CellGcmDisplayInfo* di = cellGcmGetDisplayBufferByFlipIndex(buffer_id);
        s_d3d12_stats.last_display_offset = di ? di->offset : 0;
    }
    if (s_d3d.initialized && flip_has_display) {
        s_d3d12_stats.flips_rendered++;
        submit_render_frame(1, 1);
    } else if (s_d3d.initialized) {
        s_d3d12_stats.flips_deferred++;
        for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++)
            if (!s_d3d.draws[_i].is_clear && s_d3d12_stats.last_display_offset &&
                s_d3d.draws[_i].rt_off == s_d3d12_stats.last_display_offset) {
                s_d3d12_stats.deferred_with_display_draw++;
                break;
            }
    }
    d3d12_print_stats();

    /* FPS tracking */
    ULONGLONG now = GetTickCount64();
    if (now - s_d3d.last_fps_time >= 1000) {
        static u64 s_last_fps_frame = 0;
        s_d3d.fps = (u32)(s_d3d.frame_count - s_last_fps_frame);
        s_last_fps_frame = s_d3d.frame_count;
        s_d3d.last_fps_time = now;
    }
}

static void d3d12_flush_offscreen_batch(void)
{
    s_d3d.merge_prev_draw = 0;
    s_d3d.merge_run_dc = 0;
    s_ix_run_valid = 0;
    submit_render_frame(0, 0);
}

static void d3d12_sync_main_rts(void* userdata, u32 sem_offset)
{
    (void)userdata;
    if (!s_d3d.initialized) return;
    if (!s_has_sync_rt_draw || s_main_rt_sync_first >= s_main_rt_sync_end) return;
    if (sem_offset != 0xFFFFFFFFu &&
        d3d12_main_rt_sync_label_ignored(sem_offset) &&
        d3d12_current_rt_matches_sync(s_dirty_sync_rt_off))
        return;
    d3d12_rt_wait_idle();
    if (!s_has_sync_rt_draw || s_main_rt_sync_first >= s_main_rt_sync_end) return;
    for (u32 i = 0; i < s_d3d.draw_count; ++i) {
        const D3D12DrawRecord* dr = &s_d3d.draws[i];
        if (dr->rt_loc == 2u && dr->rt_off >= s_main_rt_sync_first &&
            dr->rt_off < s_main_rt_sync_end && !dr->no_color &&
            (dr->is_clear ? (dr->clear_mask & 0xF0u) : dr->cmask)) {
            s_sync_main_rts_flush = 1;
            d3d12_flush_offscreen_batch();
            s_sync_main_rts_flush = 0;
            return;
        }
    }
}

static void d3d12_flush_if_full(void)
{
    if (!s_d3d.initialized || !s_d3d.draw_count) return;
    if (s_d3d.draw_count >= MAX_DRAWS - 4 ||
        s_d3d.vp_vb_offset + (4u * 1024u * 1024u) > (u64)s_d3d.vp_vb_max_verts * 256u ||
        s_d3d.vp_ib_offset + 65536u > VP_MAX_INDICES ||
        (s_d3d.gf_enabled && (s_d3d.gf_raw_offset + (4u * 1024u * 1024u) > GF_RAW_MAX_BYTES ||
                              s_d3d.gf_desc_count >= MAX_DRAWS - 4u)) ||
        (s_d3d.edge_gpu_ready && (s_d3d.edge_job_count >= EDGE_GPU_MAX_JOBS_PER_FRAME - 4u ||
                                  s_d3d.edge_dec_groups + 256u > EDGE_GPU_MAX_DEC_GROUPS ||
                                  s_d3d.edge_cull_groups + 512u > EDGE_GPU_MAX_CULL_GROUPS ||
                                  s_d3d.edge_in_offset + (512u * 1024u) > EDGE_GPU_IN_MAX_BYTES ||
                                  s_d3d.edge_vb_offset + (512u * 1024u) > EDGE_GPU_VB_MAX_BYTES ||
                                  s_d3d.edge_ib_offset + 65536u > EDGE_GPU_IB_MAX_INDICES ||
                                  s_d3d.edge_cull_voff + 16384u > EDGE_GPU_CULL_MAX_VERTS))) {
        d3d12_flush_offscreen_batch();
    }
}

static void d3d12_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud;

    /* Convert RSX ARGB u32 to float[4] RGBA */
    float cc[4];
    cc[0] = ((color >> 16) & 0xFF) / 255.0f; /* R */
    cc[1] = ((color >> 8) & 0xFF) / 255.0f;  /* G */
    cc[2] = (color & 0xFF) / 255.0f;          /* B */
    cc[3] = ((color >> 24) & 0xFF) / 255.0f;  /* A */
    /* CLEAR_RGB=r,g,b: override the guest clear colour. Black holes (geometry
     * that never rasterized) and black pixels a shader really wrote look
     * identical against a black clear; this separates them in one run. */
    { static int _cinit = 0; static float _co[3]; static int _con = 0;
      if (!_cinit) { _cinit = 1; const char* e = getenv("CLEAR_RGB");
          if (e && sscanf(e, "%f,%f,%f", &_co[0], &_co[1], &_co[2]) == 3) _con = 1; }
      if (_con) { cc[0] = _co[0]; cc[1] = _co[1]; cc[2] = _co[2]; } }

    u32 rt_w = 0, rt_h = 0, mrt[3] = {0, 0, 0};
    u32 rt = current_rt_off(&rt_w, &rt_h, mrt);

    /* An OFFSCREEN clear is just an ordered op in the current frame's pass
     * chain (demosaic clears each effect pass's surface) -- record it, don't
     * touch the frame boundary. So is a clear with no colour bits, wherever
     * it lands: God of War HD clears depth (mask 0x1/0x3) between compositing
     * its scene into the final surface and drawing the HUD over it, and
     * clearing colour there wiped the scene -- the menu came out black. It is
     * not a frame boundary either. */
    if (rt != 0 || !(flags & 0xF0u) || (s_d3d.current_rsx_state && s_d3d.current_rsx_state->color_target == 0)) {
        d3d12_flush_if_full();
        if (s_d3d.draw_count < MAX_DRAWS) {
            D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count++];
            memset(dr, 0, sizeof(*dr));
            dr->edge_gpu_slot = -1;
            dr->is_vp = 1; dr->is_clear = 1; dr->tex_slot = -1;
            dr->rt_off = rt; memcpy(dr->rt_mrt, mrt, sizeof(mrt));
            dr->clear_mask = flags;
            rec_zeta(dr);
            dr->rt_w = rt_w; dr->rt_h = rt_h;
            dr->rt_fmt = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->surface_format : 0;
            memcpy(dr->cc, cc, sizeof(cc));
            dr->clear_z = depth;
            dr->clear_s = stencil;
            d3d12_note_main_rt_draw(dr);
        }
        return;
    }

    memcpy(s_d3d.clear_color, cc, sizeof(cc));

    /* A DISPLAY clear marks the start of a new visible frame. If a completed
     * frame is still accumulated (the drain gulped across a frame boundary --
     * guaranteed at the FIFO ring wrap, where rest-of-frame-N + clear-N+1
     * arrive in one batch), PRESENT it now instead of discarding it. Only a
     * batch that actually contains DISPLAY draws is a completed frame: a
     * batch of offscreen pass work (render-to-texture) must keep accumulating
     * until its composite draw arrives, or the screen strobes intermediates. */
    int have_display_draws = 0;
    for (u32 i = 0; i < s_d3d.draw_count && i < MAX_DRAWS; i++)
        if (!s_d3d.draws[i].is_clear && s_d3d.draws[i].rt_off == 0 && !s_d3d.draws[i].no_color) {
            have_display_draws = 1;
            break;
        }
    if (!have_display_draws)
        return;   /* keep accumulating the in-progress frame */

    /* A title that DOUBLE-BUFFERS the display (DeferredShading clears both
     * 0x0 and 0x440000 per frame, plus a HUD pass) issues several display
     * clears per real frame -- treating each as a boundary presented the
     * 1-2-draw intermediates, strobing black between the full 146-draw
     * frames. Anchor the boundary to the FLIP instead: only present once a
     * cellGcmSetFlip has landed since the last present. Titles that flip once
     * per frame (wave/cellmark/gcmcube) are unaffected -- their single
     * display clear still follows their single flip. Fall back to the old
     * clear-only heuristic for titles that never flip (fc stays 0). */
    static u32 s_frame_draws_max = 0;   /* running max frame size (typical full frame) */
    if (s_d3d.draw_count > s_frame_draws_max) s_frame_draws_max = s_d3d.draw_count;
    {
        extern unsigned cellGcm_flip_request_count(void);
        unsigned fc = cellGcm_flip_request_count();
        if (fc != 0) {
            if (fc == s_last_clear_boundary_flip)
                return;   /* no flip since last present -> not a real boundary */
            /* A double-buffered title issues several display clears per flip
             * (DeferredShading: clear back-buffer, HUD pass, ...). They can
             * arrive in either order, so a small batch here may be an
             * intermediate that precedes the full frame's clear. Don't present
             * (or consume the flip) until the batch is a substantial fraction
             * of a full frame -- keep accumulating so the complete frame lands
             * in one present. Gauged against the running MAX frame size (not
             * the last, which a leaked tiny batch would poison), so it
             * self-scales per title with no fixed threshold. */
            if (s_frame_draws_max > 16 && s_d3d.draw_count < s_frame_draws_max / 4) {
                /* A second flip with the batch still small, though, is not an
                 * intermediate: the title's frames have become small. God of
                 * War HD plays a movie inside the game as one quad a frame
                 * after hundreds of draws of game, and holding those back until
                 * a quarter of the game's size had piled up presented one frame
                 * every four seconds or so while the movie's sound played on.
                 * Take the new size as the title's frame size. */
                if (fc - s_last_clear_boundary_flip < 2u)
                    return;   /* intermediate: keep accumulating, flip stays pending */
                s_frame_draws_max = s_d3d.draw_count;
            }
            s_last_clear_boundary_flip = fc;
        }
    }

    /* RSX_ACCUM_FRAME=1: never present at a clear boundary, so every draw in a
     * guest frame accumulates into one image. A title that clears several times
     * per frame (render-to-texture passes) otherwise gets presented mid-scene,
     * and each captured frame holds only a slice of the geometry -- the floor in
     * one, a wall in the next -- which makes a single model impossible to see. */
    { static int accum = -1;
      if (accum < 0) { const char* e = getenv("RSX_ACCUM_FRAME"); accum = e ? atoi(e) : 0; }
      if (accum) return; }
    if (s_d3d.initialized) {
        if (blink_dbg())
            printf("[CLEAR] presenting %u accumulated draws at frame boundary\n",
                   s_d3d.draw_count);
        submit_render_frame(1, 1);
        s_clear_presents++;
        s_last_clear_presented_flip = s_last_clear_boundary_flip;
    }
    s_dbg_clears_since_present++;
    /* Note: draw records, offsets, and parity were already reset/flipped by submit_render_frame(). */
}

static void d3d12_set_render_target(void* ud, const rsx_state* state)
{
    (void)ud;
    s_d3d.current_rsx_state = state;
    if (s_d3d.initialized && s_has_sync_rt_draw &&
        s_main_rt_sync_first < s_main_rt_sync_end &&
        !d3d12_current_rt_matches_sync(s_dirty_sync_rt_off)) {
        s_sync_main_rts_flush = 1;
        d3d12_flush_offscreen_batch();
        s_sync_main_rts_flush = 0;
    }
    /* Log only the first few; set_render_target is called every frame and
     * floods the log otherwise. */
    static int s_count = 0;
    if (s_count < 5) {
        printf("[D3D12] set_render_target(%ux%u)\n",
               state->surface_clip_w, state->surface_clip_h);
        s_count++;
    }
}

static void d3d12_set_viewport(void* ud, const rsx_state* state)
{
    (void)ud;
    /* TODO: update D3D12 viewport from RSX state */
    (void)state;
}

/* Our host vertex layout for the fallback path: position (xyz) + color (rgba)
 * + texcoord (uv), 36 bytes. (The real VP path feeds raw float4 attrib0.) */
typedef struct { float x, y, z; float r, g, b, a; float u, v; } BasicVertex;


/* Read one RSX vertex (by absolute vertex index) from guest memory into our
 * host layout. Position is attrib 0 (float3+), color is attrib 3 (ubyte4 or
 * float4); missing attribs default to opaque white. RSX stores each 32-bit
 * component big-endian, so every lane is byte-swapped. */
static void read_rsx_vertex(const rsx_state* state, u32 vindex, BasicVertex* out)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveOffset(u32);

    out->x = out->y = out->z = 0.0f;
    out->r = out->g = out->b = out->a = 1.0f;
    out->u = out->v = 0.0f;
    if (!state || !vm_base) return;

    const rsx_vertex_attrib* pos = &state->vertex_attribs[0];
    if (pos->enabled && pos->type == 2 /* float */ && pos->size >= 2) {
        u8* src = vm_base + cellGcmResolveOffset(pos->offset + vindex * pos->stride);
        out->x = rsx_rd_bef(src);
        out->y = rsx_rd_bef(src + 4);
        if (pos->size >= 3) out->z = rsx_rd_bef(src + 8);

        /* dbgfont (and similar 2D overlays) store screen positions biased far
         * outside clip space; their vertex program folds them back to clip
         * space using transform constants we don't execute. When a position is
         * well outside NDC, recover the fractional part as a normalized [0,1]
         * screen coord and map it to NDC (screen Y-down -> clip Y-up). In this
         * layout the attribute is [posX, posY, U, V] (size 4), so the last two
         * components are the atlas texcoords, not depth.
         * TODO: execute the real vertex-program / RSX viewport transform so
         * this is not needed. */
        if (out->x > 2.0f || out->x < -2.0f || out->y > 2.0f || out->y < -2.0f) {
            float sx = out->x - floorf(out->x);
            float sy = out->y - floorf(out->y);
            out->x = sx * 2.0f - 1.0f;
            out->y = 1.0f - sy * 2.0f;
            out->z = 0.0f;
            if (pos->size >= 4) {
                out->u = rsx_rd_bef(src + 8);   /* U */
                out->v = rsx_rd_bef(src + 12);  /* V */
            }
        }
    }

    const rsx_vertex_attrib* col = &state->vertex_attribs[3];
    if (col->enabled && col->size >= 3) {
        u8* src = vm_base + cellGcmResolveOffset(col->offset + vindex * col->stride);
        if (col->type == 4 /* ubyte */) {
            out->r = src[0] / 255.0f;
            out->g = src[1] / 255.0f;
            out->b = src[2] / 255.0f;
            out->a = (col->size >= 4) ? src[3] / 255.0f : 1.0f;
        } else if (col->type == 2 /* float */) {
            u32 fr, fg, fb, fa;
            memcpy(&fr, src,     4); fr = ((fr>>24)&0xFF)|((fr>>8)&0xFF00)|((fr<<8)&0xFF0000)|((fr<<24)&0xFF000000);
            memcpy(&fg, src + 4, 4); fg = ((fg>>24)&0xFF)|((fg>>8)&0xFF00)|((fg<<8)&0xFF0000)|((fg<<24)&0xFF000000);
            memcpy(&fb, src + 8, 4); fb = ((fb>>24)&0xFF)|((fb>>8)&0xFF00)|((fb<<8)&0xFF0000)|((fb<<24)&0xFF000000);
            memcpy(&out->r, &fr, 4); memcpy(&out->g, &fg, 4); memcpy(&out->b, &fb, 4);
            if (col->size >= 4) {
                memcpy(&fa, src + 12, 4); fa = ((fa>>24)&0xFF)|((fa>>8)&0xFF00)|((fa<<8)&0xFF0000)|((fa<<24)&0xFF000000);
                memcpy(&out->a, &fa, 4);
            }
        }
    }
}

/* Upload `count` sequential vertices [first, first+count). Returns the count
 * actually written (clamped to the remaining per-frame buffer). */
static u32 upload_vertices_from_rsx(u32 first, u32 count)
{
    BasicVertex* verts = (BasicVertex*)((u8*)s_d3d.vb_mapped + s_d3d.vb_offset);
    u32 max_verts = (MAX_VERTICES * VERTEX_STRIDE - s_d3d.vb_offset) / sizeof(BasicVertex);
    if (count > max_verts) count = max_verts;
    const rsx_state* state = s_d3d.current_rsx_state;
    for (u32 i = 0; i < count; i++)
        read_rsx_vertex(state, first + i, &verts[i]);
    s_d3d.vb_offset += count * sizeof(BasicVertex);
    return count;
}

/* Upload RSX QUADS (prim 8) as a triangle list: each 4-vertex quad v0..v3
 * (perimeter winding) splits into triangles (v0,v1,v2) and (v0,v2,v3).
 * D3D12 has no quad topology, so this expansion is how quads render at all.
 * Returns the number of triangle-list vertices emitted (6 per quad). */
static u32 upload_quads_from_rsx(u32 first, u32 count)
{
    const rsx_state* state = s_d3d.current_rsx_state;
    u32 quads = count / 4;
    u32 max_verts = (MAX_VERTICES * VERTEX_STRIDE - s_d3d.vb_offset) / sizeof(BasicVertex);
    if (quads * 6 > max_verts) quads = max_verts / 6;
    BasicVertex* verts = (BasicVertex*)((u8*)s_d3d.vb_mapped + s_d3d.vb_offset);
    u32 o = 0;
    for (u32 q = 0; q < quads; q++) {
        BasicVertex c[4];
        for (u32 k = 0; k < 4; k++)
            read_rsx_vertex(state, first + q * 4 + k, &c[k]);
        verts[o++] = c[0]; verts[o++] = c[1]; verts[o++] = c[2];
        verts[o++] = c[0]; verts[o++] = c[2]; verts[o++] = c[3];
    }
    s_d3d.vb_offset += o * sizeof(BasicVertex);
    return o;
}

/* Upload RSX QUADS as raw float4 attrib0 (byte-swapped) into vp_vb, expanded
 * to a triangle list (6 verts/quad). The decompiled vertex shader does the
 * transform. Returns emitted vertex count. */
/* Generic VP vertex: all 16 RSX vertex attributes, each converted to a float4
 * slot -- 256 bytes/vertex, input layout ATTRi @ i*16. Apps place attributes at
 * arbitrary indices (tiny3d: pos=a0 colour=a3 tex=a8; SDK gcm samples: pos=a0
 * colour=a1 tex=a2; dbgfont: a0..a2), so a hardcoded pos+colour pair can't
 * cover them: every enabled attrib is fetched from guest memory and converted
 * by its RSX type; disabled slots read (0,0,0,1). */
typedef struct { float v[4]; } VPSlot;
#define VP_VERT_STRIDE (16 * sizeof(VPSlot))   /* 256 */


void rsx_vtx_pos_dbg(const rsx_state* state, const float* v, u32 n);

/* Fill all 16 attribute slots for one vertex. The per-attribute work lives in
 * rsx_vertex_fetch.c so the Metal and null backends read guest vertices the
 * same way this one does, rather than each porting the logic again. */
/* VTX_STATS=1: every 5 s, what the vertex path is given and what it does with
 * it -- draws by primitive, index references against distinct vertices, the
 * conversions actually run, vertices written, attribute formats, and the time
 * the indexed uploads take. */
static int s_vs_on = -1;
static struct {
    unsigned long long draws_idx[11], draws_arr[11], refs_idx, refs_arr, uniq, range, conv, out;
    unsigned long long attr[8][5], nattr[17], freq, wide;
    long long t_up, t0;
} s_vs;
static u32* s_vs_stamp;
static u32 s_vs_gen;
static int vs_on(void) { if (s_vs_on < 0) s_vs_on = getenv("VTX_STATS") ? 1 : 0; return s_vs_on; }
static long long vs_now(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
static u32 read_guest_index(const rsx_state* st, u32 k);
static void vs_attrs(const rsx_state* st)
{
    int n = 0;
    for (int i = 0; i < 16; i++) {
        const rsx_vertex_attrib* a = &st->vertex_attribs[i];
        if (!a->enabled || !a->stride) continue;
        n++;
        u32 sz = a->size ? a->size : 4; if (sz > 4) sz = 4;
        s_vs.attr[a->type & 7][sz]++;
        if (a->frequency > 1) s_vs.freq++;
    }
    s_vs.nattr[n]++;
}
static void vs_report(void)
{
    LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    const long long now = vs_now();
    if (!s_vs.t0) { s_vs.t0 = now; return; }
    if (now - s_vs.t0 < 5 * f.QuadPart) return;
    const double sec = (double)(now - s_vs.t0) / (double)f.QuadPart;
    fprintf(stderr, "[vtx-stats] %.1f s; indexed draws/s:", sec);
    for (int p = 0; p < 11; p++) if (s_vs.draws_idx[p]) fprintf(stderr, " prim%d=%.0f", p, s_vs.draws_idx[p] / sec);
    fprintf(stderr, "; array draws/s:");
    for (int p = 0; p < 11; p++) if (s_vs.draws_arr[p]) fprintf(stderr, " prim%d=%.0f", p, s_vs.draws_arr[p] / sec);
    fprintf(stderr, "%c", 10);
    fprintf(stderr, "[vtx-stats]   per s: index refs %.0f, distinct %.0f, index range %.0f, array verts %.0f,"
                    " conversions %.0f, vertices written %.0f; indexed upload %.1f ms/s%c",
            s_vs.refs_idx / sec, s_vs.uniq / sec, s_vs.range / sec, s_vs.refs_arr / sec,
            s_vs.conv / sec, s_vs.out / sec, 1000.0 * (double)s_vs.t_up / (double)f.QuadPart / sec, 10);
    fprintf(stderr, "[vtx-stats]   attributes (type x size, per s):");
    for (int t = 0; t < 8; t++) for (int z = 0; z < 5; z++)
        if (s_vs.attr[t][z]) fprintf(stderr, " t%dx%d=%.0f", t, z, s_vs.attr[t][z] / sec);
    fprintf(stderr, "; draws by enabled count:");
    for (int k = 0; k < 17; k++) if (s_vs.nattr[k]) fprintf(stderr, " %d:%.0f", k, s_vs.nattr[k] / sec);
    fprintf(stderr, "; freq-divided %.0f, indices >= 2^20 %.0f%c", s_vs.freq / sec, s_vs.wide / sec, 10);
    memset(&s_vs, 0, sizeof s_vs);
    s_vs.t0 = now;
}
static long long vs_begin_indexed(const rsx_state* st, u32 prim, u32 first, u32 count)
{
    if (!vs_on() || !st) return 0;
    vs_report();
    if (prim < 11) s_vs.draws_idx[prim]++;
    s_vs.refs_idx += count;
    vs_attrs(st);
    if (!s_vs_stamp) s_vs_stamp = (u32*)calloc(1u << 20, sizeof(u32));
    if (!s_vs_stamp) return 0;
    if (++s_vs_gen == 0) { memset(s_vs_stamp, 0, (1u << 20) * sizeof(u32)); s_vs_gen = 1; }
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    const int local = ((st->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, st->index_array_offset);
    const int sixteen = (((st->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = st->vertex_data_base_index;
    u32 lo = 0xFFFFFFFFu, hi = 0, uq = 0;
    for (u32 k = 0; k < count; k++) {
        const u32 kk = first + k;
        const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                   : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                      ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
        const u32 ix = raw_ix + base_ix;
        if (ix < lo) lo = ix;
        if (ix > hi) hi = ix;
        if (ix < (1u << 20)) { if (s_vs_stamp[ix] != s_vs_gen) { s_vs_stamp[ix] = s_vs_gen; uq++; } }
        else s_vs.wide++;
    }
    s_vs.uniq += uq;
    if (count) s_vs.range += hi - lo + 1;
    return vs_now();
}
static void vs_end(long long t0, u32 emitted)
{
    if (!t0) return;
    s_vs.t_up += vs_now() - t0;
    s_vs.out += emitted;
}
static void vs_arrays(const rsx_state* st, u32 prim, u32 count)
{
    if (!vs_on() || !st) return;
    vs_report();
    if (prim < 11) s_vs.draws_arr[prim]++;
    s_vs.refs_arr += count;
    vs_attrs(st);
}

static void read_vp_vertex(const rsx_state* state, u32 vi, VPSlot* out16)
{
    if (s_vs_on > 0) s_vs.conv++;
    for (int i = 0; i < 16; i++) {
        rsx_fetch_attrib(state, i, vi, out16[i].v);
        if (i == 0) {
            const rsx_vertex_attrib* a = &state->vertex_attribs[0];
            u32 n = a->size ? a->size : 4; if (n > 4) n = 4;
            rsx_vtx_pos_dbg(state, out16[0].v, n);
        }
    }
}

/* Per-draw vertex cache for the paths that expand one guest vertex into
 * several output vertices: indexed lists (shared vertices), strips and fans
 * (each vertex in up to three triangles) and indexed quads. Fetching all 16
 * attributes of a vertex costs far more than copying its 256 converted bytes,
 * and God of War HD's gameplay frames expand ~370k vertices through these
 * paths; converting each one every time it was referenced was a third of the
 * frame. Direct-mapped on the low index bits (meshes reference nearby
 * indices), and dropped at every draw because attribute state and the guest
 * arrays may change between draws. VTX_NOCACHE=1 disables it. */
#define VC_BITS 13
#define VC_N (1u << VC_BITS)
static VPSlot (*s_vc)[16];
static u32 s_vc_tag[VC_N], s_vc_gen[VC_N], s_vc_cur;

static void vc_begin_draw(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VTX_NOCACHE") ? 0 : 1;
    if (!on) return;
    if (!s_vc) s_vc = malloc(sizeof(*s_vc) * VC_N);
    if (++s_vc_cur == 0) { memset(s_vc_gen, 0, sizeof s_vc_gen); s_vc_cur = 1; }
}

static void read_vp_vertex_cached(const rsx_state* state, u32 vi, VPSlot* out16)
{
    if (!s_vc || !s_vc_cur) { read_vp_vertex(state, vi, out16); return; }
    u32 h = vi & (VC_N - 1);
    if (s_vc_gen[h] != s_vc_cur || s_vc_tag[h] != vi) {
        read_vp_vertex(state, vi, s_vc[h]);
        s_vc_gen[h] = s_vc_cur;
        s_vc_tag[h] = vi;
    }
    memcpy(out16, s_vc[h], sizeof(VPSlot) * 16);
    /* VTX_CACHE_CHECK=1: also refetch on every lookup and count differences
     * (validation for a new title; the refetch costs what the cache saves). */
    { static int chk = -1; if (chk < 0) chk = getenv("VTX_CACHE_CHECK") ? 1 : 0;
      if (chk) { static unsigned long long hits, bad; VPSlot fresh[16];
        read_vp_vertex(state, vi, fresh); hits++;
        if (memcmp(fresh, s_vc[h], sizeof fresh)) bad++;
        if ((hits & 0xFFFFF) == 0)
            fprintf(stderr, "[vtx-cache-check] %llu lookups, %llu mismatches\n", hits, bad); } }
}

/* VTX_POS=<N>: print the first fetched position of the first N draws. A guest
 * vertex array that resolves to the wrong memory reads as garbage/denormals, and
 * that is indistinguishable from "the shader is wrong" without seeing the input. */
void rsx_vtx_pos_dbg(const rsx_state* state, const float* v, u32 n)
{
    static int cap = -1, seen = 0;
    if (cap < 0) { const char* e = getenv("VTX_POS"); cap = e ? atoi(e) : 0; }
    if (!cap || seen >= cap) return;
    seen++;
    const rsx_vertex_attrib* a = &state->vertex_attribs[0];
    fprintf(stderr, "[VTXPOS] a0 off=0x%X stride=%u size=%u type=%u -> (%g, %g, %g, %g)\n",
            a->offset, a->stride, a->size, a->type,
            v[0], v[1], v[2], v[3]);   /* all four: masking by `size` hid whether w survived */
}

static void vp_attrs_dbg(const rsx_state* state)
{
    if (!env_on("VP_ATTRS", &s_env_vp_attrs)) return;
    /* VP_ATTRS_FP=<hex shader_program>: dump only the draws that use one
     * fragment program. Without it the first six draws are whatever the frame
     * happens to start with, which is never the mesh being investigated. */
    { static const char* e = (const char*)1; static u32 want = 0;
      if (e == (const char*)1) { e = getenv("VP_ATTRS_FP");
          want = e ? (u32)strtoul(e, NULL, 0) : 0; }
      if (want && (!state || state->shader_program != want)) return; }
    /* Dedupe by the set of enabled attributes rather than printing the first
     * few draws: one fragment program can be used by meshes with different
     * vertex layouts, and a mesh missing an attribute takes the constant
     * register instead -- which is exactly the case worth seeing. */
    { u32 mask = 0;
      for (int i = 0; i < 16; i++) if (state->vertex_attribs[i].enabled) mask |= 1u << i;
      static u32 seen[16]; static int ns = 0;
      for (int i = 0; i < ns; i++) if (seen[i] == mask) return;
      if (ns >= 16) return;
      seen[ns++] = mask; }
    fprintf(stderr, "[VPATTR] --- fp=0x%X ---%c", state->shader_program, 10);
    fprintf(stderr, "[VPATTR] divider_op=0x%08X\n", state->frequency_divider_op);
    for (int i = 0; i < 16; i++) {
        const rsx_vertex_attrib* a = &state->vertex_attribs[i];
        if (a->enabled) fprintf(stderr, "[VPATTR] a%d off=0x%X stride=%u size=%u type=%u freq=%u fmt=0x%08X\n",
                                i, a->offset, a->stride, a->size, a->type, a->frequency, a->format);
    }
    /* VP_ATTRS_DUMP=<attr>:<n>: read n entries of that attribute straight out of
     * guest memory. Answers "did the guest write these values, or did our fetch
     * mangle them" without inferring it from the rendered image. */
    { const char* e = getenv("VP_ATTRS_DUMP"); if (!e) return;
      int ai = 0, cnt = 8; sscanf(e, "%d:%d", &ai, &cnt);
      const rsx_vertex_attrib* a = &state->vertex_attribs[ai];
      if (!a->enabled || !a->stride) return;
      extern uint8_t* vm_base;
      extern u32 cellGcmResolveLocated(int, u32);
      u32 nbad = 0, nzero = 0;
      for (int v = 0; v < cnt; v++) {
          u32 aoff = (a->offset & 0x7FFFFFFFu) + (u32)v * a->stride;
          const u8* q = vm_base + ((a->offset & 0x80000000u)
                        ? cellGcmResolveLocated(0, aoff) : cellGcmResolveLocated(1, aoff));
          /* Also read the same offset through the OTHER context-DMA. An array
           * the guest put in main memory but whose offset we resolve as LOCAL
           * reads as untouched VRAM, i.e. all zeros -- indistinguishable from
           * "the producer never ran". */
          if (v == 0) {
              u32 la = cellGcmResolveLocated(1, aoff), ma = cellGcmResolveLocated(0, aoff);
              const u8* lp = vm_base + la; const u8* mp = vm_base + ma;
              const u8* rp = vm_base + (a->offset & 0x7FFFFFFFu);   /* raw, unresolved */
              fprintf(stderr, "[VPDUMP] a%d off=0x%X  LOCAL@0x%X=(%g,%g,%g)  MAIN@0x%X=(%g,%g,%g)"
                              "  RAW@0x%X=(%g,%g,%g)%c",
                      ai, aoff, la, rsx_rd_bef(lp), rsx_rd_bef(lp+4), rsx_rd_bef(lp+8),
                      ma, rsx_rd_bef(mp), rsx_rd_bef(mp+4), rsx_rd_bef(mp+8),
                      (a->offset & 0x7FFFFFFFu), rsx_rd_bef(rp), rsx_rd_bef(rp+4), rsx_rd_bef(rp+8), 10);
          }
          u32 nc = a->size ? a->size : 3; if (nc > 3) nc = 3;
          float f[3] = {0,0,0};
          for (u32 k = 0; k < nc; k++) f[k] = rsx_rd_bef(q + k * 4);
          if (v < 12)
              fprintf(stderr, "[VPDUMP] a%d[%d] = (%g, %g, %g)%c", ai, v, f[0], f[1], f[2], 10);
          int allz = 1; for (u32 k = 0; k < nc; k++) if (f[k] != 0.f) allz = 0;
          if (allz) nzero++;
          else if (f[2] < -0.9f && f[0] > -0.1f && f[0] < 0.1f) nbad++;
      }
      fprintf(stderr, "[VPDUMP] a%d over %d verts: %u zero, %u near (0,0,-1)%c",
              ai, cnt, nzero, nbad, 10);
      /* How many entries differ from the first? An all-identical position array
       * is a degenerate mesh: it rasterizes nothing, which looks the same as
       * "the draw never happened". */
      { float f0[3]; u32 o0 = (a->offset & 0x7FFFFFFFu);
        const u8* q0 = vm_base + ((a->offset & 0x80000000u)
                       ? cellGcmResolveLocated(0, o0) : cellGcmResolveLocated(1, o0));
        for (int k = 0; k < 3; k++) f0[k] = rsx_rd_bef(q0 + k * 4);
        u32 diff = 0;
        for (int v = 1; v < cnt; v++) {
            u32 ao = o0 + (u32)v * a->stride;
            const u8* q = vm_base + ((a->offset & 0x80000000u)
                          ? cellGcmResolveLocated(0, ao) : cellGcmResolveLocated(1, ao));
            for (int k = 0; k < 3; k++)
                if (rsx_rd_bef(q + k * 4) != f0[k]) { diff++; break; }
        }
        fprintf(stderr, "[VPDUMP] a%d: %u/%d entries differ from entry 0 (%g,%g,%g)%c",
                ai, diff, cnt, f0[0], f0[1], f0[2], 10);
        /* Extent: an isosurface with little fluid is a speck, and a speck that
         * rasterizes nothing is correct, not a bug. */
        { float lo[3] = {1e30f,1e30f,1e30f}, hi[3] = {-1e30f,-1e30f,-1e30f};
          for (int v = 0; v < cnt; v++) {
              u32 ao = o0 + (u32)v * a->stride;
              const u8* q = vm_base + ((a->offset & 0x80000000u)
                            ? cellGcmResolveLocated(0, ao) : cellGcmResolveLocated(1, ao));
              for (int k = 0; k < 3; k++) { float f = rsx_rd_bef(q + k * 4);
                  if (f < lo[k]) lo[k] = f; if (f > hi[k]) hi[k] = f; } }
          u32 nnan = 0, nfin = 0;
          for (int v = 0; v < cnt; v++) {
              u32 ao = o0 + (u32)v * a->stride;
              const u8* q = vm_base + ((a->offset & 0x80000000u)
                            ? cellGcmResolveLocated(0, ao) : cellGcmResolveLocated(1, ao));
              int bad = 0;
              for (int k = 0; k < 3; k++) { float f = rsx_rd_bef(q + k * 4);
                  if (!(f == f) || f > 1e30f || f < -1e30f) bad = 1; }
              if (bad) nnan++; else nfin++;
          }
          fprintf(stderr, "[VPDUMP] a%d extent x[%g..%g] y[%g..%g] z[%g..%g]"
                          "  finite=%u nan/inf=%u%c",
                  ai, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], nfin, nnan, 10); } } }
}

#if !defined(__F16C__)
static float s_lut_sf[65536];
#endif
static float s_lut_ub[256];
static int   s_vtx_luts_ready = 0;

static void vtx_luts_init(void)
{
    if (s_vtx_luts_ready) return;
#if !defined(__F16C__)
    for (u32 raw_le = 0; raw_le < 65536u; raw_le++) {
        u16 be = (u16)(((raw_le & 0xFFu) << 8) | (raw_le >> 8));
        u32 sgn = (be >> 15) & 1u, exp = (be >> 10) & 0x1Fu, man = be & 0x3FFu, f;
        if (exp == 0)       f = sgn << 31;
        else if (exp == 31) f = (sgn << 31) | 0x7F800000u | (man << 13);
        else                f = (sgn << 31) | ((exp - 15u + 127u) << 23) | (man << 13);
        memcpy(&s_lut_sf[raw_le], &f, 4);
    }
#endif
    for (u32 b = 0; b < 256u; b++) s_lut_ub[b] = (float)b / 255.0f;
    s_vtx_luts_ready = 1;
}

static inline u32 vp_vs_input_mask(int vs_idx)
{
    if (vs_idx >= 0 && vs_idx < s_d3d.vp_vs_n && s_d3d.vp_vs[vs_idx].input_mask)
        return s_d3d.vp_vs[vs_idx].input_mask;
    return 0xFFFFu;
}

typedef struct {
    int       ai;
    int       is_local;
    u32       raw_base;
    u32       base_page;
    const u8* fast_ptr;
    u32       stride;
    u32       type;
    u32       size;
    int       freq_plain;
    u32       freq;
    int       freq_mod;
} FastAttr;

static void vp_prep_fast_attrs(const rsx_state* state, VPSlot tmpl[16],
                               FastAttr attrs[16], int* out_en_cnt,
                               u64* out_sig, u32 attr_mask)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!s_vtx_luts_ready) vtx_luts_init();
    int en_cnt = 0;
    const u32 base_off = state->vertex_data_base_offset;
    static int s_nofreq = -1;
    if (s_nofreq < 0) s_nofreq = getenv("VP_NOFREQ") ? 1 : 0;
    u64 sig = 14695981039346656037ULL;
    sig = (sig ^ base_off) * 1099511628211ULL;
    for (int i = 0; i < 16; i++) {
        tmpl[i].v[0] = state->vertex_data4f[i][0];
        tmpl[i].v[1] = state->vertex_data4f[i][1];
        tmpl[i].v[2] = state->vertex_data4f[i][2];
        tmpl[i].v[3] = state->vertex_data4f[i][3];
        const rsx_vertex_attrib* a = &state->vertex_attribs[i];
        if (a->enabled && a->stride) {
            const int is_local   = !(a->offset & 0x80000000u);
            const u32 raw_base   = (a->offset & 0x7FFFFFFFu) + base_off;
            const u32 sz         = a->size ? (a->size > 4 ? 4u : a->size) : 4u;
            const int freq_mod   = (int)((state->frequency_divider_op >> i) & 1u);
            const u32 freq       = a->frequency;
            const int freq_plain = s_nofreq || (freq == 0 || (freq == 1 && !freq_mod));
            if (sz < 4) tmpl[i].v[3] = 1.0f;
            if (sz < 3) tmpl[i].v[2] = 0.0f;
            if (sz < 2) tmpl[i].v[1] = 0.0f;
            if (out_sig) {
                u64 w0 = ((u64)i << 56) | ((u64)is_local << 55) |
                         ((u64)a->type << 48) | ((u64)sz << 44) |
                         ((u64)freq_plain << 43) | ((u64)freq_mod << 42) |
                         (u64)raw_base;
                u64 w1 = ((u64)a->stride << 32) | (u64)freq;
                sig = (sig ^ w0) * 1099511628211ULL;
                sig = (sig ^ w1) * 1099511628211ULL;
            }
            if (attr_mask & (1u << i)) {
                FastAttr* fa = &attrs[en_cnt++];
                fa->ai         = i;
                fa->is_local   = is_local;
                fa->raw_base   = raw_base;
                fa->base_page  = raw_base >> 20;
                fa->fast_ptr   = vm_base + cellGcmResolveLocated(is_local, raw_base);
                fa->stride     = a->stride;
                fa->type       = a->type;
                fa->size       = sz;
                fa->freq_mod   = freq_mod;
                fa->freq       = freq;
                fa->freq_plain = freq_plain;
            }
        }
    }
    if (out_sig) {
        const u64* tp = (const u64*)tmpl;
        for (int i = 0; i < 32; i++) sig = (sig ^ tp[i]) * 1099511628211ULL;
        *out_sig = sig ? sig : 1ULL;
    }
    *out_en_cnt = en_cnt;
}

static inline void vp_copy256(void* dst, const void* src)
{
#ifdef __AVX2__
    const float* s = (const float*)src;
    float* d = (float*)dst;
    __m256 r0 = _mm256_loadu_ps(s +  0); __m256 r1 = _mm256_loadu_ps(s +  8);
    __m256 r2 = _mm256_loadu_ps(s + 16); __m256 r3 = _mm256_loadu_ps(s + 24);
    __m256 r4 = _mm256_loadu_ps(s + 32); __m256 r5 = _mm256_loadu_ps(s + 40);
    __m256 r6 = _mm256_loadu_ps(s + 48); __m256 r7 = _mm256_loadu_ps(s + 56);
    _mm256_storeu_ps(d +  0, r0); _mm256_storeu_ps(d +  8, r1);
    _mm256_storeu_ps(d + 16, r2); _mm256_storeu_ps(d + 24, r3);
    _mm256_storeu_ps(d + 32, r4); _mm256_storeu_ps(d + 40, r5);
    _mm256_storeu_ps(d + 48, r6); _mm256_storeu_ps(d + 56, r7);
#else
    memcpy(dst, src, 256);
#endif
}

static inline void vp_fetch_fast(const uint8_t* vm_base,
                                 const VPSlot tmpl[16],
                                 const FastAttr* attrs, int en_cnt,
                                 u32 ix, VPSlot tmp[16])
{
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    vp_copy256(tmp, tmpl);
    if (s_vs_on > 0) s_vs.conv++;
    for (int e = 0; e < en_cnt; e++) {
        const FastAttr* fa = &attrs[e];
        const u32 ei = fa->freq_plain ? ix : (fa->freq_mod ? (ix % fa->freq) : (ix / fa->freq));
        const u32 delta = ei * fa->stride;
        const u32 off = fa->raw_base + delta;
        const u8* p = (fa->is_local || (off >> 20) == fa->base_page)
            ? (fa->fast_ptr + delta)
            : (vm_base + cellGcmResolveLocated(0, off));
        float* out = tmp[fa->ai].v;
        const u32 sz = fa->size;
        switch (fa->type) {
        case 1: /* S1: s16 normalized [-1,1] */
#ifdef __SSE4_1__
            if (sz == 4) {
                __m128i v = _mm_loadl_epi64((const __m128i*)p);
                v = _mm_shuffle_epi8(v, _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, -1,-1,-1,-1, -1,-1,-1,-1));
                __m128i v32 = _mm_cvtepi16_epi32(v);
                __m128 fv = _mm_mul_ps(_mm_cvtepi32_ps(v32), _mm_set1_ps(1.0f / 32767.0f));
                _mm_storeu_ps(out, fv);
                break;
            }
#endif
            for (u32 c = 0; c < sz; c++) {
                u16 raw; memcpy(&raw, p + c * 2, 2);
                out[c] = (float)(s16)__builtin_bswap16(raw) * (1.0f / 32767.0f);
            }
            break;
        case 2: /* F: float32 BE */
#ifdef __SSE4_1__
            if (sz == 4) {
                __m128i v = _mm_loadu_si128((const __m128i*)p);
                v = _mm_shuffle_epi8(v, _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12));
                _mm_storeu_si128((__m128i*)out, v);
                break;
            }
#endif
            for (u32 c = 0; c < sz; c++) {
                u32 w; memcpy(&w, p + c * 4, 4);
                w = __builtin_bswap32(w);
                memcpy(&out[c], &w, 4);
            }
            break;
        case 3: /* SF: half float BE */
#ifdef __F16C__
            if (sz == 4) {
                __m128i v = _mm_loadl_epi64((const __m128i*)p);
                v = _mm_shuffle_epi8(v, _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, -1,-1,-1,-1, -1,-1,-1,-1));
                __m128 fv = _mm_cvtph_ps(v);
                _mm_storeu_ps(out, fv);
                break;
            } else {
                u16 h[4] = {0, 0, 0, 0};
                for (u32 c = 0; c < sz; c++) {
                    u16 raw; memcpy(&raw, p + c * 2, 2);
                    h[c] = __builtin_bswap16(raw);
                }
                float tmp4[4];
                _mm_storeu_ps(tmp4, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)h)));
                for (u32 c = 0; c < sz; c++) out[c] = tmp4[c];
                break;
            }
#else
            for (u32 c = 0; c < sz; c++) {
                u16 raw_le; memcpy(&raw_le, p + c * 2, 2);
                out[c] = s_lut_sf[raw_le];
            }
            break;
#endif
        case 4: /* UB: u8 normalized [0,1] */
            for (u32 c = 0; c < sz; c++) out[c] = s_lut_ub[p[c]];
            break;
        case 5: /* S32K: s16 integer */
            for (u32 c = 0; c < sz; c++) {
                u16 raw; memcpy(&raw, p + c * 2, 2);
                out[c] = (float)(s16)__builtin_bswap16(raw);
            }
            break;
        case 6: /* CMP: packed 11-11-10 signed normalized */
            {
                u32 w; memcpy(&w, p, 4); w = __builtin_bswap32(w);
                s32 x = (s32)(w << 21) >> 21;
                s32 y = (s32)(w << 10) >> 21;
                s32 z = (s32)w >> 22;
                out[0] = (float)x * (1.0f / 1023.0f);
                out[1] = (float)y * (1.0f / 1023.0f);
                out[2] = (float)z * (1.0f / 511.0f);
                out[3] = 1.0f;
            }
            break;
        case 7: /* UB256: u8 unnormalized */
            for (u32 c = 0; c < sz; c++) out[c] = (float)p[c];
            break;
        default:
            for (u32 c = 0; c < sz; c++) {
                u32 w; memcpy(&w, p + c * 4, 4);
                w = __builtin_bswap32(w);
                memcpy(&out[c], &w, 4);
            }
            break;
        }
    }
}

typedef struct {
    u32 ai;
    u32 ea_start;
    u32 ea_end;
    u32 min_ei;
    u32 stride;
    u32 type;
    u32 sz;
    u32 fm;
    u32 freq;
    int is_local;
} GfAttrSpan;

typedef struct {
    u32 ea_start;
    u32 ea_end;
    u32 dst_off;
    int is_local;
} GfMergedSpan;

static int gf_stage_attrs(const rsx_state* state, u32 attr_mask,
                          u32 min_ix, u32 max_ix, u32 draw_count,
                          u32* out_desc_slot,
                          const VPSlot* pre_tmpl,
                          const FastAttr* pre_attrs, int pre_en_cnt)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.gf_enabled || !s_d3d.gf_raw_vb_mapped ||
        !s_d3d.gf_desc_cb_mapped || min_ix > max_ix ||
        s_d3d.gf_desc_count >= MAX_DRAWS)
        return 0;

    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    if (pre_attrs && pre_tmpl) {
        memcpy(tmpl, pre_tmpl, sizeof tmpl);
        for (int e = 0; e < pre_en_cnt; e++) {
            if (attr_mask & (1u << pre_attrs[e].ai))
                attrs[en_cnt++] = pre_attrs[e];
        }
    } else {
        vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    }

    GfAttrSpan spans[16];
    int nspans = 0;
    for (int e = 0; e < en_cnt; e++) {
        const FastAttr* fa = &attrs[e];
        if (fa->stride == 0u || fa->stride >= 4096u) return 0;

        u32 fm = 0u, min_ei = min_ix, max_ei = max_ix;
        if (!fa->freq_plain) {
            if (fa->freq == 0u) return 0;
            if (fa->freq_mod) {
                fm = 2u;
                if (max_ix < fa->freq) {
                    min_ei = min_ix;
                    max_ei = max_ix;
                } else {
                    min_ei = 0u;
                    max_ei = fa->freq - 1u;
                }
            } else {
                fm = 1u;
                min_ei = min_ix / fa->freq;
                max_ei = max_ix / fa->freq;
            }
        }
        u32 attr_bytes;
        switch (fa->type) {
        case 1: case 3: case 5: attr_bytes = fa->size * 2u; break;
        case 4: case 7:         attr_bytes = fa->size; break;
        case 6:                 attr_bytes = 4u; break;
        default:                attr_bytes = fa->size * 4u; break;
        }
        const u64 r_start_64 = (u64)fa->raw_base + (u64)min_ei * (u64)fa->stride;
        const u64 r_span_64  = (u64)(max_ei - min_ei) * (u64)fa->stride + (u64)attr_bytes;
        if (r_span_64 == 0ull || r_span_64 > (4ull * 1024ull * 1024ull) ||
            r_start_64 + r_span_64 > 0xFFFFFFFFull)
            return 0;
        if (r_span_64 > 65536ull && r_span_64 > (u64)draw_count * 256ull)
            return 0;

        const u32 r_start = (u32)r_start_64;
        const u32 r_end   = (u32)(r_start_64 + r_span_64 - 1ull);
        const u32 ea0     = (fa->is_local || (r_start >> 20) == fa->base_page)
            ? ((u32)(fa->fast_ptr - vm_base) + (r_start - fa->raw_base))
            : cellGcmResolveLocated(0, r_start);
        if (!fa->is_local) {
            const u32 p0 = r_start >> 20, p1 = r_end >> 20;
            if (p0 != p1) {
                for (u32 pg = p0 + 1u; pg <= p1; pg++) {
                    const u32 expect = (ea0 & ~0xFFFFFu) + ((pg - p0) << 20);
                    if (cellGcmResolveLocated(0, pg << 20) != expect)
                        return 0;
                }
            }
        }

        GfAttrSpan* sp = &spans[nspans++];
        sp->ai       = (u32)fa->ai;
        sp->ea_start = ea0;
        sp->ea_end   = ea0 + (u32)r_span_64;
        sp->min_ei   = min_ei;
        sp->stride   = fa->stride;
        sp->type     = fa->type;
        sp->sz       = fa->size;
        sp->fm       = fm;
        sp->freq     = fa->freq;
        sp->is_local = fa->is_local;
    }

    for (int i = 1; i < nspans; i++) {
        GfAttrSpan key = spans[i];
        int j = i - 1;
        while (j >= 0 && spans[j].ea_start > key.ea_start) {
            spans[j + 1] = spans[j];
            j--;
        }
        spans[j + 1] = key;
    }

    GfMergedSpan merged[16];
    int span_to_m[16];
    int nm = 0;
    for (int i = 0; i < nspans; i++) {
        const GfAttrSpan* sp = &spans[i];
        if (nm > 0) {
            GfMergedSpan* cur = &merged[nm - 1];
            if (sp->is_local == cur->is_local &&
                sp->ea_start <= cur->ea_end + 256u &&
                ((sp->ea_start <= cur->ea_end) || ((cur->ea_end >> 20) == (sp->ea_start >> 20)))) {
                if (sp->ea_end > cur->ea_end) cur->ea_end = sp->ea_end;
                span_to_m[i] = nm - 1;
                continue;
            }
        }
        merged[nm].ea_start = sp->ea_start;
        merged[nm].ea_end   = sp->ea_end;
        merged[nm].dst_off  = 0u;
        merged[nm].is_local = sp->is_local;
        span_to_m[i] = nm++;
    }

    u32 sim_off = s_d3d.gf_raw_offset;
    for (int m = 0; m < nm; m++) {
        sim_off = (sim_off + 3u) & ~3u;
        const u32 len = merged[m].ea_end - merged[m].ea_start;
        if ((u64)sim_off + (u64)len + 8ull > (u64)GF_RAW_MAX_BYTES)
            return 0;
        merged[m].dst_off = sim_off;
        sim_off = (sim_off + len + 7u) & ~3u;
    }

    u8* raw_dst = s_d3d.gf_raw_vb_mapped + (u64)s_d3d.vp_parity * GF_RAW_MAX_BYTES;
    u64 copied = 0;
    for (int m = 0; m < nm; m++) {
        const u32 len = merged[m].ea_end - merged[m].ea_start;
        memcpy(raw_dst + merged[m].dst_off, vm_base + merged[m].ea_start, len);
        memset(raw_dst + merged[m].dst_off + len, 0, 4);
        copied += len;
    }
    s_d3d.gf_raw_offset = sim_off;

    GPUVtxDesc desc;
    memset(&desc, 0, sizeof desc);
    memcpy(desc.def, tmpl, sizeof(desc.def));
    for (int i = 0; i < nspans; i++) {
        const GfAttrSpan* sp = &spans[i];
        const GfMergedSpan* mp = &merged[span_to_m[i]];
        desc.attr[sp->ai][0] = mp->dst_off + (sp->ea_start - mp->ea_start);
        desc.attr[sp->ai][1] = (sp->stride & 0xFFFu) | ((sp->type & 15u) << 12) |
                               ((sp->sz & 15u) << 16) | ((sp->fm & 3u) << 20);
        desc.attr[sp->ai][2] = sp->freq;
        desc.attr[sp->ai][3] = sp->min_ei;
    }

    const u32 slot = s_d3d.gf_desc_count++;
    memcpy(s_d3d.gf_desc_cb_mapped
           + (u64)s_d3d.vp_parity * MAX_DRAWS * GF_DESC_STRIDE
           + (u64)slot * GF_DESC_STRIDE,
           &desc, sizeof desc);
    *out_desc_slot = slot;
    s_perf_gf_draws++;
    s_perf_gf_bytes += copied;
    return 1;
}

static u32 gf_upload_indexed(const rsx_state* state, u32 primitive, u32 first, u32 count,
                             u32 attr_mask, u32* out_desc_slot, u32* out_ib0, u8* out_ib16,
                             const VPSlot* pre_tmpl,
                             const FastAttr* pre_attrs, int pre_en_cnt, u32 pre_idx_ea)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (out_ib16) *out_ib16 = 0u;
    if (!state || !vm_base || !s_d3d.gf_enabled || !s_d3d.vp_ib_mapped) return 0;
    if (!state->vertex_attribs[0].enabled || !count) return 0;

    const int local = ((state->index_array_dma & 0xF) == 0);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    const int rst_en = state->restart_index_enable;
    const u32 rst_ix = state->restart_index;
    const int use_ib16 = (out_ib16 && d3d12_ib16_enabled() &&
                          primitive == RSX_PRIMITIVE_TRIANGLES &&
                          sixteen && !rst_en && base_ix == 0u);

    if (use_ib16) {
        const u32 slots_needed = (count + 1u) >> 1;
        if (!slots_needed || s_d3d.vp_ib_offset + slots_needed > VP_MAX_INDICES) return 0;
        const u32 idx_ea = (pre_idx_ea != 0xFFFFFFFFu)
            ? pre_idx_ea
            : cellGcmResolveLocated(local, state->index_array_offset);
        const u8* ip2 = vm_base + idx_ea + (u64)first * 2u;
        u16* ib16_dst = (u16*)((u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset);

        double _tv = perf_on() ? perf_now() : 0.0;
        u32 min_ix = 0xFFFFFFFFu, max_ix = 0u;
        u32 k = 0;
#if defined(__AVX2__)
        if (count >= 16u) {
            const __m256i v_bswap16 = _mm256_setr_epi8(
                1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14,
                1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
            __m256i v_min16 = _mm256_set1_epi16(-1);
            __m256i v_max16 = _mm256_setzero_si256();
            for (; k + 16u <= count; k += 16u) {
                __m256i raw = _mm256_loadu_si256((const __m256i*)(ip2 + (u64)k * 2u));
                __m256i swz = _mm256_shuffle_epi8(raw, v_bswap16);
                v_min16 = _mm256_min_epu16(v_min16, swz);
                v_max16 = _mm256_max_epu16(v_max16, swz);
                _mm256_storeu_si256((__m256i*)(ib16_dst + k), swz);
            }
            u16 tmin[16], tmax[16];
            _mm256_storeu_si256((__m256i*)tmin, v_min16);
            _mm256_storeu_si256((__m256i*)tmax, v_max16);
            for (int i = 0; i < 16; i++) {
                if ((u32)tmin[i] < min_ix) min_ix = (u32)tmin[i];
                if ((u32)tmax[i] > max_ix) max_ix = (u32)tmax[i];
            }
        }
#endif
        for (; k < count; k++) {
            u16 raw_le;
            memcpy(&raw_le, ip2 + (u64)k * 2u, 2);
            const u16 ix = __builtin_bswap16(raw_le);
            if ((u32)ix < min_ix) min_ix = (u32)ix;
            if ((u32)ix > max_ix) max_ix = (u32)ix;
            ib16_dst[k] = ix;
        }
        if (count & 1u) ib16_dst[count] = 0u;
        if (min_ix > max_ix) return 0;
        if (!gf_stage_attrs(state, attr_mask, min_ix, max_ix, count, out_desc_slot, pre_tmpl, pre_attrs, pre_en_cnt))
            return 0;
        *out_ib0 = s_d3d.vp_ib_offset * 2u;
        *out_ib16 = 1u;
        s_d3d.vp_ib_offset += slots_needed;
        if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += count; }
        return count;
    }

    u32 max_out_ix = 0;
    if (primitive == RSX_PRIMITIVE_TRIANGLES) {
        max_out_ix = count;
    } else if (primitive == RSX_PRIMITIVE_TRIANGLE_STRIP ||
               primitive == RSX_PRIMITIVE_TRIANGLE_FAN ||
               primitive == RSX_PRIMITIVE_POLYGON) {
        if (count < 3u) return 0;
        max_out_ix = (count - 2u) * 3u;
    } else if (primitive == RSX_PRIMITIVE_QUADS) {
        if (count < 4u) return 0;
        max_out_ix = (count / 4u) * 6u;
    } else {
        return 0;
    }
    if (!max_out_ix || s_d3d.vp_ib_offset + max_out_ix > VP_MAX_INDICES) return 0;

    u32* ib_dst = (u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset;

    const u32 idx_ea = (pre_idx_ea != 0xFFFFFFFFu)
        ? pre_idx_ea
        : cellGcmResolveLocated(local, state->index_array_offset);
    const u8* ip = vm_base + idx_ea;

    double _tv = perf_on() ? perf_now() : 0.0;
    u32 min_ix = 0xFFFFFFFFu, max_ix = 0u, out_ix = 0u;

    if (primitive == RSX_PRIMITIVE_TRIANGLES) {
        if (sixteen && !rst_en) {
            const u8* ip2 = ip + (u64)first * 2u;
            u32 k = 0;
#if defined(__AVX2__)
            if (count >= 16u) {
                const __m256i v_bswap16 = _mm256_setr_epi8(
                    1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14,
                    1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
                const __m256i v_base = _mm256_set1_epi32((int)base_ix);
                __m256i v_min = _mm256_set1_epi32(-1);
                __m256i v_max = _mm256_setzero_si256();
                for (; k + 16u <= count; k += 16u) {
                    __m256i raw = _mm256_loadu_si256((const __m256i*)(ip2 + (u64)k * 2u));
                    __m256i swz = _mm256_shuffle_epi8(raw, v_bswap16);
                    __m256i lo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(swz)), v_base);
                    __m256i hi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(swz, 1)), v_base);
                    v_min = _mm256_min_epu32(v_min, _mm256_min_epu32(lo, hi));
                    v_max = _mm256_max_epu32(v_max, _mm256_max_epu32(lo, hi));
                    _mm256_storeu_si256((__m256i*)(ib_dst + k), lo);
                    _mm256_storeu_si256((__m256i*)(ib_dst + k + 8u), hi);
                }
                u32 tmin[8], tmax[8];
                _mm256_storeu_si256((__m256i*)tmin, v_min);
                _mm256_storeu_si256((__m256i*)tmax, v_max);
                for (int i = 0; i < 8; i++) {
                    if (tmin[i] < min_ix) min_ix = tmin[i];
                    if (tmax[i] > max_ix) max_ix = tmax[i];
                }
            }
#endif
            for (; k < count; k++) {
                u16 raw_le;
                memcpy(&raw_le, ip2 + (u64)k * 2u, 2);
                const u32 ix = (u32)__builtin_bswap16(raw_le) + base_ix;
                if (ix < min_ix) min_ix = ix;
                if (ix > max_ix) max_ix = ix;
                ib_dst[k] = ix;
            }
        } else if (!sixteen && !rst_en) {
            const u8* ip4 = ip + (u64)first * 4u;
            u32 k = 0;
#if defined(__AVX2__)
            if (count >= 8u) {
                const __m256i v_bswap32 = _mm256_setr_epi8(
                    3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
                    3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
                const __m256i v_base = _mm256_set1_epi32((int)base_ix);
                __m256i v_min = _mm256_set1_epi32(-1);
                __m256i v_max = _mm256_setzero_si256();
                for (; k + 8u <= count; k += 8u) {
                    __m256i raw = _mm256_loadu_si256((const __m256i*)(ip4 + (u64)k * 4u));
                    __m256i ixv = _mm256_add_epi32(_mm256_shuffle_epi8(raw, v_bswap32), v_base);
                    v_min = _mm256_min_epu32(v_min, ixv);
                    v_max = _mm256_max_epu32(v_max, ixv);
                    _mm256_storeu_si256((__m256i*)(ib_dst + k), ixv);
                }
                u32 tmin[8], tmax[8];
                _mm256_storeu_si256((__m256i*)tmin, v_min);
                _mm256_storeu_si256((__m256i*)tmax, v_max);
                for (int i = 0; i < 8; i++) {
                    if (tmin[i] < min_ix) min_ix = tmin[i];
                    if (tmax[i] > max_ix) max_ix = tmax[i];
                }
            }
#endif
            for (; k < count; k++) {
                u32 raw_le;
                memcpy(&raw_le, ip4 + (u64)k * 4u, 4);
                const u32 ix = __builtin_bswap32(raw_le) + base_ix;
                if (ix < min_ix) min_ix = ix;
                if (ix > max_ix) max_ix = ix;
                ib_dst[k] = ix;
            }
        } else {
            for (u32 k = 0; k < count; k++) {
                const u32 kk = first + k;
                const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                           : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                              ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
                const u32 ix = (rst_en && raw_ix == rst_ix) ? 0u : (raw_ix + base_ix);
                if (ix < min_ix) min_ix = ix;
                if (ix > max_ix) max_ix = ix;
                ib_dst[k] = ix;
            }
        }
        out_ix = count;
    } else if (primitive == RSX_PRIMITIVE_QUADS) {
        const u32 quads = count / 4u;
        for (u32 q = 0; q < quads; q++) {
            u32 s[4];
            for (u32 k = 0; k < 4u; k++) {
                const u32 kk = first + q * 4u + k;
                const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                           : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                              ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
                const u32 ix = raw_ix + base_ix;
                if (ix < min_ix) min_ix = ix;
                if (ix > max_ix) max_ix = ix;
                s[k] = ix;
            }
            ib_dst[q * 6u + 0] = s[0]; ib_dst[q * 6u + 1] = s[1]; ib_dst[q * 6u + 2] = s[2];
            ib_dst[q * 6u + 3] = s[0]; ib_dst[q * 6u + 4] = s[2]; ib_dst[q * 6u + 5] = s[3];
        }
        out_ix = quads * 6u;
    } else {
        const int fan = (primitive != RSX_PRIMITIVE_TRIANGLE_STRIP);
        u32 run = 0, s0 = 0, s1 = 0;
        for (u32 k = 0; k < count; k++) {
            const u32 kk = first + k;
            const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                       : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                          ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
            if (rst_en && raw_ix == rst_ix) { run = 0; continue; }
            const u32 ix = raw_ix + base_ix;
            if (run == 0) { s0 = ix; run = 1; }
            else if (run == 1) { s1 = ix; run = 2; }
            else {
                const u32 s2 = ix;
                if (s0 != s1 && s1 != s2 && s0 != s2) {
                    if (s0 < min_ix) min_ix = s0;
                    if (s0 > max_ix) max_ix = s0;
                    if (s1 < min_ix) min_ix = s1;
                    if (s1 > max_ix) max_ix = s1;
                    if (s2 < min_ix) min_ix = s2;
                    if (s2 > max_ix) max_ix = s2;
                    if (!fan && ((run - 2u) & 1u)) {
                        ib_dst[out_ix + 0] = s0; ib_dst[out_ix + 1] = s2; ib_dst[out_ix + 2] = s1;
                    } else {
                        ib_dst[out_ix + 0] = s0; ib_dst[out_ix + 1] = s1; ib_dst[out_ix + 2] = s2;
                    }
                    out_ix += 3u;
                }
                if (!fan) s0 = s1;
                s1 = s2;
                run++;
            }
        }
    }

    if (out_ix == 0u || min_ix > max_ix) return 0;
    if (!gf_stage_attrs(state, attr_mask, min_ix, max_ix, count, out_desc_slot, pre_tmpl, pre_attrs, pre_en_cnt))
        return 0;

    *out_ib0 = s_d3d.vp_ib_offset;
    s_d3d.vp_ib_offset += out_ix;
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += count; }
    return out_ix;
}

static u32 gf_upload_arrays(const rsx_state* state, u32 primitive, u32 first, u32 count,
                            u32 attr_mask, u32* out_desc_slot, int* out_indexed, u32* out_ib0)
{
    extern uint8_t* vm_base;
    if (!state || !vm_base || !s_d3d.gf_enabled || !state->vertex_attribs[0].enabled || !count)
        return 0;

    double _tv = perf_on() ? perf_now() : 0.0;
    if (primitive == RSX_PRIMITIVE_TRIANGLES) {
        if (!gf_stage_attrs(state, attr_mask, first, first + count - 1u, count, out_desc_slot, NULL, NULL, 0))
            return 0;
        *out_indexed = 0;
        *out_ib0 = 0u;
        if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += count; }
        return count;
    }

    if (!s_d3d.vp_ib_mapped) return 0;
    u32 out_ix = 0u, used_v = 0u;
    if (primitive == RSX_PRIMITIVE_QUADS) {
        u32 quads = count / 4u;
        out_ix = quads * 6u;
        used_v = quads * 4u;
    } else if (primitive == RSX_PRIMITIVE_TRIANGLE_STRIP ||
               primitive == RSX_PRIMITIVE_TRIANGLE_FAN ||
               primitive == RSX_PRIMITIVE_POLYGON) {
        if (count < 3u) return 0;
        out_ix = (count - 2u) * 3u;
        used_v = count;
    } else if (primitive == RSX_PRIMITIVE_QUAD_STRIP) {
        if (count < 4u) return 0;
        u32 quads = (count - 2u) / 2u;
        out_ix = quads * 6u;
        used_v = quads * 2u + 2u;
    } else {
        return 0;
    }
    if (!out_ix || !used_v || s_d3d.vp_ib_offset + out_ix > VP_MAX_INDICES) return 0;

    u32* ib_dst = (u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset;
    if (!gf_stage_attrs(state, attr_mask, first, first + used_v - 1u, used_v, out_desc_slot, NULL, NULL, 0))
        return 0;

    if (primitive == RSX_PRIMITIVE_QUADS) {
        u32 quads = count / 4u;
        for (u32 q = 0; q < quads; q++) {
            u32 b = first + q * 4u;
            ib_dst[q * 6u + 0] = b + 0u; ib_dst[q * 6u + 1] = b + 1u; ib_dst[q * 6u + 2] = b + 2u;
            ib_dst[q * 6u + 3] = b + 0u; ib_dst[q * 6u + 4] = b + 2u; ib_dst[q * 6u + 5] = b + 3u;
        }
    } else if (primitive == RSX_PRIMITIVE_QUAD_STRIP) {
        u32 quads = (count - 2u) / 2u;
        for (u32 q = 0; q < quads; q++) {
            u32 b = first + q * 2u;
            ib_dst[q * 6u + 0] = b + 0u; ib_dst[q * 6u + 1] = b + 1u; ib_dst[q * 6u + 2] = b + 3u;
            ib_dst[q * 6u + 3] = b + 0u; ib_dst[q * 6u + 4] = b + 3u; ib_dst[q * 6u + 5] = b + 2u;
        }
    } else {
        const int fan = (primitive != RSX_PRIMITIVE_TRIANGLE_STRIP);
        u32 tris = count - 2u;
        for (u32 t = 0; t < tris; t++) {
            if (fan) {
                ib_dst[t * 3u + 0] = first; ib_dst[t * 3u + 1] = first + t + 1u; ib_dst[t * 3u + 2] = first + t + 2u;
            } else if (t & 1u) {
                ib_dst[t * 3u + 0] = first + t; ib_dst[t * 3u + 1] = first + t + 2u; ib_dst[t * 3u + 2] = first + t + 1u;
            } else {
                ib_dst[t * 3u + 0] = first + t; ib_dst[t * 3u + 1] = first + t + 1u; ib_dst[t * 3u + 2] = first + t + 2u;
            }
        }
    }

    *out_indexed = 1;
    *out_ib0 = s_d3d.vp_ib_offset;
    s_d3d.vp_ib_offset += out_ix;
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += used_v; }
    return out_ix;
}

static u32 upload_quads_vp(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    vp_attrs_dbg(state);
    u32 quads = count / 4;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (quads * 6 > maxv) quads = maxv / 6;
    if (!quads) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    u32 o = 0;
    for (u32 q = 0; q < quads; q++) {
        VPSlot c[4][16];
        for (u32 k = 0; k < 4; k++)
            vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + q*4 + k, c[k]);
        /* quad -> two triangles (perimeter winding) */
        static const int idx[6] = {0,1,2, 0,2,3};
        for (int t = 0; t < 6; t++) { vp_copy256(&out[o*16], c[idx[t]]); o++; }
        if (env_on("VTX_DUMP", &s_env_vtx_dump)) { static int _n=0; if (PS3_LOG_FIRST(_n, 4)) {
            FILE* f = fopen("vtx_dump.txt", _n==1 ? "w" : "a");
            if (f) { for (u32 k = 0; k < 4; k++)
                fprintf(f, "q%02d v%u a0=(%.3f,%.3f,%.3f,%.3f) a8=(%.3f,%.3f)\n", _n, k,
                    c[k][0].v[0],c[k][0].v[1],c[k][0].v[2],c[k][0].v[3],
                    c[k][8].v[0],c[k][8].v[1]);
              fclose(f); } } }
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += quads * 4u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

/* Straight triangle-list upload through the VP path (gcm/cube's cube draws
 * TRIANGLES, prim 5 -- no expansion needed). */
static u32 upload_tris_vp(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    s_req_verts += count; s_req_draws++;
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    vp_attrs_dbg(state);
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (count > maxv) { s_drop_draws++;
        { static int _n = 0; if (getenv("VBFULL") && PS3_LOG_FIRST(_n, 12))
            fprintf(stderr, "[VBFULL] fp=0x%X wanted %u verts, room for %u%c",
                    state->shader_program, count, maxv, 10); }
        count = maxv - (maxv % 3); }
    if (!count) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    { double _tv = perf_on() ? perf_now() : 0.0;
      VPSlot tmp[16];
      for (u32 k = 0; k < count; k++) {
          vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + k, tmp);
          vp_copy256(&out[k*16], tmp);
      }
      if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += count; } }
    /* IDXDBG=<hex shader_program>: vertex range for that program's draws. */
    { static const char* ie = (const char*)1; static u32 iw = 0;
      if (ie == (const char*)1) { ie = getenv("IDXDBG");
          iw = ie ? (u32)strtoul(ie, NULL, 16) : 0; }
      if (iw && state->shader_program == iw) { static int _n = 0; if (PS3_LOG_FIRST(_n, 12))
          fprintf(stderr, "[IDXDBG] tris first=%u count=%u a0off=0x%X stride=%u%c",
                  first, count, state->vertex_attribs[0].offset,
                  state->vertex_attribs[0].stride, 10); } }
    /* RSX_DBG_VTX=<hex tex0 offset>: dump attribute-0 positions for the draws that
     * bind that texture. */
    { static const char* dv = (const char*)1; static u32 want = 0; static int n = 0;
      if (dv == (const char*)1) { dv = getenv("RSX_DBG_VTX");
                                  want = dv ? (u32)strtoul(dv, NULL, 16) : 0; }
      if (want && s_d3d.cur_texs[0].raw == want && n < 6) { n++;
        fprintf(stderr, "[DUCKVTX] first=%u count=%u", first, count);
        for (u32 k = 0; k < count && k < 4; k++)
            fprintf(stderr, "  v%u=(%.2f,%.2f,%.2f)", k,
                    out[k*16].v[0], out[k*16].v[1], out[k*16].v[2]);
        { int lo = -1, hi = -1, nz = 0;
          for (int r = 0; r < RSX_MAX_VERTEX_CONSTANTS; r++) {
              const float* m = state->vertex_constants[r];
              if (m[0] || m[1] || m[2] || m[3]) { if (lo < 0) lo = r; hi = r; nz++; }
          }
          fprintf(stderr, "  | constants: %d non-zero, slots %d..%d", nz, lo, hi); }
        fprintf(stderr, "%c", 10);
      } }
    if (env_on("VTX_DUMP", &s_env_vtx_dump) && state->surface_color_offset[0] == 0xCC0000) {
        static int _n=0; if (PS3_LOG_FIRST(_n, 1)) {
        FILE* f = fopen("vtx_dump.txt", "w");
        if (f) { fprintf(f, "G-buffer draw surf0=0x%X count=%u first=%u\n",
                         state->surface_color_offset[0], count, first);
          for (u32 k = 0; k < count && k < 30; k++)
            fprintf(f, "v%02u a0=(%.3f,%.3f,%.3f) a2=(%.3f,%.3f,%.3f) a9=(%.4f,%.4f,%.4f,%.4f)\n", k,
                out[k*16].v[0],out[k*16].v[1],out[k*16].v[2],
                out[k*16+2].v[0],out[k*16+2].v[1],out[k*16+2].v[2],
                out[k*16+9].v[0],out[k*16+9].v[1],out[k*16+9].v[2],out[k*16+9].v[3]);
          fclose(f); } } }
    s_d3d.vp_vb_offset += count * VP_VERT_STRIDE;
    return count;
}

/* Non-indexed TRIANGLE_STRIP (fan=0) / TRIANGLE_FAN (fan=1) through the VP
 * path, expanded to a triangle list. Unpacks each vertex once into a rolling
 * 3-slot stack buffer and writes 256B sequential copies to WC upload memory. */
static u32 upload_strip_vp(const rsx_state* state, u32 first, u32 count, int fan, u32 attr_mask)
{
    extern uint8_t* vm_base;
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    if (count < 3) return 0;
    u32 tris = count - 2;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (tris * 3 > maxv) tris = maxv / 3;
    if (!tris) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    VPSlot ring[3][16];
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + 0, ring[0]);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + 1, ring[1]);
    u32 o = 0;
    for (u32 t = 0; t < tris; t++) {
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + t + 2, ring[2]);
        if (fan) {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[1]);
            vp_copy256(&out[(o + 2) * 16], ring[2]);
            vp_copy256(ring[1], ring[2]);
        } else if (t & 1u) {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[2]);
            vp_copy256(&out[(o + 2) * 16], ring[1]);
            vp_copy256(ring[0], ring[1]);
            vp_copy256(ring[1], ring[2]);
        } else {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[1]);
            vp_copy256(&out[(o + 2) * 16], ring[2]);
            vp_copy256(ring[0], ring[1]);
            vp_copy256(ring[1], ring[2]);
        }
        o += 3;
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += tris + 2u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

static u32 upload_quad_strip_vp(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    if (count < 4) return 0;
    u32 quads = (count - 2) / 2;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (quads * 6 > maxv) quads = maxv / 6;
    if (!quads) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    VPSlot v0[16], v1[16], v2[16], v3[16];
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + 0, v0);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, first + 1, v1);
    u32 o = 0;
    for (u32 q = 0; q < quads; q++) {
        u32 b = first + q * 2;
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, b + 2, v2);
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, b + 3, v3);
        vp_copy256(&out[(o + 0)*16], v0);
        vp_copy256(&out[(o + 1)*16], v1);
        vp_copy256(&out[(o + 2)*16], v3);
        vp_copy256(&out[(o + 3)*16], v0);
        vp_copy256(&out[(o + 4)*16], v3);
        vp_copy256(&out[(o + 5)*16], v2);
        vp_copy256(v0, v2);
        vp_copy256(v1, v3);
        o += 6;
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += quads * 2u + 2u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

/* Fetch index k from the guest index array (SET_INDEX_ARRAY_ADDRESS/_DMA:
 * dma [3:0] = location (0 local, 1 main), [7:4] = type (0 u32, 1 u16)).
 * Indices are big-endian in guest memory. */
static u32 read_guest_index(const rsx_state* st, u32 k)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    int local = ((st->index_array_dma & 0xF) == 0);
    u32 base = cellGcmResolveLocated(local, st->index_array_offset);
    const u8* p = vm_base + base;
    u32 raw;
    if (((st->index_array_dma >> 4) & 0xF) == 1) {
        p += (u64)k * 2;
        raw = ((u32)p[0] << 8) | p[1];
    } else {
        p += (u64)k * 4;
        raw = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
    }
    return raw + st->vertex_data_base_index;
}

/* Indexed variants of the VP-path uploads. */
static u32 upload_quads_vp_indexed(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    u32 quads = count / 4;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (quads * 6 > maxv) quads = maxv / 6;
    if (!quads) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    u32 o = 0;
    for (u32 q = 0; q < quads; q++) {
        VPSlot c[4][16];
        for (u32 k = 0; k < 4; k++) {
            u32 kk = first + q*4 + k;
            u32 raw_ix = sixteen ? (((u32)ip[kk*2] << 8) | ip[kk*2 + 1])
                                 : (((u32)ip[kk*4] << 24) | ((u32)ip[kk*4 + 1] << 16) |
                                    ((u32)ip[kk*4 + 2] << 8) | ip[kk*4 + 3]);
            vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, raw_ix + base_ix, c[k]);
        }
        static const int idx[6] = {0,1,2, 0,2,3};
        for (int t = 0; t < 6; t++) { vp_copy256(&out[o*16], c[idx[t]]); o++; }
        if (env_on("VTX_DUMP", &s_env_vtx_dump)) { static int _n=0; if (PS3_LOG_FIRST(_n, 6)) {
            FILE* f = fopen("vtx_dump.txt", _n==1 ? "w" : "a");
            if (f) {
                const float* vs_ = state->viewport_scale;
                const float* vo_ = state->viewport_offset;
                fprintf(f, "iq%02d vp_scale=(%.1f,%.1f,%.3f) vp_off=(%.1f,%.1f,%.3f)\n", _n,
                        vs_[0], vs_[1], vs_[2], vo_[0], vo_[1], vo_[2]);
                for (int _c = 464; _c <= 467; _c++)
                    fprintf(f, "  c[%d]=(%.3f,%.3f,%.3f,%.3f)\n", _c,
                            state->vertex_constants[_c][0], state->vertex_constants[_c][1],
                            state->vertex_constants[_c][2], state->vertex_constants[_c][3]);
                for (u32 k = 0; k < 4; k++)
                    fprintf(f, "  v%u i%u a0=(%.3f,%.3f,%.3f,%.3f) a8=(%.3f,%.3f)\n", k,
                        read_guest_index(state, first + q*4 + k),
                        c[k][0].v[0],c[k][0].v[1],c[k][0].v[2],c[k][0].v[3],
                        c[k][8].v[0],c[k][8].v[1]);
                fclose(f);
            } } }
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += quads * 4u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

/* Indexed TRIANGLES/STRIPS/FANS/QUADS without vertex-list expansion: each
 * distinct vertex is converted once into the vertex buffer, and the draw keeps
 * its indices (DrawIndexedInstanced). Consecutive draws sharing the exact same
 * guest vertex stream signature also reuse the active stamp table and vertex
 * base, eliminating duplicate vertex unpacks across submesh material changes. */
static u32* s_ix_stamp;   /* guest index -> generation that converted it */
static u32* s_ix_slot;    /* guest index -> vertex within the run        */
static u32  s_ix_gen, s_ix_vbase, s_ix_nverts;
static u64  s_ix_stream_sig;
static u32  s_ix_decoded_mask;

static int ix_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VTX_LIST") ? 0 : 1;
    return on;
}

static int ix_reuse_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VTX_NOREUSE") ? 0 : 1;
    return on;
}

static int ix_dc_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VTX_NODC") ? 0 : 1;
    return on;
}

static int ix_dc_build_key_fp(const rsx_state* state, u32 primitive, u32 first, u32 count,
                              u64* out_key, u64* out_fp,
                              VPSlot out_tmpl[16],
                              FastAttr out_attrs[16], int* out_en_cnt, u32* out_idx_ea)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !state->vertex_attribs[0].enabled || !count) return 0;
    VPSlot local_tmpl[16]; FastAttr local_attrs[16];
    VPSlot* tmpl = out_tmpl ? out_tmpl : local_tmpl;
    FastAttr* attrs = out_attrs ? out_attrs : local_attrs;
    int en_cnt = 0; u64 stream_sig = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, &stream_sig, 0xFFFFu);
    if (en_cnt <= 0) return 0;

    const int local = ((state->index_array_dma & 0xF) == 0);
    const u32 idx_ea = cellGcmResolveLocated(local, state->index_array_offset);
    if (out_en_cnt) *out_en_cnt = en_cnt;
    if (out_idx_ea) *out_idx_ea = idx_ea;
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    const int rst_en = state->restart_index_enable;
    const u32 rst_ix = state->restart_index;

    u64 key = stream_sig;
    key = (key ^ ((u64)idx_ea << 32 | (u64)first)) * 1099511628211ULL;
    key = (key ^ ((u64)count << 32 | (u64)base_ix)) * 1099511628211ULL;
    key = (key ^ ((u64)primitive << 40 | (u64)sixteen << 33 | (u64)rst_en << 32 | (u64)rst_ix)) * 1099511628211ULL;

    const u8* ip = vm_base + idx_ea;
    const u32 nsamp = (count <= 8u) ? count : 8u;
    u64 fp = 14695981039346656037ULL;
    for (u32 j = 0; j < nsamp; j++) {
        const u32 kk = (count <= 8u) ? (first + j)
                                     : (first + (u32)(((u64)(count - 1u) * (u64)j) / 7u));
        const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                   : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                      ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
        fp = (fp ^ raw_ix) * 1099511628211ULL;
        if (rst_en && raw_ix == rst_ix) continue;
        const u32 ix = raw_ix + base_ix;
        for (int e = 0; e < en_cnt && e < 4; e++) {
            const FastAttr* fa = &attrs[e];
            const u32 ei = fa->freq_plain ? ix : (fa->freq_mod ? (ix % fa->freq) : (ix / fa->freq));
            const u32 delta = ei * fa->stride;
            const u32 off = fa->raw_base + delta;
            const u8* p = (fa->is_local || (off >> 20) == fa->base_page)
                ? (fa->fast_ptr + delta)
                : (vm_base + cellGcmResolveLocated(0, off));
            u32 w0 = 0, w1 = 0;
            if (fa->stride >= 4) memcpy(&w0, p, 4);
            if (fa->stride >= 8) memcpy(&w1, p + 4, 4);
            fp = (fp ^ ((u64)w0 | ((u64)w1 << 32))) * 1099511628211ULL;
        }
    }
    *out_key = key;
    *out_fp  = fp;
    return 1;
}

/* May this batch extend the indexed run of the previous record? Mirrors the
 * list path's merge test, plus the run's own buffers lining up. */
static int ix_can_continue(u32 first, u32 req_mask)
{
    if (!s_ix_run_valid || !s_d3d.merge_prev_draw || s_d3d.draw_count == 0) return 0;
    if ((s_ix_decoded_mask & req_mask) != req_mask) return 0;
    const D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
    const rsx_state* st = s_d3d.current_rsx_state;
    return pv->indexed && !pv->static_geom && s_d3d.merge_first_end == first &&
           pv->fp_addr == (st ? st->shader_program : 0) &&
           pv->begin_epoch == (st ? st->begin_epoch : 0) &&
           pv->sc_x == (st ? st->scissor_x : 0) &&
           pv->sc_y == (st ? st->scissor_y : 0) &&
           pv->sc_w == (st ? st->scissor_w : 4096) &&
           pv->sc_h == (st ? st->scissor_h : 4096) &&
           pv->ib_first + pv->index_count == s_d3d.vp_ib_offset &&
           pv->vb_byte_offset == s_ix_vbase * VP_VERT_STRIDE &&
           s_d3d.vp_vb_offset == (s_ix_vbase + s_ix_nverts) * VP_VERT_STRIDE;
}

static inline int ix_ensure_tables(void)
{
    if (!s_ix_stamp) {
        s_ix_stamp = (u32*)calloc(1u << 20, sizeof(u32));
        s_ix_slot  = (u32*)malloc((1u << 20) * sizeof(u32));
        if (!s_ix_stamp || !s_ix_slot) return 0;
    }
    return 1;
}

static inline void ix_begin_or_reuse(int cont, u64 stream_sig, u32 decode_mask, int force_fresh)
{
    int reuse = !force_fresh && (cont || (s_ix_run_valid && ix_reuse_on() &&
                         stream_sig && stream_sig == s_ix_stream_sig &&
                         (s_ix_decoded_mask & decode_mask) == decode_mask &&
                         s_d3d.vp_vb_offset == (s_ix_vbase + s_ix_nverts) * VP_VERT_STRIDE));
    if (!reuse) {
        if (++s_ix_gen == 0) { memset(s_ix_stamp, 0, (1u << 20) * sizeof(u32)); s_ix_gen = 1; }
        s_ix_vbase        = s_d3d.vp_vb_offset / VP_VERT_STRIDE;
        s_ix_nverts       = 0;
        s_ix_stream_sig   = stream_sig;
        s_ix_decoded_mask = decode_mask;
    }
}

/* Returns the number of indices written; 0 means "use the list path". */
static u32 upload_tris_vp_ix(const rsx_state* state, u32 first, u32 count, int cont, u32 attr_mask, int force_fresh)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped || !s_d3d.vp_ib_mapped) return 0;
    if (!state->vertex_attribs[0].enabled || !count) return 0;
    if (s_d3d.vp_ib_offset + count > VP_MAX_INDICES) {
        static int _ib_full = 0;
        if (PS3_LOG_FIRST(_ib_full, 4))
            fprintf(stderr, "[D3D12] WARNING: VP_MAX_INDICES (%u) full (used=%u want=%u)\n",
                    (u32)VP_MAX_INDICES, s_d3d.vp_ib_offset, count);
        return 0;
    }
    if (!ix_ensure_tables()) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0; u64 stream_sig = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, &stream_sig, attr_mask);
    ix_begin_or_reuse(cont, stream_sig, attr_mask, force_fresh);

    VPSlot* vb = (VPSlot*)((u8*)s_d3d.vp_vb_mapped + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE);
    u32* ib = (u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset;
    u32* ib_dst = ib_scratch_get(count);
    u32* ib_w = ib_dst ? ib_dst : ib;
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);

    const u32 base_ix = state->vertex_data_base_index;
    const int rst_en = state->restart_index_enable;
    const u32 rst_ix = state->restart_index;
    double _tv = perf_on() ? perf_now() : 0.0;
    u32 n = s_ix_nverts;
    if (sixteen && !rst_en) {
        const u8* ip2 = ip + (u64)first * 2u;
        for (u32 k = 0; k < count; k++) {
            u16 raw_le;
            memcpy(&raw_le, ip2 + (u64)k * 2u, 2);
            const u32 ix = (u32)__builtin_bswap16(raw_le) + base_ix;
            if (ix >= (1u << 20) || s_ix_vbase + n >= s_d3d.vp_vb_max_verts) {
                static int _vb_full = 0;
                if (PS3_LOG_FIRST(_vb_full, 4))
                    fprintf(stderr, "[D3D12] WARNING: upload_tris_vp_ix bail (ix=%u vbase=%u n=%u MAX_VERTICES=%u)\n",
                            ix, s_ix_vbase, n, (u32)s_d3d.vp_vb_max_verts);
                s_ix_run_valid = 0; s_ix_stream_sig = 0; s_ix_decoded_mask = 0;
                if (++s_ix_gen == 0) { memset(s_ix_stamp, 0, (1u << 20) * sizeof(u32)); s_ix_gen = 1; }
                return 0;
            }
            if (s_ix_stamp[ix] != s_ix_gen) {
                s_ix_stamp[ix] = s_ix_gen;
                s_ix_slot[ix] = n;
                VPSlot tmp[16];
                vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, ix, tmp);
                vp_copy256(&vb[(u64)(s_ix_vbase + n) * 16], tmp);
                n++;
            }
            ib_w[k] = s_ix_slot[ix];
        }
    } else {
        for (u32 k = 0; k < count; k++) {
            const u32 kk = first + k;
            const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                       : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                          ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
            const u32 ix = (rst_en && raw_ix == rst_ix) ? 0u : (raw_ix + base_ix);
            if (ix >= (1u << 20) || s_ix_vbase + n >= s_d3d.vp_vb_max_verts) {
                static int _vb_full = 0;
                if (PS3_LOG_FIRST(_vb_full, 4))
                    fprintf(stderr, "[D3D12] WARNING: upload_tris_vp_ix bail (ix=%u vbase=%u n=%u MAX_VERTICES=%u)\n",
                            ix, s_ix_vbase, n, (u32)s_d3d.vp_vb_max_verts);
                s_ix_run_valid = 0; s_ix_stream_sig = 0; s_ix_decoded_mask = 0;
                if (++s_ix_gen == 0) { memset(s_ix_stamp, 0, (1u << 20) * sizeof(u32)); s_ix_gen = 1; }
                return 0;
            }
            if (s_ix_stamp[ix] != s_ix_gen) {
                s_ix_stamp[ix] = s_ix_gen;
                s_ix_slot[ix] = n;
                VPSlot tmp[16];
                vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, ix, tmp);
                vp_copy256(&vb[(u64)(s_ix_vbase + n) * 16], tmp);
                n++;
            }
            ib_w[k] = s_ix_slot[ix];
        }
    }
    if (ib_dst && count > 0) memcpy(ib, ib_dst, (size_t)count * sizeof(u32));
    const u32 added = n - s_ix_nverts;
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += added; }
    s_d3d.vp_vb_offset += added * VP_VERT_STRIDE;
    s_ix_nverts = n;
    s_d3d.vp_ib_offset += count;
    s_ix_run_valid = 1;
    return count;
}

/* Indexed TRIANGLE_STRIP (fan=0) / TRIANGLE_FAN / POLYGON (fan=1) into vp_ib
 * + vp_vb: unpacks each unique vertex ONCE instead of 3x, skips degenerate
 * strip-stitch triangles, and handles primitive restart. */
static u32 upload_strip_vp_ix(const rsx_state* state, u32 first, u32 count, int fan, u32 attr_mask, int force_fresh)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped || !s_d3d.vp_ib_mapped) return 0;
    if (!state->vertex_attribs[0].enabled || count < 3) return 0;
    const u32 max_out_ix = (count - 2u) * 3u;
    if (s_d3d.vp_ib_offset + max_out_ix > VP_MAX_INDICES) return 0;
    if (!ix_ensure_tables()) return 0;

    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0; u64 stream_sig = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, &stream_sig, attr_mask);
    ix_begin_or_reuse(0, stream_sig, attr_mask, force_fresh);

    VPSlot* vb = (VPSlot*)((u8*)s_d3d.vp_vb_mapped + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE);
    u32* ib = (u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset;
    u32* ib_dst = ib_scratch_get(max_out_ix);
    u32* ib_w = ib_dst ? ib_dst : ib;
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    const int rst_en = state->restart_index_enable;
    const u32 rst_ix = state->restart_index;

    double _tv = perf_on() ? perf_now() : 0.0;
    u32 n = s_ix_nverts;
    u32 out_ix = 0;
    u32 run = 0, s0 = 0, s1 = 0;
    for (u32 k = 0; k < count; k++) {
        const u32 kk = first + k;
        const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                   : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                      ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
        if (rst_en && raw_ix == rst_ix) { run = 0; continue; }
        const u32 ix = raw_ix + base_ix;
        if (ix >= (1u << 20) || s_ix_vbase + n >= s_d3d.vp_vb_max_verts) {
            s_ix_run_valid = 0; s_ix_stream_sig = 0; s_ix_decoded_mask = 0;
            if (++s_ix_gen == 0) { memset(s_ix_stamp, 0, (1u << 20) * sizeof(u32)); s_ix_gen = 1; }
            return 0;
        }
        if (s_ix_stamp[ix] != s_ix_gen) {
            s_ix_stamp[ix] = s_ix_gen;
            s_ix_slot[ix] = n;
            VPSlot tmp[16];
            vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, ix, tmp);
            vp_copy256(&vb[(u64)(s_ix_vbase + n) * 16], tmp);
            n++;
        }
        const u32 slot = s_ix_slot[ix];
        if (run == 0) { s0 = slot; run = 1; }
        else if (run == 1) { s1 = slot; run = 2; }
        else {
            const u32 s2 = slot;
            if (s0 != s1 && s1 != s2 && s0 != s2) {
                if (!fan && ((run - 2u) & 1u)) {
                    ib_w[out_ix + 0] = s0; ib_w[out_ix + 1] = s2; ib_w[out_ix + 2] = s1;
                } else {
                    ib_w[out_ix + 0] = s0; ib_w[out_ix + 1] = s1; ib_w[out_ix + 2] = s2;
                }
                out_ix += 3u;
            }
            if (!fan) s0 = s1;
            s1 = s2;
            run++;
        }
    }
    if (ib_dst && out_ix > 0) memcpy(ib, ib_dst, (size_t)out_ix * sizeof(u32));
    const u32 added = n - s_ix_nverts;
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += added; }
    s_d3d.vp_vb_offset += added * VP_VERT_STRIDE;
    s_ix_nverts = n;
    s_d3d.vp_ib_offset += out_ix;
    s_ix_run_valid = 1;
    return out_ix;
}

/* Indexed QUADS into vp_ib + vp_vb: emits 6 indices per quad while unpacking
 * each distinct vertex once. */
static u32 upload_quads_vp_ix(const rsx_state* state, u32 first, u32 count, u32 attr_mask, int force_fresh)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped || !s_d3d.vp_ib_mapped) return 0;
    if (!state->vertex_attribs[0].enabled || count < 4) return 0;
    const u32 quads = count / 4u;
    const u32 out_ix = quads * 6u;
    if (s_d3d.vp_ib_offset + out_ix > VP_MAX_INDICES) return 0;
    if (!ix_ensure_tables()) return 0;

    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0; u64 stream_sig = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, &stream_sig, attr_mask);
    ix_begin_or_reuse(0, stream_sig, attr_mask, force_fresh);

    VPSlot* vb = (VPSlot*)((u8*)s_d3d.vp_vb_mapped + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE);
    u32* ib = (u32*)s_d3d.vp_ib_mapped + (u64)s_d3d.vp_parity * VP_MAX_INDICES + s_d3d.vp_ib_offset;
    u32* ib_dst = ib_scratch_get(out_ix);
    u32* ib_w = ib_dst ? ib_dst : ib;
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;

    double _tv = perf_on() ? perf_now() : 0.0;
    u32 n = s_ix_nverts;
    for (u32 q = 0; q < quads; q++) {
        u32 s[4];
        for (u32 k = 0; k < 4; k++) {
            const u32 kk = first + q * 4u + k;
            const u32 raw_ix = sixteen ? (((u32)ip[kk * 2] << 8) | ip[kk * 2 + 1])
                                       : (((u32)ip[kk * 4] << 24) | ((u32)ip[kk * 4 + 1] << 16) |
                                          ((u32)ip[kk * 4 + 2] << 8) | ip[kk * 4 + 3]);
            const u32 ix = raw_ix + base_ix;
            if (ix >= (1u << 20) || s_ix_vbase + n >= s_d3d.vp_vb_max_verts) {
                s_ix_run_valid = 0; s_ix_stream_sig = 0; s_ix_decoded_mask = 0;
                if (++s_ix_gen == 0) { memset(s_ix_stamp, 0, (1u << 20) * sizeof(u32)); s_ix_gen = 1; }
                return 0;
            }
            if (s_ix_stamp[ix] != s_ix_gen) {
                s_ix_stamp[ix] = s_ix_gen;
                s_ix_slot[ix] = n;
                VPSlot tmp[16];
                vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, ix, tmp);
                vp_copy256(&vb[(u64)(s_ix_vbase + n) * 16], tmp);
                n++;
            }
            s[k] = s_ix_slot[ix];
        }
        ib_w[q * 6u + 0] = s[0]; ib_w[q * 6u + 1] = s[1]; ib_w[q * 6u + 2] = s[2];
        ib_w[q * 6u + 3] = s[0]; ib_w[q * 6u + 4] = s[2]; ib_w[q * 6u + 5] = s[3];
    }
    if (ib_dst && out_ix > 0) memcpy(ib, ib_dst, (size_t)out_ix * sizeof(u32));
    const u32 added = n - s_ix_nverts;
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += added; }
    s_d3d.vp_vb_offset += added * VP_VERT_STRIDE;
    s_ix_nverts = n;
    s_d3d.vp_ib_offset += out_ix;
    s_ix_run_valid = 1;
    return out_ix;
}

static u32 upload_tris_vp_indexed(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    s_req_verts += count; s_req_draws++;
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    vp_attrs_dbg(state);
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (count > maxv) { s_drop_draws++;
        { static int _n = 0; if (getenv("VBFULL") && PS3_LOG_FIRST(_n, 12))
            fprintf(stderr, "[VBFULL] fp=0x%X wanted %u verts, room for %u%c",
                    state->shader_program, count, maxv, 10); }
        count = maxv - (maxv % 3); }
    if (!count) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    { double _tv = perf_on() ? perf_now() : 0.0;
      VPSlot tmp[16];
      for (u32 k = 0; k < count; k++) {
          u32 kk = first + k;
          u32 raw_ix = sixteen ? (((u32)ip[kk*2] << 8) | ip[kk*2 + 1])
                               : (((u32)ip[kk*4] << 24) | ((u32)ip[kk*4 + 1] << 16) |
                                  ((u32)ip[kk*4 + 2] << 8) | ip[kk*4 + 3]);
          vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, raw_ix + base_ix, tmp);
          vp_copy256(&out[k*16], tmp);
      }
      if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += count; } }
    /* IDXDBG=<hex shader_program>: index range for that program's draws. An
     * index past the vertex array reads unmapped guest memory as zero, which
     * shows up as a spike triangle with a zero texcoord, not as a missing draw. */
    { static const char* ie = (const char*)1; static u32 iw = 0;
      if (ie == (const char*)1) { ie = getenv("IDXDBG");
          iw = ie ? (u32)strtoul(ie, NULL, 16) : 0; }
      if (iw && state->shader_program == iw) { static int _n = 0; if (PS3_LOG_FIRST(_n, 12)) {
          u32 lo = 0xFFFFFFFFu, hi = 0;
          for (u32 k = 0; k < count; k++) {
              u32 kk = first + k;
              u32 raw_ix = sixteen ? (((u32)ip[kk*2] << 8) | ip[kk*2 + 1])
                                   : (((u32)ip[kk*4] << 24) | ((u32)ip[kk*4 + 1] << 16) |
                                      ((u32)ip[kk*4 + 2] << 8) | ip[kk*4 + 3]);
              u32 ix = raw_ix + base_ix;
              if (ix < lo) lo = ix; if (ix > hi) hi = ix; }
          fprintf(stderr, "[IDXDBG] first=%u count=%u idx=[%u..%u] dma=0x%X a0off=0x%X stride=%u%c",
                  first, count, lo, hi, state->index_array_dma,
                  state->vertex_attribs[0].offset, state->vertex_attribs[0].stride, 10); } } }
    /* DBG_LOCK tracking: projected centroid of this mesh, updated every draw. */
    { static const char* dl = (const char*)1; static u32 wantl = 0; static int mvpb = 256;
      if (dl == (const char*)1) { dl = getenv("RSX_DBG_VTX");
                                  wantl = dl ? (u32)strtoul(dl, NULL, 16) : 0;
                                  const char* mb = getenv("MVP_BASE");
                                  if (mb) mvpb = atoi(mb); }
      /* RSX_DBG_TRACK=1 tracks the content-identified duck without needing its
       * offset passed in (VRAM offsets move between runs). Re-read every call:
       * s_duck_raw is filled by the texture upload, which happens AFTER the
       * first draws, so caching it once left the tracker watching offset 0. */
      { static int dtrk = -1;
        if (dtrk < 0) { const char* e = getenv("RSX_DBG_TRACK"); dtrk = e ? atoi(e) : 0; }
        if (dtrk && s_duck_raw) wantl = s_duck_raw; }
      /* RSX_DBG_PICK=<first>: track ONLY the draw with that starting index. The
       * mesh is one big vertex buffer sliced into 256-index chunks, so averaging
       * across all of them converges on the centre of the whole field -- which is
       * where there is nothing in particular. A single slice is a stable target
       * and can be magnified without drifting off it. */
      static int pick = -1, pick_read = 0;
      if (!pick_read) { const char* e = getenv("RSX_DBG_PICK"); pick = e ? atoi(e) : -2; pick_read = 1; }
      if (wantl && s_d3d.cur_texs[0].raw == wantl && count
          && (pick == -2 || (int)first == pick)) {
          double sx = 0, sy = 0, sz = 0;
          for (u32 k = 0; k < count; k++) {
              sx += out[k*16].v[0]; sy += out[k*16].v[1]; sz += out[k*16].v[2];
          }
          float v[4] = { (float)(sx/count), (float)(sy/count), (float)(sz/count), 1.0f };
          float clip[4];
          for (int r = 0; r < 4; r++) {
              const float* m = state->vertex_constants[mvpb + r];
              clip[r] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2] + m[3]*v[3];
          }
          if (clip[3] > 1e-6f) {
              float nx = clip[0]/clip[3], ny = clip[1]/clip[3];
              if (nx > -2.0f && nx < 2.0f && ny > -2.0f && ny < 2.0f) {
                  s_lock_sx += nx; s_lock_sy += ny; s_lock_n++;
                  if (!s_lock_valid) {        /* seed so frame 1 is usable */
                      s_lock_x = nx; s_lock_y = ny; s_lock_valid = 1;
                  }
              }
          }
      } }
    /* RSX_DBG_SCALE=<f>: multiply attribute-0 positions for the draws binding
     * RSX_DBG_VTX's texture. The duck's object-space bbox is ~0.2 units and its
     * draws rasterize only a few dozen pixels per frame -- sub-pixel. Growing it
     * about its own origin tests the rest of the chain (index buffer, texture,
     * per-draw transform): if a duck-shaped, duck-coloured object appears, only
     * the scale is wrong. Diagnostic. */
    { static const char* ds = (const char*)1; static float sc = 0.0f;
      if (ds == (const char*)1) { ds = getenv("RSX_DBG_SCALE");
                                  sc = ds ? (float)atof(ds) : 0.0f; }
      static const char* dv2 = (const char*)1; static u32 want2 = 0;
      if (dv2 == (const char*)1) { dv2 = getenv("RSX_DBG_VTX");
                                   want2 = dv2 ? (u32)strtoul(dv2, NULL, 16) : 0; }
      if (sc > 0.0f && want2 && s_d3d.cur_texs[0].raw == want2 && count) {
        /* Magnify about a FIXED point captured from the first tracked draw, not
         * about each chunk's own centre -- recentring per chunk would stack every
         * chunk of the mesh on top of the others. Combined with VP_BYPASS (which
         * maps attribute 0 straight to clip space) this renders the mesh's real
         * geometry and texture at a readable size. */
        /* RSX_DBG_RECENTER=1: recentre EVERY chunk on its own centroid, overlaying
         * them. If each chunk is one instance of the same mesh they align into a
         * single silhouette; if they are arbitrary slices of one big mesh they
         * smear. Either way the answer is visible at a glance. */
        static int recen = -1;
        if (recen < 0) { const char* e = getenv("RSX_DBG_RECENTER"); recen = e ? atoi(e) : 0; }
        static int have_c = 0; static float ox = 0, oy = 0, oz = 0;
        if (!have_c || recen) {
            double sx = 0, sy = 0, sz = 0;
            for (u32 k = 0; k < count; k++) {
                sx += out[k*16].v[0]; sy += out[k*16].v[1]; sz += out[k*16].v[2];
            }
            ox = (float)(sx/count); oy = (float)(sy/count); oz = (float)(sz/count);
            have_c = 1;
        }
        for (u32 k = 0; k < count; k++) {
            /* RSX_DBG_SHIFT="dx,dy": nudge after scaling. VP_BYPASS applies the
             * guest's posoffset, so a recentred mesh does not land at screen
             * centre -- without this the magnified geometry sits clipped against
             * the top edge. */
            static int shf = -1; static float dx = 0.0f, dy = 0.0f;
            if (shf < 0) { const char* e = getenv("RSX_DBG_SHIFT");
                           if (e) { double a=0,b=0; sscanf(e, "%lf,%lf", &a, &b);
                                    dx = (float)a; dy = (float)b; }
                           shf = 1; }
            out[k*16].v[0] = (out[k*16].v[0] - ox) * sc + dx;
            out[k*16].v[1] = (out[k*16].v[1] - oy) * sc + dy;
            /* Leave z alone: under VP_BYPASS the object z maps straight to clip
             * z, so scaling it walks the geometry out of the depth range and
             * everything clips away. */
            (void)oz;
        }
      } }
    /* RSX_DBG_VTX=<hex tex0 offset>: attribute-0 positions for the draws binding
     * that texture (see upload_tris_vp). The duck's meshes are indexed, so this
     * is the copy that actually fires for it. */
    { static const char* dv = (const char*)1; static u32 want = 0; static int n = 0;
      if (dv == (const char*)1) { dv = getenv("RSX_DBG_VTX");
                                  want = dv ? (u32)strtoul(dv, NULL, 16) : 0; }
      if (want && s_d3d.cur_texs[0].raw == want && n < 8) { n++;
        float mnx=1e30f,mny=1e30f,mnz=1e30f,mxx=-1e30f,mxy=-1e30f,mxz=-1e30f;
        for (u32 k = 0; k < count; k++) {
            float x=out[k*16].v[0], y=out[k*16].v[1], z=out[k*16].v[2];
            if (x<mnx)mnx=x; if (y<mny)mny=y; if (z<mnz)mnz=z;
            if (x>mxx)mxx=x; if (y>mxy)mxy=y; if (z>mxz)mxz=z;
        }
        const rsx_vertex_attrib* _a3 = &state->vertex_attribs[3];
        fprintf(stderr, "[DUCKVTX] a3(en=%d type=%u size=%u stride=%u off=0x%08X freq=%u)"
                        " -> col0 v0=(%.3f %.3f %.3f %.3f)%c",
                _a3->enabled, _a3->type, _a3->size, _a3->stride, _a3->offset,
                _a3->frequency,
                out[3].v[0], out[3].v[1], out[3].v[2], out[3].v[3], 10);
        const rsx_vertex_attrib* _a0 = &state->vertex_attribs[0];
        fprintf(stderr, "[DUCKVTX] first=%u count=%u a0(type=%u size=%u stride=%u off=0x%08X)"
                        " obj-bbox x[%.3f,%.3f] y[%.3f,%.3f] z[%.3f,%.3f]%c",
                first, count, _a0->type, _a0->size, _a0->stride, _a0->offset,
                mnx,mxx, mny,mxy, mnz,mxz, 10);
        /* Project the object-space bbox corners through the first four transform
         * constants (the conventional MVP rows) and report NDC. Sub-pixel output
         * with correct vertices means the placement transform is the problem, and
         * the NDC extent says by how much. */
        { float cx=(mnx+mxx)*0.5f, cy=(mny+mxy)*0.5f, cz=(mnz+mxz)*0.5f;
          /* This title's Cg programs keep their MVP at c[256..259], not c[0..3]
           * (see the vp_uses_c03 note); projecting through c0 reported zeros. */
          static int MVP = -1;
          if (MVP < 0) { const char* e = getenv("MVP_BASE"); MVP = e ? atoi(e) : 256; }
          float v[4] = { cx, cy, cz, 1.0f };
          float clip[4];
          for (int r = 0; r < 4; r++) {
              const float* m = state->vertex_constants[MVP + r];
              clip[r] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2] + m[3]*v[3];
          }
          float ex[4];
          { float e[4] = { mxx-cx, mxy-cy, mxz-cz, 0.0f };
            for (int r = 0; r < 4; r++) {
                const float* m = state->vertex_constants[MVP + r];
                ex[r] = m[0]*e[0] + m[1]*e[1] + m[2]*e[2];
            } }
          { int lo = -1, hi = -1, nz = 0;
            for (int r = 0; r < RSX_MAX_VERTEX_CONSTANTS; r++) {
                const float* m = state->vertex_constants[r];
                if (m[0] || m[1] || m[2] || m[3]) { if (lo < 0) lo = r; hi = r; nz++; }
            }
            fprintf(stderr, "[DUCKVTX]   constants: %d non-zero, slots %d..%d;", nz, lo, hi);
            for (int r = (lo < 0 ? 0 : lo); r < (lo < 0 ? 0 : lo) + 4 && r < RSX_MAX_VERTEX_CONSTANTS; r++)
                fprintf(stderr, " c%d=(%.3f %.3f %.3f %.3f)", r,
                        state->vertex_constants[r][0], state->vertex_constants[r][1],
                        state->vertex_constants[r][2], state->vertex_constants[r][3]);
            fprintf(stderr, "%c", 10); }
          fprintf(stderr, "[DUCKVTX]   mvp0=(%.3f %.3f %.3f %.3f) clip=(%.3f %.3f %.3f w=%.3f)",
                  state->vertex_constants[MVP][0], state->vertex_constants[MVP][1],
                  state->vertex_constants[MVP][2], state->vertex_constants[MVP][3],
                  clip[0], clip[1], clip[2], clip[3]);
          if (clip[3] > 1e-6f)
              fprintf(stderr, " ndc=(%.4f %.4f) half-extent-px=(%.2f %.2f)",
                      clip[0]/clip[3], clip[1]/clip[3],
                      ex[0]/clip[3]*640.0f, ex[1]/clip[3]*360.0f);
          fprintf(stderr, "%c", 10); }
      } }
    /* IDX_DBG=<N>: the first indices and the position they resolve to. An index
     * buffer read with the wrong element size or base yields huge indices and
     * degenerate triangles -- an INDEXED mesh vanishes while non-indexed
     * geometry in the same scene renders fine. */
    { static int cap = -1, n = 0;
      if (cap < 0) { const char* e = getenv("IDX_DBG"); cap = e ? atoi(e) : 0; }
      if (cap && n < cap && count >= 3) { n++;
        extern u32 cellGcmResolveOffset(u32);
        const rsx_vertex_attrib* a0 = &state->vertex_attribs[0];
        u32 vbase = cellGcmResolveOffset(a0->offset & 0x7FFFFFFFu);
        u32 nz = 0; for (u32 q = 0; q < 0x1000u; q += 29) if (vm_base[vbase + q]) nz++;
        fprintf(stderr, "[IDX] idxoff=0x%X idx: %u %u %u | a0 off=0x%08X(->0x%08X nz=%u/142)"
                        " stride=%u size=%u type=%u  pos0=(%g %g %g)%c",
                state->index_array_offset,
                read_guest_index(state, first), read_guest_index(state, first+1),
                read_guest_index(state, first+2),
                a0->offset, vbase, nz, a0->stride, a0->size, a0->type,
                out[0].v[0], out[0].v[1], out[0].v[2], 10); } }
    s_d3d.vp_vb_offset += count * VP_VERT_STRIDE;
    return count;
}

/* Indexed TRIANGLE_STRIP / TRIANGLE_FAN, expanded CPU-side into a triangle
 * list (the whole VP path draws lists). DeferredShading's spline tube meshes
 * -- the octopus tentacles -- are indexed strips. Odd strip triangles swap
 * two vertices, as in upload_strip_vp: guest culling is honoured now, and
 * without the swap every second triangle comes out back-facing (God of War
 * HD's fullscreen 4-index quads lost their lower-right half). */
static u32 upload_strip_vp_indexed(const rsx_state* state, u32 first, u32 count, int fan, u32 attr_mask)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    if (count < 3) return 0;
    u32 tris = count - 2;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (tris * 3 > maxv) tris = maxv / 3;
    if (!tris) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    VPSlot ring[3][16];
    u32 kk0 = first + 0, kk1 = first + 1;
    u32 r0 = sixteen ? (((u32)ip[kk0*2] << 8) | ip[kk0*2 + 1]) : (((u32)ip[kk0*4] << 24) | ((u32)ip[kk0*4 + 1] << 16) | ((u32)ip[kk0*4 + 2] << 8) | ip[kk0*4 + 3]);
    u32 r1 = sixteen ? (((u32)ip[kk1*2] << 8) | ip[kk1*2 + 1]) : (((u32)ip[kk1*4] << 24) | ((u32)ip[kk1*4 + 1] << 16) | ((u32)ip[kk1*4 + 2] << 8) | ip[kk1*4 + 3]);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r0 + base_ix, ring[0]);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r1 + base_ix, ring[1]);
    u32 o = 0;
    for (u32 t = 0; t < tris; t++) {
        u32 kk2 = first + t + 2;
        u32 r2 = sixteen ? (((u32)ip[kk2*2] << 8) | ip[kk2*2 + 1]) : (((u32)ip[kk2*4] << 24) | ((u32)ip[kk2*4 + 1] << 16) | ((u32)ip[kk2*4 + 2] << 8) | ip[kk2*4 + 3]);
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r2 + base_ix, ring[2]);
        if (fan) {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[1]);
            vp_copy256(&out[(o + 2) * 16], ring[2]);
            vp_copy256(ring[1], ring[2]);
        } else if (t & 1u) {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[2]);
            vp_copy256(&out[(o + 2) * 16], ring[1]);
            vp_copy256(ring[0], ring[1]);
            vp_copy256(ring[1], ring[2]);
        } else {
            vp_copy256(&out[(o + 0) * 16], ring[0]);
            vp_copy256(&out[(o + 1) * 16], ring[1]);
            vp_copy256(&out[(o + 2) * 16], ring[2]);
            vp_copy256(ring[0], ring[1]);
            vp_copy256(ring[1], ring[2]);
        }
        o += 3;
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += tris + 2u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

static u32 upload_quad_strip_vp_indexed(const rsx_state* state, u32 first, u32 count, u32 attr_mask)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!state || !vm_base || !s_d3d.vp_vb_mapped) return 0;
    if (!state->vertex_attribs[0].enabled) return 0;
    if (count < 4) return 0;
    u32 quads = (count - 2) / 2;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    if (quads * 6 > maxv) quads = maxv / 6;
    if (!quads) return 0;
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(state, tmpl, attrs, &en_cnt, NULL, attr_mask);
    const int local = ((state->index_array_dma & 0xF) == 0);
    const u8* ip = vm_base + cellGcmResolveLocated(local, state->index_array_offset);
    const int sixteen = (((state->index_array_dma >> 4) & 0xF) == 1);
    const u32 base_ix = state->vertex_data_base_index;
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    double _tv = perf_on() ? perf_now() : 0.0;
    VPSlot v0[16], v1[16], v2[16], v3[16];
    u32 kk0 = first + 0, kk1 = first + 1;
    u32 r0 = sixteen ? (((u32)ip[kk0*2] << 8) | ip[kk0*2 + 1]) : (((u32)ip[kk0*4] << 24) | ((u32)ip[kk0*4 + 1] << 16) | ((u32)ip[kk0*4 + 2] << 8) | ip[kk0*4 + 3]);
    u32 r1 = sixteen ? (((u32)ip[kk1*2] << 8) | ip[kk1*2 + 1]) : (((u32)ip[kk1*4] << 24) | ((u32)ip[kk1*4 + 1] << 16) | ((u32)ip[kk1*4 + 2] << 8) | ip[kk1*4 + 3]);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r0 + base_ix, v0);
    vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r1 + base_ix, v1);
    u32 o = 0;
    for (u32 q = 0; q < quads; q++) {
        u32 kk2 = first + q * 2 + 2, kk3 = first + q * 2 + 3;
        u32 r2 = sixteen ? (((u32)ip[kk2*2] << 8) | ip[kk2*2 + 1]) : (((u32)ip[kk2*4] << 24) | ((u32)ip[kk2*4 + 1] << 16) | ((u32)ip[kk2*4 + 2] << 8) | ip[kk2*4 + 3]);
        u32 r3 = sixteen ? (((u32)ip[kk3*2] << 8) | ip[kk3*2 + 1]) : (((u32)ip[kk3*4] << 24) | ((u32)ip[kk3*4 + 1] << 16) | ((u32)ip[kk3*4 + 2] << 8) | ip[kk3*4 + 3]);
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r2 + base_ix, v2);
        vp_fetch_fast(vm_base, tmpl, attrs, en_cnt, r3 + base_ix, v3);
        vp_copy256(&out[(o + 0)*16], v0);
        vp_copy256(&out[(o + 1)*16], v1);
        vp_copy256(&out[(o + 2)*16], v3);
        vp_copy256(&out[(o + 3)*16], v0);
        vp_copy256(&out[(o + 4)*16], v3);
        vp_copy256(&out[(o + 5)*16], v2);
        vp_copy256(v0, v2);
        vp_copy256(v1, v3);
        o += 6;
    }
    if (perf_on()) { s_perf_vtx += perf_now() - _tv; s_perf_nverts += quads * 2u + 2u; }
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    return o;
}

static void d3d12_draw_arrays(void* ud, u32 primitive, u32 first, u32 count)
{
    /* RSX_LIVE_FEED_DBG=1: pair with the [feed] method counts so "the FIFO
     * carries no draw batches" can be checked against "the backend is told
     * to draw" in the same run. */
    { static int dbg = -1; if (dbg < 0) dbg = getenv("RSX_LIVE_FEED_DBG") ? 1 : 0;
      if (dbg) { static long long n = 0;
          if (((++n) % 20000) == 0)
              printf("[backend] arrays callbacks=%lld (prim=%u count=%u)\n", n, primitive, count), fflush(stdout); } }
    (void)ud;
    d3d12_flush_if_full();
    s_d3d12_stats.calls++;
    /* Log the first 20 calls in detail, then every 1000th to show liveness
     * without flooding. */
    static u64 s_total = 0;
    if (s_total < 20 || (s_total % 1000) == 0) {
        printf("[D3D12] draw_arrays #%llu prim=%u first=%u count=%u\n",
               (unsigned long long)s_total, primitive, first, count);
    }
    s_total++;

    if (!s_d3d.pipeline_ready) D3D12_DROP(D3D12_DROP_NOT_READY);
    if (count == 0 || count > MAX_VERTICES) D3D12_DROP(D3D12_DROP_BAD_COUNT);
    vs_arrays(s_d3d.current_rsx_state, primitive, count);

    /* QUADS (prim 8) have no D3D12 topology; expand to a triangle list.
     * dbgfont draws all text as quads. Prefer the real vertex-program path
     * (exact position + texcoord): upload raw float4 attrib0 into vp_vb and
     * mark the draw is_vp; render_frame compiles the VP and draws it. Fall
     * back to the frac-approximation textured path if VP resources are absent. */
    if (primitive == RSX_PRIMITIVE_QUADS) {
        /* Prefer the real vertex-program path whenever VP resources exist --
         * NOT only when a texture is bound. Requiring tex_bound routed vkcube's
         * UNtextured cube to the fixed-function fallback, which never applies the
         * VP's MVP transform, so the cube was drawn in object space and clipped
         * off-screen. Untextured VP draws now render via the colour PSO. */
        if (s_d3d.vp_vb_mapped && s_d3d.vp_root_sig) {
            const int vs_idx = vp_get_vs(s_d3d.current_rsx_state);
            const u32 req_mask = vp_vs_input_mask(vs_idx);
            u32 rec = s_d3d.vp_vb_offset;
            u32 emitted = 0u, gf_desc_slot = 0u, gf_ib0 = 0u;
            int dr_ix = 0;
            u8  dr_gf = 0u;
            if (s_d3d.gf_enabled && vs_idx >= 0 && s_d3d.vp_vs[vs_idx].vs_gf &&
                s_d3d.current_rsx_state && s_d3d.current_rsx_state->shader_program != 0u) {
                emitted = gf_upload_arrays(s_d3d.current_rsx_state, primitive, first, count,
                                           req_mask, &gf_desc_slot, &dr_ix, &gf_ib0);
                if (emitted) dr_gf = 1u;
                else s_perf_gf_fb++;
            }
            if (!emitted)
                emitted = upload_quads_vp(s_d3d.current_rsx_state, first, count, req_mask);
            d3d12_count_record(emitted);
            if (emitted && s_d3d.draw_count < MAX_DRAWS) {
                D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count];
                dr->indexed        = dr_gf ? dr_ix : 0;
                dr->static_geom    = 0;
                dr->gpu_fetch      = dr_gf;
                dr->ib_16bit       = 0u;
                dr->edge_gpu_slot  = -1;
                dr->gf_desc_slot   = gf_desc_slot;
                dr->gf_start_vtx   = 0u;
                dr->ib_first       = dr_gf ? gf_ib0 : 0u;
                dr->index_count    = dr_gf ? emitted : 0u;
                dr->pso            = NULL;
                dr->fp_sampled_mask = 0;
                dr->fpcb_slot      = 0;
                dr->vb_byte_offset = dr_gf ? 0u : rec;
                dr->vertex_count   = dr_gf ? (count / 4u * 4u) : emitted;
                dr->topology       = RSX_TOPOLOGY_TRIANGLES;
                dr->textured       = s_d3d.tex_bound;
                dr->is_vp          = 1;
                dr->fp_addr = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_program : 0;
                dr->fp_ctrl = rec_fp_ctrl();
        dr->shader_packer = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_packer : 0;
                dr->cull = rsx_cull_key(s_d3d.current_rsx_state); dr->zs_key = rsx_zs_key(s_d3d.current_rsx_state); dr->stencil_ref = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->stencil_ref : 0;
        dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
            dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
                dr->cmask = 0xF;
                if (s_d3d.current_rsx_state) {
                    u32 _cm = s_d3d.current_rsx_state->color_mask;
                    dr->cmask = ((_cm & 0x00010000) ? 1u : 0u)   /* R */
                              | ((_cm & 0x00000100) ? 2u : 0u)   /* G */
                              | ((_cm & 0x00000001) ? 4u : 0u)   /* B */
                              | ((_cm & 0x01000000) ? 8u : 0u);  /* A */
                }
                dr->alpha_ctl = 0;
                if (s_d3d.current_rsx_state)
                    dr->alpha_ctl = ((s_d3d.current_rsx_state->alpha_test_enable ? 1u : 0u) << 16)
                                  | ((s_d3d.current_rsx_state->alpha_func & 0xFFu) << 8)
                                  | (s_d3d.current_rsx_state->alpha_ref & 0xFFu);
                for (int _u = 0; _u < 16; _u++) {
                    dr->tex[_u].off = s_d3d.cur_texs[_u].off;
                    dr->tex[_u].raw = s_d3d.cur_texs[_u].raw;
                    dr->tex[_u].w   = s_d3d.cur_texs[_u].w;
                    dr->tex[_u].h   = s_d3d.cur_texs[_u].h;
                    dr->tex[_u].fmt = s_d3d.cur_texs[_u].fmt;
                    dr->tex[_u].ctrl1 = s_d3d.cur_texs[_u].ctrl1;
                    dr->tex[_u].cube  = s_d3d.cur_texs[_u].cube;
                    dr->tex[_u].mips  = s_d3d.cur_texs[_u].mips;
                    dr->tex[_u].pitch = s_d3d.cur_texs[_u].pitch;
                    dr->tex[_u].addr = s_d3d.cur_texs[_u].addr;
                    dr->tex[_u].filter = s_d3d.cur_texs[_u].filter;
                    dr->tex[_u].ctrl0 = s_d3d.cur_texs[_u].ctrl0;
                    dr->tex[_u].border = s_d3d.cur_texs[_u].border;
                    dr->tex[_u].loc = s_d3d.cur_texs[_u].loc;
                    dr->tex[_u].set = s_d3d.cur_texs[_u].set;
                    dr->tex_rt[_u]  = -1;
                }
                dr->tex_slot = -1;
                dr->vs_idx = vs_idx;
                dr->is_clear = 0;
                dr->blend = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->blend_enable : 1;
                dr->blend_key = rsx_blend_key(s_d3d.current_rsx_state, dr->blend);
                if (getenv("BLENDDBG")) { static u32 seen[32]; static int ns=0;
                    u32 k = (dr->blend ? 0x80000000u : 0u) | dr->blend_key;
                    int f=0; for (int i=0;i<ns;i++) if (seen[i]==k) f=1;
                    if (!f && ns<32) { seen[ns++]=k;
                        fprintf(stderr, "[BLEND] enable=%d key=0x%X%c",
                                dr->blend, dr->blend_key, 10); } }
                dr->rt_off = current_rt_off(&dr->rt_w, &dr->rt_h, dr->rt_mrt); rec_zeta(dr);
                dr->rt_fmt = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->surface_format : 0;
                rec_vp_scissor(dr);
                rec_poly_offset_and_blend(dr);
                dr->cb_slot = s_d3d.draw_count;
                vp_record_cb(s_d3d.draw_count, dr->vs_idx, dr);
                d3d12_note_main_rt_draw(dr);
                s_d3d.draw_count++;
            }
            return;
        }
        if (!d3d12_ensure_legacy_vb()) D3D12_DROP(D3D12_DROP_NOT_READY);
        u32 record_offset = s_d3d.vb_offset;
        u32 emitted = upload_quads_from_rsx(first, count);
        if (emitted == 0) D3D12_DROP(D3D12_DROP_UPLOAD_EMPTY);
        if (s_d3d.draw_count < MAX_DRAWS) {
            s_d3d.draws[s_d3d.draw_count].vb_byte_offset = record_offset;
            s_d3d.draws[s_d3d.draw_count].vertex_count   = emitted;
            s_d3d.draws[s_d3d.draw_count].topology       = RSX_TOPOLOGY_TRIANGLES;
            s_d3d.draws[s_d3d.draw_count].textured       = s_d3d.tex_bound;
            s_d3d.draws[s_d3d.draw_count].is_vp          = 0;
            s_d3d.draws[s_d3d.draw_count].is_clear       = 0;
            s_d3d.draws[s_d3d.draw_count].static_geom    = 0;
            s_d3d.draws[s_d3d.draw_count].gpu_fetch      = 0;
            s_d3d.draws[s_d3d.draw_count].ib_16bit       = 0;
        s_d3d.draws[s_d3d.draw_count].edge_gpu_slot  = -1;
            s_d3d.draws[s_d3d.draw_count].rt_off         = 0;
            s_d3d.draw_count++;
        }
        return;
    }

    /* TRIANGLES (prim 5): same VP-path preference as quads -- the guest's
     * vertex program does the MVP transform (gcm/cube draws its cube this way);
     * the fixed-function fallback below applies no transform, so 3D geometry
     * ends up in object space (invisible/garbage). */
    /* Route TRIANGLES/STRIP/FAN through the VP path (sagemono: LBP draws
     * non-indexed strips/fans), but ONLY when the guest ACTUALLY HAS a vertex
     * program (flOw). The VP path transforms via the guest's VP microcode; with
     * no microcode loaded it transforms nothing and the draw silently produces
     * zero pixels (it also uploads to vp_vb, leaving the fixed-function vb empty).
     * Geometry already in clip space with no VP -- flOw's injected scene -- must
     * go down the fixed-function passthrough below instead. */
    if ((primitive == RSX_PRIMITIVE_TRIANGLES || primitive == RSX_PRIMITIVE_TRIANGLE_STRIP
         || primitive == RSX_PRIMITIVE_TRIANGLE_FAN || primitive == RSX_PRIMITIVE_POLYGON
         || primitive == RSX_PRIMITIVE_QUAD_STRIP) &&
        s_d3d.vp_vb_mapped && s_d3d.vp_root_sig &&
        s_d3d.current_rsx_state && s_d3d.current_rsx_state->vp_ucode_bytes >= 16) {
        const int vs_idx = vp_get_vs(s_d3d.current_rsx_state);
        const u32 req_mask = vp_vs_input_mask(vs_idx);
        u32 rec = s_d3d.vp_vb_offset;
        u32 emitted = 0u, gf_desc_slot = 0u, gf_ib0 = 0u;
        int dr_ix = 0;
        u8  dr_gf = 0u;
        const int skip_gf_stream = (primitive == RSX_PRIMITIVE_TRIANGLES &&
                                    ((count % 3u) != 0u ||
                                     (s_d3d.merge_prev_draw && s_d3d.draw_count > 0 &&
                                      s_d3d.merge_first_end == first)));
        if (!skip_gf_stream && s_d3d.gf_enabled && vs_idx >= 0 && s_d3d.vp_vs[vs_idx].vs_gf &&
            s_d3d.current_rsx_state->shader_program != 0u) {
            emitted = gf_upload_arrays(s_d3d.current_rsx_state, primitive, first, count,
                                       req_mask, &gf_desc_slot, &dr_ix, &gf_ib0);
            if (emitted) dr_gf = 1u;
            else s_perf_gf_fb++;
        }
        if (!emitted) {
            if (primitive == RSX_PRIMITIVE_TRIANGLES)
                emitted = upload_tris_vp(s_d3d.current_rsx_state, first, count, req_mask);
            else if (primitive == RSX_PRIMITIVE_QUAD_STRIP)
                emitted = upload_quad_strip_vp(s_d3d.current_rsx_state, first, count, req_mask);
            else
                emitted = upload_strip_vp(s_d3d.current_rsx_state, first, count,
                                          primitive == RSX_PRIMITIVE_TRIANGLE_FAN || primitive == RSX_PRIMITIVE_POLYGON,
                                          req_mask);
        }
        /* RSX splits one primitive stream across several DRAW_ARRAYS entries
         * inside a single BEGIN/END (each carries at most 256 vertices), and the
         * hardware concatenates them before assembling primitives. Recording a
         * draw per batch instead regroups the triangles: this title's tub mesh
         * arrives as 128 then 256,256,..., neither a multiple of 3, so every
         * batch after the first was assembled one vertex out of phase -- which
         * rendered as spike triangles with a zero texcoord along the tub rim.
         * The batches land contiguously in the vertex buffer, so extending the
         * previous record is all that is needed to restore the stream. */
        if (emitted && !dr_gf && s_d3d.merge_prev_draw && s_d3d.draw_count > 0 &&
            s_d3d.merge_first_end == first) {
            D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
            const rsx_state* _st = s_d3d.current_rsx_state;
            u32 fpnow = _st ? _st->shader_program : 0;
            if (pv->is_vp && !pv->indexed && !pv->gpu_fetch && pv->topology == RSX_TOPOLOGY_TRIANGLES &&
                pv->fp_addr == fpnow && primitive == RSX_PRIMITIVE_TRIANGLES &&
                pv->begin_epoch == (_st ? _st->begin_epoch : 0) &&
                pv->sc_x == (_st ? _st->scissor_x : 0) &&
                pv->sc_y == (_st ? _st->scissor_y : 0) &&
                pv->sc_w == (_st ? _st->scissor_w : 4096) &&
                pv->sc_h == (_st ? _st->scissor_h : 4096) &&
                pv->vb_byte_offset + pv->vertex_count * VP_VERT_STRIDE == rec) {
                pv->vertex_count += emitted;
                s_d3d.merge_first_end = first + count;
                return;
            }
        }
        d3d12_count_record(emitted);
        if (emitted && s_d3d.draw_count < MAX_DRAWS) {
            D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count];
            dr->indexed        = dr_gf ? dr_ix : 0;
            dr->static_geom    = 0;
            dr->gpu_fetch      = dr_gf;
            dr->ib_16bit       = 0u;
            dr->edge_gpu_slot  = -1;
            dr->gf_desc_slot   = gf_desc_slot;
            dr->gf_start_vtx   = (dr_gf && !dr_ix) ? first : 0u;
            dr->ib_first       = (dr_gf && dr_ix) ? gf_ib0 : 0u;
            dr->index_count    = (dr_gf && dr_ix) ? emitted : 0u;
            dr->pso            = NULL;
            dr->fp_sampled_mask = 0;
            dr->fpcb_slot      = 0;
            dr->vb_byte_offset = dr_gf ? 0u : rec;
            dr->vertex_count   = (dr_gf && dr_ix) ? count : emitted;
            dr->topology       = RSX_TOPOLOGY_TRIANGLES;
            dr->textured       = s_d3d.tex_bound;
            dr->is_vp          = 1;
            dr->fp_addr = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_program : 0;
            dr->fp_ctrl = rec_fp_ctrl();
        dr->shader_packer = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_packer : 0;
            dr->cull = rsx_cull_key(s_d3d.current_rsx_state); dr->zs_key = rsx_zs_key(s_d3d.current_rsx_state); dr->stencil_ref = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->stencil_ref : 0;
        dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
            dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
            dr->cmask = 0xF;
            if (s_d3d.current_rsx_state) {
                u32 _cm = s_d3d.current_rsx_state->color_mask;
                dr->cmask = ((_cm & 0x00010000) ? 1u : 0u)   /* R */
                          | ((_cm & 0x00000100) ? 2u : 0u)   /* G */
                          | ((_cm & 0x00000001) ? 4u : 0u)   /* B */
                          | ((_cm & 0x01000000) ? 8u : 0u);  /* A */
            }
            dr->alpha_ctl = 0;
            if (s_d3d.current_rsx_state)
                dr->alpha_ctl = ((s_d3d.current_rsx_state->alpha_test_enable ? 1u : 0u) << 16)
                              | ((s_d3d.current_rsx_state->alpha_func & 0xFFu) << 8)
                              | (s_d3d.current_rsx_state->alpha_ref & 0xFFu);
            for (int _u = 0; _u < 16; _u++) {
                dr->tex[_u].off = s_d3d.cur_texs[_u].off;
                dr->tex[_u].raw = s_d3d.cur_texs[_u].raw;
                dr->tex[_u].w   = s_d3d.cur_texs[_u].w;
                dr->tex[_u].h   = s_d3d.cur_texs[_u].h;
                dr->tex[_u].fmt = s_d3d.cur_texs[_u].fmt;
                dr->tex[_u].ctrl1 = s_d3d.cur_texs[_u].ctrl1;
                dr->tex[_u].cube  = s_d3d.cur_texs[_u].cube;
                dr->tex[_u].mips  = s_d3d.cur_texs[_u].mips;
                dr->tex[_u].pitch = s_d3d.cur_texs[_u].pitch;
                dr->tex[_u].addr = s_d3d.cur_texs[_u].addr;
                dr->tex[_u].filter = s_d3d.cur_texs[_u].filter;
                dr->tex[_u].ctrl0 = s_d3d.cur_texs[_u].ctrl0;
                dr->tex[_u].border = s_d3d.cur_texs[_u].border;
                dr->tex[_u].loc = s_d3d.cur_texs[_u].loc;
                dr->tex[_u].set = s_d3d.cur_texs[_u].set;
                dr->tex_rt[_u]  = -1;
            }
            dr->tex_slot = -1;
            dr->vs_idx = vs_idx;
            dr->is_clear = 0;
            dr->blend = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->blend_enable : 1;
            dr->blend_key = rsx_blend_key(s_d3d.current_rsx_state, dr->blend);
            dr->rt_off = current_rt_off(&dr->rt_w, &dr->rt_h, dr->rt_mrt); rec_zeta(dr);
            dr->rt_fmt = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->surface_format : 0;
            rec_vp_scissor(dr);
            rec_poly_offset_and_blend(dr);
            dr->cb_slot = s_d3d.draw_count;
                vp_record_cb(s_d3d.draw_count, dr->vs_idx, dr);
            d3d12_note_main_rt_draw(dr);
            s_d3d.draw_count++;
            /* Anchor for merging the next DRAW_ARRAYS batch of this stream. */
            s_d3d.merge_prev_draw  = (!dr_gf && primitive == RSX_PRIMITIVE_TRIANGLES);
            s_d3d.merge_first_end  = first + count;
            s_d3d.merge_run_first  = first;
            s_d3d.merge_run_dc     = 0;
        }
        return;
    }
    s_d3d.merge_prev_draw = 0;   /* any other primitive breaks the stream */
    s_d3d.merge_run_dc    = 0;

    u32 topo = (u32)rsx_primitive_topology(primitive);
    if (topo == RSX_TOPOLOGY_UNSUPPORTED) {
        /* Other primitives still needing index-buffer conversion
         * (line loops, triangle fans) — skip rather than draw wrong. */
        static int s_skipped_nontri = 0;
        if (s_skipped_nontri < 3) {
            printf("[D3D12] draw_arrays: skipping prim=%u (needs index conversion)\n",
                   primitive);
            s_skipped_nontri++;
        }
        return;
    }

    if (!d3d12_ensure_legacy_vb()) D3D12_DROP(D3D12_DROP_NOT_READY);
    u32 record_offset = s_d3d.vb_offset;
    u32 actual_count  = upload_vertices_from_rsx(first, count);
    if (actual_count == 0) return;

    if (s_d3d.draw_count < MAX_DRAWS) {
        s_d3d.draws[s_d3d.draw_count].vb_byte_offset = record_offset;
        s_d3d.draws[s_d3d.draw_count].vertex_count   = actual_count;
        s_d3d.draws[s_d3d.draw_count].topology       = topo;
        s_d3d.draws[s_d3d.draw_count].textured       = 0;
        s_d3d.draws[s_d3d.draw_count].is_vp          = 0;
        s_d3d.draws[s_d3d.draw_count].is_clear       = 0;
        s_d3d.draws[s_d3d.draw_count].static_geom    = 0;
        s_d3d.draws[s_d3d.draw_count].gpu_fetch      = 0;
        s_d3d.draws[s_d3d.draw_count].ib_16bit       = 0;
        s_d3d.draws[s_d3d.draw_count].edge_gpu_slot  = -1;
        s_d3d.draws[s_d3d.draw_count].rt_off         = 0;
        s_d3d.draw_count++;
    }
}

static int edge_try_draw_indexed(const rsx_state* st, int vs_idx, u32 req_mask, u32 first, u32 count)
{
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (!st || !vm_base)
        return 0;

    const int local = ((st->index_array_dma & 0xF) == 0);
    const u32 idx_ea = cellGcmResolveLocated(local, st->index_array_offset);
    if (vp_clamp_vm_span(idx_ea, sizeof(EdgeGpuSentinel)) < sizeof(EdgeGpuSentinel))
        return 0;
    EdgeGpuSentinel sen;
    memcpy(&sen, vm_base + idx_ea, sizeof(sen));
    if (sen.magic != EDGE_GPU_MAGIC || sen.alloc_ea != idx_ea)
        return 0;

    /* Once a sentinel is detected, NEVER return 0 so d3d12_draw_indexed cannot
     * interpret the sentinel bytes as guest indices/vertices. */
    if (!s_d3d.edge_gpu_ready || !s_d3d.gf_enabled ||
        vs_idx < 0 || !s_d3d.vp_vs[vs_idx].vs_gf || st->shader_program == 0u ||
        !s_eg_slots || !s_eg_raw || sen.slot >= EDGE_HOST_POOL_SLOTS || sen.gen == 0u) {
        static int _eg_skip = 0;
        if (PS3_LOG_FIRST(_eg_skip, 8))
            fprintf(stderr, "[EDGE-GPU] dropping sentinel draw: ready=%d gf=%d vs=%d fp=0x%X slot=%u gen=%u\n",
                    s_d3d.edge_gpu_ready, s_d3d.gf_enabled, vs_idx, st->shader_program, sen.slot, sen.gen);
        return 1;
    }
    EdgeHostSlot* hslot = &s_eg_slots[sen.slot];
    if (!edge_slot_raw_valid(hslot, sen.gen)) {
        static int _eg_stale = 0;
        if (PS3_LOG_FIRST(_eg_stale, 8))
            fprintf(stderr, "[EDGE-GPU] dropping stale/overwritten sentinel slot=%u want_gen=%u cur_gen=%u\n",
                    sen.slot, sen.gen, __atomic_load_n(&hslot->gen, __ATOMIC_ACQUIRE));
        return 1;
    }
    EdgeGpuJobDesc local_desc = hslot->desc;
    const u32 local_raw_off   = hslot->raw_off;
    const u32 local_raw_bytes = hslot->raw_bytes;
    if (!edge_slot_raw_valid(hslot, sen.gen)) {
        static int _eg_snap = 0;
        if (PS3_LOG_FIRST(_eg_snap, 8))
            fprintf(stderr, "[EDGE-GPU] dropping sentinel raced during desc snapshot slot=%u gen=%u\n",
                    sen.slot, sen.gen);
        return 1;
    }
    if (local_desc.num_tris == 0u || local_desc.num_active_verts == 0u)
        return 1; /* nothing survived / empty job */
    if (local_raw_bytes > EDGE_HOST_RAW_BYTES || local_raw_off > EDGE_HOST_RAW_BYTES - local_raw_bytes)
        return 1;

    const u32 header_bytes = 256u + local_desc.num_in_attrs * 96u + local_desc.num_out_attrs * 64u;
    const u32 total_in_bytes = (header_bytes + local_raw_bytes + 15u) & ~15u;
    const u32 total_ib_idx = local_desc.num_tris * 3u;
    const u32 vb_need = (local_desc.total_vb_bytes + 15u) & ~15u;
    const u32 dec_g      = (local_desc.num_active_verts + 63u) / 64u;
    const u32 cull_g     = (local_desc.num_tris + 63u) / 64u;

    /* Prepare and validate attributes (mixing Edge UAV attrs + any static attrs)
     * BEFORE writing into any GPU upload buffer so a flush never loses partial writes. */
    VPSlot tmpl[16]; FastAttr attrs[16]; int en_cnt = 0;
    vp_prep_fast_attrs(st, tmpl, attrs, &en_cnt, NULL, req_mask);

    typedef struct {
        u8  is_edge;
        u32 fm;
        u32 min_ei;
        u32 ea0;
        u32 span_bytes;
    } EdgeAttrPlan;
    EdgeAttrPlan attr_plan[16];
    memset(attr_plan, 0, sizeof(attr_plan));
    const u32 base_ix = st->vertex_data_base_index;
    u32 extra_gf_bytes = 0u;
    for (int e = 0; e < en_cnt; e++) {
        const FastAttr* fa = &attrs[e];
        if (fa->stride == 0u || fa->stride >= 4096u) return 1;
        u32 fm = 0u, min_ei = base_ix, max_ei = base_ix + local_desc.num_active_verts - 1u;
        if (!fa->freq_plain) {
            if (fa->freq == 0u) return 1;
            if (fa->freq_mod) { fm = 2u; min_ei = 0u; max_ei = fa->freq - 1u; }
            else { fm = 1u; min_ei /= fa->freq; max_ei /= fa->freq; }
        }
        attr_plan[e].fm = fm;
        attr_plan[e].min_ei = min_ei;
        const u32 raw_attr_off = st->vertex_attribs[fa->ai].offset & 0x7FFFFFFFu;
        const u32 attr_ea_no_base = cellGcmResolveLocated(fa->is_local, raw_attr_off);
        if (local_desc.slot_has_edge[fa->ai] &&
            attr_ea_no_base == sen.alloc_ea + 32u + (u32)fa->ai * 4u) {
            attr_plan[e].is_edge = 1u;
        } else {
            u32 ab;
            switch (fa->type) {
            case 1: case 3: case 5: ab = fa->size * 2u; break;
            case 4: case 7:         ab = fa->size; break;
            case 6:                 ab = 4u; break;
            default:                ab = fa->size * 4u; break;
            }
            const u64 r_start_64 = (u64)fa->raw_base + (u64)min_ei * (u64)fa->stride;
            const u64 r_span_64  = (u64)(max_ei - min_ei) * (u64)fa->stride + (u64)ab;
            if (r_span_64 == 0ull || r_span_64 > (2ull * 1024ull * 1024ull) ||
                r_start_64 + r_span_64 > 0xFFFFFFFFull)
                return 1;
            const u32 r_start = (u32)r_start_64;
            const u32 r_end   = (u32)(r_start_64 + r_span_64 - 1ull);
            const u32 ea0     = (fa->is_local || (r_start >> 20) == fa->base_page)
                ? ((u32)(fa->fast_ptr - vm_base) + (r_start - fa->raw_base))
                : cellGcmResolveLocated(0, r_start);
            if (!fa->is_local) {
                const u32 p0 = r_start >> 20, p1 = r_end >> 20;
                if (p0 != p1) {
                    for (u32 pg = p0 + 1u; pg <= p1; pg++) {
                        const u32 expect = (ea0 & ~0xFFFFFu) + ((pg - p0) << 20);
                        if (cellGcmResolveLocated(0, pg << 20) != expect)
                            return 1;
                    }
                }
            }
            if (vp_clamp_vm_span(ea0, r_span_64) < r_span_64)
                return 1;
            attr_plan[e].is_edge = 0u;
            attr_plan[e].ea0 = ea0;
            attr_plan[e].span_bytes = (u32)r_span_64;
            extra_gf_bytes = (extra_gf_bytes + 3u) & ~3u;
            extra_gf_bytes += (u32)r_span_64 + 8u;
        }
    }

    const u32 align_in_off = (s_d3d.edge_in_offset + 15u) & ~15u;
    const u32 align_vb_off = (s_d3d.edge_vb_offset + 15u) & ~15u;
    const u32 align_gf_off = (s_d3d.gf_raw_offset + 3u) & ~3u;
    if (s_d3d.edge_job_count >= EDGE_GPU_MAX_JOBS_PER_FRAME ||
        s_d3d.edge_dec_groups + dec_g > EDGE_GPU_MAX_DEC_GROUPS ||
        s_d3d.edge_cull_groups + cull_g > EDGE_GPU_MAX_CULL_GROUPS ||
        align_in_off + total_in_bytes > EDGE_GPU_IN_MAX_BYTES ||
        align_vb_off + vb_need > EDGE_GPU_VB_MAX_BYTES ||
        (u64)align_gf_off + (u64)extra_gf_bytes > (u64)GF_RAW_MAX_BYTES ||
        s_d3d.edge_ib_offset + total_ib_idx > EDGE_GPU_IB_MAX_INDICES ||
        s_d3d.edge_cull_voff + local_desc.num_active_verts > EDGE_GPU_CULL_MAX_VERTS ||
        s_d3d.gf_desc_count >= MAX_DRAWS ||
        s_d3d.draw_count >= MAX_DRAWS) {
        d3d12_flush_offscreen_batch();
        const u32 align_in_off2 = (s_d3d.edge_in_offset + 15u) & ~15u;
        const u32 align_vb_off2 = (s_d3d.edge_vb_offset + 15u) & ~15u;
        const u32 align_gf_off2 = (s_d3d.gf_raw_offset + 3u) & ~3u;
        if (s_d3d.edge_job_count >= EDGE_GPU_MAX_JOBS_PER_FRAME ||
            s_d3d.edge_dec_groups + dec_g > EDGE_GPU_MAX_DEC_GROUPS ||
            s_d3d.edge_cull_groups + cull_g > EDGE_GPU_MAX_CULL_GROUPS ||
            align_in_off2 + total_in_bytes > EDGE_GPU_IN_MAX_BYTES ||
            align_vb_off2 + vb_need > EDGE_GPU_VB_MAX_BYTES ||
            (u64)align_gf_off2 + (u64)extra_gf_bytes > (u64)GF_RAW_MAX_BYTES ||
            s_d3d.edge_ib_offset + total_ib_idx > EDGE_GPU_IB_MAX_INDICES ||
            s_d3d.edge_cull_voff + local_desc.num_active_verts > EDGE_GPU_CULL_MAX_VERTS ||
            s_d3d.gf_desc_count >= MAX_DRAWS ||
            s_d3d.draw_count >= MAX_DRAWS) {
            static int _eg_full = 0;
            if (PS3_LOG_FIRST(_eg_full, 8))
                fprintf(stderr, "[EDGE-GPU] dropping sentinel draw: exceeds batch capacity (in=%u vb=%u gf=%u ib=%u)\n",
                        total_in_bytes, vb_need, extra_gf_bytes, total_ib_idx);
            return 1;
        }
    }

    const int par = s_d3d.vp_parity;
    const u32 job_id = s_d3d.edge_job_count;
    const u32 param_off = (s_d3d.edge_in_offset + 15u) & ~15u;
    const u32 vb_base = (s_d3d.edge_vb_offset + 15u) & ~15u;
    const u32 cull_vbase = s_d3d.edge_cull_voff;
    const u32 ib_base = s_d3d.edge_ib_offset;

    /* Pack EdgeGpuShaderParams + raw chunks into edge_in_buf (stage 256B header on stack for WC) */
    u8* in_dst = s_d3d.edge_in_buf_mapped + (u64)par * EDGE_GPU_IN_MAX_BYTES + param_off;
    u32 hdr[64];
    memset(hdr, 0, sizeof(hdr));
    hdr[0]  = local_desc.num_verts;
    hdr[1]  = local_desc.num_active_verts;
    hdr[2]  = local_desc.num_tris;
    hdr[3]  = local_desc.idx_src_off;
    hdr[4]  = param_off + header_bytes;
    hdr[5]  = GF_RAW_MAX_BYTES + vb_base;
    hdr[6]  = cull_vbase;
    hdr[7]  = ib_base;
    hdr[8]  = job_id;
    hdr[9]  = local_desc.num_in_attrs;
    hdr[10] = local_desc.num_out_attrs;
    hdr[11] = local_desc.pos_in_idx;
    hdr[12] = local_desc.num_streams;
    hdr[13] = local_desc.has_cull;
    hdr[14] = local_desc.is_msaa4;
    hdr[15] = local_desc.clip_and_mask;
    hdr[16] = local_desc.check_winding;
    hdr[17] = local_desc.flip_wind;
    hdr[18] = (u32)local_desc.mask_sub;
    memcpy(&hdr[19], &local_desc.sw, 4);
    memcpy(&hdr[20], &local_desc.sh, 4);
    for (u32 s = 0; s < EDGE_GPU_MAX_STREAMS; s++) {
        hdr[21 + s] = local_desc.stream_gpu_stride[s];
        hdr[25 + s] = local_desc.stream_vb_off[s];
    }
    memcpy((u8*)hdr + 128u, local_desc.r0, 16u);
    memcpy((u8*)hdr + 144u, local_desc.r1, 16u);
    memcpy((u8*)hdr + 160u, local_desc.r2, 16u);
    memcpy((u8*)hdr + 176u, local_desc.r3, 16u);
    hdr[48] = local_desc.has_skin;
    hdr[49] = local_desc.skin_mode;
    hdr[50] = local_desc.norm_in_idx;
    hdr[51] = local_desc.tan_in_idx;
    hdr[52] = local_desc.skin_mat_count;
    hdr[53] = local_desc.skin_mats_off;
    hdr[54] = local_desc.skin_blocks_off;
    hdr[55] = local_desc.skin_s1_off;
    hdr[56] = local_desc.skin_s2_off;
    hdr[57] = local_desc.skin_s3_off;
    hdr[58] = local_desc.num_bs_ops;
    hdr[59] = local_desc.bs_ops_off;
    hdr[60] = local_desc.bs_attr_mask;
    memcpy(in_dst, hdr, sizeof(hdr));
    if (local_desc.num_in_attrs)
        memcpy(in_dst + 256u, local_desc.in_attrs, (size_t)local_desc.num_in_attrs * sizeof(EdgeGpuInAttrDesc));
    if (local_desc.num_out_attrs)
        memcpy(in_dst + 256u + (size_t)local_desc.num_in_attrs * sizeof(EdgeGpuInAttrDesc),
               local_desc.out_attrs, (size_t)local_desc.num_out_attrs * sizeof(EdgeGpuOutAttrDesc));
    memcpy(in_dst + header_bytes, s_eg_raw + local_raw_off, local_raw_bytes);

    /* Post-copy validation: drop job without committing if the SPU ring wrapped
     * around or recycled this slot while raw bytes were being copied. */
    if (!edge_slot_raw_valid(hslot, sen.gen)) {
        static int _eg_race = 0;
        if (PS3_LOG_FIRST(_eg_race, 8))
            fprintf(stderr, "[EDGE-GPU] dropping sentinel overwritten during raw copy slot=%u gen=%u\n",
                    sen.slot, sen.gen);
        return 1;
    }

    GPUVtxDesc vdesc;
    memset(&vdesc, 0, sizeof(vdesc));
    memcpy(vdesc.def, tmpl, sizeof(vdesc.def));
    u32 sim_gf_off = s_d3d.gf_raw_offset;
    for (int e = 0; e < en_cnt; e++) {
        const FastAttr* fa = &attrs[e];
        const EdgeAttrPlan* ap = &attr_plan[e];
        if (ap->is_edge) {
            vdesc.attr[fa->ai][0] = GF_RAW_MAX_BYTES + vb_base + local_desc.slot_vb_off[fa->ai];
            vdesc.attr[fa->ai][1] = (local_desc.slot_gpu_stride[fa->ai] & 0xFFFu) |
                                    ((fa->type & 15u) << 12) | ((fa->size & 15u) << 16) | ((ap->fm & 3u) << 20);
            vdesc.attr[fa->ai][2] = fa->freq;
            vdesc.attr[fa->ai][3] = ap->min_ei;
        } else {
            sim_gf_off = (sim_gf_off + 3u) & ~3u;
            u8* raw_dst = s_d3d.gf_raw_vb_mapped + (u64)par * GF_RAW_MAX_BYTES;
            memcpy(raw_dst + sim_gf_off, vm_base + ap->ea0, (size_t)ap->span_bytes);
            memset(raw_dst + sim_gf_off + ap->span_bytes, 0, 4);
            vdesc.attr[fa->ai][0] = sim_gf_off;
            vdesc.attr[fa->ai][1] = (fa->stride & 0xFFFu) |
                                    ((fa->type & 15u) << 12) | ((fa->size & 15u) << 16) | ((ap->fm & 3u) << 20);
            vdesc.attr[fa->ai][2] = fa->freq;
            vdesc.attr[fa->ai][3] = ap->min_ei;
            sim_gf_off = (sim_gf_off + ap->span_bytes + 7u) & ~3u;
        }
    }
    s_d3d.gf_raw_offset = sim_gf_off;

    /* Initial indirect draw arguments (IndexCountPerInstance starts at 0; CS_EdgeCull atomically adds 3 per surviving tri) */
    D3D12_DRAW_INDEXED_ARGUMENTS args = {0};
    args.IndexCountPerInstance = 0;
    args.InstanceCount = 1;
    args.StartIndexLocation = ib_base;
    args.BaseVertexLocation = (INT)base_ix;
    args.StartInstanceLocation = 0;
    memcpy(s_d3d.edge_args_up_mapped +
           ((u64)par * EDGE_GPU_MAX_JOBS_PER_FRAME + job_id) * sizeof(args),
           &args, sizeof(args));

    const u32 gf_desc_slot = s_d3d.gf_desc_count++;
    memcpy(s_d3d.gf_desc_cb_mapped +
           (u64)par * MAX_DRAWS * GF_DESC_STRIDE +
           (u64)gf_desc_slot * GF_DESC_STRIDE,
           &vdesc, sizeof(vdesc));

    u32* dec_tiles      = (u32*)(s_d3d.edge_tiles_up_mapped + (u64)par * EDGE_GPU_TILES_PARITY_BYTES);
    u32* cull_tiles     = dec_tiles + EDGE_GPU_MAX_DEC_GROUPS * 2u;
    for (u32 g = 0; g < dec_g; g++) {
        const u32 idx = (s_d3d.edge_dec_groups + g) * 2u;
        dec_tiles[idx + 0] = param_off;
        dec_tiles[idx + 1] = g * 64u;
    }
    for (u32 g = 0; g < cull_g; g++) {
        const u32 idx = (s_d3d.edge_cull_groups + g) * 2u;
        cull_tiles[idx + 0] = param_off;
        cull_tiles[idx + 1] = g * 64u;
    }
    s_d3d.edge_dec_groups      += dec_g;
    s_d3d.edge_cull_groups     += cull_g;
    s_d3d.edge_job_count = job_id + 1u;
    s_d3d.edge_in_offset = param_off + total_in_bytes;
    s_d3d.edge_vb_offset = vb_base + vb_need;
    s_d3d.edge_ib_offset = ib_base + total_ib_idx;
    s_d3d.edge_cull_voff = cull_vbase + local_desc.num_active_verts;

    d3d12_count_record(total_ib_idx);
    if (s_d3d.draw_count < MAX_DRAWS) {
        D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count];
        dr->pso            = NULL;
        dr->fp_sampled_mask = 0;
        dr->fpcb_slot      = 0;
        dr->vb_byte_offset = 0u;
        dr->vertex_count   = local_desc.num_active_verts;
        dr->indexed        = 1;
        dr->static_geom    = 0;
        dr->gpu_fetch      = 1;
        dr->ib_16bit       = 0;
        dr->edge_gpu_slot  = (int)job_id;
        dr->gf_desc_slot   = gf_desc_slot;
        dr->gf_start_vtx   = 0u;
        dr->ib_first       = ib_base;
        dr->index_count    = total_ib_idx;
        dr->topology       = RSX_TOPOLOGY_TRIANGLES;
        dr->textured       = s_d3d.tex_bound;
        dr->is_vp          = 1;
        dr->fp_addr        = st->shader_program;
        dr->fp_ctrl        = rec_fp_ctrl();
        dr->shader_packer  = st->shader_packer;
        dr->cull           = rsx_cull_key(st);
        dr->zs_key         = rsx_zs_key(st);
        dr->stencil_ref    = st->stencil_ref;
        dr->begin_epoch    = st->begin_epoch;
        {
            u32 _cm = st->color_mask;
            dr->cmask = ((_cm & 0x00010000) ? 1u : 0u)
                      | ((_cm & 0x00000100) ? 2u : 0u)
                      | ((_cm & 0x00000001) ? 4u : 0u)
                      | ((_cm & 0x01000000) ? 8u : 0u);
        }
        dr->alpha_ctl = ((st->alpha_test_enable ? 1u : 0u) << 16)
                      | ((st->alpha_func & 0xFFu) << 8)
                      | (st->alpha_ref & 0xFFu);
        for (int _u = 0; _u < 16; _u++) {
            dr->tex[_u].off    = s_d3d.cur_texs[_u].off;
            dr->tex[_u].raw    = s_d3d.cur_texs[_u].raw;
            dr->tex[_u].w      = s_d3d.cur_texs[_u].w;
            dr->tex[_u].h      = s_d3d.cur_texs[_u].h;
            dr->tex[_u].fmt    = s_d3d.cur_texs[_u].fmt;
            dr->tex[_u].ctrl1  = s_d3d.cur_texs[_u].ctrl1;
            dr->tex[_u].cube   = s_d3d.cur_texs[_u].cube;
            dr->tex[_u].mips   = s_d3d.cur_texs[_u].mips;
            dr->tex[_u].pitch  = s_d3d.cur_texs[_u].pitch;
            dr->tex[_u].addr   = s_d3d.cur_texs[_u].addr;
            dr->tex[_u].filter = s_d3d.cur_texs[_u].filter;
            dr->tex[_u].ctrl0  = s_d3d.cur_texs[_u].ctrl0;
            dr->tex[_u].border = s_d3d.cur_texs[_u].border;
            dr->tex[_u].loc    = s_d3d.cur_texs[_u].loc;
            dr->tex[_u].set    = s_d3d.cur_texs[_u].set;
            dr->tex_rt[_u]     = -1;
        }
        dr->tex_slot = -1;
        dr->vs_idx   = vs_idx;
        dr->is_clear = 0;
        dr->blend    = st->blend_enable;
        dr->blend_key = rsx_blend_key(st, dr->blend);
        dr->rt_off   = current_rt_off(&dr->rt_w, &dr->rt_h, dr->rt_mrt); rec_zeta(dr);
        dr->rt_fmt   = st->surface_format;
        rec_vp_scissor(dr);
        rec_poly_offset_and_blend(dr);
        dr->cb_slot  = s_d3d.draw_count;
        vp_record_cb(s_d3d.draw_count, dr->vs_idx, dr);
        d3d12_note_main_rt_draw(dr);
        s_d3d.draw_count++;
    }
    s_d3d.merge_prev_draw = 0;
    s_d3d.merge_run_dc    = 0;
    s_ix_run_valid        = 0;
    s_perf_gf_draws++;
    s_perf_nverts += local_desc.num_active_verts;
    (void)first; (void)count;
    return 1;
}

static void d3d12_draw_indexed(void* ud, u32 primitive, u32 first, u32 count)
{
    /* RSX_LIVE_FEED_DBG=1: pair with the [feed] method counts so "the FIFO
     * carries no draw batches" can be checked against "the backend is told
     * to draw" in the same run. */
    { static int dbg = -1; if (dbg < 0) dbg = getenv("RSX_LIVE_FEED_DBG") ? 1 : 0;
      if (dbg) { static long long n = 0;
          if (((++n) % 20000) == 0)
              printf("[backend] indexed callbacks=%lld (prim=%u count=%u)\n", n, primitive, count), fflush(stdout); } }
    (void)ud;
    static int log_count = 0;
    if (log_count < 8) {
        printf("[D3D12] draw_indexed(prim=%u, first=%u, count=%u)\n",
               primitive, first, count);
        log_count++;
    }
    s_d3d12_stats.calls++;
    if (!s_d3d.pipeline_ready) D3D12_DROP(D3D12_DROP_NOT_READY);
    if (count == 0 || count > MAX_VERTICES) D3D12_DROP(D3D12_DROP_BAD_COUNT);
    if (!s_d3d.vp_vb_mapped || !s_d3d.vp_root_sig) D3D12_DROP(D3D12_DROP_NO_VP_RESOURCES);

    /* Expand through the VP path (indices resolved CPU-side): QUADS -> two
     * triangles per quad, TRIANGLES straight through, STRIP/FAN -> triangle
     * list. Other primitives are skipped rather than drawn wrong. */
    d3d12_flush_if_full();
    const rsx_state* st = s_d3d.current_rsx_state;
    const int vs_idx = vp_get_vs(st);
    const u32 req_mask = vp_vs_input_mask(vs_idx);
    if (s_d3d.edge_gpu_ready && edge_try_draw_indexed(st, vs_idx, req_mask, first, count))
        return;
    u32 emitted = 0;
    u32 rec = s_d3d.vp_vb_offset;
    const long long vs_t0 = vs_begin_indexed(st, primitive, first, count);
    int ix_used = 0, ix_cont = 0, ix_dc_hit = 0, static_hit = 0, gf_used = 0;
    u32 ix_hit_vboff = 0, ix_hit_nverts = 0, ix_hit_ib0 = 0;
    u32 gf_desc_slot = 0, gf_ib0 = 0;
    u8  gf_ib16 = 0;
    u64 ix_dc_key = 0, ix_dc_fp = 0;
    int ix_dc_has_key = 0;
    VPSlot ix_pre_tmpl[16];
    FastAttr ix_pre_attrs[16];
    int ix_pre_en_cnt = 0;
    u32 ix_pre_idx_ea = 0xFFFFFFFFu;
    const u32 fpnow = st ? st->shader_program : 0;
    const u32 epnow = st ? st->begin_epoch : 0;
    const int can_merge_prev = (s_d3d.merge_prev_draw && s_d3d.draw_count > 0 &&
                                s_d3d.merge_first_end == first &&
                                primitive == RSX_PRIMITIVE_TRIANGLES &&
                                s_d3d.draws[s_d3d.draw_count - 1].indexed &&
                                !s_d3d.draws[s_d3d.draw_count - 1].static_geom &&
                                !s_d3d.draws[s_d3d.draw_count - 1].gpu_fetch &&
                                s_d3d.draws[s_d3d.draw_count - 1].fp_addr == fpnow &&
                                s_d3d.draws[s_d3d.draw_count - 1].begin_epoch == epnow);
    const u32 ib0 = s_d3d.vp_ib_offset;
    u32 decode_mask = req_mask;
    if (ix_on()) {
        if (ix_dc_on() &&
            (primitive == RSX_PRIMITIVE_TRIANGLES ||
             primitive == RSX_PRIMITIVE_TRIANGLE_STRIP ||
             primitive == RSX_PRIMITIVE_TRIANGLE_FAN ||
             primitive == RSX_PRIMITIVE_POLYGON ||
             primitive == RSX_PRIMITIVE_QUADS)) {
            const double _tk = perf_on() ? perf_now() : 0.0;
            ix_dc_has_key = ix_dc_build_key_fp(st, primitive, first, count,
                                               &ix_dc_key, &ix_dc_fp,
                                               ix_pre_tmpl,
                                               ix_pre_attrs, &ix_pre_en_cnt, &ix_pre_idx_ea);
            if (_tk > 0.0) s_perf_key += perf_now() - _tk;
        }
        const int sc_eligible = (s_d3d.static_vb_gpu && s_d3d.static_ib_gpu && ix_dc_has_key &&
                                 !can_merge_prev && count >= 12u &&
                                 !(primitive == RSX_PRIMITIVE_TRIANGLES && (count % 3u) != 0u));
        StaticGeomEntry* sc_promote_entry = NULL;
        StaticGeomEntry* sc_found = NULL;
        u32 sc_set = 0;
        if (sc_eligible) {
            sc_set = (u32)(ix_dc_key ^ (ix_dc_key >> 14)) & (VP_STATIC_SETS - 1u);
            for (int w = 0; w < 2; w++) {
                StaticGeomEntry* e = &s_sc_table[sc_set][w];
                if (e->gen == s_sc_gen && e->state != 0 && e->key == ix_dc_key &&
                    e->first == first && e->count == count) {
                    sc_found = e;
                    if (e->state == 2) {
                        if (e->fp == ix_dc_fp && (e->decoded_mask & req_mask) == req_mask) {
                            static_hit = 1;
                            ix_used = 1;
                            emitted = e->index_count;
                            ix_hit_vboff = e->vb_byte_offset;
                            ix_hit_nverts = e->vertex_count;
                            ix_hit_ib0 = e->ib_first;
                            e->last_frame = s_d3d.producer_frame_count;
                            s_perf_sc_hit++;
                        } else {
                            if (e->fp != ix_dc_fp && e->churn < 255) e->churn++;
                            e->state = 1;
                            e->fp = ix_dc_fp;
                            e->last_frame = s_d3d.producer_frame_count;
                        }
                    } else if (e->state == 1) {
                        if (e->fp == ix_dc_fp && e->last_frame != s_d3d.producer_frame_count &&
                            e->churn < 2 &&
                            !s_static_need_reset && s_static_promote_n[s_d3d.vp_parity] < VP_STATIC_MAX_PROMOTES) {
                            sc_promote_entry = e;
                            decode_mask = 0xFFFFu;
                        } else if (e->fp != ix_dc_fp) {
                            if (e->churn < 255) e->churn++;
                            e->fp = ix_dc_fp;
                            e->last_frame = s_d3d.producer_frame_count;
                        }
                    }
                    break;
                }
            }
        }
        if (!static_hit) {
            /* Never take an s_ix_dc hit while extending a live (non-DC) BEGIN/END
             * triangle run: a hit points into an older vp_ib slice and would split
             * a 256-index batch stream out of phase (% 3 != 0). */
            if (!sc_promote_entry && ix_dc_has_key && !(can_merge_prev && !s_d3d.merge_run_dc)) {
                const IxDrawCacheEntry* ce = &s_ix_dc[(u32)(ix_dc_key ^ (ix_dc_key >> 12)) & (IX_DC_SIZE - 1u)];
                if (ce->gen == s_ix_dc_gen && ce->key == ix_dc_key && ce->fp == ix_dc_fp &&
                    ce->first == first && ce->count == count && ce->index_count > 0) {
                    if (ce->gpu_fetch) {
                        if (!can_merge_prev && (ce->decoded_mask & req_mask) == req_mask &&
                            s_d3d.gf_enabled && vs_idx >= 0 && s_d3d.vp_vs[vs_idx].vs_gf &&
                            fpnow != 0u) {
                            ix_dc_hit = 1;
                            ix_used = 1;
                            gf_used = 1;
                            emitted = ce->index_count;
                            gf_ib0 = ce->ib_first;
                            gf_ib16 = ce->ib_16bit;
                            gf_desc_slot = ce->gf_desc_slot;
                        } else if ((ce->decoded_mask & req_mask) != req_mask) {
                            decode_mask = 0xFFFFu;
                        }
                    } else if ((ce->decoded_mask & req_mask) == req_mask) {
                        ix_dc_hit = 1;
                        ix_used = 1;
                        emitted = ce->index_count;
                        ix_hit_vboff = ce->vb_byte_offset;
                        ix_hit_nverts = ce->vertex_count;
                        ix_hit_ib0 = ce->ib_first;
                    } else {
                        decode_mask = 0xFFFFu;
                    }
                }
            }
            /* Extending a cached (s_ix_dc) BEGIN/END triangle run: if this batch
             * missed s_ix_dc or landed non-contiguously in vp_ib, NEVER split the
             * triangle stream (256 % 3 != 0 shifts every following triangle out of
             * phase, turning meshes into Swiss cheese). Re-upload the entire run
             * contiguously from merge_run_first and convert the run to live mode. */
            if (can_merge_prev && s_d3d.merge_run_dc) {
                D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
                if (ix_dc_hit &&
                    pv->vb_byte_offset == ix_hit_vboff &&
                    pv->ib_first + pv->index_count == ix_hit_ib0) {
                    vs_end(vs_t0, emitted);
                    pv->index_count += emitted;
                    if (ix_hit_nverts > pv->vertex_count) pv->vertex_count = ix_hit_nverts;
                    s_d3d.merge_first_end = first + count;
                    return;
                }
                const u32 run_total = (first + count) - s_d3d.merge_run_first;
                const u32 run_ib0 = s_d3d.vp_ib_offset;
                const u32 run_emitted = upload_tris_vp_ix(st, s_d3d.merge_run_first, run_total, 0, decode_mask, 0);
                if (run_emitted) {
                    vs_end(vs_t0, run_emitted);
                    pv->vb_byte_offset = s_ix_vbase * VP_VERT_STRIDE;
                    pv->vertex_count   = s_ix_nverts;
                    pv->ib_first       = run_ib0;
                    pv->index_count    = run_emitted;
                    s_d3d.merge_run_dc = 0;
                    s_d3d.merge_first_end = first + count;
                    return;
                }
                ix_dc_hit = 0;
                ix_used = 0;
                emitted = 0;
            }
            if (!ix_dc_hit) {
                const int force_fresh = (sc_promote_entry != NULL) ? 1 : 0;
                const int can_gf = (!sc_promote_entry && !can_merge_prev &&
                                    s_d3d.gf_enabled && vs_idx >= 0 &&
                                    s_d3d.vp_vs[vs_idx].vs_gf != NULL &&
                                    fpnow != 0u &&
                                    !(primitive == RSX_PRIMITIVE_TRIANGLES && (count % 3u) != 0u));
                if (can_gf) {
                    emitted = gf_upload_indexed(st, primitive, first, count, decode_mask,
                                                &gf_desc_slot, &gf_ib0, &gf_ib16,
                                                ix_dc_has_key ? ix_pre_tmpl : NULL,
                                                ix_dc_has_key ? ix_pre_attrs : NULL,
                                                ix_dc_has_key ? ix_pre_en_cnt : 0,
                                                ix_dc_has_key ? ix_pre_idx_ea : 0xFFFFFFFFu);
                    if (emitted) {
                        gf_used = 1;
                        ix_used = 1;
                        s_ix_run_valid = 0;
                    } else {
                        s_perf_gf_fb++;
                    }
                }
                if (!gf_used) {
                    if (primitive == RSX_PRIMITIVE_TRIANGLES) {
                        ix_cont = force_fresh ? 0 : ix_can_continue(first, decode_mask);
                        emitted = upload_tris_vp_ix(st, first, count, ix_cont, decode_mask, force_fresh);
                        ix_used = emitted != 0;
                    } else if (primitive == RSX_PRIMITIVE_TRIANGLE_STRIP ||
                               primitive == RSX_PRIMITIVE_TRIANGLE_FAN ||
                               primitive == RSX_PRIMITIVE_POLYGON) {
                        emitted = upload_strip_vp_ix(st, first, count,
                                                     primitive != RSX_PRIMITIVE_TRIANGLE_STRIP,
                                                     decode_mask, force_fresh);
                        ix_used = emitted != 0;
                    } else if (primitive == RSX_PRIMITIVE_QUADS) {
                        emitted = upload_quads_vp_ix(st, first, count, decode_mask, force_fresh);
                        ix_used = emitted != 0;
                    }
                }
                if (!gf_used && ix_used && sc_promote_entry) {
                    if (s_ix_nverts > 0 &&
                        s_static_vb_used + s_ix_nverts <= VP_STATIC_MAX_VERTS &&
                        s_static_ib_used + emitted <= VP_STATIC_MAX_INDICES) {
                        u32 dst_vbase = s_static_vb_used;
                        u32 dst_ib0   = s_static_ib_used;
                        s_static_vb_used += s_ix_nverts;
                        s_static_ib_used += emitted;
                        StaticPromoteCopy* pr = &s_static_promotes[s_d3d.vp_parity][s_static_promote_n[s_d3d.vp_parity]++];
                        pr->src_vb_byte = s_ix_vbase * VP_VERT_STRIDE;
                        pr->dst_vb_byte = dst_vbase * VP_VERT_STRIDE;
                        pr->vb_bytes    = s_ix_nverts * VP_VERT_STRIDE;
                        pr->src_ib_off  = ib0;
                        pr->dst_ib_off  = dst_ib0;
                        pr->ib_count    = emitted;

                        sc_promote_entry->state          = 2;
                        sc_promote_entry->decoded_mask   = decode_mask;
                        sc_promote_entry->vb_byte_offset = pr->dst_vb_byte;
                        sc_promote_entry->vertex_count   = s_ix_nverts;
                        sc_promote_entry->ib_first       = dst_ib0;
                        sc_promote_entry->index_count    = emitted;
                        sc_promote_entry->last_frame     = s_d3d.producer_frame_count;

                        static_hit     = 1;
                        ix_hit_vboff   = sc_promote_entry->vb_byte_offset;
                        ix_hit_nverts  = sc_promote_entry->vertex_count;
                        ix_hit_ib0     = sc_promote_entry->ib_first;
                        s_ix_run_valid = 0;
                        s_perf_sc_prom++;
                    } else if (s_static_vb_used + s_ix_nverts > VP_STATIC_MAX_VERTS ||
                               s_static_ib_used + emitted > VP_STATIC_MAX_INDICES) {
                        s_static_need_reset = 1;
                    }
                }
                if (ix_used && ix_dc_has_key && !static_hit) {
                    IxDrawCacheEntry* ce = &s_ix_dc[(u32)(ix_dc_key ^ (ix_dc_key >> 12)) & (IX_DC_SIZE - 1u)];
                    ce->key = ix_dc_key;
                    ce->fp = ix_dc_fp;
                    ce->gen = s_ix_dc_gen;
                    ce->first = first;
                    ce->count = count;
                    if (gf_used) {
                        ce->decoded_mask = decode_mask;
                        ce->vb_byte_offset = 0u;
                        ce->vertex_count = count;
                        ce->ib_first = gf_ib0;
                        ce->index_count = emitted;
                        ce->gpu_fetch = 1u;
                        ce->ib_16bit = gf_ib16;
                        ce->gf_desc_slot = gf_desc_slot;
                    } else {
                        ce->decoded_mask = s_ix_decoded_mask ? s_ix_decoded_mask : decode_mask;
                        ce->vb_byte_offset = s_ix_vbase * VP_VERT_STRIDE;
                        ce->vertex_count = s_ix_nverts;
                        ce->ib_first = ib0;
                        ce->index_count = emitted;
                        ce->gpu_fetch = 0u;
                        ce->ib_16bit = 0u;
                        ce->gf_desc_slot = 0u;
                    }
                }
            }
            if (ix_used && !static_hit && sc_eligible) {
                if (!sc_found) {
                    StaticGeomEntry* e0 = &s_sc_table[sc_set][0];
                    StaticGeomEntry* e1 = &s_sc_table[sc_set][1];
                    StaticGeomEntry* dst_e = NULL;
                    if (e0->gen != s_sc_gen || e0->state == 0) dst_e = e0;
                    else if (e1->gen != s_sc_gen || e1->state == 0) dst_e = e1;
                    else {
                        int ev0 = !(e0->state == 2 && e0->last_frame == s_d3d.producer_frame_count);
                        int ev1 = !(e1->state == 2 && e1->last_frame == s_d3d.producer_frame_count);
                        if (ev0 && ev1) {
                            if (e0->state != e1->state) dst_e = (e0->state != 2) ? e0 : e1;
                            else dst_e = (e0->last_frame <= e1->last_frame) ? e0 : e1;
                        } else if (ev0) dst_e = e0;
                        else if (ev1) dst_e = e1;
                    }
                    if (dst_e) {
                        memset(dst_e, 0, sizeof(*dst_e));
                        dst_e->key        = ix_dc_key;
                        dst_e->fp         = ix_dc_fp;
                        dst_e->gen        = s_sc_gen;
                        dst_e->first      = first;
                        dst_e->count      = count;
                        dst_e->last_frame = s_d3d.producer_frame_count;
                        dst_e->state      = 1;
                    }
                }
                s_perf_sc_miss++;
            }
        }
    }
    if (ix_used) { /* the indexed run took it */ }
    else if (primitive == RSX_PRIMITIVE_QUADS)        emitted = upload_quads_vp_indexed(st, first, count, decode_mask);
    else if (primitive == RSX_PRIMITIVE_TRIANGLES)    emitted = upload_tris_vp_indexed(st, first, count, decode_mask);
    else if (primitive == RSX_PRIMITIVE_TRIANGLE_STRIP) emitted = upload_strip_vp_indexed(st, first, count, 0, decode_mask);
    else if (primitive == RSX_PRIMITIVE_TRIANGLE_FAN ||
             primitive == RSX_PRIMITIVE_POLYGON)        emitted = upload_strip_vp_indexed(st, first, count, 1, decode_mask);
    else if (primitive == RSX_PRIMITIVE_QUAD_STRIP)     emitted = upload_quad_strip_vp_indexed(st, first, count, decode_mask);
    else {
        static int _skip = 0;
        if (PS3_LOG_FIRST(_skip, 3))
            printf("[D3D12] draw_indexed: skipping prim=%u (not wired)\n", primitive);
        D3D12_DROP(D3D12_DROP_PRIM_UNWIRED);
    }
    vs_end(vs_t0, emitted);
    if (ix_dc_hit && !gf_used && s_d3d.merge_prev_draw && s_d3d.draw_count > 0 &&
        s_d3d.merge_first_end == first && primitive == RSX_PRIMITIVE_TRIANGLES &&
        !s_d3d.draws[s_d3d.draw_count - 1].static_geom &&
        !s_d3d.draws[s_d3d.draw_count - 1].gpu_fetch) {
        D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
        if (pv->indexed && pv->fp_addr == fpnow &&
            pv->begin_epoch == epnow &&
            pv->vb_byte_offset == ix_hit_vboff &&
            pv->ib_first + pv->index_count == ix_hit_ib0) {
            pv->index_count += emitted;
            if (ix_hit_nverts > pv->vertex_count) pv->vertex_count = ix_hit_nverts;
            s_d3d.merge_first_end = first + count;
            return;
        }
    }
    if (ix_used && ix_cont) {          /* a batch of the previous record's run */
        D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
        pv->index_count += emitted;
        pv->vertex_count = s_ix_nverts;
        s_d3d.merge_first_end = first + count;
        return;
    }
    /* Same BEGIN/END batch concatenation as the non-indexed path: this title's
     * fluid arrives as ~3000 DRAW_INDEX_ARRAY batches of 256, and 256 is not a
     * multiple of 3, so every batch after the first assembled out of phase. */
    if (emitted && !ix_used && !gf_used && s_d3d.merge_prev_draw && s_d3d.draw_count > 0 &&
        s_d3d.merge_first_end == first && primitive == RSX_PRIMITIVE_TRIANGLES &&
        !s_d3d.draws[s_d3d.draw_count - 1].indexed &&
        !s_d3d.draws[s_d3d.draw_count - 1].gpu_fetch) {
        D3D12DrawRecord* pv = &s_d3d.draws[s_d3d.draw_count - 1];
        u32 fpnow = s_d3d.current_rsx_state
                    ? s_d3d.current_rsx_state->shader_program : 0;
        if (pv->is_vp && pv->topology == RSX_TOPOLOGY_TRIANGLES &&
            pv->fp_addr == fpnow &&
            pv->begin_epoch == (s_d3d.current_rsx_state
                                ? s_d3d.current_rsx_state->begin_epoch : 0) &&
            pv->vb_byte_offset + pv->vertex_count * VP_VERT_STRIDE == rec) {
            pv->vertex_count += emitted;
            s_d3d.merge_first_end = first + count;
            return;
        }
    }
    d3d12_count_record(emitted);
    if (emitted && s_d3d.draw_count < MAX_DRAWS) {
        D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count];
        dr->pso            = NULL;
        dr->fp_sampled_mask = 0;
        dr->fpcb_slot      = 0;
        dr->vb_byte_offset = rec;
        dr->vertex_count   = emitted;
        dr->indexed        = ix_used;
        dr->static_geom    = static_hit ? 1u : 0u;
        dr->gpu_fetch      = gf_used ? 1u : 0u;
        dr->ib_16bit       = gf_used ? gf_ib16 : 0u;
        dr->edge_gpu_slot  = -1;
        dr->gf_desc_slot   = gf_used ? gf_desc_slot : 0u;
        dr->gf_start_vtx   = 0u;
        if (gf_used) {
            dr->vb_byte_offset = 0u;
            dr->vertex_count   = count;
            dr->ib_first       = gf_ib0;
            dr->index_count    = emitted;
        } else if (ix_used) {
            if (static_hit || ix_dc_hit) {
                dr->vb_byte_offset = ix_hit_vboff;
                dr->vertex_count   = ix_hit_nverts;
                dr->ib_first       = ix_hit_ib0;
                dr->index_count    = emitted;
            } else {
                dr->vb_byte_offset = s_ix_vbase * VP_VERT_STRIDE;
                dr->vertex_count   = s_ix_nverts;
                dr->ib_first       = ib0;
                dr->index_count    = emitted;
            }
        }
        dr->topology       = RSX_TOPOLOGY_TRIANGLES;
        dr->textured       = s_d3d.tex_bound;
        dr->is_vp          = 1;
        dr->fp_addr = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_program : 0;
        dr->fp_ctrl = rec_fp_ctrl();
        dr->shader_packer = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_packer : 0;
        dr->cull = rsx_cull_key(s_d3d.current_rsx_state); dr->zs_key = rsx_zs_key(s_d3d.current_rsx_state); dr->stencil_ref = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->stencil_ref : 0;
        dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
        dr->cmask = 0xF;
        if (s_d3d.current_rsx_state) {
            u32 _cm = s_d3d.current_rsx_state->color_mask;
            dr->cmask = ((_cm & 0x00010000) ? 1u : 0u)   /* R */
                      | ((_cm & 0x00000100) ? 2u : 0u)   /* G */
                      | ((_cm & 0x00000001) ? 4u : 0u)   /* B */
                      | ((_cm & 0x01000000) ? 8u : 0u);  /* A */
        }
        dr->alpha_ctl = 0;
        if (s_d3d.current_rsx_state)
            dr->alpha_ctl = ((s_d3d.current_rsx_state->alpha_test_enable ? 1u : 0u) << 16)
                          | ((s_d3d.current_rsx_state->alpha_func & 0xFFu) << 8)
                          | (s_d3d.current_rsx_state->alpha_ref & 0xFFu);
        for (int _u = 0; _u < 16; _u++) {
            dr->tex[_u].off = s_d3d.cur_texs[_u].off;
            dr->tex[_u].raw = s_d3d.cur_texs[_u].raw;
            dr->tex[_u].w   = s_d3d.cur_texs[_u].w;
            dr->tex[_u].h   = s_d3d.cur_texs[_u].h;
            dr->tex[_u].fmt = s_d3d.cur_texs[_u].fmt;
            dr->tex[_u].ctrl1 = s_d3d.cur_texs[_u].ctrl1;
            dr->tex[_u].cube  = s_d3d.cur_texs[_u].cube;
            dr->tex[_u].mips  = s_d3d.cur_texs[_u].mips;
            dr->tex[_u].pitch = s_d3d.cur_texs[_u].pitch;
            dr->tex[_u].addr = s_d3d.cur_texs[_u].addr;
            dr->tex[_u].filter = s_d3d.cur_texs[_u].filter;
            dr->tex[_u].ctrl0 = s_d3d.cur_texs[_u].ctrl0;
            dr->tex[_u].border = s_d3d.cur_texs[_u].border;
            dr->tex[_u].loc = s_d3d.cur_texs[_u].loc;
            dr->tex[_u].set = s_d3d.cur_texs[_u].set;
            dr->tex_rt[_u]  = -1;
        }
        dr->tex_slot = -1;
        dr->vs_idx = vs_idx;
        dr->is_clear = 0;
        dr->blend = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->blend_enable : 1;
        dr->blend_key = rsx_blend_key(s_d3d.current_rsx_state, dr->blend);
        dr->rt_off = current_rt_off(&dr->rt_w, &dr->rt_h, dr->rt_mrt); rec_zeta(dr);
        dr->rt_fmt = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->surface_format : 0;
        rec_vp_scissor(dr);
        rec_poly_offset_and_blend(dr);
        dr->cb_slot = s_d3d.draw_count;
                vp_record_cb(s_d3d.draw_count, dr->vs_idx, dr);
        d3d12_note_main_rt_draw(dr);
        s_d3d.draw_count++;
        /* Anchor for merging the next batch of this indexed stream. */
        s_d3d.merge_prev_draw = (!static_hit && !gf_used && primitive == RSX_PRIMITIVE_TRIANGLES);
        s_d3d.merge_first_end = first + count;
        s_d3d.merge_run_first = first;
        s_d3d.merge_run_dc    = (static_hit || gf_used) ? 0 : ix_dc_hit;
    }
}

static void d3d12_draw_immediate(void* ud, u32 primitive, const float (*verts)[16][4], u32 count)
{
    (void)ud;
    if (!verts || !count) return;
    if (!s_d3d.pipeline_ready || !s_d3d.vp_vb_mapped || !s_d3d.vp_root_sig) return;
    d3d12_flush_if_full();
    s_d3d.merge_prev_draw = 0;
    s_d3d.merge_run_dc = 0;
    s_ix_run_valid = 0;
    s_d3d12_stats.calls++;

    u32 rec = s_d3d.vp_vb_offset;
    u32 maxv = (s_d3d.vp_vb_max_verts * VP_VERT_STRIDE - s_d3d.vp_vb_offset) / VP_VERT_STRIDE;
    VPSlot* out = (VPSlot*)((u8*)s_d3d.vp_vb_mapped
        + (u64)s_d3d.vp_parity * s_d3d.vp_vb_max_verts * VP_VERT_STRIDE + s_d3d.vp_vb_offset);
    u32 o = 0;
    if (primitive == RSX_PRIMITIVE_QUADS) {
        u32 quads = count / 4u;
        if (quads * 6u > maxv) quads = maxv / 6u;
        for (u32 q = 0; q < quads; q++) {
            u32 b = q * 4u;
            memcpy(&out[(o + 0) * 16], verts[b + 0], VP_VERT_STRIDE);
            memcpy(&out[(o + 1) * 16], verts[b + 1], VP_VERT_STRIDE);
            memcpy(&out[(o + 2) * 16], verts[b + 2], VP_VERT_STRIDE);
            memcpy(&out[(o + 3) * 16], verts[b + 0], VP_VERT_STRIDE);
            memcpy(&out[(o + 4) * 16], verts[b + 2], VP_VERT_STRIDE);
            memcpy(&out[(o + 5) * 16], verts[b + 3], VP_VERT_STRIDE);
            o += 6u;
        }
    } else if (primitive == RSX_PRIMITIVE_TRIANGLES) {
        u32 n = count - (count % 3u);
        if (n > maxv) n = maxv - (maxv % 3u);
        for (u32 i = 0; i < n; i++) {
            memcpy(&out[o * 16], verts[i], VP_VERT_STRIDE);
            o++;
        }
    } else if (primitive == RSX_PRIMITIVE_TRIANGLE_STRIP) {
        u32 tris = (count >= 3u) ? (count - 2u) : 0u;
        if (tris * 3u > maxv) tris = maxv / 3u;
        for (u32 t = 0; t < tris; t++) {
            u32 i0 = (t & 1u) ? (t + 1u) : t;
            u32 i1 = (t & 1u) ? t : (t + 1u);
            u32 i2 = t + 2u;
            memcpy(&out[(o + 0) * 16], verts[i0], VP_VERT_STRIDE);
            memcpy(&out[(o + 1) * 16], verts[i1], VP_VERT_STRIDE);
            memcpy(&out[(o + 2) * 16], verts[i2], VP_VERT_STRIDE);
            o += 3u;
        }
    } else if (primitive == RSX_PRIMITIVE_TRIANGLE_FAN || primitive == RSX_PRIMITIVE_POLYGON) {
        u32 tris = (count >= 3u) ? (count - 2u) : 0u;
        if (tris * 3u > maxv) tris = maxv / 3u;
        for (u32 t = 0; t < tris; t++) {
            memcpy(&out[(o + 0) * 16], verts[0], VP_VERT_STRIDE);
            memcpy(&out[(o + 1) * 16], verts[t + 1u], VP_VERT_STRIDE);
            memcpy(&out[(o + 2) * 16], verts[t + 2u], VP_VERT_STRIDE);
            o += 3u;
        }
    } else if (primitive == RSX_PRIMITIVE_QUAD_STRIP) {
        u32 quads = (count >= 4u) ? ((count - 2u) / 2u) : 0u;
        if (quads * 6u > maxv) quads = maxv / 6u;
        for (u32 q = 0; q < quads; q++) {
            u32 b = q * 2u;
            memcpy(&out[(o + 0) * 16], verts[b + 0], VP_VERT_STRIDE);
            memcpy(&out[(o + 1) * 16], verts[b + 1], VP_VERT_STRIDE);
            memcpy(&out[(o + 2) * 16], verts[b + 3], VP_VERT_STRIDE);
            memcpy(&out[(o + 3) * 16], verts[b + 0], VP_VERT_STRIDE);
            memcpy(&out[(o + 4) * 16], verts[b + 3], VP_VERT_STRIDE);
            memcpy(&out[(o + 5) * 16], verts[b + 2], VP_VERT_STRIDE);
            o += 6u;
        }
    }
    if (!o) return;
    s_d3d.vp_vb_offset += o * VP_VERT_STRIDE;
    d3d12_count_record(o);
    if (s_d3d.draw_count < MAX_DRAWS) {
        D3D12DrawRecord* dr = &s_d3d.draws[s_d3d.draw_count];
        memset(dr, 0, sizeof(*dr));
        dr->edge_gpu_slot  = -1;
        dr->vb_byte_offset = rec;
        dr->vertex_count   = o;
        dr->topology       = RSX_TOPOLOGY_TRIANGLES;
        dr->textured       = s_d3d.tex_bound;
        dr->is_vp          = 1;
        dr->fp_addr = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_program : 0;
        dr->fp_ctrl = rec_fp_ctrl();
        dr->shader_packer = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->shader_packer : 0;
        dr->cull = rsx_cull_key(s_d3d.current_rsx_state);
        dr->zs_key = rsx_zs_key(s_d3d.current_rsx_state);
        dr->stencil_ref = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->stencil_ref : 0;
        dr->begin_epoch = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->begin_epoch : 0;
        dr->cmask = 0xF;
        if (s_d3d.current_rsx_state) {
            u32 _cm = s_d3d.current_rsx_state->color_mask;
            dr->cmask = ((_cm & 0x00010000) ? 1u : 0u)
                      | ((_cm & 0x00000100) ? 2u : 0u)
                      | ((_cm & 0x00000001) ? 4u : 0u)
                      | ((_cm & 0x01000000) ? 8u : 0u);
        }
        dr->alpha_ctl = 0;
        if (s_d3d.current_rsx_state)
            dr->alpha_ctl = ((s_d3d.current_rsx_state->alpha_test_enable ? 1u : 0u) << 16)
                          | ((s_d3d.current_rsx_state->alpha_func & 0xFFu) << 8)
                          | (s_d3d.current_rsx_state->alpha_ref & 0xFFu);
        for (int _u = 0; _u < 16; _u++) {
            dr->tex[_u].off    = s_d3d.cur_texs[_u].off;
            dr->tex[_u].raw    = s_d3d.cur_texs[_u].raw;
            dr->tex[_u].w      = s_d3d.cur_texs[_u].w;
            dr->tex[_u].h      = s_d3d.cur_texs[_u].h;
            dr->tex[_u].fmt    = s_d3d.cur_texs[_u].fmt;
            dr->tex[_u].ctrl1  = s_d3d.cur_texs[_u].ctrl1;
            dr->tex[_u].cube   = s_d3d.cur_texs[_u].cube;
            dr->tex[_u].mips   = s_d3d.cur_texs[_u].mips;
            dr->tex[_u].pitch  = s_d3d.cur_texs[_u].pitch;
            dr->tex[_u].addr   = s_d3d.cur_texs[_u].addr;
            dr->tex[_u].filter = s_d3d.cur_texs[_u].filter;
            dr->tex[_u].ctrl0  = s_d3d.cur_texs[_u].ctrl0;
            dr->tex[_u].border = s_d3d.cur_texs[_u].border;
            dr->tex[_u].loc    = s_d3d.cur_texs[_u].loc;
            dr->tex[_u].set    = s_d3d.cur_texs[_u].set;
            dr->tex_rt[_u]     = -1;
            dr->tex_ds[_u]     = -1;
            dr->tex_cube[_u]   = -1;
            dr->tex_mip[_u]    = -1;
        }
        dr->tex_slot = -1;
        dr->vs_idx = vp_get_vs(s_d3d.current_rsx_state);
        dr->is_clear = 0;
        dr->blend = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->blend_enable : 0;
        dr->blend_key = rsx_blend_key(s_d3d.current_rsx_state, dr->blend);
        dr->rt_off = current_rt_off(&dr->rt_w, &dr->rt_h, dr->rt_mrt); rec_zeta(dr);
        dr->rt_fmt = s_d3d.current_rsx_state ? s_d3d.current_rsx_state->surface_format : 0;
        rec_vp_scissor(dr);
        rec_poly_offset_and_blend(dr);
        dr->cb_slot = s_d3d.draw_count;
        vp_record_cb(s_d3d.draw_count, dr->vs_idx, dr);
        { static int _imlog = 0;
          if (_imlog < 12) {
              _imlog++;
              fprintf(stderr, "[D3D12] draw_immediate #%d prim=%u in=%u out=%u rt=0x%X(%ux%u) fp=0x%X vs=%d\n",
                      _imlog, primitive, count, o, dr->rt_off, dr->rt_w, dr->rt_h, dr->fp_addr, dr->vs_idx);
          } }
        d3d12_note_main_rt_draw(dr);
        s_d3d.draw_count++;
    }
}

static void d3d12_bind_texture(void* ud, u32 unit, const rsx_texture_state* tex)
{
    (void)ud;
    extern uint8_t* vm_base;
    extern u32 cellGcmResolveOffset(u32);

    u32 width  = (tex->image_rect >> 16) & 0xFFFF;
    u32 height = tex->image_rect & 0xFFFF;
    u32 format = (tex->format >> 8) & 0xFF;
    u32 offset = tex->offset;
    /* TEXFMT_ALL=1: every distinct texture a draw binds, whatever its format.
     * TEXFMTDBG logs only the formats this backend binds; a format it drops
     * (the draw then samples nothing) never shows up there. */
    { static int ta = -1;
      if (ta < 0) ta = getenv("TEXFMT_ALL") ? 1 : 0;
      if (ta) {
          static u32 seen[256]; static int ns = 0; int known = 0;
          const u32 key = offset ^ (format << 24) ^ unit;
          for (int k = 0; k < ns; k++) if (seen[k] == key) known = 1;
          if (!known && ns < 256) { seen[ns++] = key;
              fprintf(stderr, "[TEXFMT_ALL] unit=%u fmt=0x%02X %ux%u pitch=%u off=0x%08X "
                              "remap=0x%08X ctrl0=0x%08X filter=0x%08X%c",
                      unit, format, (tex->image_rect >> 16) & 0xFFFF, tex->image_rect & 0xFFFF,
                      tex->control3 & 0xFFFFF, offset, tex->control1, tex->control0, tex->filter, 10); }
      } }
    /* CUBEDBG=1: NV4097_SET_TEXTURE_FORMAT bit 2 is the cubemap flag, and the
     * line above throws it away with the rest of the low byte. Nothing in this
     * backend handles cube textures, so a cubemap bound for an environment
     * reflection is sampled as a plain 2D image -- which is what the chrome
     * faucet's black patches and banded escutcheons look like. */
    { static int cd = -1;
      if (cd < 0) { const char* e = getenv("CUBEDBG"); cd = e ? atoi(e) : 0; }
      if (cd && (tex->format & 4)) {
          static u32 seen[8]; static int ns = 0; int known = 0;
          for (int k = 0; k < ns; k++) if (seen[k] == offset) known = 1;
          if (!known && ns < 8) { seen[ns++] = offset;
              fprintf(stderr, "[CUBE] unit=%u offset=0x%08X %ux%u fmt=0x%02X"
                              " raw_format=0x%08X (cubemap bit SET)%c",
                      unit, offset, width, height, format, tex->format, 10); }
      } }

    static int log_count = 0;
    if (log_count < 10) {
        printf("[D3D12] bind_texture(unit=%u, offset=0x%X, fmt=0x%02X, %ux%u)\n",
               unit, offset, format, width, height);
        log_count++;
    }
    /* MOVIE_BIND=1: trace movie-plane binds (640x360 Y / 320x180 U/V) with the
     * resolved EA + a content probe -- used to diagnose the Bink frame-buffer
     * ring mismatch (the draw binds a cleared buffer 0x4D80 before the one the
     * decoder actually fills). */
    if (env_on("MOVIE_BIND", &s_env_movie_bind) &&
        ((width == 640 && height == 360) || (width == 320 && height == 180))) {
        extern u32 cellGcmResolveLocated(int local, u32 offset);
        static int _mv = 0; if (PS3_LOG_FIRST(_mv, 24)) {
            /* Resolve the SAME raw offset both ways -- as LOCAL (VRAM) and as MAIN
             * (IO-mapped) -- and count nonzero bytes over the whole plane for each.
             * If the plane the game declares (loc bits fmt&3) is zero but the OTHER
             * pool has content, the decoder wrote to a different memory space than
             * our texture resolve picked (the local-vs-main mismatch). */
            u32 loc = tex->format & 3;               /* 1=LOCAL, 2=MAIN */
            u32 ea_loc  = cellGcmResolveLocated(1, offset);
            u32 ea_main = cellGcmResolveLocated(0, offset);
            u32 plane = width * height;
            u32 nz_loc = 0, nz_main = 0;
            if (vm_base) for (u32 i = 0; i < plane; i += 137) {
                if (vm_base[ea_loc  + i]) nz_loc++;
                if (vm_base[ea_main + i]) nz_main++;
            }
            fprintf(stderr, "[mv-bind] unit=%u fmt=0x%02X loc=%u %ux%u off=0x%X | LOCAL ea=0x%08X nz=%u | MAIN ea=0x%08X nz=%u\n",
                    unit, format, loc, width, height, offset,
                    ea_loc, nz_loc, ea_main, nz_main);
        }
    }

    if (!vm_base || width == 0 || height == 0) return;

    /* Record the currently-bound atlas so subsequent quad draws sample it. The
     * actual GPU upload happens in render_frame (we have no open command list
     * here). Only the 8-bit single-channel font atlas (B8, RSX fmt base 0x81 /
     * as-seen 0xA1 with the LN flag) is wired up so far; other formats fall
     * back to untextured. */
    u32 base_fmt = format & 0x9F;   /* strip LN(0x20)/UN(0x40) flags */
    /* VP path: record the latest bound texture (any supported format) so draws
     * can carry it per-draw. Location bits (format[1:0]): 1 = LOCAL, 2 = MAIN. */
    extern u32 cellGcmResolveLocated(int local, u32 offset);
    if (unit < 16 &&
        (base_fmt == 0x81 /* B8 */ || base_fmt == 0x85 /* A8R8G8B8 */ ||
         base_fmt == 0x8B /* G8B8: LBP's font atlas */ ||
         (base_fmt >= 0x86 && base_fmt <= 0x88) /* DXT1/23/45 */ ||
         (base_fmt >= 0x90 && base_fmt <= 0x93) /* DEPTH24_D8 / DEPTH16 (_FLOAT) */ ||
         base_fmt == 0x9A /* W16Z16Y16X16 half-float: RTT intermediates */ ||
         /* One- and two-channel 16/32-bit formats rsx_texture_layout already
          * decodes: X16 (God of War: Ascension's 256x256 font atlas -- without
          * it every glyph drew as a solid quad), Y16_X16, X32_FLOAT and
          * Y16_X16_FLOAT (its post-process intermediates). */
         base_fmt == 0x94 || base_fmt == 0x95 || base_fmt == 0x9C || base_fmt == 0x9F)) {
        /* TEX_RESOLVE_AUTO=1: resolve through the page tables (local-page map
         * then IO table) instead of trusting the format's location bits. A
         * texture the guest built in main memory but tagged local resolves to
         * untouched VRAM and samples as all-zero -- geometry renders, flat. */
        { static int _ra = -1; if (_ra < 0) _ra = getenv("TEX_RESOLVE_AUTO") ? 1 : 0;
          extern u32 cellGcmResolveIO(u32);
          u32 _r = 0;
          if (_ra) _r = cellGcmResolveIO(offset);          /* IO table first */
          if (!_r) _r = cellGcmResolveLocated((tex->format & 3) == 1, offset);
          /* TEX_PROBE=1: the location bits are not always right. This title
           * binds its menu textures with a location that resolves into main
           * memory, where the bytes are all zero, while the same raw offset
           * resolved as LOCAL lands on real data -- so 100k menu draws sample
           * black and the menu never appears. When the chosen resolution is
           * empty over a sample and the other one is not, take the other. */
          { static int _tp = -1;
            if (_tp < 0) _tp = getenv("TEX_PROBE") ? 1 : 0;
            if (_tp && vm_base && _r) {
                u32 alt = cellGcmResolveLocated((tex->format & 3) != 1, offset);
                if (alt && alt != _r && alt < 0xE0000000u && _r < 0xE0000000u) {
                    u32 span = width * height / 2;
                    if (span > 4096) span = 4096;
                    u32 nz_r = 0, nz_a = 0;
                    for (u32 i = 0; i < span; i += 7) {
                        if (vm_base[_r  + i]) nz_r++;
                        if (vm_base[alt + i]) nz_a++;
                    }
                    if (nz_r == 0 && nz_a > 0) {
                        static u32 seen[32]; static int ns = 0; int known = 0;
                        for (int k = 0; k < ns; k++) if (seen[k] == offset) known = 1;
                        if (!known && ns < 32) { seen[ns++] = offset;
                            fprintf(stderr, "[TEX_PROBE] 0x%08X: %s empty, using %s"
                                            " (%u non-zero)%c", offset,
                                    ((tex->format & 3) == 1) ? "local" : "main",
                                    ((tex->format & 3) == 1) ? "main" : "local",
                                    nz_a, 10); }
                        _r = alt;
                    }
                }
            } }
          s_d3d.cur_texs[unit].off = _r; }
        s_d3d.cur_texs[unit].raw = offset;
        s_d3d.cur_texs[unit].w = width; s_d3d.cur_texs[unit].h = height;
        s_d3d.cur_texs[unit].fmt = format;   /* full byte: LN(0x20)/UN(0x40) kept */
        s_d3d.cur_texs[unit].ctrl1 = tex->control1;
        s_d3d.cur_texs[unit].cube  = (tex->format & 4) ? 1 : 0;
        s_d3d.cur_texs[unit].mips  = (tex->format >> 16) & 0xFFFFu;
        s_d3d.cur_texs[unit].pitch = tex->control3 & 0xFFFFFu;
        s_d3d.cur_texs[unit].addr   = tex->address;
        s_d3d.cur_texs[unit].filter = tex->filter;
        s_d3d.cur_texs[unit].ctrl0  = tex->control0;
        s_d3d.cur_texs[unit].border = tex->border_color;
        s_d3d.cur_texs[unit].loc    = rsx_tex_loc(tex->format);
        if (env_str("TEXFMTDBG", &s_env_texfmtdbg)) { static u32 seen[64]; static int ns=0;
            u32 k = (unit<<24) | (((tex->format>>8) & 0xFFu)<<16) | (width & 0xFFFFu);
            int f=0; for (int i=0;i<ns;i++) if (seen[i]==k) f=1;
            if (!f && ns < 64) { seen[ns++]=k;
                fprintf(stderr, "[TEXFMT] unit=%u fmt=0x%02X %ux%u mips=%u cube=%d off=0x%X%c",
                        unit, (tex->format >> 8) & 0xFFu, width, height,
                        (tex->format>>16)&0xFFFFu, (tex->format&4)?1:0, offset, 10); } }
        s_d3d.cur_texs[unit].set = 1;
    }
    if (base_fmt == 0x81 /* B8 */) {
        s_d3d.tex_src_offset = cellGcmResolveLocated((tex->format & 3) == 1, offset);
        if (s_d3d.tex_w != width || s_d3d.tex_h != height) {
            /* dims changed -> resource must be (re)created in render_frame */
            s_d3d.tex_ready = 0;
        }
        s_d3d.tex_w     = width;
        s_d3d.tex_h     = height;
        s_d3d.tex_bound = 1;
        s_d3d.tex_dirty = 1;
    } else {
        s_d3d.tex_bound = 0;
        s_d3d.tex_dirty = 0;
    }
}

static void d3d12_set_vertex_attribs(void* ud, const rsx_state* state)
{
    (void)ud;
    s_d3d.current_rsx_state = state;

    /* Log enabled vertex attributes for debugging. RSX_VTXDBG=<N> raises the
     * cap: the fixed 5 were all consumed by boot-time setup, so the layouts the
     * real draws use were never printed. */
    static int log_count = 0, log_cap = -1;
    if (log_cap < 0) { const char* e = getenv("RSX_VTXDBG"); log_cap = e ? atoi(e) : 5; }
    if (log_count < log_cap) {
        printf("[D3D12] set_vertex_attribs:\n");
        for (int i = 0; i < 16; i++) {
            const rsx_vertex_attrib* a = &state->vertex_attribs[i];
            if (a->enabled) {
                const char* type_name = "?";
                switch (a->type) {
                case 1: type_name = "snorm16"; break;
                case 2: type_name = "float32"; break;
                case 3: type_name = "float16"; break;
                case 4: type_name = "ubyte"; break;
                case 5: type_name = "s16"; break;
                case 7: type_name = "ubyte256"; break;
                }
                printf("  attrib[%d]: %s x%u, stride=%u, offset=0x%X\n",
                       i, type_name, a->size, a->stride, a->offset);
            }
        }
        log_count++;
    }
}

static void d3d12_set_shader(void* ud, const rsx_state* state)
{
    (void)ud;
    s_d3d.current_rsx_state = state;

    static int log_count = 0;
    if (log_count < 5) {
        printf("[D3D12] set_shader: fp_addr=0x%08X, vp_load=%u, output_mask=0x%08X\n",
               state->fragment_program_addr, state->transform_program_load,
               state->vertex_attrib_output_mask);
        log_count++;
    }

    /* TODO: Look up or compile a PSO matching this shader combination.
     * For now we use the basic vertex-colored PSO for everything. */
}

static void d3d12_set_blend(void* ud, const rsx_state* state)
{
    (void)ud;
    /* TODO: modify PSO blend state or use dynamic state.
     * D3D12 requires PSO recreation for blend state changes,
     * so we'd need a PSO cache keyed by blend configuration. */
    static int log_count = 0;
    if (log_count < 5) {
        printf("[D3D12] set_blend(enable=%d, sfactor=0x%X, dfactor=0x%X)\n",
               state->blend_enable, state->blend_sfactor, state->blend_dfactor);
        log_count++;
    }
}

static void d3d12_set_depth_stencil(void* ud, const rsx_state* state)
{
    (void)ud;
    static int log_count = 0;
    if (log_count < 5) {
        printf("[D3D12] set_depth_stencil(depth=%d, stencil=%d, func=0x%X)\n",
               state->depth_test_enable, state->stencil_test_enable,
               state->depth_func);
        log_count++;
    }
}

/* ---------------------------------------------------------------------------
 * Backend registration
 * -----------------------------------------------------------------------*/

static rsx_backend s_d3d12_backend = {0};

/* ---------------------------------------------------------------------------
 * Public API
 * -----------------------------------------------------------------------*/

int rsx_d3d12_backend_init(u32 width, u32 height, const char* title)
{
    /* PS3RECOMP_RSX_PRESENT_THREAD has no half here: say so once and present
     * as always. */
    if (rsx_present_thread_requested()) rsx_present_thread_unsupported("d3d12", NULL);
    memset(&s_d3d, 0, sizeof(s_d3d));
    s_d3d.guest_width  = width  ? width  : 1280u;
    s_d3d.guest_height = height ? height : 720u;
    s_d3d.res_num = 1u;
    s_d3d.res_den = 1u;
    {
        const char* sc_e = getenv("PS3RECOMP_RES_SCALE");
        const char* rw_e = getenv("PS3RECOMP_RENDER_WIDTH");
        if (sc_e && *sc_e) {
            double sc = atof(sc_e);
            if (sc >= 0.5 && sc <= 4.0) {
                u32 num = (u32)llround(sc * 100.0);
                u32 den = 100u;
                u32 g = gcd_u32(num, den);
                s_d3d.res_num = num / g;
                s_d3d.res_den = den / g;
            }
        } else if (rw_e && *rw_e) {
            u32 rw = (u32)atoi(rw_e);
            if (rw >= 320u && rw <= 7680u) {
                u32 g = gcd_u32(rw, s_d3d.guest_width);
                s_d3d.res_num = rw / g;
                s_d3d.res_den = s_d3d.guest_width / g;
            }
        }
    }
    s_d3d.width  = rsx_scale_axis(s_d3d.guest_width);
    s_d3d.height = rsx_scale_axis(s_d3d.guest_height);
    s_d3d.clear_color[0] = 0.0f;
    s_d3d.clear_color[1] = 0.0f;
    s_d3d.clear_color[2] = 0.1f;
    s_d3d.clear_color[3] = 1.0f;

    /* Debug: dump the first N presented frames to BMP if CELLMARK_DUMP is set
     * (its numeric value when > 1, else 24). */
    {
        const char* dv = getenv("CELLMARK_DUMP");
        int n = dv ? atoi(dv) : 0;
        s_d3d.dump_frames_left = dv ? (n > 1 ? n : 24) : 0;
        /* CELLMARK_DUMP_SKIP=N: ignore the first N presents before dumping.
         * The opening frames are the loading screen; the interesting content
         * only appears once the sim SPUs have advanced the scene. */
        { const char* sv = getenv("CELLMARK_DUMP_SKIP");
          s_d3d.dump_skip_left = sv ? atoi(sv) : 0; }
    }

    /* Create window */
    {
        extern char g_rsx_title_base[128];
        snprintf(g_rsx_title_base, sizeof(g_rsx_title_base), "%s",
                 title ? title : "ps3recomp");
    }
    s_d3d.hwnd = create_window(s_d3d.width, s_d3d.height, title);
    if (!s_d3d.hwnd) {
        printf("[D3D12] ERROR: Window creation failed\n");
        return -1;
    }

    /* Initialize D3D12 */
    if (init_d3d12(s_d3d.width, s_d3d.height) != 0) {
        printf("[D3D12] ERROR: D3D12 initialization failed\n");
        return -1;
    }

    /* Set up backend callbacks */
    s_d3d12_backend.userdata          = &s_d3d;
    s_d3d12_backend.init              = d3d12_init;
    s_d3d12_backend.shutdown          = d3d12_shutdown;
    s_d3d12_backend.begin_frame       = d3d12_begin_frame;
    s_d3d12_backend.end_frame         = d3d12_end_frame;
    s_d3d12_backend.present           = d3d12_present;
    s_d3d12_backend.clear             = d3d12_clear;
    s_d3d12_backend.set_render_target = d3d12_set_render_target;
    s_d3d12_backend.set_viewport      = d3d12_set_viewport;
    s_d3d12_backend.set_blend         = d3d12_set_blend;
    s_d3d12_backend.set_depth_stencil = d3d12_set_depth_stencil;
    s_d3d12_backend.set_shader        = d3d12_set_shader;
    s_d3d12_backend.set_vertex_attribs = d3d12_set_vertex_attribs;
    s_d3d12_backend.draw_arrays       = d3d12_draw_arrays;
    s_d3d12_backend.draw_indexed      = d3d12_draw_indexed;
    s_d3d12_backend.draw_immediate    = d3d12_draw_immediate;
    s_d3d12_backend.bind_texture      = d3d12_bind_texture;
    s_d3d12_backend.sync_main_rts     = d3d12_sync_main_rts;

    rsx_set_backend(&s_d3d12_backend);

    /* Initialize zero-readback GPU Edge Geometry compute shaders (before initialized=1). */
    cs_edge_ensure_ready();

    if (d3d12_gpu_tex_decode_enabled()) cs_tex_ensure_ready();
    D3D12_HEAP_DESC heap = {0};
    heap.SizeInBytes = STARTUP_TEX_BYTES;
    heap.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
    s_d3d.device->lpVtbl->CreateHeap(s_d3d.device, &heap, &IID_ID3D12Heap,
                                    (void**)&s_d3d.startup_tex_heap);

    s_d3d.initialized = 1;
    s_d3d.last_fps_time = GetTickCount64();
    d3d12_async_pso_start();
    d3d12_rt_start();

    printf("[D3D12] Backend ready: %ux%u (guest %ux%u, scale %u/%u)\n",
           s_d3d.width, s_d3d.height, s_d3d.guest_width, s_d3d.guest_height,
           s_d3d.res_num, s_d3d.res_den);
    return 0;
}

void rsx_d3d12_backend_shutdown(void)
{
    if (!s_d3d.initialized) return;

    d3d12_rt_shutdown();
    d3d12_async_pso_shutdown();
    wait_for_gpu();
    d3d12_flush_deferred_releases();
    memset(s_tex_ht, 0, sizeof(s_tex_ht));
    s_tex_next_empty = 0;

    /* Release D3D12 resources */
    for (int i = 0; i < VP_TEX_SLOTS; ++i) {
        VPTexSlot* t = &s_d3d.vp_tex[i];
        if (t->res) t->res->lpVtbl->Release(t->res);
        if (t->up) t->up->lpVtbl->Release(t->up);
        memset(t, 0, sizeof(*t));
    }
    if (s_d3d.startup_tex_heap) {
        s_d3d.startup_tex_heap->lpVtbl->Release(s_d3d.startup_tex_heap);
        s_d3d.startup_tex_heap = NULL;
        s_d3d.startup_tex_offset = 0;
    }
    if (s_d3d.vp_vb_gpu) s_d3d.vp_vb_gpu->lpVtbl->Release(s_d3d.vp_vb_gpu);
    if (s_d3d.vp_ib_gpu) s_d3d.vp_ib_gpu->lpVtbl->Release(s_d3d.vp_ib_gpu);
    if (s_d3d.static_vb_gpu) { s_d3d.static_vb_gpu->lpVtbl->Release(s_d3d.static_vb_gpu); s_d3d.static_vb_gpu = NULL; }
    if (s_d3d.static_ib_gpu) { s_d3d.static_ib_gpu->lpVtbl->Release(s_d3d.static_ib_gpu); s_d3d.static_ib_gpu = NULL; }
    if (s_d3d.gf_raw_vb_gpu) { s_d3d.gf_raw_vb_gpu->lpVtbl->Release(s_d3d.gf_raw_vb_gpu); s_d3d.gf_raw_vb_gpu = NULL; }
    if (s_d3d.gf_raw_vb) {
        s_d3d.gf_raw_vb->lpVtbl->Unmap(s_d3d.gf_raw_vb, 0, NULL);
        s_d3d.gf_raw_vb->lpVtbl->Release(s_d3d.gf_raw_vb);
        s_d3d.gf_raw_vb = NULL;
        s_d3d.gf_raw_vb_mapped = NULL;
    }
    if (s_d3d.gf_desc_cb) {
        s_d3d.gf_desc_cb->lpVtbl->Unmap(s_d3d.gf_desc_cb, 0, NULL);
        s_d3d.gf_desc_cb->lpVtbl->Release(s_d3d.gf_desc_cb);
        s_d3d.gf_desc_cb = NULL;
        s_d3d.gf_desc_cb_mapped = NULL;
    }
    for (int i = 0; i < s_d3d.vp_vs_n && i < VP_VS_CACHE; i++) {
        if (s_d3d.vp_vs[i].vs)    { s_d3d.vp_vs[i].vs->lpVtbl->Release(s_d3d.vp_vs[i].vs);       s_d3d.vp_vs[i].vs = NULL; }
        if (s_d3d.vp_vs[i].vs_gf) { s_d3d.vp_vs[i].vs_gf->lpVtbl->Release(s_d3d.vp_vs[i].vs_gf); s_d3d.vp_vs[i].vs_gf = NULL; }
    }
    free(s_ib_scratch); s_ib_scratch = NULL; s_ib_scratch_cap = 0;
    if (s_d3d.vp_vb) {
        s_d3d.vp_vb->lpVtbl->Unmap(s_d3d.vp_vb, 0, NULL);
        s_d3d.vp_vb->lpVtbl->Release(s_d3d.vp_vb);
    }
    if (s_d3d.vp_ib) {
        s_d3d.vp_ib->lpVtbl->Unmap(s_d3d.vp_ib, 0, NULL);
        s_d3d.vp_ib->lpVtbl->Release(s_d3d.vp_ib);
    }
    if (s_d3d.vertex_buffer) {
        s_d3d.vertex_buffer->lpVtbl->Unmap(s_d3d.vertex_buffer, 0, NULL);
        s_d3d.vertex_buffer->lpVtbl->Release(s_d3d.vertex_buffer);
    }
    if (s_d3d.pipeline_state)        s_d3d.pipeline_state->lpVtbl->Release(s_d3d.pipeline_state);
    if (s_d3d.pipeline_state_lines)  s_d3d.pipeline_state_lines->lpVtbl->Release(s_d3d.pipeline_state_lines);
    if (s_d3d.pipeline_state_points) s_d3d.pipeline_state_points->lpVtbl->Release(s_d3d.pipeline_state_points);
    if (s_d3d.depth_buffer) s_d3d.depth_buffer->lpVtbl->Release(s_d3d.depth_buffer);
    if (s_d3d.dsv_heap)     s_d3d.dsv_heap->lpVtbl->Release(s_d3d.dsv_heap);
    if (s_d3d.root_signature) s_d3d.root_signature->lpVtbl->Release(s_d3d.root_signature);
    if (s_d3d.ts_query_heap) {
        s_d3d.ts_query_heap->lpVtbl->Release(s_d3d.ts_query_heap);
        s_d3d.ts_query_heap = NULL;
    }
    if (s_d3d.ts_readback_buf) {
        s_d3d.ts_readback_buf->lpVtbl->Release(s_d3d.ts_readback_buf);
        s_d3d.ts_readback_buf = NULL;
    }
    if (s_d3d.fence) s_d3d.fence->lpVtbl->Release(s_d3d.fence);
    if (s_d3d.fence_event) CloseHandle(s_d3d.fence_event);
    if (s_d3d.vp_parity_fence_event) { CloseHandle(s_d3d.vp_parity_fence_event); s_d3d.vp_parity_fence_event = NULL; }
    free(s_d3d.draws_buf[0]); s_d3d.draws_buf[0] = NULL;
    free(s_d3d.draws_buf[1]); s_d3d.draws_buf[1] = NULL;
    s_d3d.draws = NULL;
    if (s_d3d.cmd_list) s_d3d.cmd_list->lpVtbl->Release(s_d3d.cmd_list);
    if (s_d3d.tex_ring) s_d3d.tex_ring->lpVtbl->Release(s_d3d.tex_ring);
    if (s_main_rb_pack_gpu) {
        s_main_rb_pack_gpu->lpVtbl->Release(s_main_rb_pack_gpu);
        s_main_rb_pack_gpu = NULL;
        s_main_rb_pack_cap = 0;
    }
    __atomic_store_n(&s_eg_ready, 0, __ATOMIC_RELEASE);
    if (s_d3d.cs_edge_dec_pso)      { s_d3d.cs_edge_dec_pso->lpVtbl->Release(s_d3d.cs_edge_dec_pso);           s_d3d.cs_edge_dec_pso = NULL; }
    if (s_d3d.cs_edge_dec_rs)       { s_d3d.cs_edge_dec_rs->lpVtbl->Release(s_d3d.cs_edge_dec_rs);             s_d3d.cs_edge_dec_rs = NULL; }
    if (s_d3d.cs_edge_cull_pso)     { s_d3d.cs_edge_cull_pso->lpVtbl->Release(s_d3d.cs_edge_cull_pso);         s_d3d.cs_edge_cull_pso = NULL; }
    if (s_d3d.cs_edge_cull_rs)      { s_d3d.cs_edge_cull_rs->lpVtbl->Release(s_d3d.cs_edge_cull_rs);           s_d3d.cs_edge_cull_rs = NULL; }
    if (s_d3d.edge_cmd_sig)         { s_d3d.edge_cmd_sig->lpVtbl->Release(s_d3d.edge_cmd_sig);                 s_d3d.edge_cmd_sig = NULL; }
    if (s_d3d.edge_in_buf)          { s_d3d.edge_in_buf->lpVtbl->Unmap(s_d3d.edge_in_buf, 0, NULL); s_d3d.edge_in_buf->lpVtbl->Release(s_d3d.edge_in_buf); s_d3d.edge_in_buf = NULL; s_d3d.edge_in_buf_mapped = NULL; }
    if (s_d3d.edge_args_up)         { s_d3d.edge_args_up->lpVtbl->Unmap(s_d3d.edge_args_up, 0, NULL); s_d3d.edge_args_up->lpVtbl->Release(s_d3d.edge_args_up); s_d3d.edge_args_up = NULL; s_d3d.edge_args_up_mapped = NULL; }
    if (s_d3d.edge_tiles_up)        { s_d3d.edge_tiles_up->lpVtbl->Unmap(s_d3d.edge_tiles_up, 0, NULL); s_d3d.edge_tiles_up->lpVtbl->Release(s_d3d.edge_tiles_up); s_d3d.edge_tiles_up = NULL; s_d3d.edge_tiles_up_mapped = NULL; }
    if (s_d3d.edge_gpu_ib)          { s_d3d.edge_gpu_ib->lpVtbl->Release(s_d3d.edge_gpu_ib);                   s_d3d.edge_gpu_ib = NULL; }
    if (s_d3d.edge_cull_verts)      { s_d3d.edge_cull_verts->lpVtbl->Release(s_d3d.edge_cull_verts);           s_d3d.edge_cull_verts = NULL; }
    if (s_d3d.edge_gpu_args)        { s_d3d.edge_gpu_args->lpVtbl->Release(s_d3d.edge_gpu_args);               s_d3d.edge_gpu_args = NULL; }
    AcquireSRWLockExclusive(&s_eg_lock);
    free(s_eg_slots); s_eg_slots = NULL;
    free(s_eg_raw);   s_eg_raw = NULL;
    ReleaseSRWLockExclusive(&s_eg_lock);
    if (s_d3d.cs_tex_pso_rgba8) { s_d3d.cs_tex_pso_rgba8->lpVtbl->Release(s_d3d.cs_tex_pso_rgba8); s_d3d.cs_tex_pso_rgba8 = NULL; }
    if (s_d3d.cs_tex_pso_r32f)  { s_d3d.cs_tex_pso_r32f->lpVtbl->Release(s_d3d.cs_tex_pso_r32f);   s_d3d.cs_tex_pso_r32f = NULL; }
    if (s_d3d.cs_tex_rs)        { s_d3d.cs_tex_rs->lpVtbl->Release(s_d3d.cs_tex_rs);               s_d3d.cs_tex_rs = NULL; }
    if (s_d3d.cs_main_rb_pso)   { s_d3d.cs_main_rb_pso->lpVtbl->Release(s_d3d.cs_main_rb_pso);     s_d3d.cs_main_rb_pso = NULL; }
    if (s_d3d.cs_main_rb_rs)    { s_d3d.cs_main_rb_rs->lpVtbl->Release(s_d3d.cs_main_rb_rs);       s_d3d.cs_main_rb_rs = NULL; }
    if (s_main_rb_buf) {
        s_main_rb_buf->lpVtbl->Release(s_main_rb_buf);
        s_main_rb_buf = NULL;
        s_main_rb_cap = 0;
    }
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        if (s_small_main_rb[i]) {
            s_small_main_rb[i]->lpVtbl->Release(s_small_main_rb[i]);
            s_small_main_rb[i] = NULL;
        }
        s_small_main_rb_cap[i] = 0;
        s_small_main_rb_count[i] = 0;
        if (s_async_main_rb[i]) {
            s_async_main_rb[i]->lpVtbl->Release(s_async_main_rb[i]);
            s_async_main_rb[i] = NULL;
        }
        s_async_main_rb_cap[i] = 0;
        s_async_main_rb_count[i] = 0;
    }
    rsx_dxbc_shutdown();
    rsx_pso_cache_shutdown();
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        if (s_d3d.cmd_allocators[i]) s_d3d.cmd_allocators[i]->lpVtbl->Release(s_d3d.cmd_allocators[i]);
        if (s_d3d.render_targets[i]) s_d3d.render_targets[i]->lpVtbl->Release(s_d3d.render_targets[i]);
    }
    if (s_d3d.rtv_heap) s_d3d.rtv_heap->lpVtbl->Release(s_d3d.rtv_heap);
    if (s_d3d.swap_chain) s_d3d.swap_chain->lpVtbl->Release(s_d3d.swap_chain);
    if (s_d3d.cmd_queue) s_d3d.cmd_queue->lpVtbl->Release(s_d3d.cmd_queue);
    if (s_d3d.device) s_d3d.device->lpVtbl->Release(s_d3d.device);

    if (s_d3d.hwnd) DestroyWindow(s_d3d.hwnd);

    rsx_set_backend(NULL);
    s_d3d.initialized = 0;

    printf("[D3D12] Backend shut down\n");
}

int rsx_d3d12_backend_pump_messages(void)
{
    d3d12_flush_pending_title();
    MSG msg;
    while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) return -1;
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return s_d3d.window_closed ? -1 : 0;
}

void rsx_d3d12_backend_present(void)
{
    if (blink_dbg())
        printf("[PRESENT] draws=%u clears_since_last=%u clear_presents=%u\n",
               s_d3d.draw_count, s_dbg_clears_since_present, s_clear_presents);
    s_dbg_clears_since_present = 0;

    /* A clear boundary may have already rendered this exact guest flip. Skip
     * only that duplicate. A lifetime `s_clear_presents > 0` gate permanently
     * disabled flip presentation when a later title phase stopped issuing
     * display clears, so records accumulated to MAX_DRAWS and were truncated. */
    {
        extern unsigned cellGcm_flip_request_count(void);
        if (rsx_present_flip_already_rendered(
                s_clear_presents, s_last_clear_presented_flip,
                cellGcm_flip_request_count()))
            return;
    }

    /* Same display gate as d3d12_present: a batch of offscreen pass work only
     * (render-to-texture) keeps accumulating until its composite arrives.
     * Empty batches present only until the first real frame -- after that an
     * empty present is a flip/drain race and wipes the screen for a frame
     * (wave: black flashes and layout flicker between frames). */
    static int s_seen_content = 0;
    int has_display = (s_d3d.draw_count == 0 && !s_seen_content);
    for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++)
        if (!s_d3d.draws[_i].is_clear && s_d3d.draws[_i].rt_off == 0) {
            has_display = 1;
            break;
        }
    /* The guest-framebuffer present needs the pass to run at all. */
    { static int gfb = -1;
      if (gfb < 0) { const char* e = getenv("GCM_GUEST_FB"); gfb = e ? 1 : 0; }
      if (gfb) has_display = 1; }
    if (s_composite_src) has_display = 1;
    if (has_display && s_d3d.draw_count > 0) s_seen_content = 1;
    /* The same accounting as d3d12_present: this ticker is the present many
     * titles reach. A title that renders only to offscreen surfaces had
     * every flip skipped here with nothing logged. */
    s_d3d12_stats.flips++;
    {
        const CellGcmDisplayInfo* di = cellGcmGetDisplayBufferByFlipIndex(cellGcmGetCurrentDisplayBufferId());
        s_d3d12_stats.last_display_offset = di ? di->offset : 0;
    }
    if (s_d3d.initialized && has_display) s_d3d12_stats.flips_rendered++;
    else if (s_d3d.initialized && s_d3d.draw_count) {
        s_d3d12_stats.flips_deferred++;
        for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++)
            if (!s_d3d.draws[_i].is_clear && s_d3d12_stats.last_display_offset &&
                s_d3d.draws[_i].rt_off == s_d3d12_stats.last_display_offset) {
                s_d3d12_stats.deferred_with_display_draw++;
                break;
            }
    }
    d3d12_print_stats();

    /* VP_SUBMIT=<N>: has_display gates render_frame() entirely, so a batch whose
     * records all target an OFFSCREEN rt (rt_off != 0) presents without ever
     * running the draw pass -- the backbuffer then shows only the clear, which
     * reads as "nothing rasterizes" from every downstream check. */
    { static int cap = -1, n = 0;
      if (cap < 0) { const char* e = getenv("VP_SUBMIT"); cap = e ? atoi(e) : 0; }
      if (cap && n < cap && s_d3d.draw_count) { n++;
        u32 onscreen = 0, offscreen = 0, clears = 0;
        for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++) {
            if (s_d3d.draws[_i].is_clear) { clears++; continue; }
            if (s_d3d.draws[_i].rt_off) offscreen++; else onscreen++;
        }
        { /* Which surfaces the batch's draws actually target -- "offscreen=57"
           * does not say whether they all go to one RT or scatter. */
          u32 offs[8]; u32 cnt[8]; int nd = 0;
          for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++) {
              if (s_d3d.draws[_i].is_clear) continue;
              u32 o = s_d3d.draws[_i].rt_off; int f = -1;
              for (int _j = 0; _j < nd; _j++) if (offs[_j] == o) { f = _j; break; }
              if (f < 0) { if (nd < 8) { offs[nd] = o; cnt[nd] = 1; nd++; } }
              else cnt[f]++;
          }
          { u32 vp = 0, novp = 0;
            for (u32 _i = 0; _i < s_d3d.draw_count && _i < MAX_DRAWS; _i++) {
                if (s_d3d.draws[_i].is_clear) continue;
                if (s_d3d.draws[_i].is_vp) vp++; else novp++;
            }
            /* The execution loop skips anything without is_vp, so a batch full
             * of !is_vp records is counted, gated and then never drawn. */
            fprintf(stderr, "[PRESENTGATE] is_vp=%u not_vp=%u%c", vp, novp, 10); }
          fprintf(stderr, "[PRESENTGATE] targets:");
          for (int _j = 0; _j < nd; _j++)
              fprintf(stderr, " 0x%08X x%u", offs[_j], cnt[_j]);
          fprintf(stderr, "%c", 10); }
        fprintf(stderr, "[PRESENTGATE] records=%u onscreen=%u offscreen=%u clears=%u"
                        " has_display=%d seen_content=%d -> render_frame=%s\n",
                s_d3d.draw_count, onscreen, offscreen, clears, has_display,
                s_seen_content, (s_d3d.initialized && has_display) ? "YES" : "SKIPPED"); } }

    /* Execute the batch whenever it has draws. Gating the whole call on
     * has_display meant a render-to-texture pass -- every draw targeting an
     * offscreen surface -- was DISCARDED rather than deferred, so the texture
     * it produces was never written and whatever sampled it later read an
     * empty resource. Only the Present needs onscreen content. */
    if (s_d3d.initialized && (has_display || s_d3d.draw_count > 0)) {
        { extern void rsx_reset_upload_claims(void);
          static int remap = -1;
          if (remap < 0) { const char* e = getenv("TEX_REMAP"); remap = e ? atoi(e) : 0; }
          if (remap) rsx_reset_upload_claims(); }
        submit_render_frame(has_display, has_display ? 1 : 0);
    }
}

#else /* !_WIN32 */

#include <ps3emu/ps3types.h>   /* u32 (header includes above are inside the _WIN32 guard) */
#include <stdio.h>

/* Stub for non-Windows — D3D12 is Windows-only */
int rsx_d3d12_backend_init(u32 w, u32 h, const char* t)
{
    (void)w; (void)h; (void)t;
    printf("[D3D12] Not available on this platform (use Vulkan backend)\n");
    return -1;
}
void rsx_d3d12_backend_shutdown(void) {}
int rsx_d3d12_backend_pump_messages(void) { return 0; }
void rsx_d3d12_backend_present(void) {}

#endif /* _WIN32 */
