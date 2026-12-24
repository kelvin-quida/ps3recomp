#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EDGE_GPU_MAGIC            0x4544474547505531ULL /* "EDGEGPU1" */
#define EDGE_GPU_MAX_IN_ATTRS     16u
#define EDGE_GPU_MAX_OUT_ATTRS    16u
#define EDGE_GPU_MAX_STREAMS      4u
#define EDGE_GPU_MAX_STRIDE_BYTES 64u
#define EDGE_GPU_MAX_CHUNKS       32u
#define EDGE_GPU_MAX_BS_OPS       64u

typedef struct EdgeGpuSentinel {
    uint64_t magic;
    uint32_t slot;
    uint32_t gen;
    uint32_t alloc_ea;
    uint32_t pad;
} EdgeGpuSentinel;

typedef struct EdgeGpuChunk {
    const uint8_t* ptr;
    uint32_t bytes;
} EdgeGpuChunk;

/* 20 DWORDs = 80 bytes (4-byte aligned for HLSL ByteAddressBuffer reads). */
typedef struct EdgeGpuBsOpDesc {
    uint32_t in_idx;       /* +0: target input attr index (0..num_in-1) */
    uint32_t cnt;          /* +4: component count (1..4) */
    uint32_t runs_off;     /* +8: offset from raw_base to op27 uint32 run table */
    uint32_t num_runs;     /* +12: number of uint32 entries in op27 run table */
    uint32_t data_off;     /* +16: offset from raw_base to packed bit delta stream */
    uint32_t total_bits;   /* +20: bits[0]+bits[1]+bits[2]+bits[3] */
    float    weight;       /* +24: blendshape weight */
    uint32_t bits_packed;  /* +28: b0 | (b1<<8) | (b2<<16) | (b3<<24) */
    float    scale[4];     /* +32 */
    float    bias[4];      /* +48 */
    uint32_t iadd[4];      /* +64 */
} EdgeGpuBsOpDesc;

/* 24 DWORDs = 96 bytes (4-byte aligned for HLSL ByteAddressBuffer reads). */
typedef struct EdgeGpuInAttrDesc {
    uint32_t is_op10;
    uint32_t op9_fmt;
    uint32_t op9_cnt;
    uint32_t op9_stride;
    uint32_t op9_off;
    uint32_t src_off;
    uint32_t stride_bits;
    uint32_t pad0;
    uint32_t bits[4];
    float    scale[4];
    float    offset[4];
    uint32_t ibias[4];
} EdgeGpuInAttrDesc;

/* 16 DWORDs = 64 bytes (4-byte aligned for HLSL ByteAddressBuffer reads). */
typedef struct EdgeGpuOutAttrDesc {
    uint32_t in_idx; /* 0xFFFFFFFFu if missing attribute (leaves zeros) */
    uint32_t fmt;
    uint32_t cnt;
    uint32_t do_scale;
    uint32_t stream_idx;
    uint32_t attr_off;
    uint32_t pad0;
    uint32_t pad1;
    float    sc[4];
    float    bs[4];
} EdgeGpuOutAttrDesc;

typedef struct EdgeGpuJobDesc {
    uint32_t num_verts;
    uint32_t num_active_verts;
    uint32_t num_tris;
    uint32_t idx_src_off;

    uint32_t num_in_attrs;
    uint32_t num_out_attrs;
    uint32_t pos_in_idx; /* 0xFFFFFFFFu if no position attribute */
    uint32_t num_streams;

    uint32_t stream_orig_stride[EDGE_GPU_MAX_STREAMS];
    uint32_t stream_gpu_stride[EDGE_GPU_MAX_STREAMS];
    uint32_t stream_vb_off[EDGE_GPU_MAX_STREAMS];
    uint32_t total_vb_bytes;

    uint8_t  slot_has_edge[16];
    uint32_t slot_vb_off[16];
    uint32_t slot_gpu_stride[16];

    uint32_t has_cull;
    uint32_t is_msaa4;
    uint32_t clip_and_mask;
    uint32_t check_winding;
    uint32_t flip_wind;
    int32_t  mask_sub;
    float    sw;
    float    sh;
    float    r0[4];
    float    r1[4];
    float    r2[4];
    float    r3[4];

    uint32_t has_skin;        /* 0=none, 1=LBS, 2=DQS */
    uint32_t skin_mode;       /* op33 flags & 7 (1=pos, 3=pos+norm, 7=pos+norm+tan) */
    uint32_t norm_in_idx;     /* 0xFFFFFFFFu if absent */
    uint32_t tan_in_idx;      /* 0xFFFFFFFFu if absent */
    uint32_t skin_mat_count;
    uint32_t skin_mats_off;   /* offset from raw_base to float[skin_mat_count*12] (LE) */
    uint32_t skin_blocks_off; /* offset from raw_base to uint32_t[(num_verts+3)/4] */
    uint32_t skin_s1_off;     /* offset from raw_base to raw BE s1 bytes */
    uint32_t skin_s2_off;     /* offset from raw_base to raw BE s2 bytes */
    uint32_t skin_s3_off;     /* offset from raw_base to raw u8 s3 bytes */
    uint32_t num_bs_ops;
    uint32_t bs_ops_off;      /* offset from raw_base to EdgeGpuBsOpDesc[num_bs_ops] */
    uint32_t bs_attr_mask;    /* bitmask of in_idx (0..15) with >=1 active op29 */

    EdgeGpuInAttrDesc  in_attrs[EDGE_GPU_MAX_IN_ATTRS];
    EdgeGpuOutAttrDesc out_attrs[EDGE_GPU_MAX_OUT_ATTRS];
} EdgeGpuJobDesc;

int rsx_d3d12_edge_gpu_is_ready(void);
int rsx_d3d12_edge_gpu_submit(const EdgeGpuJobDesc* desc,
                              const EdgeGpuChunk* chunks,
                              uint32_t num_chunks,
                              uint32_t* out_slot,
                              uint32_t* out_gen);

#ifdef __cplusplus
}
#endif
