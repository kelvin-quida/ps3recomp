/* Unit test for spu_frsqest_fi and spu_frest_fi in both exact mode (default)
 * and native fast mode (-DSPU_FAST_FP). */
#include "../spu_helpers.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint64_t s_rng = 0x123456789ABCDEF0ull;
static uint32_t rnd32(void)
{
    s_rng ^= s_rng << 13;
    s_rng ^= s_rng >> 7;
    s_rng ^= s_rng << 17;
    return (uint32_t)(s_rng >> 16);
}

static uint32_t rnd_float_bits(void)
{
    uint32_t sign = (rnd32() & 1u) << 31;
    uint32_t man = rnd32() & 0x7FFFFFu;
    uint32_t e;
    switch (rnd32() % 8) {
    case 0: e = 0; break;                       /* zero / denormal */
    case 1: e = 1 + rnd32() % 4; break;         /* near min normal */
    case 2: e = 248 + rnd32() % 7; break;       /* near max normal */
    case 3: return sign;                        /* +/-0.0f */
    default: e = 90 + rnd32() % 76; break;      /* ordinary normal floats */
    }
    return sign | (e << 23) | man;
}

int main(void)
{
    static const uint32_t edge_words[] = {
        0x00000000u, 0x80000000u, /* +0, -0 */
        0x00000001u, 0x80000001u, /* denormals */
        0x3F800000u, 0xBF800000u, /* +1, -1 */
        0x40800000u, 0xC0800000u, /* +4, -4 */
        0x7F7FFFFFu, 0xFF7FFFFFu, /* +FLT_MAX, -FLT_MAX */
        0x00800000u, 0x80800000u, /* +FLT_MIN, -FLT_MIN */
    };
    const int n_edges = (int)(sizeof(edge_words) / sizeof(edge_words[0]));

    for (int i = 0; i < 50000; i++) {
        u128 a;
        for (int k = 0; k < 4; k++) {
            a._u32[k] = (i < 100) ? edge_words[(i * 4 + k) % n_edges] : rnd_float_bits();
        }
        u128 r_rsq = spu_frsqest_fi(a);
        u128 r_rcp = spu_frest_fi(a);
#ifndef SPU_FAST_FP
        u128 ref_rsq = spu_fi(a, spu_frsqest(a));
        u128 ref_rcp = spu_fi(a, spu_frest(a));
        if (memcmp(&r_rsq, &ref_rsq, 16) != 0 || memcmp(&r_rcp, &ref_rcp, 16) != 0) {
            printf("test_spu_fast_est_fi (exact): MISMATCH at iter %d\n", i);
            return 1;
        }
#else
        for (int k = 0; k < 4; k++) {
            uint32_t in_b = a._u32[k];
            uint32_t rsq_b = r_rsq._u32[k];
            uint32_t rcp_b = r_rcp._u32[k];
            uint32_t in_exp = (in_b >> 23) & 0xFFu;
            /* No NaN/Inf in SPU_FAST_FP output */
            if (((rsq_b >> 23) & 0xFFu) == 0xFFu || ((rcp_b >> 23) & 0xFFu) == 0xFFu) {
                printf("test_spu_fast_est_fi (fast): NaN/Inf at iter %d lane %d (in=%08X rsq=%08X rcp=%08X)\n",
                       i, k, in_b, rsq_b, rcp_b);
                return 1;
            }
            /* frsqest ignores sign bit */
            if ((rsq_b & 0x80000000u) != 0) {
                printf("test_spu_fast_est_fi (fast): negative frsqest_fi at iter %d lane %d\n", i, k);
                return 1;
            }
            /* frest preserves sign bit */
            if ((rcp_b & 0x80000000u) != (in_b & 0x80000000u)) {
                printf("test_spu_fast_est_fi (fast): wrong sign on frest_fi at iter %d lane %d\n", i, k);
                return 1;
            }
            if (in_exp >= 10 && in_exp <= 240) {
                float abs_x = fabsf(a._f32[k]);
                double want_rsq = 1.0 / sqrt((double)abs_x);
                double want_rcp = 1.0 / (double)a._f32[k];
                double err_rsq = fabs((double)r_rsq._f32[k] - want_rsq) / fabs(want_rsq);
                double err_rcp = fabs((double)r_rcp._f32[k] - want_rcp) / fabs(want_rcp);
                if (err_rsq >= 1e-3 || err_rcp >= 1e-3) {
                    printf("test_spu_fast_est_fi (fast): accuracy err at iter %d lane %d (rsq=%g rcp=%g)\n",
                           i, k, err_rsq, err_rcp);
                    return 1;
                }
            }
        }
#endif
    }
#ifdef SPU_FAST_FP
    puts("test_spu_fast_est_fi (SPU_FAST_FP): ok (50000 cases)");
#else
    puts("test_spu_fast_est_fi (exact): ok (50000 cases)");
#endif
    return 0;
}
