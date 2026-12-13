/* spu_shufb (pshufb / NEON tbl path) must match the byte-loop reference for
 * every selector class: a/b sources, 0x00 / 0xFF / 0x80 specials. Build with
 * -msse4.1 on x86 so the SIMD version is the one under test (NEON is always
 * on for arm64). */
#include "../spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
#if !defined(__SSE4_1__) && !defined(__ARM_NEON)
    puts("test_spu_shufb: built without SSE4.1 or NEON, nothing to compare");
    return 0;
#else
    srand(12345);
    for (int it = 0; it < 200000; it++) {
        u128 a, b, c;
        for (int i = 0; i < 16; i++) {
            a._u8[i] = (uint8_t)rand(); b._u8[i] = (uint8_t)rand();
            c._u8[i] = (uint8_t)rand();          /* covers all 256 selector values */
        }
        u128 x = spu_shufb(a, b, c), y = spu_shufb_ref(a, b, c);
        if (memcmp(&x, &y, 16)) {
            printf("test_spu_shufb: MISMATCH at iteration %d\n", it);
            return 1;
        }
        spu_shuf_plan p = spu_shuf_prep(c);
        spu_shuf_plan1 p1 = spu_shuf_prep1(c);
        u128 y1 = spu_shufb_ref(a, a, c);
        u128 x1 = spu_shufb1(a, c);
        u128 xp = spu_shufb_p(a, b, &p);
        u128 x1fp = spu_shufb1_from_p(a, &p);
        u128 x1p = spu_shufb1_p(a, &p1);
        if (memcmp(&x1, &y1, 16) || memcmp(&xp, &y, 16) ||
            memcmp(&x1fp, &y1, 16) || memcmp(&x1p, &y1, 16)) {
            printf("test_spu_shufb: plan/shufb1 MISMATCH at iteration %d\n", it);
            return 1;
        }
    }
    puts("test_spu_shufb: ok (200000 random cases across shufb/shufb1/plans)");
    return 0;
#endif
}
