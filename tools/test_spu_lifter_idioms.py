#!/usr/bin/env python3
"""Unit tests for spu_lifter.py Etapa 1A + 1B optimizations:
  * frsqest + fi and frest + fi basic-block fusion
  * spu_shufb1 single-source shuffle lowering
  * function-invariant shufb mask hoisting (before any loc_ label)
  * --local-ib-lut indirect branch LUT + self-loop goto fast-path
  * zero-imm copy / zero-idiom simplification
  * loop local register promotion (ro_scalar, ro_vec, rw_live_in, def_first)
    and cold-exit _FLUSH_GPRS() write-back
  * compiled end-to-end differential execution against unoptimized trace lift
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from spu_disasm import disassemble_spu
from spu_lifter import SPULifter


def enc_rr(op11, rt, ra, rb=0):
    return (op11 << 21) | (rb << 14) | (ra << 7) | rt


def enc_rrr(op4, rt, ra, rb, rc):
    return (op4 << 28) | (rt << 21) | (rb << 14) | (ra << 7) | rc


def enc_ri10(op8, rt, ra, i10):
    return (op8 << 24) | ((i10 & 0x3FF) << 14) | (ra << 7) | rt


def enc_ri7(op11, rt, ra, i7):
    return (op11 << 21) | ((i7 & 0x7F) << 14) | (ra << 7) | rt


def enc_ri16(op9, rt, i16):
    return (op9 << 23) | ((i16 & 0xFFFF) << 7) | rt


def enc_branch_rel(op9, rt, target, pc):
    off = ((target - pc) >> 2) & 0xFFFF
    return enc_ri16(op9, rt, off)


def lift_words(words, base=0x4000, trace=False, local_ib_lut=False, prefix="",
               copy_simplify=False, local_regs="none", max_selective_vecs=8,
               max_selective_live_in=4, func_starts=None):
    data = b"".join(struct.pack(">I", w) for w in words)
    insns = disassemble_spu(data, base)
    lifter = SPULifter(trace=trace, prefix=prefix)
    lifter.local_ib_lut = local_ib_lut
    lifter.copy_simplify = copy_simplify
    lifter.local_regs = local_regs
    lifter.max_selective_vecs = max_selective_vecs
    lifter.max_selective_live_in = max_selective_live_in
    lifter.func_starts = {base} if func_starts is None else set(func_starts)
    lifter.lift_function(insns, base, base + len(data))
    return lifter, lifter.emit_header(), lifter.emit_source("spu_recomp.h")


def _find_clang():
    for cand in (
        shutil.which("clang-cl"),
        r"C:\Program Files\LLVM\bin\clang-cl.exe",
        shutil.which("clang"),
    ):
        if cand and os.path.exists(cand):
            return cand
    return None


class TestSpuLifterIdioms(unittest.TestCase):
    def test_frsqest_fi_and_frest_fi_fusion(self):
        words = [
            enc_rr(0x1B9, 96, 81),        # frsqest $r96, $r81
            enc_rr(0x3D4, 12, 81, 96),    # fi $r12, $r81, $r96
            enc_ri10(0x1C, 96, 56, 0),    # ai $r96, $r56, 0
            enc_rr(0x1B8, 99, 82),        # frest $r99, $r82
            enc_rr(0x3D4, 82, 82, 99),    # fi $r82, $r82, $r99
            enc_ri10(0x1C, 99, 57, 0),    # ai $r99, $r57, 0
            enc_rr(0x1A8, 0, 0),          # bi $r0
        ]
        lifter, _, _ = lift_words(words, copy_simplify=True)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("ctx->gpr[12] = spu_frsqest_fi(ctx->gpr[81]);", body)
        self.assertIn("ctx->gpr[82] = spu_frest_fi(ctx->gpr[82]);", body)
        self.assertNotIn("spu_frsqest(", body)
        self.assertNotIn("spu_frest(", body)
        self.assertNotIn("spu_fi(", body)

    def test_est_fi_not_fused_when_est_live_or_src_modified_or_trace(self):
        words_live = [
            enc_rr(0x1B9, 96, 81),
            enc_rr(0x3D4, 12, 81, 96),
            enc_ri10(0x1C, 13, 96, 0),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_live)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("spu_frsqest(", body)
        self.assertIn("spu_fi(", body)
        self.assertNotIn("spu_frsqest_fi(", body)

        words_mod_src = [
            enc_rr(0x1B9, 96, 81),
            enc_ri10(0x1C, 81, 5, 1),
            enc_rr(0x3D4, 96, 81, 96),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_mod_src)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("spu_frsqest(", body)
        self.assertNotIn("spu_frsqest_fi(", body)

        words_trace = [
            enc_rr(0x1B9, 96, 81),
            enc_rr(0x3D4, 96, 81, 96),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_trace, trace=True)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("spu_frsqest(", body)
        self.assertNotIn("spu_frsqest_fi(", body)

    def test_shufb1_and_hoist_and_guardrails(self):
        words_single = [
            enc_rrr(0b1011, 10, 11, 11, 12),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_single)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("ctx->gpr[10] = spu_shufb1(ctx->gpr[11], ctx->gpr[12]);", body)
        self.assertNotIn("spu_shuf_prep", body)

        words_multi = [
            enc_rrr(0b1011, 10, 11, 11, 117),
            enc_rrr(0b1011, 12, 13, 13, 117),
            enc_rrr(0b1011, 14, 15, 16, 113),
            enc_rrr(0b1011, 17, 18, 18, 113),
            enc_ri10(0x1C, 120, 5, 1),
            enc_rrr(0b1011, 19, 20, 20, 120),
            enc_rrr(0b1011, 21, 22, 23, 120),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_multi)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("const spu_shuf_plan1 _sp1_117 = spu_shuf_prep1(ctx->gpr[117]);", body)
        self.assertIn("spu_shufb1_p(ctx->gpr[11], &_sp1_117)", body)
        self.assertIn("const spu_shuf_plan _sp_113 = spu_shuf_prep(ctx->gpr[113]);", body)
        self.assertIn("spu_shufb_p(ctx->gpr[15], ctx->gpr[16], &_sp_113)", body)
        self.assertIn("spu_shufb1_from_p(ctx->gpr[18], &_sp_113)", body)
        self.assertNotIn("_sp_120", body)
        self.assertNotIn("_sp1_120", body)
        self.assertIn("spu_shufb1(ctx->gpr[20], ctx->gpr[120])", body)
        self.assertIn("spu_shufb(ctx->gpr[22], ctx->gpr[23], ctx->gpr[120])", body)

        words_call = [
            enc_ri16(0b001100110, 0, 0x10),
            enc_rrr(0b1011, 10, 11, 11, 117),
            enc_rrr(0b1011, 12, 13, 13, 117),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words_call)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertNotIn("spu_shuf_prep", body)
        self.assertNotIn("_FLUSH_GPRS", body)

    def test_local_ib_lut_and_loop_hoist_ordering(self):
        words = [
            enc_rrr(0b1011, 10, 11, 12, 117),  # shufb $r10, $r11, $r12, $r117
            enc_rr(0x1A8, 0, 73),              # bi $r73
        ]
        lifter, _, src = lift_words(words, base=0x4000, local_ib_lut=True, local_regs="all")
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("const spu_shuf_plan _sp_117 = spu_shuf_prep(ctx->gpr[117]);", body)
        self.assertIn("const uint32_t _s73 = ctx->gpr[73]._u32[0];", body)
        self.assertIn("const u128 _r11 = ctx->gpr[11];", body)
        self.assertIn("u128 _r10;", body)
        self.assertIn("loc_00004000:", body)
        self.assertLess(body.index("_sp_117"), body.index("loc_00004000:"))
        self.assertLess(body.index("_FLUSH_GPRS()"), body.index("loc_00004000:"))
        self.assertIn("== 0x4000u && !ctx->int_enable, 1)) goto loc_00004000;", body)
        self.assertIn("_FLUSH_GPRS(); SPU_LOCAL_IB(ctx, _s73);", body)
        self.assertIn("#undef _FLUSH_GPRS", body)
        self.assertIn("s_local_ib_lut[", src)
        self.assertIn("s_local_ib_lut[e->addr >> 2] = e->func;", src)

    def test_copy_and_zero_idiom_simplification(self):
        words = [
            enc_ri10(0x1C, 5, 5, 0),          # ai $r5, $r5, 0 (self-move -> omitted)
            enc_ri10(0x1C, 6, 7, 0),          # ai $r6, $r7, 0 -> r6 = r7
            enc_ri10(0x04, 8, 9, 0),          # ori $r8, $r9, 0 -> r8 = r9
            enc_ri7(0x1FC, 10, 11, 0),        # rotqbyi $r10, $r11, 0 -> r10 = r11
            enc_rr(0x041, 12, 13, 13),        # or $r12, $r13, $r13 -> r12 = r13
            enc_rr(0x241, 14, 15, 15),        # xor $r14, $r15, $r15 -> r14 = spu_zero()
            enc_rr(0x040, 16, 17, 17),        # sf $r16, $r17, $r17 -> r16 = spu_zero()
            enc_rr(0x1A8, 0, 0),              # bi $r0
        ]
        lifter, _, _ = lift_words(words, copy_simplify=True)
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertNotIn("ctx->gpr[5]", body)
        self.assertIn("ctx->gpr[6] = ctx->gpr[7];", body)
        self.assertIn("ctx->gpr[8] = ctx->gpr[9];", body)
        self.assertIn("ctx->gpr[10] = ctx->gpr[11];", body)
        self.assertIn("ctx->gpr[12] = ctx->gpr[13];", body)
        self.assertIn("ctx->gpr[14] = spu_zero();", body)
        self.assertIn("ctx->gpr[16] = spu_zero();", body)

    def test_loop_local_promotion_liveness_and_guardrails(self):
        # 0x4000: xor $r21, $r99, $r99    (def_first: r21, r99 is NOT read!)
        # 0x4004: lqd $r10, 0x0($r3)      (ro_scalar: r3, def_first: r10)
        # 0x4008: brz $r5, 0x401C         (early exit! r5 is ro_scalar)
        # 0x400C: fa  $r22, $r10, $r4     (r22 written AFTER barrier -> rw_live_in; r4 is ro_vec)
        # 0x4010: stqd $r22, 0x10($r3)
        # 0x4014: ai  $r6, $r6, -1        (r6 read+written -> rw_live_in)
        # 0x4018: brnz $r6, 0x4000        (loop back-edge -> must NOT flush)
        # 0x401C: bi  $r0                 (exit -> must flush)
        base = 0x4000
        words = [
            enc_rr(0x241, 21, 99, 99),
            enc_ri10(0x34, 10, 3, 0),
            enc_branch_rel(0b001000000, 5, 0x401C, 0x4008),
            enc_rr(0x2C4, 22, 10, 4),
            enc_ri10(0x24, 22, 3, 1),
            enc_ri10(0x1C, 6, 6, -1),
            enc_branch_rel(0b001000010, 6, 0x4000, 0x4018),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter, _, _ = lift_words(words, base=base, copy_simplify=True, local_regs="all")
        body = "\n".join(lifter.functions[0].body_lines)
        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", body)
        self.assertIn("const uint32_t _s5 = ctx->gpr[5]._u32[0];", body)
        self.assertIn("const u128 _r4 = ctx->gpr[4];", body)
        self.assertIn("u128 _r6 = ctx->gpr[6];", body)
        self.assertIn("u128 _r22 = ctx->gpr[22];", body)
        self.assertIn("    u128 _r10;\n", body)
        self.assertIn("    u128 _r21;\n", body)
        self.assertNotIn("ctx->gpr[99]", body)
        self.assertNotIn("_r99", body)
        # Loop body must contain zero ctx->gpr references after #define _FLUSH_GPRS line
        post_flush = body.split("loc_00004000:", 1)[1].split("#undef _FLUSH_GPRS", 1)[0]
        self.assertNotIn("ctx->gpr[", post_flush)
        self.assertIn("if (_r6._u32[0] != 0) goto loc_00004000;", body)
        self.assertNotIn("_FLUSH_GPRS(); if (_r6", body)
        self.assertIn("_FLUSH_GPRS(); SPU_RET(ctx);", body)

        # Channel op in loop disables local promotion
        words_ch = [
            enc_rr(0x00D, 10, 3),           # rdch $r10, ch3
            enc_ri10(0x1C, 6, 6, -1),
            enc_branch_rel(0b001000010, 6, 0x4000, 0x4008),
            enc_rr(0x1A8, 0, 0),
        ]
        lifter_ch, _, _ = lift_words(words_ch, base=base, local_regs="all")
        self.assertNotIn("_FLUSH_GPRS", "\n".join(lifter_ch.functions[0].body_lines))

    def test_local_reg_variants_a_b_c(self):
        base = 0x4000
        # Test copy simplification toggle on straight-line sequence
        copy_words = [
            enc_ri10(0x1C, 5, 5, 0),    # ai $r5, $r5, 0
            enc_ri10(0x1C, 6, 7, 0),    # ai $r6, $r7, 0
            enc_rr(0x241, 14, 15, 15),  # xor $r14, $r15, $r15
            enc_rr(0x1A8, 0, 0),        # bi $r0
        ]
        _, _, src_no_simp = lift_words(copy_words, copy_simplify=False, local_regs="none")
        self.assertIn("spu_ai(ctx->gpr[5], 0)", src_no_simp)
        self.assertIn("spu_ai(ctx->gpr[7], 0)", src_no_simp)
        self.assertIn("spu_xor(ctx->gpr[15], ctx->gpr[15])", src_no_simp)

        loop_words = [
            enc_rr(0x241, 21, 99, 99),                        # 0x4000: xor $r21, $r99, $r99 (def_first)
            enc_ri10(0x34, 10, 3, 0),                         # 0x4004: lqd $r10, 0($r3)     (ro_scalar r3, def_first r10)
            enc_branch_rel(0b001000000, 5, 0x401C, 0x4008),   # 0x4008: brz $r5, 0x401C      (ro_scalar r5)
            enc_rr(0x2C4, 22, 10, 4),                         # 0x400C: fa $r22, $r10, $r4   (ro_vec r4, rw_live_in r22)
            enc_ri10(0x24, 22, 3, 1),                         # 0x4010: stqd $r22, 16($r3)
            enc_ri10(0x1C, 6, 6, -1),                         # 0x4014: ai $r6, $r6, -1      (rw_live_in r6)
            enc_branch_rel(0b001000010, 6, 0x4000, 0x4018),   # 0x4018: brnz $r6, 0x4000
            enc_rr(0x1A8, 0, 0),                              # 0x401C: bi $r0
        ]

        # Default + Variant A: Etapa 1A baseline (local_regs="none", copy_simplify=False)
        for l_a in (
            lift_words(loop_words, base=base)[0],
            lift_words(loop_words, base=base, copy_simplify=False, local_regs="none")[0],
        ):
            b_a = "\n".join(l_a.functions[0].body_lines)
            self.assertNotIn("_s3", b_a)
            self.assertNotIn("u128 _r", b_a)
            self.assertNotIn("_FLUSH_GPRS", b_a)
            self.assertIn("spu_xor(ctx->gpr[99], ctx->gpr[99])", b_a)

        # Variant B: copy/zero simplification + scalar _sN only, zero u128 _rN / _FLUSH_GPRS
        l_b, _, _ = lift_words(loop_words, base=base, copy_simplify=True, local_regs="scalar")
        b_b = "\n".join(l_b.functions[0].body_lines)
        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", b_b)
        self.assertIn("const uint32_t _s5 = ctx->gpr[5]._u32[0];", b_b)
        self.assertIn("ctx->gpr[21] = spu_zero();", b_b)
        self.assertIn("ctx->gpr[10] = spu_ls_read128(ctx, _s3 + 0x0);", b_b)
        self.assertIn("if (_s5 == 0)", b_b)
        self.assertNotIn("const u128 _r", b_b)
        self.assertNotIn("u128 _r", b_b)
        self.assertNotIn("_FLUSH_GPRS", b_b)

        # Merged chunks must NOT be promoted in Variant B
        l_b_ms, _, _ = lift_words(loop_words, base=base, copy_simplify=True, local_regs="scalar",
                                  func_starts={base, base + 4})
        b_b_ms = "\n".join(l_b_ms.functions[0].body_lines)
        self.assertNotIn("const uint32_t _s", b_b_ms)
        self.assertNotIn("_FLUSH_GPRS", b_b_ms)

        # Variant C (selective): no ro_vec, small loop gets rw_regs + _FLUSH_GPRS, large falls back to scalar
        l_c, _, _ = lift_words(loop_words, base=base, copy_simplify=True, local_regs="selective")
        b_c = "\n".join(l_c.functions[0].body_lines)
        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", b_c)
        self.assertNotIn("const u128 _r", b_c)
        self.assertIn("u128 _r6 = ctx->gpr[6];", b_c)
        self.assertIn("_FLUSH_GPRS(); SPU_RET(ctx);", b_c)

        l_c_cap, _, _ = lift_words(loop_words, base=base, copy_simplify=True,
                                   local_regs="selective", max_selective_vecs=2)
        b_c_cap = "\n".join(l_c_cap.functions[0].body_lines)
        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", b_c_cap)
        self.assertNotIn("u128 _r", b_c_cap)
        self.assertNotIn("_FLUSH_GPRS", b_c_cap)

        l_c_ms, _, _ = lift_words(loop_words, base=base, copy_simplify=True,
                                  local_regs="selective", func_starts={base, base + 4})
        b_c_ms = "\n".join(l_c_ms.functions[0].body_lines)
        self.assertNotIn("const uint32_t _s", b_c_ms)
        self.assertNotIn("u128 _r", b_c_ms)
        self.assertNotIn("_FLUSH_GPRS", b_c_ms)

    def test_compiled_differential_execution(self):
        cc = _find_clang()
        if not cc:
            self.skipTest("clang-cl/clang not available")

        # Multi-iteration loop exercising def_first, rw_live_in, ro_scalar, ro_vec,
        # identity copy, zero-idiom, hoisted shufb, fused frsqest+fi, early exit,
        # and normal exit.
        base = 0x4000
        words = [
            enc_rr(0x241, 21, 99, 99),                        # 0x4000: xor $r21, $r99, $r99
            enc_rr(0x1B9, 25, 4),                             # 0x4004: frsqest $r25, $r4
            enc_rr(0x3D4, 26, 4, 25),                         # 0x4008: fi $r26, $r4, $r25
            enc_ri10(0x1C, 25, 21, 0),                        # 0x400C: ai $r25, $r21, 0 (kills r25, copies r21)
            enc_ri10(0x34, 10, 3, 0),                         # 0x4010: lqd $r10, 0x0($r3) (ro_scalar r3)
            enc_branch_rel(0b001000000, 5, 0x4038, 0x4014),   # 0x4014: brz $r5, 0x4038 (early exit)
            enc_rrr(0b1011, 11, 10, 26, 15),                  # 0x4018: shufb $r11, $r10, $r26, $r15 (hoisted)
            enc_rrr(0b1011, 12, 11, 11, 16),                  # 0x401C: shufb $r12, $r11, $r11, $r16 (plan1)
            enc_ri7(0x1FC, 20, 12, 0),                        # 0x4020: rotqbyi $r20, $r12, 0 (after barrier -> rw_live_in)
            enc_rr(0x0C0, 22, 22, 20),                        # 0x4024: a $r22, $r22, $r20
            enc_ri10(0x24, 22, 3, 1),                         # 0x4028: stqd $r22, 0x10($r3)
            enc_ri10(0x1C, 5, 5, -1),                         # 0x402C: ai $r5, $r5, -1
            enc_ri10(0x1C, 6, 6, -1),                         # 0x4030: ai $r6, $r6, -1
            enc_branch_rel(0b001000010, 6, 0x4000, 0x4034),   # 0x4034: brnz $r6, 0x4000
            enc_rr(0x1A8, 0, 0),                              # 0x4038: bi $r0
        ]

        _, hdr_scl, src_scl = lift_words(words, base=base, trace=False, prefix="scl_",
                                         copy_simplify=True, local_regs="scalar")
        _, hdr_sel, src_sel = lift_words(words, base=base, trace=False, prefix="sel_",
                                         copy_simplify=True, local_regs="selective",
                                         max_selective_vecs=12, max_selective_live_in=6)
        _, hdr_ref, src_ref = lift_words(words, base=base, trace=True, prefix="ref_")

        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", src_scl)
        self.assertNotIn("_FLUSH_GPRS", src_scl)
        self.assertNotIn("u128 _r", src_scl)
        self.assertIn("const uint32_t _s3 = ctx->gpr[3]._u32[0];", src_sel)
        self.assertIn("_FLUSH_GPRS", src_sel)

        harness = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "scl_recomp.h"
#include "sel_recomp.h"
#include "ref_recomp.h"

SPU_THREAD_LOCAL void (*g_spu_trampoline_fn)(spu_context*) = NULL;
int g_spu_ls_watch_n = 0;
int g_spu_lqd_diag = 0;
volatile int g_spu_direct = 1;
uint8_t g_spu_stack_reset_hint[1024];

void spu_ls_watch_slow(uint32_t lsa, int is_write, const uint8_t* p, uint32_t pc, uint32_t lr) {
    (void)lsa; (void)is_write; (void)p; (void)pc; (void)lr;
}
unsigned* spu_ls_watch_list(int* out_n) { *out_n = 0; return NULL; }
void spu_indirect_branch(spu_context* ctx) { (void)ctx; }
void spu_indirect_branch_mt(spu_context* ctx) { (void)ctx; }
void spu_stop(spu_context* ctx) { (void)ctx; }
void spu_halt(spu_context* ctx) { (void)ctx; }
u128 spu_rdch(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; u128 z = {0}; return z; }
uint32_t spu_rchcnt(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; return 0; }
void spu_wrch(spu_context* ctx, uint32_t ch, u128 val) { (void)ctx; (void)ch; (void)val; }
void spu_register_function(uint32_t addr, void (*fn)(spu_context*)) { (void)addr; (void)fn; }
void spu_trace_init(const char* path) { (void)path; }
void spu_trace_pc(spu_context* ctx, uint32_t pc) { (void)ctx; (void)pc; }
void spu_trace_rt(spu_context* ctx, uint32_t rt) { (void)ctx; (void)rt; }

static void check_eq(const char* tag, int id, const spu_context* got, const spu_context* ref) {
    if (got->pc != ref->pc) {
        fprintf(stderr, "%s case %d: pc mismatch %08X vs %08X\n", tag, id, got->pc, ref->pc);
        exit(1);
    }
    for (int i = 0; i < 128; i++) {
        if (memcmp(&got->gpr[i], &ref->gpr[i], 16) != 0) {
            fprintf(stderr, "%s case %d: gpr[%d] mismatch\n", tag, id, i);
            exit(1);
        }
    }
    if (memcmp(got->ls_store, ref->ls_store, SPU_LS_SIZE) != 0) {
        fprintf(stderr, "%s case %d: ls_store mismatch\n", tag, id);
        exit(1);
    }
}

static void run_case(int id, uint32_t r5_init, uint32_t r6_init) {
    spu_context a, b, c;
    memset(&a, 0, sizeof a);
    a.ls = a.ls_store;
    a.host_depth = 1;
    for (int i = 0; i < 128; i++) {
        a.gpr[i]._u32[0] = (uint32_t)(0x12340000u + i * 0x01010101u + id * 17);
        a.gpr[i]._u32[1] = (uint32_t)(0x3F800000u + i * 0x1000u);
        a.gpr[i]._u32[2] = (uint32_t)(0x40400000u ^ (i * 0x1357u));
        a.gpr[i]._u32[3] = (uint32_t)(0xCAFE0000u + i);
    }
    a.gpr[0]._u32[0] = 0x12340u;
    a.gpr[3]._u32[0] = 0x2000u;
    a.gpr[4]._f32[0] = 2.5f; a.gpr[4]._f32[1] = 9.0f; a.gpr[4]._f32[2] = 0.25f; a.gpr[4]._f32[3] = 16.0f;
    a.gpr[5]._u32[0] = r5_init;
    a.gpr[6]._u32[0] = r6_init;
    a.gpr[15]._u32[0] = 0x00011213u; a.gpr[15]._u32[1] = 0x04051617u;
    a.gpr[15]._u32[2] = 0x08091A1Bu; a.gpr[15]._u32[3] = 0x0C0D80FFu;
    a.gpr[16]._u32[0] = 0x03020100u; a.gpr[16]._u32[1] = 0x07060504u;
    a.gpr[16]._u32[2] = 0x0B0A0908u; a.gpr[16]._u32[3] = 0x0F0E0D0Cu;
    for (int k = 0; k < 64; k++) a.ls_store[0x2000 + k] = (uint8_t)(k * 3 + id);

    memcpy(&b, &a, sizeof a);
    b.ls = b.ls_store;
    memcpy(&c, &a, sizeof a);
    c.ls = c.ls_store;

    scl_spu_func_00004000(&a);
    sel_spu_func_00004000(&c);
    ref_spu_func_00004000(&b);

    check_eq("scalar", id, &a, &b);
    check_eq("selective", id, &c, &b);
}

int main(void) {
    run_case(0, 10, 5);  /* normal multi-iter exit */
    run_case(1, 5, 1);   /* single iteration */
    run_case(2, 0, 5);   /* immediate early exit on first iter */
    run_case(3, 2, 5);   /* early exit on 3rd iter after writing r20 */
    puts("diff_exec: ok");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "scl_recomp.h").write_text(hdr_scl.replace('../../runtime/spu/spu_context.h', 'spu_context.h'))
            (td_p / "scl_recomp.c").write_text(
                src_scl.replace('#include "spu_recomp.h"', '#include "scl_recomp.h"')
                       .replace('../../runtime/spu/spu_helpers.h', 'spu_helpers.h')
            )
            (td_p / "sel_recomp.h").write_text(hdr_sel.replace('../../runtime/spu/spu_context.h', 'spu_context.h'))
            (td_p / "sel_recomp.c").write_text(
                src_sel.replace('#include "spu_recomp.h"', '#include "sel_recomp.h"')
                       .replace('../../runtime/spu/spu_helpers.h', 'spu_helpers.h')
            )
            (td_p / "ref_recomp.h").write_text(hdr_ref.replace('../../runtime/spu/spu_context.h', 'spu_context.h'))
            (td_p / "ref_recomp.c").write_text(
                src_ref.replace('#include "spu_recomp.h"', '#include "ref_recomp.h"')
                       .replace('../../runtime/spu/spu_helpers.h', 'spu_helpers.h')
            )
            (td_p / "main.c").write_text(harness)

            exe = td_p / ("diff_test.exe" if os.name == "nt" else "diff_test")
            inc_spu = str(ROOT / "runtime" / "spu")
            inc_root = str(ROOT / "include")
            srcs = [
                str(td_p / "scl_recomp.c"),
                str(td_p / "sel_recomp.c"),
                str(td_p / "ref_recomp.c"),
                str(td_p / "main.c"),
            ]
            if os.path.basename(cc).lower().startswith("clang-cl"):
                cmd = [
                    cc, "/nologo", "/O2", "/W3", "/D_CRT_SECURE_NO_WARNINGS",
                    "-I", inc_root, "-I", inc_spu, "-I", str(td_p),
                    "-msse4.1", "-mavx2", "-mfma",
                    *srcs,
                    f"/Fe:{exe}",
                ]
            else:
                cmd = [
                    cc, "-O2", "-Wall", "-I", inc_root, "-I", inc_spu, "-I", str(td_p),
                    "-msse4.1", "-mavx2", "-mfma",
                    *srcs,
                    "-o", str(exe),
                ]
            r = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=f"compile failed:\n{r.stdout}\n{r.stderr}")
            r2 = subprocess.run([str(exe)], cwd=td, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, msg=f"exec failed:\n{r2.stdout}\n{r2.stderr}")
            self.assertIn("diff_exec: ok", r2.stdout)


if __name__ == "__main__":
    unittest.main()
