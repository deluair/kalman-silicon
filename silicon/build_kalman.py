#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON machine-code emitter for Koopman & Durbin (2000)
Univariate Sequential State-Space Kalman Filter, Durbin & Koopman (2012) Smoother,
and High-Throughput Batch Log-Likelihood Sweep.

Zero clang, zero as, zero ld, zero libc, zero libm: emits raw 32-bit AArch64
machine-code words directly into a standalone, SHA-256 ad-hoc signed macOS
ARM64 Mach-O executable (`dist/kalman_arm64`, <= 64 KiB).

CLI:
  dist/kalman_arm64 <input.bin> <output.bin>
"""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

KALMAN_MAGIC = 0x31304E414D4C414B  # b"KALMAN01" little-endian

# Context struct byte offsets (pointed to by callee-saved X19)
CTX_T = 0x00
CTX_P = 0x08
CTX_M = 0x10
CTX_MM = 0x18
CTX_MODE = 0x20
CTX_NEVALS = 0x28
CTX_PARAM_BYTES = 0x30
CTX_Y_PTR = 0x38
CTX_PARAMS_BASE = 0x40
CTX_OUT_BUF = 0x48
CTX_OUT_BYTES = 0x50
CTX_A_PTR = 0x58
CTX_P_PTR = 0x60
CTX_G_PTR = 0x68
CTX_K_VEC = 0x70
CTX_A_TMP = 0x78
CTX_W_MAT = 0x80
CTX_A_PRED_HIST = 0x88
CTX_P_PRED_HIST = 0x90
CTX_A_FILT_OUT = 0x98
CTX_A_SM_OUT = 0xA0
CTX_V_OUT = 0xA8
CTX_F_OUT = 0xB0
CTX_FINV_HIST = 0xB8
CTX_K_HIST = 0xC0
CTX_R_VEC = 0xC8
CTX_R_TMP = 0xD0
CTX_Z_PTR = 0xD8
CTX_D_PTR = 0xE0
CTX_H_PTR = 0xE8
CTX_TMAT_PTR = 0xF0
CTX_C_PTR = 0xF8
CTX_QSTAR_PTR = 0x100
CTX_A1_PTR = 0x108
CTX_P1_PTR = 0x110
CTX_N_OBS = 0x118
CTX_OUT_PATH = 0x120
CTX_COMPUTE_NS = 0x128
CTX_CNTFRQ = 0x130
CTX_YT_PTR = 0x138
CTX_SIZE = 0x140


def _align16_reg(asm: Arm64Asm, reg: int) -> None:
    """Round unsigned byte count in `reg` up to a multiple of 16."""
    asm.add_imm(reg, reg, 15)
    asm.lsr_imm(reg, reg, 4)
    asm.lsl_imm(reg, reg, 4)


def _emit_inline_dot(
    asm: Arm64Asm,
    ptr_a: int,
    ptr_b: int,
    cnt_reg: int,
    dst_d: int,
    tag: str,
    tmp_a: int = 0,
    tmp_b: int = 1,
    tmp_n: int = 2,
) -> None:
    """Emit zero-call inline 128-bit NEON FP64 dot product -> dst_d.

    Uses dependency-breaking `movi.2d #0` and bottom-tested loops.
    """
    if tmp_a != ptr_a:
        asm.mov(tmp_a, ptr_a)
    if tmp_b != ptr_b:
        asm.mov(tmp_b, ptr_b)
    if tmp_n != cnt_reg:
        asm.mov(tmp_n, cnt_reg)

    asm.movi_2d_zero(0)

    l4 = f"_id4_{tag}"
    lm = f"_idm_{tag}"
    lh = f"_idh_{tag}"
    ld = f"_idd_{tag}"

    asm.cmp_imm(tmp_n, 4)
    asm.b_cond("lo", lm)
    asm.movi_2d_zero(3)
    asm.label(l4)
    asm.ldp_q_post(1, 4, tmp_a, 32)
    asm.ldp_q_post(2, 5, tmp_b, 32)
    asm.fmla_2d(0, 1, 2)
    asm.fmla_2d(3, 4, 5)
    asm.sub_imm(tmp_n, tmp_n, 4)
    asm.cmp_imm(tmp_n, 4)
    asm.b_cond("hs", l4)
    asm.fadd_2d(0, 0, 3)

    asm.label(lm)
    asm.cmp_imm(tmp_n, 2)
    asm.b_cond("lo", lh)
    asm.ldr_q_post(1, tmp_a, 16)
    asm.ldr_q_post(2, tmp_b, 16)
    asm.fmla_2d(0, 1, 2)
    asm.sub_imm(tmp_n, tmp_n, 2)

    asm.label(lh)
    asm.faddp_d(dst_d, 0)
    asm.cbz(tmp_n, ld)
    asm.ldr_d(1, tmp_a, 0)
    asm.ldr_d(2, tmp_b, 0)
    asm.fmadd_d(dst_d, 1, 2, dst_d)
    asm.label(ld)


def emit_neon_kernels(asm: Arm64Asm) -> None:
    """Emit leaf 128-bit NEON FP64 SIMD helper subroutines (bottom-tested, movi #0)."""
    asm.label("_neon_dot")
    _emit_inline_dot(asm, 0, 1, 2, 0, "sub_dot")
    asm.ret()

    asm.label("_neon_axpy")
    asm.dup_2d_elem0(3, 0)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_naxpy_tail")
    asm.label("_naxpy_2")
    asm.ldr_q(1, 0, 0)
    asm.ldr_q_post(2, 1, 16)
    asm.fmla_2d(1, 2, 3)
    asm.str_q_post(1, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.cmp_imm(2, 2)
    asm.b_cond("hs", "_naxpy_2")
    asm.label("_naxpy_tail")
    asm.cbz(2, "_naxpy_done")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(1, 2, 0, 1)
    asm.str_d(1, 0, 0)
    asm.label("_naxpy_done")
    asm.ret()

    asm.label("_neon_copy_f64")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_ncpy_2")
    asm.label("_ncpy_4")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", "_ncpy_4")
    asm.label("_ncpy_2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_ncpy_tail")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.label("_ncpy_tail")
    asm.cbz(2, "_ncpy_done")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)
    asm.label("_ncpy_done")
    asm.ret()

    asm.label("_neon_zero_f64")
    asm.movi_2d_zero(0)
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_nzero_2")
    asm.label("_nzero_4")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.cmp_imm(1, 4)
    asm.b_cond("hs", "_nzero_4")
    asm.label("_nzero_2")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_nzero_tail")
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(1, 1, 2)
    asm.label("_nzero_tail")
    asm.cbz(1, "_nzero_done")
    asm.str_d(0, 0, 0)
    asm.label("_nzero_done")
    asm.ret()


def emit_bind_params_subroutine(asm: Arm64Asm) -> None:
    """Bind parameter block base X0 into ctx[CTX_Z_PTR .. CTX_P1_PTR]."""
    asm.label("_bind_params")
    asm.ldr(1, 19, CTX_P)
    asm.ldr(2, 19, CTX_M)
    asm.ldr(3, 19, CTX_MM)

    asm.str(0, 19, CTX_Z_PTR)
    asm.mul(4, 1, 2)
    asm.add(0, 0, 4, 3)

    asm.str(0, 19, CTX_D_PTR)
    asm.add(0, 0, 1, 3)

    asm.str(0, 19, CTX_H_PTR)
    asm.add(0, 0, 1, 3)

    asm.str(0, 19, CTX_TMAT_PTR)
    asm.add(0, 0, 3, 3)

    asm.str(0, 19, CTX_C_PTR)
    asm.add(0, 0, 2, 3)

    asm.str(0, 19, CTX_QSTAR_PTR)
    asm.add(0, 0, 3, 3)

    asm.str(0, 19, CTX_A1_PTR)
    asm.add(0, 0, 2, 3)

    asm.str(0, 19, CTX_P1_PTR)
    asm.ret()


def emit_kalman_filter_subroutine(asm: Arm64Asm) -> None:
    """High-throughput Koopman & Durbin (2000) Univariate Sequential Kalman Filter
    in raw ARM64 + 128-bit NEON FP64 SIMD.

    Micro-architectural highlights (100% general for any T, p, m >= 1):
      - True Apple Silicon zeroing idiom (`movi.2d #0`, breaking false rename deps)
      - Bottom-tested inner loops + native indexed-element NEON (`fmla/fmls/fmul Vd, Vn, Vm[lane]`)
      - 128-bit `faddp.2d` + `str q` writes for `g`, `a_tmp`, and `P[r, j..j+1]` (no store-forwarding stalls)
      - 2-row x 4-col register-blocked, 2x k-unrolled NEON `W = T * P`
      - 4-accumulator dual-j shared-W symmetric NEON `P_next = W * T^T + Q*`
      - Inlined, branchless, constant-hoisted NEON Estrin `ln(F)` (< 2 ULP, bit-exact, overlapped with K/a/P)
    """
    asm.add_f64_const("_c_two54", float(1 << 54))
    asm.add_f64_const("_c_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("_c_half", 0.5)
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64x2_const("_c_v3_7", 1.0 / 3.0, 1.0 / 7.0)
    asm.add_f64x2_const("_c_v5_9", 1.0 / 5.0, 1.0 / 9.0)
    asm.add_f64x2_const("_c_v11_15", 1.0 / 11.0, 1.0 / 15.0)
    asm.add_f64x2_const("_c_v13_17", 1.0 / 13.0, 1.0 / 17.0)
    asm.add_f64x2_const("_c_v0_19", 0.0, 1.0 / 19.0)
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = 1.90821492927058770002e-10
    asm.add_f64_const("_c_ln2_hi", ln2_hi)
    asm.add_f64_const("_c_ln2_lo", ln2_lo)
    asm.add_f64_const("_c_log2pi", math.log(2.0 * math.pi))
    asm.add_f64_const("_c_neghalf", -0.5)
    asm.add_f64_const("_c_f_min", 1e-15)
    asm.add_f64_const("_c_f_max", 1e300)
    asm.add_f64_const("_c_v_tol", 1e-12)
    asm.add_f64_const("_c_neg_inf", float("-inf"))

    asm.label("_kalman_filter")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    asm.mov(25, 0)              # x25 = save_history
    asm.ldr(21, 19, CTX_T)      # x21 = T
    asm.ldr(22, 19, CTX_P)      # x22 = p
    asm.ldr(23, 19, CTX_M)      # x23 = m

    asm.ldr(0, 19, CTX_A_PTR)
    asm.ldr(1, 19, CTX_A1_PTR)
    asm.mov(2, 23)
    asm.bl("_neon_copy_f64")

    asm.ldr(0, 19, CTX_P_PTR)
    asm.ldr(1, 19, CTX_P1_PTR)
    asm.ldr(2, 19, CTX_MM)
    asm.bl("_neon_copy_f64")

    # Initialize scalar state and hoist all F-check + Estrin ln(F) constants into V18..V31
    # (never clobbered by _neon_copy_f64 / _neon_zero_f64 which only touch V0, V1).
    asm.movi_2d_zero(8)
    asm.movz(26, 0)
    asm.ldr_d_lit(12, "_c_log2pi")
    asm.ldr_d_lit(13, "_c_neghalf")
    asm.ldr_d_lit(18, "_c_one")
    asm.ldr_d_lit(19, "_c_half")
    asm.ldr_d_lit(20, "_c_sqrt2")
    asm.ldr_d_lit(21, "_c_f_min")
    asm.ldr_d_lit(22, "_c_f_max")
    asm.ldr_d_lit(23, "_c_v_tol")
    asm.ldr_d_lit(24, "_c_ln2_hi")
    asm.ldr_d_lit(25, "_c_ln2_lo")
    asm.ldr_q_lit(26, "_c_v3_7")
    asm.ldr_q_lit(27, "_c_v5_9")
    asm.ldr_q_lit(28, "_c_v11_15")
    asm.ldr_q_lit(29, "_c_v13_17")
    asm.ldr_q_lit(30, "_c_v0_19")
    asm.ldr_d_lit(31, "_c_two54")

    # Outer time loop: t = 0 .. T-1 (hoist yt pointer)
    asm.ldr(6, 19, CTX_Y_PTR)
    asm.str(6, 19, CTX_YT_PTR)
    asm.movz(20, 0)
    asm.cmp(20, 21)
    asm.b_cond("hs", "_kf_t_done")
    asm.label("_kf_t_loop")

    asm.cbz(25, "_kf_no_save_pred")
    asm.ldr(0, 19, CTX_A_PRED_HIST)
    asm.mul(3, 20, 23)
    asm.add(0, 0, 3, 3)
    asm.ldr(1, 19, CTX_A_PTR)
    asm.mov(2, 23)
    asm.bl("_neon_copy_f64")

    asm.ldr(0, 19, CTX_P_PRED_HIST)
    asm.ldr(4, 19, CTX_MM)
    asm.mul(3, 20, 4)
    asm.add(0, 0, 3, 3)
    asm.ldr(1, 19, CTX_P_PTR)
    asm.mov(2, 4)
    asm.bl("_neon_copy_f64")
    asm.label("_kf_no_save_pred")

    # Inner univariate observation loop: i = 0 .. p-1 (bottom-tested)
    asm.ldr(28, 19, CTX_Z_PTR)
    asm.movz(24, 0)
    asm.cmp(24, 22)
    asm.b_cond("hs", "_kf_i_done")
    asm.label("_kf_i_loop")

    asm.ldr(6, 19, CTX_YT_PTR)
    asm.ldr_d_reg_lsl3(9, 6, 24)

    asm.fcmp_d(9, 9)
    asm.b_cond("vs", "_kf_obs_missing")

    # 1) v = y_ti - d[i] - z_i^T a
    asm.ldr(7, 19, CTX_A_PTR)
    _emit_inline_dot(asm, 28, 7, 23, 0, "za")
    asm.ldr(6, 19, CTX_D_PTR)
    asm.ldr_d_reg_lsl3(1, 6, 24)
    asm.fsub_d(9, 9, 1)
    asm.fsub_d(9, 9, 0)

    # 2) 2-row shared-z NEON g = P * z_i (4-col unrolled, 128-bit str q) and F = H[i] + z_i^T g
    asm.ldr(6, 19, CTX_H_PTR)
    asm.ldr_d_reg_lsl3(10, 6, 24)
    asm.ldr(8, 19, CTX_P_PTR)      # x8 = P[r, :]
    asm.ldr(9, 19, CTX_G_PTR)      # x9 = &g[r]
    asm.mov(10, 28)                # x10 = &z_i[r]
    asm.lsl_imm(11, 23, 3)         # x11 = m_bytes
    asm.mov(27, 23)                # x27 = rows remaining

    asm.cmp_imm(27, 2)
    asm.b_cond("lo", "_kf_g1_tail")
    asm.label("_kf_g2_loop")
    asm.mov(0, 8)                  # P[r, :]
    asm.add(1, 8, 11)              # P[r+1, :]
    asm.mov(2, 28)                 # z_i[:]
    asm.mov(3, 23)                 # c remaining
    asm.movi_2d_zero(0)            # acc0 row r
    asm.movi_2d_zero(3)            # acc0 row r+1
    asm.cmp_imm(3, 4)
    asm.b_cond("lo", "_kf_g2_c2")
    asm.movi_2d_zero(5)            # acc1 row r
    asm.movi_2d_zero(6)            # acc1 row r+1
    asm.label("_kf_g2_c4")
    asm.ldp_q_post(1, 7, 2, 32)    # shared z_i[c..c+3]
    asm.ldp_q_post(2, 4, 0, 32)    # P[r, c..c+3]
    asm.ldp_q_post(16, 17, 1, 32)  # P[r+1, c..c+3]
    asm.fmla_2d(0, 2, 1)
    asm.fmla_2d(5, 4, 7)
    asm.fmla_2d(3, 16, 1)
    asm.fmla_2d(6, 17, 7)
    asm.sub_imm(3, 3, 4)
    asm.cmp_imm(3, 4)
    asm.b_cond("hs", "_kf_g2_c4")
    asm.fadd_2d(0, 0, 5)
    asm.fadd_2d(3, 3, 6)

    asm.label("_kf_g2_c2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_kf_g2_c1")
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 1)
    asm.fmla_2d(3, 4, 1)
    asm.sub_imm(3, 3, 2)

    asm.label("_kf_g2_c1")
    asm.faddp_2d_vec(0, 0, 3)      # V0 = [g[r], g[r+1]]
    asm.cbz(3, "_kf_g2_st")
    asm.ldr_d(1, 2, 0)
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.ins_d_from_d0(2, 1, 4)     # V2 = [P[r, c], P[r+1, c]]
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.label("_kf_g2_st")
    asm.str_q_post(0, 9, 16)       # 128-bit store g[r..r+1] (zero store-forwarding stall)
    asm.ldp_d_post(1, 2, 10, 16)   # load z_i[r], z_i[r+1]
    asm.dup_d_elem(3, 0, 1)        # D3 = g[r+1] (pure SIMD domain)
    asm.fmadd_d(10, 1, 0, 10)
    asm.fmadd_d(10, 2, 3, 10)
    asm.add(8, 8, 11, 1)           # P += 2 * m_bytes
    asm.sub_imm(27, 27, 2)
    asm.cmp_imm(27, 2)
    asm.b_cond("hs", "_kf_g2_loop")

    asm.label("_kf_g1_tail")
    asm.cbz(27, "_kf_g_done")
    _emit_inline_dot(asm, 8, 28, 23, 0, "pz1")
    asm.str_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.fmadd_d(10, 1, 0, 10)
    asm.label("_kf_g_done")

    # Validate innovation variance F (D10) using hoisted register constants D21..D23:
    asm.fcmp_d(10, 21)
    asm.b_cond("lt", "_kf_check_small_F")
    asm.fcmp_d(10, 22)
    asm.b_cond("ge", "_kf_invalid_ll")
    asm.b("_kf_F_valid")

    asm.label("_kf_check_small_F")
    asm.fcmp_d_zero(10)
    asm.b_cond("gt", "_kf_F_pos_tiny")
    asm.b("_kf_invalid_ll")

    asm.label("_kf_F_pos_tiny")
    asm.fabs_d(1, 9)
    asm.fcmp_d(1, 23)
    asm.b_cond("ls", "_kf_obs_zero_F")
    asm.b("_kf_invalid_ll")

    asm.label("_kf_F_valid")

    # 3a) Launch Finv = 1.0 / F AND run branchless ln(F) range reduction in parallel!
    asm.fdiv_d(11, 18, 10)         # D11 = 1.0 / F (in flight during range reduction)
    asm.fmov_x_d(0, 10)
    asm.lsr_imm(1, 0, 52)          # biased exponent (F > 0 => sign bit is 0)
    asm.cbnz(1, "_kf_log_norm")
    asm.fmul_d(0, 10, 31)          # subnormal scale by 2^54
    asm.fmov_x_d(0, 0)
    asm.lsr_imm(1, 0, 52)
    asm.sub_imm(1, 1, 1077)
    asm.b("_kf_log_have_k")
    asm.label("_kf_log_norm")
    asm.sub_imm(1, 1, 1023)
    asm.label("_kf_log_have_k")
    asm.movz(2, 0x3FF0, 48)
    asm.bfxil(2, 0, 0, 52)
    asm.fmov_d_x(14, 2)            # D14 = m in [1, 2)
    asm.fmul_d(0, 14, 19)          # D0 = m * 0.5
    asm.fcmp_d(14, 20)             # m > sqrt(2)?
    asm.fcsel_d(14, 0, 14, "gt")   # branchless m selection
    asm.cinc(1, 1, "gt")           # branchless k++
    asm.scvtf_d_x(15, 1)           # D15 = (double)k

    # 4) Fused 4-wide NEON K = g * Finv AND a += K * v (indexed element, bottom-tested)
    asm.ldr(0, 19, CTX_K_VEC)
    asm.ldr(1, 19, CTX_A_PTR)
    asm.ldr(2, 19, CTX_G_PTR)
    asm.mov(3, 23)
    asm.cmp_imm(3, 4)
    asm.b_cond("lo", "_kf_ks2")
    asm.label("_kf_ks4")
    asm.ldp_q_post(2, 4, 2, 32)
    asm.ldp_q(3, 5, 1, 0)
    asm.fmul_2d_elem(2, 2, 11, 0)
    asm.fmul_2d_elem(4, 4, 11, 0)
    asm.stp_q_post(2, 4, 0, 32)
    asm.fmla_2d_elem(3, 2, 9, 0)
    asm.fmla_2d_elem(5, 4, 9, 0)
    asm.stp_q_post(3, 5, 1, 32)
    asm.sub_imm(3, 3, 4)
    asm.cmp_imm(3, 4)
    asm.b_cond("hs", "_kf_ks4")
    asm.label("_kf_ks2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_kf_kst")
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_q(3, 1, 0)
    asm.fmul_2d_elem(2, 2, 11, 0)
    asm.str_q_post(2, 0, 16)
    asm.fmla_2d_elem(3, 2, 9, 0)
    asm.str_q_post(3, 1, 16)
    asm.sub_imm(3, 3, 2)
    asm.label("_kf_kst")
    asm.cbz(3, "_kf_ksd")
    asm.ldr_d(2, 2, 0)
    asm.fmul_d(2, 2, 11)
    asm.str_d(2, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.fmadd_d(3, 2, 9, 3)
    asm.str_d(3, 1, 0)
    asm.label("_kf_ksd")

    # 3b) Launch u = (m - 1) / (m + 1) BEFORE P -= K * g^T so fdiv hides behind matrix downdate!
    asm.fsub_d(3, 14, 18)
    asm.fadd_d(4, 14, 18)
    asm.fdiv_d(14, 3, 4)           # D14 = u (executes concurrently with rank-1 downdate)

    # 5) 2-row shared-g NEON rank-1 downdate: P[r:r+2, :] -= K[r:r+2] * g[:]
    #    128-bit load K[r..r+1] -> indexed fmls.2d v*[0]/v*[1] (zero dup.2d, bottom-tested)
    asm.ldr(8, 19, CTX_P_PTR)      # x8 = P[r, :]
    asm.ldr(9, 19, CTX_K_VEC)      # x9 = &K[r]
    asm.ldr(10, 19, CTX_G_PTR)     # x10 = g base
    asm.lsl_imm(11, 23, 3)         # x11 = m_bytes
    asm.mov(27, 23)                # rows remaining

    asm.cmp_imm(27, 2)
    asm.b_cond("lo", "_kf_dd1_r")
    asm.label("_kf_dd2_r")
    asm.ldr_q_post(0, 9, 16)       # Q0 = [K[r], K[r+1]] (matches 128-bit K store)
    asm.mov(0, 8)                  # P[r, :]
    asm.add(1, 8, 11)              # P[r+1, :]
    asm.mov(2, 10)                 # g[:]
    asm.mov(3, 23)                 # cols remaining
    asm.cmp_imm(3, 4)
    asm.b_cond("lo", "_kf_dd2_c2")
    asm.label("_kf_dd2_c4")
    asm.ldp_q_post(4, 5, 2, 32)    # shared g[c..c+3]
    asm.ldp_q(6, 7, 0, 0)
    asm.ldp_q(16, 17, 1, 0)
    asm.fmls_2d_elem(6, 4, 0, 0)
    asm.fmls_2d_elem(7, 5, 0, 0)
    asm.stp_q_post(6, 7, 0, 32)
    asm.fmls_2d_elem(16, 4, 0, 1)
    asm.fmls_2d_elem(17, 5, 0, 1)
    asm.stp_q_post(16, 17, 1, 32)
    asm.sub_imm(3, 3, 4)
    asm.cmp_imm(3, 4)
    asm.b_cond("hs", "_kf_dd2_c4")

    asm.label("_kf_dd2_c2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_kf_dd2_c1")
    asm.ldr_q_post(4, 2, 16)
    asm.ldr_q(6, 0, 0)
    asm.ldr_q(16, 1, 0)
    asm.fmls_2d_elem(6, 4, 0, 0)
    asm.str_q_post(6, 0, 16)
    asm.fmls_2d_elem(16, 4, 0, 1)
    asm.str_q_post(16, 1, 16)
    asm.sub_imm(3, 3, 2)

    asm.label("_kf_dd2_c1")
    asm.cbz(3, "_kf_dd2_next")
    asm.ldr_d(4, 2, 0)
    asm.ldr_d(6, 0, 0)
    asm.dup_d_elem(1, 0, 1)        # D1 = K[r+1]
    asm.fmsub_d(6, 4, 0, 6)
    asm.str_d(6, 0, 0)
    asm.ldr_d(16, 1, 0)
    asm.fmsub_d(16, 4, 1, 16)
    asm.str_d(16, 1, 0)

    asm.label("_kf_dd2_next")
    asm.add(8, 8, 11, 1)
    asm.sub_imm(27, 27, 2)
    asm.cmp_imm(27, 2)
    asm.b_cond("hs", "_kf_dd2_r")

    asm.label("_kf_dd1_r")
    asm.cbz(27, "_kf_dd_done")
    asm.ldr_d(0, 9, 0)
    asm.mov(1, 10)
    asm.mov(2, 23)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_kf_dd1_c1")
    asm.label("_kf_dd1_c2")
    asm.ldr_q(4, 8, 0)
    asm.ldr_q_post(6, 1, 16)
    asm.fmls_2d_elem(4, 6, 0, 0)
    asm.str_q_post(4, 8, 16)
    asm.sub_imm(2, 2, 2)
    asm.cmp_imm(2, 2)
    asm.b_cond("hs", "_kf_dd1_c2")
    asm.label("_kf_dd1_c1")
    asm.cbz(2, "_kf_dd_done")
    asm.ldr_d(4, 8, 0)
    asm.ldr_d(6, 1, 0)
    asm.fmsub_d(4, 6, 0, 4)
    asm.str_d(4, 8, 0)
    asm.label("_kf_dd_done")

    # 3c) Finish bit-exact inlined NEON Estrin ln(F) (D14 = u ready!) + accumulate loglik
    asm.fmul_d(3, 14, 14)          # D3 = s = u^2
    asm.fmul_d(1, 3, 3)            # D1 = s2 = s^2
    asm.orr_v16b(4, 26, 26)        # V4 = [1/3, 1/7]
    asm.orr_v16b(5, 28, 28)        # V5 = [1/11, 1/15]
    asm.fmla_2d_elem(4, 27, 3, 0)  # V4 = [c3 + c5*s, c7 + c9*s]
    asm.fmla_2d_elem(5, 29, 3, 0)  # V5 = [c11 + c13*s, c15 + c17*s]
    asm.fmul_d(7, 1, 1)            # D7 = s4 = s2^2
    asm.fmla_2d_elem(5, 30, 1, 0)  # V5[1] += c19 * s2
    asm.fmla_2d_elem(4, 5, 7, 0)   # V4 = [p0 + p2*s4, p1 + p3'*s4]
    asm.dup_d_elem(5, 4, 1)        # D5 = V4[1] (zero FP<->GP transfer!)
    asm.fmadd_d(4, 5, 1, 4)        # D4 = P(s)
    asm.fadd_d(2, 14, 14)          # D2 = 2u
    asm.fmul_d(5, 2, 3)            # D5 = 2u * s
    asm.fmadd_d(0, 5, 4, 2)        # D0 = ln(m)
    asm.fmadd_d(0, 15, 25, 0)      # Cody-Waite lo: k * LN2_LO + ln(m)
    asm.fmadd_d(0, 15, 24, 0)      # Cody-Waite hi: k * LN2_HI + (...)
    asm.fadd_d(0, 0, 12)           # + log(2*pi)
    asm.fmul_d(1, 9, 9)            # v^2
    asm.fmadd_d(0, 1, 11, 0)       # + v^2 * Finv
    asm.fmadd_d(8, 0, 13, 8)       # loglik += -0.5 * (...)
    asm.add_imm(26, 26, 1)

    # Save observation history if mode 0
    asm.cbz(25, "_kf_i_next")
    asm.mul(5, 20, 22)
    asm.add(5, 5, 24)
    asm.ldr(6, 19, CTX_V_OUT)
    asm.str_d_reg_lsl3(9, 6, 5)
    asm.ldr(6, 19, CTX_F_OUT)
    asm.str_d_reg_lsl3(10, 6, 5)
    asm.ldr(6, 19, CTX_FINV_HIST)
    asm.str_d_reg_lsl3(11, 6, 5)
    asm.ldr(0, 19, CTX_K_HIST)
    asm.mul(7, 5, 23)
    asm.add(0, 0, 7, 3)
    asm.ldr(1, 19, CTX_K_VEC)
    asm.mov(2, 23)
    asm.bl("_neon_copy_f64")
    asm.b("_kf_i_next")

    asm.label("_kf_obs_missing")
    asm.cbz(25, "_kf_i_next")
    asm.movi_2d_zero(9)

    asm.label("_kf_obs_zero_F")
    asm.cbz(25, "_kf_i_next")
    asm.mul(5, 20, 22)
    asm.add(5, 5, 24)
    asm.movi_2d_zero(0)
    asm.ldr(6, 19, CTX_V_OUT)
    asm.str_d_reg_lsl3(9, 6, 5)
    asm.ldr(6, 19, CTX_F_OUT)
    asm.str_d_reg_lsl3(0, 6, 5)
    asm.ldr(6, 19, CTX_FINV_HIST)
    asm.str_d_reg_lsl3(0, 6, 5)
    asm.ldr(0, 19, CTX_K_HIST)
    asm.mul(7, 5, 23)
    asm.add(0, 0, 7, 3)
    asm.mov(1, 23)
    asm.bl("_neon_zero_f64")

    asm.label("_kf_i_next")
    asm.add(28, 28, 23, 3)
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 22)
    asm.b_cond("lo", "_kf_i_loop")
    asm.label("_kf_i_done")

    asm.cbz(25, "_kf_no_save_filt")
    asm.ldr(0, 19, CTX_A_FILT_OUT)
    asm.mul(3, 20, 23)
    asm.add(0, 0, 3, 3)
    asm.ldr(1, 19, CTX_A_PTR)
    asm.mov(2, 23)
    asm.bl("_neon_copy_f64")
    asm.label("_kf_no_save_filt")

    asm.add_imm(5, 20, 1)
    asm.cmp(5, 21)
    asm.b_cond("hs", "_kf_t_next")

    # ==================== State Prediction: 2-row shared-a a_tmp = T_mat * a + c + ptr swap ====================
    asm.ldr(8, 19, CTX_TMAT_PTR)
    asm.ldr(9, 19, CTX_C_PTR)
    asm.ldr(10, 19, CTX_A_TMP)
    asm.ldr(11, 19, CTX_A_PTR)
    asm.lsl_imm(12, 23, 3)
    asm.mov(27, 23)

    asm.cmp_imm(27, 2)
    asm.b_cond("lo", "_kf_ap1")
    asm.label("_kf_ap2_loop")
    asm.mov(0, 8)
    asm.add(1, 8, 12)
    asm.mov(2, 11)
    asm.mov(3, 23)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(3)
    asm.cmp_imm(3, 4)
    asm.b_cond("lo", "_kf_ap2_c2")
    asm.movi_2d_zero(5)
    asm.movi_2d_zero(6)
    asm.label("_kf_ap2_c4")
    asm.ldp_q_post(1, 7, 2, 32)
    asm.ldp_q_post(2, 4, 0, 32)
    asm.ldp_q_post(16, 17, 1, 32)
    asm.fmla_2d(0, 2, 1)
    asm.fmla_2d(5, 4, 7)
    asm.fmla_2d(3, 16, 1)
    asm.fmla_2d(6, 17, 7)
    asm.sub_imm(3, 3, 4)
    asm.cmp_imm(3, 4)
    asm.b_cond("hs", "_kf_ap2_c4")
    asm.fadd_2d(0, 0, 5)
    asm.fadd_2d(3, 3, 6)
    asm.label("_kf_ap2_c2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_kf_ap2_c1")
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 1)
    asm.fmla_2d(3, 4, 1)
    asm.sub_imm(3, 3, 2)
    asm.label("_kf_ap2_c1")
    asm.faddp_2d_vec(0, 0, 3)
    asm.cbz(3, "_kf_ap2_st")
    asm.ldr_d(1, 2, 0)
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.ins_d_from_d0(2, 1, 4)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.label("_kf_ap2_st")
    asm.ldr_q_post(1, 9, 16)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 10, 16)
    asm.add(8, 8, 12, 1)
    asm.sub_imm(27, 27, 2)
    asm.cmp_imm(27, 2)
    asm.b_cond("hs", "_kf_ap2_loop")

    asm.label("_kf_ap1")
    asm.cbz(27, "_kf_ap_swap")
    _emit_inline_dot(asm, 8, 11, 23, 0, "ap")
    asm.ldr_d(1, 9, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, 10, 0)

    asm.label("_kf_ap_swap")
    # Zero-copy swap CTX_A_PTR <-> CTX_A_TMP
    asm.ldr(0, 19, CTX_A_PTR)
    asm.ldr(1, 19, CTX_A_TMP)
    asm.str(1, 19, CTX_A_PTR)
    asm.str(0, 19, CTX_A_TMP)

    # ==================== Covariance Step 1: 2-row x 4-col, 2x k-unrolled W = T * P ====================
    asm.ldr(8, 19, CTX_TMAT_PTR)   # x8 = &T[r, 0]
    asm.ldr(9, 19, CTX_W_MAT)      # x9 = &W[r, 0]
    asm.ldr(10, 19, CTX_P_PTR)     # x10 = P base
    asm.lsl_imm(12, 23, 3)         # x12 = m_bytes
    asm.mov(27, 23)                # rows remaining

    asm.cmp_imm(27, 2)
    asm.b_cond("lo", "_kf_w1_r")
    asm.label("_kf_w2_r")
    asm.add(15, 8, 12)             # x15 = &T[r+1, 0]
    asm.mov(6, 9)                  # x6 = &W[r, c]
    asm.add(7, 9, 12)              # x7 = &W[r+1, c]
    asm.mov(13, 10)                # x13 = &P[0, c]
    asm.mov(14, 23)                # x14 = cols remaining

    # 2x4 micro-tile (4 NEON Q accumulators, 2x k-unroll with 128-bit T loads + indexed fmla)
    asm.cmp_imm(14, 4)
    asm.b_cond("lo", "_kf_w2_c2")
    asm.label("_kf_w2_c4")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(3)
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.mov(0, 8)                  # &T[r, k]
    asm.mov(3, 15)                 # &T[r+1, k]
    asm.mov(1, 13)                 # &P[k, c]
    asm.mov(2, 23)                 # k countdown
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_kf_w2_c4k1")
    asm.label("_kf_w2_c4k2")
    asm.ldr_q_post(1, 0, 16)       # T[r, k..k+1]
    asm.ldr_q_post(5, 3, 16)       # T[r+1, k..k+1]
    asm.ldp_q(2, 4, 1, 0)          # P[k, c..c+3]
    asm.add(1, 1, 12)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.fmla_2d_elem(3, 4, 1, 0)
    asm.fmla_2d_elem(16, 2, 5, 0)
    asm.fmla_2d_elem(17, 4, 5, 0)
    asm.ldp_q(2, 4, 1, 0)          # P[k+1, c..c+3]
    asm.add(1, 1, 12)
    asm.fmla_2d_elem(0, 2, 1, 1)
    asm.fmla_2d_elem(3, 4, 1, 1)
    asm.fmla_2d_elem(16, 2, 5, 1)
    asm.fmla_2d_elem(17, 4, 5, 1)
    asm.sub_imm(2, 2, 2)
    asm.cmp_imm(2, 2)
    asm.b_cond("hs", "_kf_w2_c4k2")
    asm.label("_kf_w2_c4k1")
    asm.cbz(2, "_kf_w2_c4st")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(5, 3, 0)
    asm.ldp_q(2, 4, 1, 0)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.fmla_2d_elem(3, 4, 1, 0)
    asm.fmla_2d_elem(16, 2, 5, 0)
    asm.fmla_2d_elem(17, 4, 5, 0)
    asm.label("_kf_w2_c4st")
    asm.stp_q_post(0, 3, 6, 32)
    asm.stp_q_post(16, 17, 7, 32)
    asm.add_imm(13, 13, 32)
    asm.sub_imm(14, 14, 4)
    asm.cmp_imm(14, 4)
    asm.b_cond("hs", "_kf_w2_c4")

    # 2x2 micro-tile (2x k-unroll + indexed fmla)
    asm.label("_kf_w2_c2")
    asm.cmp_imm(14, 2)
    asm.b_cond("lo", "_kf_w2_c1")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(16)
    asm.mov(0, 8)
    asm.mov(3, 15)
    asm.mov(1, 13)
    asm.mov(2, 23)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_kf_w2_c2k1")
    asm.label("_kf_w2_c2k2")
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q_post(5, 3, 16)
    asm.ldr_q(2, 1, 0)
    asm.add(1, 1, 12)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.fmla_2d_elem(16, 2, 5, 0)
    asm.ldr_q(2, 1, 0)
    asm.add(1, 1, 12)
    asm.fmla_2d_elem(0, 2, 1, 1)
    asm.fmla_2d_elem(16, 2, 5, 1)
    asm.sub_imm(2, 2, 2)
    asm.cmp_imm(2, 2)
    asm.b_cond("hs", "_kf_w2_c2k2")
    asm.label("_kf_w2_c2k1")
    asm.cbz(2, "_kf_w2_c2st")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(5, 3, 0)
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.fmla_2d_elem(16, 2, 5, 0)
    asm.label("_kf_w2_c2st")
    asm.str_q_post(0, 6, 16)
    asm.str_q_post(16, 7, 16)
    asm.add_imm(13, 13, 16)
    asm.sub_imm(14, 14, 2)

    # 2x1 scalar tail
    asm.label("_kf_w2_c1")
    asm.cbz(14, "_kf_w2_next")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(16)
    asm.mov(0, 8)
    asm.mov(3, 15)
    asm.mov(1, 13)
    asm.mov(2, 23)
    asm.label("_kf_w2_c1k")
    asm.ldr_d_post(1, 0, 8)
    asm.ldr_d_post(5, 3, 8)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(0, 1, 2, 0)
    asm.fmadd_d(16, 5, 2, 16)
    asm.add(1, 1, 12)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_kf_w2_c1k")
    asm.str_d(0, 6, 0)
    asm.str_d(16, 7, 0)

    asm.label("_kf_w2_next")
    asm.add(8, 8, 12, 1)           # T_row += 2 * m_bytes
    asm.add(9, 9, 12, 1)           # W_row += 2 * m_bytes
    asm.sub_imm(27, 27, 2)
    asm.cmp_imm(27, 2)
    asm.b_cond("hs", "_kf_w2_r")

    # Single remaining row if m is odd
    asm.label("_kf_w1_r")
    asm.cbz(27, "_kf_w_done")
    asm.mov(13, 10)
    asm.mov(14, 23)
    asm.cmp_imm(14, 2)
    asm.b_cond("lo", "_kf_w1_c1")
    asm.label("_kf_w1_c2")
    asm.movi_2d_zero(0)
    asm.mov(0, 8)
    asm.mov(1, 13)
    asm.mov(2, 23)
    asm.label("_kf_w1_c2k")
    asm.ldr_d_post(1, 0, 8)
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d_elem(0, 2, 1, 0)
    asm.add(1, 1, 12)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_kf_w1_c2k")
    asm.str_q_post(0, 9, 16)
    asm.add_imm(13, 13, 16)
    asm.sub_imm(14, 14, 2)
    asm.cmp_imm(14, 2)
    asm.b_cond("hs", "_kf_w1_c2")
    asm.label("_kf_w1_c1")
    asm.cbz(14, "_kf_w_done")
    asm.movi_2d_zero(0)
    asm.mov(0, 8)
    asm.mov(1, 13)
    asm.mov(2, 23)
    asm.label("_kf_w1_c1k")
    asm.ldr_d_post(1, 0, 8)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(1, 1, 12)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_kf_w1_c1k")
    asm.str_d(0, 9, 0)
    asm.label("_kf_w_done")

    # ==================== Covariance Step 2: 4-acc Dual-j Shared-W Symmetric P_next = W * T^T + Q* ====================
    asm.ldr(8, 19, CTX_W_MAT)      # x8 = &W[r, 0]
    asm.ldr(9, 19, CTX_TMAT_PTR)   # x9 = &T[r, 0]
    asm.ldr(10, 19, CTX_QSTAR_PTR) # x10 = &Q*[r, 0]
    asm.ldr(15, 19, CTX_P_PTR)     # x15 = &P[r, 0]
    asm.lsl_imm(12, 23, 3)         # x12 = m_bytes
    asm.movz(27, 0)                # r = 0

    asm.label("_kf_pt_r")
    asm.mov(28, 27)                # j = r
    asm.mov(13, 9)                 # x13 = &T[j, 0]
    asm.add(5, 15, 27, 3)          # x5 = &P[j, r] (starts at &P[r, r], zero mul!)

    asm.add_imm(3, 28, 1)
    asm.cmp(3, 23)
    asm.b_cond("hs", "_kf_pt_j1")

    asm.label("_kf_pt_j2")
    asm.mov(0, 8)
    asm.mov(1, 13)
    asm.add(2, 13, 12)
    asm.mov(4, 23)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(3)

    asm.cmp_imm(4, 4)
    asm.b_cond("lo", "_kf_pt_j2k2")
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.label("_kf_pt_j2k4")
    asm.ldp_q_post(1, 5, 0, 32)
    asm.ldp_q_post(2, 6, 1, 32)
    asm.ldp_q_post(4, 7, 2, 32)
    asm.fmla_2d(0, 1, 2)
    asm.fmla_2d(3, 1, 4)
    asm.fmla_2d(16, 5, 6)
    asm.fmla_2d(17, 5, 7)
    asm.sub_imm(4, 4, 4)
    asm.cmp_imm(4, 4)
    asm.b_cond("hs", "_kf_pt_j2k4")
    asm.fadd_2d(0, 0, 16)
    asm.fadd_2d(3, 3, 17)

    asm.label("_kf_pt_j2k2")
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_kf_pt_j2k1")
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.fmla_2d(0, 1, 2)
    asm.fmla_2d(3, 1, 4)
    asm.sub_imm(4, 4, 2)

    asm.label("_kf_pt_j2k1")
    asm.faddp_2d_vec(0, 0, 3)      # V0 = [sum_j, sum_{j+1}]
    asm.cbz(4, "_kf_pt_j2st")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.ldr_d(4, 2, 0)
    asm.ins_d_from_d0(2, 1, 4)
    asm.fmla_2d_elem(0, 2, 1, 0)

    asm.label("_kf_pt_j2st")
    asm.lsl_imm(6, 28, 3)          # j * 8 bytes
    asm.ldr_q_reg(5, 10, 6)        # Q*[r, j..j+1] (128-bit load)
    asm.fadd_2d(0, 0, 5)
    asm.str_q_reg(0, 15, 6)        # P[r, j..j+1] (128-bit store!)
    asm.str_d(0, 5, 0)             # P[j, r]
    asm.add(6, 5, 12)              # &P[j+1, r]
    asm.st1_d_lane(0, 1, 6)        # P[j+1, r]

    asm.add(5, 5, 12, 1)           # x5 += 2 * m_bytes
    asm.add(13, 13, 12, 1)
    asm.add_imm(28, 28, 2)
    asm.add_imm(3, 28, 1)
    asm.cmp(3, 23)
    asm.b_cond("lo", "_kf_pt_j2")

    asm.label("_kf_pt_j1")
    asm.cmp(28, 23)
    asm.b_cond("hs", "_kf_pt_r_next")
    _emit_inline_dot(asm, 8, 13, 23, 0, "pt1")
    asm.ldr_d_reg_lsl3(5, 10, 28)
    asm.fadd_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 15, 28)
    asm.str_d(0, 5, 0)

    asm.label("_kf_pt_r_next")
    asm.add(8, 8, 12)
    asm.add(9, 9, 12)
    asm.add(10, 10, 12)
    asm.add(15, 15, 12)
    asm.add_imm(27, 27, 1)
    asm.cmp(27, 23)
    asm.b_cond("lo", "_kf_pt_r")
    asm.label("_kf_pt_done")

    asm.label("_kf_t_next")
    asm.ldr(6, 19, CTX_YT_PTR)
    asm.add(6, 6, 22, 3)           # yt += p * 8
    asm.str(6, 19, CTX_YT_PTR)
    asm.add_imm(20, 20, 1)
    asm.cmp(20, 21)
    asm.b_cond("lo", "_kf_t_loop")
    asm.b("_kf_t_done")

    asm.label("_kf_invalid_ll")
    asm.ldr_d_lit(8, "_c_neg_inf")

    asm.label("_kf_t_done")
    asm.str(26, 19, CTX_N_OBS)
    asm.fmov_d(0, 8)

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_kalman_smoother_subroutine(asm: Arm64Asm) -> None:
    """Durbin & Koopman (2012) Sec 6.4.2 exact univariate state smoother in raw ARM64 NEON."""
    asm.label("_kalman_smoother")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.ldr(21, 19, CTX_T)
    asm.ldr(22, 19, CTX_P)
    asm.ldr(23, 19, CTX_M)

    asm.ldr(0, 19, CTX_R_VEC)
    asm.mov(1, 23)
    asm.bl("_neon_zero_f64")

    asm.movz(25, 0)
    asm.label("_ks_t_loop")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_ks_t_done")

    asm.sub(20, 21, 25)
    asm.sub_imm(20, 20, 1)

    asm.cbz(25, "_ks_skip_trans")
    asm.ldr(0, 19, CTX_R_TMP)
    asm.mov(1, 23)
    asm.bl("_neon_zero_f64")

    asm.movz(27, 0)
    asm.label("_ks_tr_loop")
    asm.cmp(27, 23)
    asm.b_cond("hs", "_ks_tr_done")
    asm.ldr(6, 19, CTX_R_VEC)
    asm.ldr_d_reg_lsl3(0, 6, 27)
    asm.ldr(0, 19, CTX_R_TMP)
    asm.ldr(1, 19, CTX_TMAT_PTR)
    asm.mul(7, 27, 23)
    asm.add(1, 1, 7, 3)
    asm.mov(2, 23)
    asm.bl("_neon_axpy")
    asm.add_imm(27, 27, 1)
    asm.b("_ks_tr_loop")
    asm.label("_ks_tr_done")

    asm.ldr(0, 19, CTX_R_VEC)
    asm.ldr(1, 19, CTX_R_TMP)
    asm.mov(2, 23)
    asm.bl("_neon_copy_f64")
    asm.label("_ks_skip_trans")

    asm.movz(26, 0)
    asm.label("_ks_i_loop")
    asm.cmp(26, 22)
    asm.b_cond("hs", "_ks_i_done")
    asm.sub(24, 22, 26)
    asm.sub_imm(24, 24, 1)

    asm.mul(5, 20, 22)
    asm.add(5, 5, 24)
    asm.ldr(6, 19, CTX_FINV_HIST)
    asm.ldr_d_reg_lsl3(1, 6, 5)
    asm.fcmp_d_zero(1)
    asm.b_cond("eq", "_ks_i_next")

    asm.ldr(0, 19, CTX_K_HIST)
    asm.mul(7, 5, 23)
    asm.add(0, 0, 7, 3)
    asm.ldr(1, 19, CTX_R_VEC)
    asm.mov(2, 23)
    asm.bl("_neon_dot")

    asm.mul(5, 20, 22)
    asm.add(5, 5, 24)
    asm.ldr(6, 19, CTX_V_OUT)
    asm.ldr_d_reg_lsl3(2, 6, 5)
    asm.ldr(6, 19, CTX_FINV_HIST)
    asm.ldr_d_reg_lsl3(1, 6, 5)
    asm.fmul_d(2, 2, 1)
    asm.fsub_d(0, 2, 0)

    asm.ldr(0, 19, CTX_R_VEC)
    asm.ldr(1, 19, CTX_Z_PTR)
    asm.mul(7, 24, 23)
    asm.add(1, 1, 7, 3)
    asm.mov(2, 23)
    asm.bl("_neon_axpy")

    asm.label("_ks_i_next")
    asm.add_imm(26, 26, 1)
    asm.b("_ks_i_loop")
    asm.label("_ks_i_done")

    asm.ldr(8, 19, CTX_P_PRED_HIST)
    asm.ldr(4, 19, CTX_MM)
    asm.mul(6, 20, 4)
    asm.add(8, 8, 6, 3)
    asm.ldr(9, 19, CTX_A_PRED_HIST)
    asm.mul(7, 20, 23)
    asm.add(9, 9, 7, 3)
    asm.ldr(10, 19, CTX_A_SM_OUT)
    asm.add(10, 10, 7, 3)
    asm.ldr(11, 19, CTX_R_VEC)
    asm.lsl_imm(12, 23, 3)
    asm.mov(27, 23)

    asm.label("_ks_sm_loop")
    _emit_inline_dot(asm, 8, 11, 23, 0, "ksm")
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(0, 0, 1)
    asm.str_d_post(0, 10, 8)
    asm.add(8, 8, 12)
    asm.subs_imm(27, 27, 1)
    asm.b_cond("ne", "_ks_sm_loop")

    asm.add_imm(25, 25, 1)
    asm.b("_ks_t_loop")

    asm.label("_ks_t_done")
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_ticks_to_ns_subroutine(asm: Arm64Asm) -> None:
    """Convert tick delta X0 to exact nanoseconds using X1 = cntfrq (overflow-safe)."""
    asm.label("_ticks_to_ns")
    asm.mov_imm64(2, 1_000_000_000)
    asm.cmp(1, 2)
    asm.b_cond("eq", "_t2ns_done")
    asm.udiv(3, 0, 1)
    asm.msub(4, 3, 1, 0)
    asm.mul(5, 3, 2)
    asm.mul(6, 4, 2)
    asm.udiv(6, 6, 1)
    asm.add(0, 5, 6)
    asm.label("_t2ns_done")
    asm.ret()


def build_kalman_binary(out_path: pathlib.Path | None = None) -> dict:
    asm = Arm64Asm()
    target = out_path or (ROOT / "dist" / "kalman_arm64")

    asm.label("_start")
    asm.stp_pre(FP, LR, SP, -16)

    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_args_ok")
    emit_write_literal(asm, "_s_usage", b"Usage: kalman_arm64 <input.bin> <output.bin>\n")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.ldr(20, 1, 8)
    asm.ldr(21, 1, 16)

    asm.mov(0, 20)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(22, 0)
    asm.mov(23, 1)

    asm.ldr(2, 22, 0)
    asm.mov_imm64(3, KALMAN_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 2)
    asm.label("_magic_ok")

    asm.ldr(24, 22, 8)
    asm.ldr(25, 22, 16)
    asm.ldr(26, 22, 24)
    asm.ldr(27, 22, 32)
    asm.ldr(28, 22, 40)

    # Validate dimensions, mode, and overflow-safe bounds:
    #   1 <= T <= 16_777_216 (2^24), 1 <= p <= 4096, 1 <= m <= 4096,
    #   mode in {0, 1}, 1 <= n_evals <= 16_777_216, and mode == 0 => n_evals == 1.
    # Every downstream 64-bit size calculation stays strictly < 2^54 (zero overflow).
    asm.cbz(24, "_bad_hdr")
    asm.cbz(25, "_bad_hdr")
    asm.cbz(26, "_bad_hdr")
    asm.cbz(28, "_bad_hdr")
    asm.cmp_imm(27, 1)
    asm.b_cond("hi", "_bad_hdr")
    asm.mov_imm64(3, 16_777_216)
    asm.cmp(24, 3)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp(28, 3)
    asm.b_cond("hi", "_bad_hdr")
    asm.mov_imm64(3, 4096)
    asm.cmp(25, 3)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp(26, 3)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbnz(27, "_hdr_dims_ok")
    asm.cmp_imm(28, 1)
    asm.b_cond("eq", "_hdr_dims_ok")
    asm.label("_bad_hdr")
    emit_exit(asm, 2)

    asm.label("_hdr_dims_ok")
    asm.mul(4, 26, 26)
    asm.mul(5, 25, 26)
    asm.add(5, 5, 25, 1)
    asm.add(5, 5, 26, 1)
    asm.add(5, 5, 4)
    asm.add(5, 5, 4, 1)
    asm.lsl_imm(5, 5, 3)

    asm.mul(6, 24, 25)
    asm.lsl_imm(6, 6, 3)
    asm.mul(7, 28, 5)
    asm.add(8, 6, 7)
    asm.add_imm(8, 8, 64)
    asm.cmp(23, 8)
    asm.b_cond("hs", "_size_valid")
    emit_exit(asm, 2)
    asm.label("_size_valid")

    asm.mov_imm64(9, CTX_SIZE)
    asm.lsl_imm(10, 26, 3)
    _align16_reg(asm, 10)
    asm.lsl_imm(11, 4, 3)
    _align16_reg(asm, 11)

    asm.add(9, 9, 10, 2)
    asm.add(9, 9, 11, 1)

    asm.cbnz(27, "_arena_mode1")
    asm.mul(12, 24, 26)
    asm.mul(13, 24, 25)
    asm.add(14, 12, 13)
    asm.lsl_imm(14, 14, 4)
    asm.add_imm(14, 14, 48)
    asm.mov(15, 14)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.lsl_imm(15, 12, 3)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.mul(15, 24, 4)
    asm.lsl_imm(15, 15, 3)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.lsl_imm(15, 13, 3)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.mul(15, 13, 26)
    asm.lsl_imm(15, 15, 3)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.add(9, 9, 10, 1)
    asm.b("_arena_alloc")

    asm.label("_arena_mode1")
    asm.lsl_imm(14, 28, 3)
    asm.add_imm(14, 14, 32)
    asm.mov(15, 14)
    _align16_reg(asm, 15)
    asm.add(9, 9, 15)

    asm.label("_arena_alloc")
    asm.stp_pre(5, 14, SP, -16)
    asm.stp_pre(10, 11, SP, -16)
    emit_mmap_anon(asm, 9, 19)
    asm.ldp_post(10, 11, SP, 16)
    asm.ldp_post(5, 14, SP, 16)

    asm.mul(4, 26, 26)
    asm.str(24, 19, CTX_T)
    asm.str(25, 19, CTX_P)
    asm.str(26, 19, CTX_M)
    asm.str(4, 19, CTX_MM)
    asm.str(27, 19, CTX_MODE)
    asm.str(28, 19, CTX_NEVALS)
    asm.str(5, 19, CTX_PARAM_BYTES)
    asm.str(21, 19, CTX_OUT_PATH)
    asm.str(14, 19, CTX_OUT_BYTES)

    asm.add_imm(6, 22, 64)
    asm.str(6, 19, CTX_Y_PTR)
    asm.mul(7, 24, 25)
    asm.add(7, 6, 7, 3)
    asm.str(7, 19, CTX_PARAMS_BASE)

    asm.mrs_cntfrq_el0(6)
    asm.str(6, 19, CTX_CNTFRQ)

    asm.add_imm(8, 19, CTX_SIZE)
    asm.str(8, 19, CTX_A_PTR)
    asm.add(8, 8, 10)
    asm.str(8, 19, CTX_G_PTR)
    asm.add(8, 8, 10)
    asm.str(8, 19, CTX_K_VEC)
    asm.add(8, 8, 10)
    asm.str(8, 19, CTX_A_TMP)
    asm.add(8, 8, 10)
    asm.str(8, 19, CTX_P_PTR)
    asm.add(8, 8, 11)
    asm.str(8, 19, CTX_W_MAT)
    asm.add(8, 8, 11)

    asm.str(8, 19, CTX_OUT_BUF)
    asm.mov(15, 14)
    _align16_reg(asm, 15)
    asm.add(8, 8, 15)

    asm.cbnz(27, "_run_mode1")

    asm.mul(12, 24, 26)
    asm.mul(13, 24, 25)

    asm.ldr(6, 19, CTX_OUT_BUF)
    asm.add_imm(6, 6, 48)
    asm.str(6, 19, CTX_A_FILT_OUT)
    asm.add(6, 6, 12, 3)
    asm.str(6, 19, CTX_A_SM_OUT)
    asm.add(6, 6, 12, 3)
    asm.str(6, 19, CTX_V_OUT)
    asm.add(6, 6, 13, 3)
    asm.str(6, 19, CTX_F_OUT)

    asm.str(8, 19, CTX_A_PRED_HIST)
    asm.lsl_imm(15, 12, 3)
    _align16_reg(asm, 15)
    asm.add(8, 8, 15)

    asm.str(8, 19, CTX_P_PRED_HIST)
    asm.mul(15, 24, 4)
    asm.lsl_imm(15, 15, 3)
    _align16_reg(asm, 15)
    asm.add(8, 8, 15)

    asm.str(8, 19, CTX_FINV_HIST)
    asm.lsl_imm(15, 13, 3)
    _align16_reg(asm, 15)
    asm.add(8, 8, 15)

    asm.str(8, 19, CTX_K_HIST)
    asm.mul(15, 13, 26)
    asm.lsl_imm(15, 15, 3)
    _align16_reg(asm, 15)
    asm.add(8, 8, 15)

    asm.str(8, 19, CTX_R_VEC)
    asm.add(8, 8, 10)
    asm.str(8, 19, CTX_R_TMP)

    asm.ldr(0, 19, CTX_PARAMS_BASE)
    asm.bl("_bind_params")

    asm.mrs_cntvct_el0(20)
    asm.movz(0, 1)
    asm.bl("_kalman_filter")
    asm.fmov_d(8, 0)
    # Skip smoother if filter rejected invalid parameters (loglik is NaN or +/-Inf)
    asm.fmov_x_d(0, 8)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("eq", "_m0_skip_smoother")
    asm.bl("_kalman_smoother")
    asm.label("_m0_skip_smoother")
    asm.mrs_cntvct_el0(21)

    asm.sub(0, 21, 20)
    asm.ldr(1, 19, CTX_CNTFRQ)
    asm.bl("_ticks_to_ns")
    asm.str(0, 19, CTX_COMPUTE_NS)

    asm.ldr(6, 19, CTX_OUT_BUF)
    asm.str_d(8, 6, 0)
    asm.ldr(7, 19, CTX_N_OBS)
    asm.str(7, 6, 8)
    asm.ldr(7, 19, CTX_T)
    asm.str(7, 6, 16)
    asm.ldr(7, 19, CTX_P)
    asm.str(7, 6, 24)
    asm.ldr(7, 19, CTX_M)
    asm.str(7, 6, 32)
    asm.ldr(7, 19, CTX_COMPUTE_NS)
    asm.str(7, 6, 40)

    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.ldr(1, 19, CTX_OUT_BUF)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    emit_write_literal(asm, "_s_ll", b"loglik=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64")
    emit_print_newline(asm, "_nl1")

    emit_write_literal(asm, "_s_nobs", b"n_obs=")
    asm.ldr(0, 19, CTX_N_OBS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl2")

    emit_write_literal(asm, "_s_ns", b"compute_ns=")
    asm.ldr(0, 19, CTX_COMPUTE_NS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl3")

    emit_exit(asm, 0)

    asm.label("_run_mode1")
    asm.mrs_cntvct_el0(20)

    asm.movz(21, 0)
    asm.ldr(22, 19, CTX_NEVALS)
    asm.ldr(23, 19, CTX_PARAM_BYTES)
    asm.ldr(24, 19, CTX_PARAMS_BASE)
    asm.ldr(25, 19, CTX_OUT_BUF)
    asm.add_imm(25, 25, 32)

    asm.label("_m1_loop")
    asm.cmp(21, 22)
    asm.b_cond("hs", "_m1_done")

    asm.mul(0, 21, 23)
    asm.add(0, 24, 0)
    asm.bl("_bind_params")

    asm.movz(0, 0)
    asm.bl("_kalman_filter")
    asm.str_d_reg_lsl3(0, 25, 21)

    asm.add_imm(21, 21, 1)
    asm.b("_m1_loop")

    asm.label("_m1_done")
    asm.mrs_cntvct_el0(26)
    asm.sub(0, 26, 20)
    asm.ldr(1, 19, CTX_CNTFRQ)
    asm.bl("_ticks_to_ns")
    asm.str(0, 19, CTX_COMPUTE_NS)

    asm.ldr(6, 19, CTX_OUT_BUF)
    asm.ldr(7, 19, CTX_NEVALS)
    asm.str(7, 6, 0)
    asm.ldr(7, 19, CTX_T)
    asm.str(7, 6, 8)
    asm.ldr(7, 19, CTX_P)
    asm.str(7, 6, 16)
    asm.ldr(7, 19, CTX_COMPUTE_NS)
    asm.str(7, 6, 24)

    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.ldr(1, 19, CTX_OUT_BUF)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    emit_write_literal(asm, "_s_ev", b"evals=")
    asm.ldr(0, 19, CTX_NEVALS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl4")

    emit_write_literal(asm, "_s_ll0", b"loglik0=")
    asm.ldr_d(0, 25, 0)
    asm.bl("_print_f64")
    emit_print_newline(asm, "_nl5")

    emit_write_literal(asm, "_s_ns1", b"compute_ns=")
    asm.ldr(0, 19, CTX_COMPUTE_NS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl6")

    emit_exit(asm, 0)

    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_neon_kernels(asm)
    emit_bind_params_subroutine(asm)
    emit_kalman_filter_subroutine(asm)
    emit_kalman_smoother_subroutine(asm)
    emit_ticks_to_ns_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, target, identifier="kalman_arm64")


if __name__ == "__main__":
    info = build_kalman_binary()
    print(
        f"Built {info['binary']} | total={info['total_bytes']} B | "
        f"code={info['code_bytes']} B ({info['instruction_count']} insns) | "
        f"rodata={info['rodata_bytes']} B | sha256={info['sha256'][:16]}..."
    )
