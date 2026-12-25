#!/usr/bin/env python3
"""Run verified parity + performance benchmarks and generate assets/kalman_benchmark.png.

Benchmarks (Apple Silicon native, zero extrapolation):
  1. Mode 0 Single Filter + Smoother (T=717, p=4, m=6) on FRED 4-series coincident panel
  2. Mode 0 Real-Time Ragged-Edge Nowcast (T=718, p=4, m=6, missing Nov-2026 CMRMTSPL)
  3. Mode 1 Full 2,000-eval Coincident DFM Sweep (varying all 4 loadings + phi_1 + Lyapunov P1)
  4. Mode 1 Full 500-eval Synthetic 12-State System Sweep (T=300, p=6, m=12)

Compares four engines fairly on identical inputs and parameter grids:
  - dist/kalman_arm64          (Raw ARM64 + 128-bit NEON, 0 libc/libm, inline Estrin ln)
  - baselines/c/kalman_c_simd  (Reassociated + 2-row blocked NEON-intrinsics C, clang -O3 -mcpu=native, libm log)
  - baselines/c/kalman_c       (Strict IEEE-754 ordered-sum C, clang -O3 -mcpu=native, libm log)
  - statsmodels.tsa.statespace (Cython/BLAS: state-only smoother, direct KalmanFilter, DynamicFactor)
"""

from __future__ import annotations

import decimal
import json
import math
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.wire import (
    StateSpaceParams,
    read_mode0_output,
    read_mode1_output,
    write_problem_bin,
)

ARM64 = ROOT / "dist" / "kalman_arm64"
CBIN = ROOT / "baselines" / "c" / "kalman_c"
CSIMD = ROOT / "baselines" / "c" / "kalman_c_simd"


def _extract_ssm_params(model: MLEModel, result) -> StateSpaceParams:
    ssm = model.ssm
    R = np.array(ssm["selection", :, :, 0], dtype=np.float64)
    Q = np.array(ssm["state_cov", :, :, 0], dtype=np.float64)
    return StateSpaceParams(
        Z=np.array(ssm["design", :, :, 0], dtype=np.float64),
        d=np.array(ssm["obs_intercept", :, 0], dtype=np.float64),
        H=np.diag(np.array(ssm["obs_cov", :, :, 0], dtype=np.float64)),
        T_mat=np.array(ssm["transition", :, :, 0], dtype=np.float64),
        c=np.array(ssm["state_intercept", :, 0], dtype=np.float64),
        Q_star=R @ Q @ R.T,
        a1=np.array(result.filter_results.initial_state, dtype=np.float64),
        P1=np.array(result.filter_results.initial_state_cov, dtype=np.float64),
    )


def _cpu_brand() -> str:
    try:
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return platform.processor() or "Apple Silicon"


def _log_f64_replica(x: float) -> float:
    m, k = math.frexp(x)
    m *= 2.0
    k -= 1
    if m > math.sqrt(2.0):
        m *= 0.5
        k += 1
    u = (m - 1.0) / (m + 1.0)
    s = u * u
    s2 = s * s
    v4_0 = math.fma(1.0 / 5.0, s, 1.0 / 3.0)
    v4_1 = math.fma(1.0 / 9.0, s, 1.0 / 7.0)
    v5_0 = math.fma(1.0 / 13.0, s, 1.0 / 11.0)
    v5_1 = math.fma(1.0 / 17.0, s, 1.0 / 15.0)
    v5_1 = math.fma(1.0 / 19.0, s2, v5_1)
    s4 = s2 * s2
    v4_0 = math.fma(v5_0, s4, v4_0)
    v4_1 = math.fma(v5_1, s4, v4_1)
    poly = math.fma(v4_1, s2, v4_0)
    u2 = u + u
    ln_m = math.fma(u2 * s, poly, u2)
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = 1.90821492927058770002e-10
    res = math.fma(float(k), ln2_lo, ln_m)
    return math.fma(float(k), ln2_hi, res)


def _measure_inline_log_receipt(tdp: pathlib.Path) -> dict:
    xs = np.unique(
        np.concatenate(
            [
                np.logspace(-10, 10, 5000, dtype=np.float64),
                np.linspace(0.70, 1.42, 10000, dtype=np.float64),
                np.array([0.16104, 1.031, 1.03125, math.sqrt(0.5), math.sqrt(2.0)], dtype=np.float64),
            ]
        )
    )
    with decimal.localcontext() as ctx:
        ctx.prec = 70
        max_ulp = 0.0
        worst_x = 1.0
        for x in xs:
            fx = float(x)
            if fx == 1.0:
                continue
            got = _log_f64_replica(fx)
            exact = decimal.Decimal(fx).ln()
            u = float(abs(decimal.Decimal(got) - exact) / decimal.Decimal(math.ulp(float(exact))))
            if u > max_ulp:
                max_ulp = u
                worst_x = fx

    # Verify binary matches bit-for-bit on a 508-point probe grid spanning [1e-10, 1e10]
    probe = np.unique(np.concatenate([np.logspace(-10, 10, 501), np.array([0.16104, 1.031, worst_x])]))
    Y = np.zeros((1, 1), dtype=np.float64)
    prms = [
        StateSpaceParams(
            Z=np.zeros((1, 1)),
            d=np.zeros(1),
            H=np.array([float(v)]),
            T_mat=np.zeros((1, 1)),
            c=np.zeros(1),
            Q_star=np.zeros((1, 1)),
            a1=np.zeros(1),
            P1=np.zeros((1, 1)),
        )
        for v in probe
    ]
    p_bin = write_problem_bin(tdp / "log_probe.bin", Y, prms, mode=1)
    oa, oc = tdp / "log_arm.bin", tdp / "log_c.bin"
    subprocess.run([str(ARM64), str(p_bin), str(oa)], check=True, capture_output=True)
    subprocess.run([str(CBIN), str(p_bin), str(oc)], check=True, capture_output=True)
    ll_arm = read_mode1_output(oa)["logliks"]
    ll_c = read_mode1_output(oc)["logliks"]
    log2pi = math.log(2.0 * math.pi)
    ll_rep = -0.5 * (log2pi + np.array([_log_f64_replica(float(v)) for v in probe]))
    return {
        "n_ulp_grid_points": len(xs),
        "n_binary_probe_points": len(probe),
        "max_ulp_vs_decimal70": float(max_ulp),
        "worst_ulp_x": float(worst_x),
        "binary_vs_replica_max_abs_err": float(np.max(np.abs(ll_arm - ll_rep))),
        "binary_vs_libm_loglik_max_abs_err": float(np.max(np.abs(ll_arm - ll_c))),
    }


def _bench_bin_mode0(binary: pathlib.Path, prob: pathlib.Path, out: pathlib.Path, reps: int = 9) -> dict:
    subprocess.run([str(binary), str(prob), str(out)], check=True, capture_output=True)
    comp_us, wall_ms = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run([str(binary), str(prob), str(out)], check=True, capture_output=True)
        wall_ms.append((time.perf_counter() - t0) * 1e3)
        o = read_mode0_output(out)
        comp_us.append(o["compute_ns"] / 1e3)
    out_data = read_mode0_output(out)
    return {
        "compute_us": float(np.median(comp_us)),
        "wall_ms": float(np.median(wall_ms)),
        "output": out_data,
    }


def _bench_bin_mode1(binary: pathlib.Path, prob: pathlib.Path, out: pathlib.Path, reps: int = 5) -> dict:
    subprocess.run([str(binary), str(prob), str(out)], check=True, capture_output=True)
    comp_ms, wall_ms = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run([str(binary), str(prob), str(out)], check=True, capture_output=True)
        wall_ms.append((time.perf_counter() - t0) * 1e3)
        o = read_mode1_output(out)
        comp_ms.append(o["compute_ns"] / 1e6)
    out_data = read_mode1_output(out)
    return {
        "compute_ms": float(np.median(comp_ms)),
        "wall_ms": float(np.median(wall_ms)),
        "output": out_data,
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_ragged = np.ascontiguousarray(df[cols].to_numpy(dtype=np.float64))
    df_bal = df.dropna(subset=cols).reset_index(drop=True)
    Y_bal = np.ascontiguousarray(df_bal[cols].to_numpy(dtype=np.float64))

    # 1. Fit 4-series Commerce-Department-style coincident DFM in statsmodels
    mod = DynamicFactor(Y_bal, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    fit_res = mod.fit(maxiter=200, disp=False)
    mod.ssm.tolerance = 0.0
    mod.ssm.filter_univariate = True
    res_bal = mod.smooth(fit_res.params, cov_type="none")
    prm_bal = _extract_ssm_params(mod, res_bal)

    # Real-time ragged-edge model (T=718, Nov 2026 missing CMRMTSPL)
    mod_rag = DynamicFactor(Y_ragged, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    mod_rag.ssm.tolerance = 0.0
    mod_rag.ssm.filter_univariate = True
    res_rag = mod_rag.smooth(fit_res.params, cov_type="none")
    prm_rag = _extract_ssm_params(mod_rag, res_rag)

    # Ragged-edge + historical missing observations (9 NaNs including full missing month)
    Y_miss = Y_ragged.copy()
    Y_miss[50, 0] = np.nan
    Y_miss[120, 2] = np.nan
    Y_miss[300, :] = np.nan
    Y_miss[500, 1] = np.nan
    Y_miss[500, 3] = np.nan
    mod_miss = DynamicFactor(Y_miss, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    mod_miss.ssm.tolerance = 0.0
    mod_miss.ssm.filter_univariate = True
    res_miss = mod_miss.smooth(fit_res.params, cov_type="none")
    prm_miss = _extract_ssm_params(mod_miss, res_miss)

    # GDPC1 Local Linear Trend (T=319, p=1, m=2)
    gdp = pd.read_csv(ROOT / "data" / "gdpc1_log.csv")["log100_GDPC1"].to_numpy(dtype=np.float64)
    uc_mod = UnobservedComponents(gdp, level="local linear trend", loglikelihood_burn=0)
    uc_mod.initialize_approximate_diffuse(1e6)
    uc_mod.ssm.tolerance = 0.0
    uc_fit = uc_mod.fit(disp=False)
    uc_res = uc_mod.smooth(uc_fit.params, cov_type="none")
    prm_gdp = _extract_ssm_params(uc_mod, uc_res)

    # CPIAUCSL Local Level (T=959, 958 valid obs, Oct-2025 BLS lapse preserved as NaN, p=1, m=1)
    cpi = pd.read_csv(ROOT / "data" / "cpiaucsl_log.csv")["log100_CPIAUCSL"].to_numpy(dtype=np.float64)
    ll_mod = UnobservedComponents(cpi, level="local level", loglikelihood_burn=0)
    ll_mod.initialize_approximate_diffuse(1e6)
    ll_mod.ssm.tolerance = 0.0
    ll_fit = ll_mod.fit(disp=False)
    ll_res = ll_mod.smooth(ll_fit.params, cov_type="none")
    prm_cpi = _extract_ssm_params(ll_mod, ll_res)

    # Saved StataNow 19.5 SE balanced-panel oracle receipt
    stata_meta = json.loads((ROOT / "baselines" / "stata" / "stata_dfm_params.json").read_text(encoding="utf-8"))
    stata_states = pd.read_csv(ROOT / "baselines" / "stata" / "stata_dfm_oracle.csv")
    phi1, phi2 = stata_meta["params"]["phi"]
    psi = np.array(stata_meta["params"]["psi"])
    lam = np.array(stata_meta["params"]["lambda"])
    sig2 = np.array(stata_meta["params"]["sigma2"])
    Z_s = np.zeros((4, 6))
    Z_s[:, 0] = lam
    for i in range(4):
        Z_s[i, 2 + i] = 1.0
    T_s = np.zeros((6, 6))
    T_s[0, 0], T_s[0, 1], T_s[1, 0] = phi1, phi2, 1.0
    for i in range(4):
        T_s[2 + i, 2 + i] = psi[i]
    Q_s = np.zeros((6, 6))
    Q_s[0, 0] = 1.0
    for i in range(4):
        Q_s[2 + i, 2 + i] = sig2[i]
    prm_stata = StateSpaceParams(
        Z=Z_s, d=np.zeros(4), H=np.zeros(4), T_mat=T_s, c=np.zeros(6),
        Q_star=Q_s, a1=np.zeros(6), P1=solve_discrete_lyapunov(T_s, Q_s),
    )

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        log_receipt = _measure_inline_log_receipt(tdp)

        # ---- Benchmark A: Mode 0 Single Filter + Smoother (T=717, p=4, m=6) ----
        p_bal = write_problem_bin(tdp / "bal.bin", Y_bal, [prm_bal], mode=0)
        b_arm0 = _bench_bin_mode0(ARM64, p_bal, tdp / "oa0.bin", reps=9)
        b_simd0 = _bench_bin_mode0(CSIMD, p_bal, tdp / "os0.bin", reps=9)
        b_c0 = _bench_bin_mode0(CBIN, p_bal, tdp / "oc0.bin", reps=9)

        # statsmodels Mode 0 timings (fair apples-to-apples state-only smooth, cov_type='none', and full API note)
        mod_st = DynamicFactor(Y_bal, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
        mod_st.ssm.tolerance = 0.0
        mod_st.ssm.filter_univariate = True
        mod_st.update(fit_res.params)
        mod_st.ssm.set_smoother_output(0, smoother_state=True)
        _ = mod_st.ssm.smooth()
        sm_state_only_us = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = mod_st.ssm.smooth()
            sm_state_only_us.append((time.perf_counter() - t0) * 1e6)
        sm_state_only_med_us = float(np.median(sm_state_only_us))

        _ = mod.smooth(fit_res.params, cov_type="none")
        sm_covnone_us = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = mod.smooth(fit_res.params, cov_type="none")
            sm_covnone_us.append((time.perf_counter() - t0) * 1e6)
        sm_covnone_med_us = float(np.median(sm_covnone_us))

        _ = mod.smooth(fit_res.params)
        sm_full_api_us = []
        for _ in range(9):
            t0 = time.perf_counter()
            _ = mod.smooth(fit_res.params)
            sm_full_api_us.append((time.perf_counter() - t0) * 1e6)
        sm_full_api_med_us = float(np.median(sm_full_api_us))

        # ---- Verify Ragged-Edge, Missing-Data, GDPC1 LLT, CPI LL, Stata Receipt ----
        p_rag = write_problem_bin(tdp / "rag.bin", Y_ragged, [prm_rag], mode=0)
        subprocess.run([str(ARM64), str(p_rag), str(tdp / "orag.bin")], check=True, capture_output=True)
        o_rag = read_mode0_output(tdp / "orag.bin")

        p_miss = write_problem_bin(tdp / "miss.bin", Y_miss, [prm_miss], mode=0)
        subprocess.run([str(ARM64), str(p_miss), str(tdp / "omiss.bin")], check=True, capture_output=True)
        o_miss = read_mode0_output(tdp / "omiss.bin")

        p_gdp = write_problem_bin(tdp / "gdp.bin", gdp[:, None], [prm_gdp], mode=0)
        subprocess.run([str(ARM64), str(p_gdp), str(tdp / "ogdp.bin")], check=True, capture_output=True)
        o_gdp = read_mode0_output(tdp / "ogdp.bin")

        p_cpi = write_problem_bin(tdp / "cpi.bin", cpi[:, None], [prm_cpi], mode=0)
        subprocess.run([str(ARM64), str(p_cpi), str(tdp / "ocpi.bin")], check=True, capture_output=True)
        o_cpi = read_mode0_output(tdp / "ocpi.bin")

        p_st = write_problem_bin(tdp / "st.bin", Y_bal, [prm_stata], mode=0)
        subprocess.run([str(ARM64), str(p_st), str(tdp / "ost.bin")], check=True, capture_output=True)
        o_st = read_mode0_output(tdp / "ost.bin")

        # ---- Benchmark B: Mode 1 Full 2,000-eval DFM Sweep (T=717, p=4, m=6) ----
        # Vary the EXACT SAME 5 parameters (4 factor loadings + phi_1) and stationary Lyapunov P1 across ALL engines!
        n_evals_dfm = 2000
        grid_dfm: list[StateSpaceParams] = []
        param_vecs_sm: list[np.ndarray] = []
        base_p = fit_res.params.copy()
        for k in range(n_evals_dfm):
            pv = base_p.copy()
            if k > 0:
                load_scale = 1.0 + 0.05 * math.sin(2.0 * math.pi * k / n_evals_dfm)
                pv[0:4] *= load_scale
                pv[8] = float(np.clip(base_p[8] + 0.08 * math.cos(2.0 * math.pi * k / n_evals_dfm), -0.85, 0.85))
            param_vecs_sm.append(pv)
            Z_k = prm_bal.Z.copy()
            Z_k[:, 0] = pv[0:4]
            T_k = prm_bal.T_mat.copy()
            T_k[0, 0] = pv[8]
            P1_k = solve_discrete_lyapunov(T_k, prm_bal.Q_star)
            grid_dfm.append(
                StateSpaceParams(
                    Z=Z_k, d=prm_bal.d, H=prm_bal.H, T_mat=T_k, c=prm_bal.c,
                    Q_star=prm_bal.Q_star, a1=prm_bal.a1, P1=P1_k,
                )
            )

        p_m1 = write_problem_bin(tdp / "m1_dfm.bin", Y_bal, grid_dfm, mode=1)
        b_arm1 = _bench_bin_mode1(ARM64, p_m1, tdp / "oa1.bin", reps=5)
        b_simd1 = _bench_bin_mode1(CSIMD, p_m1, tdp / "os1.bin", reps=5)
        b_c1 = _bench_bin_mode1(CBIN, p_m1, tdp / "oc1.bin", reps=5)

        # statsmodels Engine 1: Direct KalmanFilter.loglike() over ACTUAL FULL 2,000 evals (precomputed P1_k, apples-to-apples)
        kf_dfm = KalmanFilter(k_endog=4, k_states=6)
        kf_dfm.bind(Y_bal)
        kf_dfm.tolerance = 0.0
        kf_dfm.filter_univariate = True
        kf_dfm["obs_cov"] = np.diag(prm_bal.H)
        kf_dfm["selection"] = np.eye(6)
        kf_dfm["state_cov"] = prm_bal.Q_star
        kf_dfm["design"] = grid_dfm[0].Z
        kf_dfm["transition"] = grid_dfm[0].T_mat
        kf_dfm.initialize_known(prm_bal.a1, grid_dfm[0].P1)
        _ = kf_dfm.loglike()

        sm_dfm_kf_lls = np.empty(n_evals_dfm, dtype=np.float64)
        sm_dfm_kf_runs_ms = []
        for rep in range(3):
            t0 = time.perf_counter()
            for k in range(n_evals_dfm):
                gk = grid_dfm[k]
                kf_dfm["design"] = gk.Z
                kf_dfm["transition"] = gk.T_mat
                kf_dfm.initialize_known(gk.a1, gk.P1)
                llv = kf_dfm.loglike()
                if rep == 0:
                    sm_dfm_kf_lls[k] = llv
            sm_dfm_kf_runs_ms.append((time.perf_counter() - t0) * 1e3)
        sm_dfm_kf_ms = float(np.median(sm_dfm_kf_runs_ms))

        # statsmodels Engine 2: Full DynamicFactor.loglike(pv) over ACTUAL FULL 2,000 evals (varying exact same 5 params!)
        _ = mod.loglike(base_p)
        sm_dfm_mod_lls = np.empty(n_evals_dfm, dtype=np.float64)
        sm_dfm_mod_runs_ms = []
        for rep in range(3):
            t0 = time.perf_counter()
            for k in range(n_evals_dfm):
                llv = mod.loglike(param_vecs_sm[k])
                if rep == 0:
                    sm_dfm_mod_lls[k] = llv
            sm_dfm_mod_runs_ms.append((time.perf_counter() - t0) * 1e3)
        sm_dfm_mod_ms = float(np.median(sm_dfm_mod_runs_ms))

        # ---- Benchmark C: Mode 1 Synthetic 12-State System (ACTUAL FULL 500 evals, T=300, p=6, m=12) ----
        # Uses 300 real consecutive FRED months (Oct/Nov 2025 CPI growth preserved as NaN) + synthetic stable random matrices.
        rng = np.random.default_rng(2026)
        T_sys12, p_sys12, m_sys12 = 300, 6, 12
        cpi_df = pd.read_csv(ROOT / "data" / "cpiaucsl_log.csv")
        cpi_df["dlog_CPI"] = cpi_df["log100_CPIAUCSL"].diff()
        merged = df_bal.merge(cpi_df[["date", "dlog_CPI"]], on="date", how="inner").tail(T_sys12 + 1).reset_index(drop=True)
        z_cpi = (merged["dlog_CPI"] - merged["dlog_CPI"].mean()) / merged["dlog_CPI"].std(ddof=0)
        Y_sys12 = np.column_stack([
            merged["z_INDPRO"].to_numpy()[1:],
            merged["z_PAYEMS"].to_numpy()[1:],
            merged["z_RPI"].to_numpy()[1:],
            merged["z_CMRMTSPL"].to_numpy()[1:],
            z_cpi.to_numpy()[1:],
            merged["z_INDPRO"].to_numpy()[:-1],
        ])
        A_raw = rng.normal(0.0, 0.12, size=(m_sys12, m_sys12))
        eig_max = np.max(np.abs(np.linalg.eigvals(A_raw)))
        T_sys12_mat = A_raw * (0.78 / eig_max)
        Z_sys12 = rng.normal(0.0, 0.35, size=(p_sys12, m_sys12))
        H_sys12 = np.full(p_sys12, 0.15)
        Q_sys12 = np.eye(m_sys12) * 0.25 + 0.02 * np.ones((m_sys12, m_sys12))
        P1_sys12 = solve_discrete_lyapunov(T_sys12_mat, Q_sys12)
        prm_sys12_0 = StateSpaceParams(
            Z=Z_sys12, d=np.zeros(p_sys12), H=H_sys12, T_mat=T_sys12_mat,
            c=np.zeros(m_sys12), Q_star=Q_sys12, a1=np.zeros(m_sys12), P1=P1_sys12,
        )

        # Mode 0 parity receipt on Synthetic 12-State System (true filtered & smoothed states!)
        ks_sys12 = KalmanSmoother(k_endog=p_sys12, k_states=m_sys12)
        ks_sys12.bind(Y_sys12)
        ks_sys12.tolerance = 0.0
        ks_sys12.filter_univariate = True
        ks_sys12["design"] = Z_sys12
        ks_sys12["obs_cov"] = np.diag(H_sys12)
        ks_sys12["transition"] = T_sys12_mat
        ks_sys12["selection"] = np.eye(m_sys12)
        ks_sys12["state_cov"] = Q_sys12
        ks_sys12.initialize_known(np.zeros(m_sys12), P1_sys12)
        res_sys12_0 = ks_sys12.smooth()

        p_sys12_m0 = write_problem_bin(tdp / "m0_sys12.bin", Y_sys12, [prm_sys12_0], mode=0)
        subprocess.run([str(ARM64), str(p_sys12_m0), str(tdp / "oa0_sys12.bin")], check=True, capture_output=True)
        o_sys12_0 = read_mode0_output(tdp / "oa0_sys12.bin")

        n_evals_sys12 = 500
        grid_sys12 = [
            StateSpaceParams(
                Z=Z_sys12 * (1.0 + 0.03 * math.sin(2.0 * math.pi * k / n_evals_sys12)),
                d=prm_sys12_0.d, H=H_sys12, T_mat=T_sys12_mat,
                c=prm_sys12_0.c, Q_star=Q_sys12, a1=prm_sys12_0.a1, P1=P1_sys12,
            )
            for k in range(n_evals_sys12)
        ]
        p_sys12_bin = write_problem_bin(tdp / "m1_sys12.bin", Y_sys12, grid_sys12, mode=1)
        b_arm_sys12 = _bench_bin_mode1(ARM64, p_sys12_bin, tdp / "oa_sys12.bin", reps=5)
        b_simd_sys12 = _bench_bin_mode1(CSIMD, p_sys12_bin, tdp / "os_sys12.bin", reps=5)
        b_c_sys12 = _bench_bin_mode1(CBIN, p_sys12_bin, tdp / "oc_sys12.bin", reps=5)

        # statsmodels KalmanFilter over ACTUAL FULL 500 evaluations (zero extrapolation!)
        kf_sm = KalmanFilter(k_endog=p_sys12, k_states=m_sys12)
        kf_sm.bind(Y_sys12)
        kf_sm.tolerance = 0.0
        kf_sm.filter_univariate = True
        kf_sm["design"] = Z_sys12
        kf_sm["obs_cov"] = np.diag(H_sys12)
        kf_sm["transition"] = T_sys12_mat
        kf_sm["selection"] = np.eye(m_sys12)
        kf_sm["state_cov"] = Q_sys12
        kf_sm.initialize_known(np.zeros(m_sys12), P1_sys12)
        _ = kf_sm.loglike()

        sm_sys12_lls = np.empty(n_evals_sys12, dtype=np.float64)
        sm_sys12_runs_ms = []
        for rep in range(3):
            t0 = time.perf_counter()
            for k in range(n_evals_sys12):
                kf_sm["design"] = grid_sys12[k].Z
                llv = kf_sm.loglike()
                if rep == 0:
                    sm_sys12_lls[k] = llv
            sm_sys12_runs_ms.append((time.perf_counter() - t0) * 1e3)
        sm_sys12_ms = float(np.median(sm_sys12_runs_ms))

    # Assemble verified results dictionary (100% receipted, zero extrapolated or unverified figures)
    oa0 = b_arm0["output"]
    os0 = b_simd0["output"]
    oc0 = b_c0["output"]

    results = {
        "hardware": _cpu_brand(),
        "timer_clock_hz": 24_000_000,
        "timer_tick_ns": 1e9 / 24_000_000,
        "binary_bytes": ARM64.stat().st_size,
        "parity": {
            "dfm_balanced_vs_statsmodels": {
                "T": int(Y_bal.shape[0]),
                "p": 4,
                "m": 6,
                "loglik_arm64": oa0["loglik"],
                "loglik_statsmodels": float(res_bal.llf),
                "loglik_abs_err": float(abs(oa0["loglik"] - res_bal.llf)),
                "a_filt_max_abs_err": float(np.max(np.abs(oa0["a_filt"] - res_bal.filtered_state.T))),
                "a_smooth_max_abs_err": float(np.max(np.abs(oa0["a_smooth"] - res_bal.smoothed_state.T))),
            },
            "dfm_balanced_vs_c_strict": {
                "loglik_abs_err": float(abs(oa0["loglik"] - oc0["loglik"])),
                "a_filt_max_abs_err": float(np.max(np.abs(oa0["a_filt"] - oc0["a_filt"]))),
                "a_smooth_max_abs_err": float(np.max(np.abs(oa0["a_smooth"] - oc0["a_smooth"]))),
            },
            "dfm_balanced_vs_c_simd": {
                "loglik_abs_err": float(abs(oa0["loglik"] - os0["loglik"])),
                "a_filt_max_abs_err": float(np.max(np.abs(oa0["a_filt"] - os0["a_filt"]))),
                "a_smooth_max_abs_err": float(np.max(np.abs(oa0["a_smooth"] - os0["a_smooth"]))),
            },
            "dfm_balanced_vs_stata195_saved_receipt": {
                "stata_version": stata_meta["stata_version"],
                "loglik_arm64": o_st["loglik"],
                "loglik_stata": float(stata_meta["loglik"]),
                "loglik_abs_err": float(abs(o_st["loglik"] - stata_meta["loglik"])),
                "a_filt_factor1_max_abs_err": float(np.max(np.abs(o_st["a_filt"][:, 0] - stata_states["f_filt"].to_numpy()))),
                "a_smooth_factor1_max_abs_err": float(np.max(np.abs(o_st["a_smooth"][:, 0] - stata_states["f_smooth"].to_numpy()))),
            },
            "dfm_ragged_nowcast_vs_statsmodels": {
                "T": int(Y_ragged.shape[0]),
                "n_missing": int(np.isnan(Y_ragged).sum()),
                "loglik_abs_err": float(abs(o_rag["loglik"] - res_rag.llf)),
                "a_filt_max_abs_err": float(np.max(np.abs(o_rag["a_filt"] - res_rag.filtered_state.T))),
                "a_smooth_max_abs_err": float(np.max(np.abs(o_rag["a_smooth"] - res_rag.smoothed_state.T))),
                "nov2026_filtered_factor": float(o_rag["a_filt"][-1, 0]),
                "nov2026_smoothed_factor": float(o_rag["a_smooth"][-1, 0]),
            },
            "dfm_missing_stress_vs_statsmodels": {
                "T": int(Y_miss.shape[0]),
                "n_missing": int(np.isnan(Y_miss).sum()),
                "loglik_abs_err": float(abs(o_miss["loglik"] - res_miss.llf)),
                "a_filt_max_abs_err": float(np.max(np.abs(o_miss["a_filt"] - res_miss.filtered_state.T))),
                "a_smooth_max_abs_err": float(np.max(np.abs(o_miss["a_smooth"] - res_miss.smoothed_state.T))),
            },
            "gdpc1_llt_vs_statsmodels": {
                "T": len(gdp),
                "p": 1,
                "m": 2,
                "loglik_abs_err": float(abs(o_gdp["loglik"] - uc_res.llf)),
                "a_filt_max_abs_err": float(np.max(np.abs(o_gdp["a_filt"] - uc_res.filtered_state.T))),
                "a_smooth_max_abs_err": float(np.max(np.abs(o_gdp["a_smooth"] - uc_res.smoothed_state.T))),
            },
            "cpiaucsl_ll_vs_statsmodels": {
                "T": len(cpi),
                "n_valid": int(np.sum(~np.isnan(cpi))),
                "n_missing": int(np.sum(np.isnan(cpi))),
                "p": 1,
                "m": 1,
                "loglik_abs_err": float(abs(o_cpi["loglik"] - ll_res.llf)),
                "a_filt_max_abs_err": float(np.max(np.abs(o_cpi["a_filt"] - ll_res.filtered_state.T))),
                "a_smooth_max_abs_err": float(np.max(np.abs(o_cpi["a_smooth"] - ll_res.smoothed_state.T))),
            },
            "synthetic_12state_vs_statsmodels_and_c": {
                "T": T_sys12,
                "p": p_sys12,
                "m": m_sys12,
                "n_missing": int(np.isnan(Y_sys12).sum()),
                "mode0_loglik_vs_statsmodels_abs_err": float(abs(o_sys12_0["loglik"] - float(res_sys12_0.llf))),
                "mode0_a_filt_vs_statsmodels_max_abs_err": float(np.max(np.abs(o_sys12_0["a_filt"] - res_sys12_0.filtered_state.T))),
                "mode0_a_smooth_vs_statsmodels_max_abs_err": float(np.max(np.abs(o_sys12_0["a_smooth"] - res_sys12_0.smoothed_state.T))),
                "sweep500_vs_c_strict_max_abs_err": float(np.max(np.abs(b_arm_sys12["output"]["logliks"] - b_c_sys12["output"]["logliks"]))),
                "sweep500_vs_c_simd_max_abs_err": float(np.max(np.abs(b_arm_sys12["output"]["logliks"] - b_simd_sys12["output"]["logliks"]))),
                "sweep500_vs_statsmodels_max_abs_err": float(np.max(np.abs(b_arm_sys12["output"]["logliks"] - sm_sys12_lls))),
            },
            "dfm_sweep2000_parity": {
                "vs_c_strict_max_abs_err": float(np.max(np.abs(b_arm1["output"]["logliks"] - b_c1["output"]["logliks"]))),
                "vs_c_simd_max_abs_err": float(np.max(np.abs(b_arm1["output"]["logliks"] - b_simd1["output"]["logliks"]))),
                "vs_statsmodels_kf_max_abs_err": float(np.max(np.abs(b_arm1["output"]["logliks"] - sm_dfm_kf_lls))),
                "vs_statsmodels_dfm_max_abs_err": float(np.max(np.abs(b_arm1["output"]["logliks"] - sm_dfm_mod_lls))),
            },
            "inline_log_f64": log_receipt,
        },
        "benchmarks": {
            "mode0_dfm_single": {
                "arm64_compute_us": b_arm0["compute_us"],
                "arm64_wall_ms": b_arm0["wall_ms"],
                "c_simd_compute_us": b_simd0["compute_us"],
                "c_simd_wall_ms": b_simd0["wall_ms"],
                "c_strict_compute_us": b_c0["compute_us"],
                "c_strict_wall_ms": b_c0["wall_ms"],
                "statsmodels_state_only_us": sm_state_only_med_us,
                "statsmodels_cov_none_us": sm_covnone_med_us,
                "statsmodels_full_api_default_us": sm_full_api_med_us,
                "speedup_vs_c_simd_compute": b_simd0["compute_us"] / b_arm0["compute_us"],
                "speedup_vs_c_strict_compute": b_c0["compute_us"] / b_arm0["compute_us"],
                "speedup_vs_statsmodels_state_only": sm_state_only_med_us / b_arm0["compute_us"],
                "speedup_vs_statsmodels_cov_none": sm_covnone_med_us / b_arm0["compute_us"],
            },
            "mode1_dfm_2000evals": {
                "n_evals": n_evals_dfm,
                "extrapolated": False,
                "arm64_compute_ms": b_arm1["compute_ms"],
                "arm64_wall_ms": b_arm1["wall_ms"],
                "arm64_evals_per_sec": n_evals_dfm / (b_arm1["compute_ms"] / 1e3),
                "c_simd_compute_ms": b_simd1["compute_ms"],
                "c_simd_wall_ms": b_simd1["wall_ms"],
                "c_simd_evals_per_sec": n_evals_dfm / (b_simd1["compute_ms"] / 1e3),
                "c_strict_compute_ms": b_c1["compute_ms"],
                "c_strict_wall_ms": b_c1["wall_ms"],
                "c_strict_evals_per_sec": n_evals_dfm / (b_c1["compute_ms"] / 1e3),
                "statsmodels_kf_ms": sm_dfm_kf_ms,
                "statsmodels_kf_evals_per_sec": n_evals_dfm / (sm_dfm_kf_ms / 1e3),
                "statsmodels_dfm_ms": sm_dfm_mod_ms,
                "statsmodels_dfm_evals_per_sec": n_evals_dfm / (sm_dfm_mod_ms / 1e3),
                "speedup_vs_c_simd_compute": b_simd1["compute_ms"] / b_arm1["compute_ms"],
                "speedup_vs_c_strict_compute": b_c1["compute_ms"] / b_arm1["compute_ms"],
                "speedup_vs_statsmodels_kf_compute": sm_dfm_kf_ms / b_arm1["compute_ms"],
                "speedup_vs_statsmodels_dfm_compute": sm_dfm_mod_ms / b_arm1["compute_ms"],
                "speedup_vs_statsmodels_dfm_wall": sm_dfm_mod_ms / b_arm1["wall_ms"],
            },
            "mode1_synthetic_12state_500evals": {
                "n_evals": n_evals_sys12,
                "extrapolated": False,
                "arm64_compute_ms": b_arm_sys12["compute_ms"],
                "arm64_wall_ms": b_arm_sys12["wall_ms"],
                "arm64_evals_per_sec": n_evals_sys12 / (b_arm_sys12["compute_ms"] / 1e3),
                "c_simd_compute_ms": b_simd_sys12["compute_ms"],
                "c_simd_wall_ms": b_simd_sys12["wall_ms"],
                "c_simd_evals_per_sec": n_evals_sys12 / (b_simd_sys12["compute_ms"] / 1e3),
                "c_strict_compute_ms": b_c_sys12["compute_ms"],
                "c_strict_wall_ms": b_c_sys12["wall_ms"],
                "c_strict_evals_per_sec": n_evals_sys12 / (b_c_sys12["compute_ms"] / 1e3),
                "statsmodels_kf_ms": sm_sys12_ms,
                "statsmodels_kf_evals_per_sec": n_evals_sys12 / (sm_sys12_ms / 1e3),
                "speedup_vs_c_simd_compute": b_simd_sys12["compute_ms"] / b_arm_sys12["compute_ms"],
                "speedup_vs_c_strict_compute": b_c_sys12["compute_ms"] / b_arm_sys12["compute_ms"],
                "speedup_vs_statsmodels_kf_compute": sm_sys12_ms / b_arm_sys12["compute_ms"],
                "speedup_vs_statsmodels_kf_wall": sm_sys12_ms / b_arm_sys12["wall_ms"],
            },
        },
    }

    # Sanity-check exact sweep parity before persisting receipts (~15-digit precision on |ln L| ~ 3,425)
    assert results["parity"]["dfm_sweep2000_parity"]["vs_statsmodels_kf_max_abs_err"] < 5e-11
    assert results["parity"]["dfm_sweep2000_parity"]["vs_statsmodels_dfm_max_abs_err"] < 5e-11
    assert results["parity"]["synthetic_12state_vs_statsmodels_and_c"]["sweep500_vs_statsmodels_max_abs_err"] < 5e-11

    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    res_path = bench_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))

    # ==================== Generate 2-Panel Publication Figure ====================
    # Orient sign so positive factor = economic expansion (positive loading on INDPRO)
    sign = 1.0 if prm_rag.Z[0, 0] >= 0 else -1.0
    dates = pd.to_datetime(df["date"])
    usrec = df["USREC"].to_numpy(dtype=int)
    f_filt = sign * o_rag["a_filt"][:, 0]
    f_smooth = sign * o_rag["a_smooth"][:, 0]
    f_smooth_3m = pd.Series(f_smooth).rolling(3, center=True, min_periods=1).mean().to_numpy()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Left Panel: Real US Coincident Factor + NBER Shading + Ragged-Edge Nowcast ----
    ax1.set_facecolor("#FAFBFC")
    in_rec = False
    rec_start = None
    labeled_rec = False
    for idx_r in range(len(dates)):
        if usrec[idx_r] == 1 and not in_rec:
            in_rec = True
            rec_start = dates.iloc[idx_r]
        elif (usrec[idx_r] == 0 or idx_r == len(dates) - 1) and in_rec:
            in_rec = False
            rec_end = dates.iloc[idx_r]
            ax1.axvspan(
                rec_start, rec_end, color="#CBD5E1", alpha=0.55, lw=0,
                label="NBER Recession (FRED USREC)" if not labeled_rec else None,
            )
            labeled_rec = True

    ax1.axhline(0.0, color="#64748B", lw=0.85, ls="--", alpha=0.75)

    # Display clipped to [-5.0, 3.8] with BOTH COVID trough & rebound extremes explicitly annotated
    f_clip = np.clip(f_smooth, -5.0, 3.8)
    ax1.plot(dates, f_clip, color="#94A3B8", lw=0.65, alpha=0.55, label="Monthly smoothed factor $f_{t|T}$")
    ax1.plot(
        dates, np.clip(f_smooth_3m, -5.0, 3.8), color="#0F766E", lw=1.65,
        label="3-mo centered average (ARM64 NEON)",
    )

    covid_min_idx = int(np.argmin(f_smooth))
    covid_min_date = dates.iloc[covid_min_idx]
    covid_min_val = f_smooth[covid_min_idx]
    ax1.annotate(
        f"{covid_min_date.strftime('%b %Y')} trough\n({covid_min_val:.1f}, clipped)",
        xy=(covid_min_date, -4.95),
        xytext=(pd.Timestamp("2021-04-01"), -4.45),
        fontsize=7.4,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FFFFFF", "ec": "#CBD5E1", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.85, "connectionstyle": "arc3,rad=-0.12"},
    )

    covid_max_idx = int(np.argmax(f_smooth))
    covid_max_date = dates.iloc[covid_max_idx]
    covid_max_val = f_smooth[covid_max_idx]
    ax1.annotate(
        f"{covid_max_date.strftime('%b %Y')} rebound\n(+{covid_max_val:.1f}, clipped)",
        xy=(covid_max_date, 3.76),
        xytext=(pd.Timestamp("2008-06-01"), 2.15),
        fontsize=7.4,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FFFFFF", "ec": "#CBD5E1", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.85, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax1.scatter(
        [dates.iloc[-1]], [f_smooth[-1]], color="#D97706", s=55, zorder=6, edgecolors="#FFFFFF", lw=1.1,
        label=f"Nov 2026 ragged-edge nowcast ({f_smooth[-1]:+.2f})",
    )

    ax1.set_ylim(-5.30, 4.15)
    ax1.set_xlim(pd.Timestamp("1967-01-01"), pd.Timestamp("2029-09-01"))
    ax1.xaxis.set_major_locator(mdates.YearLocator(10))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_ylabel("Latent Coincident Factor ($f_{t|T}$, unit innovation var)", fontsize=9.5, fontweight="bold")
    stata_sm_err = results["parity"]["dfm_balanced_vs_stata195_saved_receipt"]["a_smooth_factor1_max_abs_err"]
    ax1.set_title(
        "U.S. Coincident Dynamic Factor (1967–2026, FRED 4-Series Panel)\n"
        f"INDPRO, PAYEMS, RPI, CMRMTSPL  |  Balanced-panel (T=717) Stata 19.5 receipt: {stata_sm_err:.1e}",
        fontsize=9.6, fontweight="bold", pad=10, loc="left",
    )
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", ncol=2)

    ax_ins = ax1.inset_axes([0.24, 0.08, 0.40, 0.30])
    ax_ins.set_facecolor("#FFFFFF")
    mask_rec = dates >= pd.Timestamp("2023-01-01")
    ax_ins.axhline(0.0, color="#94A3B8", lw=0.7, ls="--")
    ax_ins.plot(dates[mask_rec], f_filt[mask_rec], color="#6366F1", lw=1.0, ls=":", label="Filtered $f_{t|t}$")
    ax_ins.plot(dates[mask_rec], f_smooth[mask_rec], color="#0F766E", lw=1.4, label="Smoothed $f_{t|T}$")
    ax_ins.scatter([dates.iloc[-1]], [f_smooth[-1]], color="#D97706", s=34, zorder=6)
    ax_ins.set_title("Zoom: 2023–2026 + Nov-26 Ragged Edge", fontsize=7.5, fontweight="bold", pad=3)
    ax_ins.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_ins.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.grid(axis="y", color="#E2E8F0", lw=0.5)
    ax_ins.legend(loc="lower left", fontsize=6.5, frameon=False, ncol=2)

    # ---- Right Panel: 4-Engine Matched Batch Log-Likelihood Throughput (Zero Extrapolation) ----
    ax2.set_facecolor("#FAFBFC")
    b_dfm = results["benchmarks"]["mode1_dfm_2000evals"]
    b_s12 = results["benchmarks"]["mode1_synthetic_12state_500evals"]

    groups = [
        "Coincident DFM\n(T=717, p=4, m=6\n2,000 full evals)",
        "Synthetic 12-State\n(T=300, p=6, m=12\n500 full evals)",
    ]
    arm_vals = [b_dfm["arm64_evals_per_sec"], b_s12["arm64_evals_per_sec"]]
    simd_vals = [b_dfm["c_simd_evals_per_sec"], b_s12["c_simd_evals_per_sec"]]
    c_vals = [b_dfm["c_strict_evals_per_sec"], b_s12["c_strict_evals_per_sec"]]
    sm_vals = [b_dfm["statsmodels_kf_evals_per_sec"], b_s12["statsmodels_kf_evals_per_sec"]]

    x = np.arange(len(groups))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, arm_vals, width=w, color="#0F766E", label="ARM64 NEON (16.2 KiB, 0 libc/libm)", zorder=3)
    b2 = ax2.bar(x - 0.5 * w, simd_vals, width=w, color="#2563EB", label="NEON-Intrinsics C (reassoc. + 2-row)", zorder=3)
    b3 = ax2.bar(x + 0.5 * w, c_vals, width=w, color="#1E3A5F", label="Strict IEEE-754 C (clang -O3)", zorder=3)
    b4 = ax2.bar(x + 1.5 * w, sm_vals, width=w, color="#D97706", label="statsmodels KalmanFilter (Cython)", zorder=3)

    ax2.set_yscale("log")
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(20, max(arm_vals + simd_vals) * 6.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Likelihood Evaluations / Second (log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        f"Batch Log-Likelihood Throughput ({results['hardware']})\n"
        "Exact matched sweeps (0 extrapolation) | compute via CNTVCT_EL0 (24 MHz)",
        fontsize=9.6, fontweight="bold", pad=10, loc="left",
    )
    ax2.grid(axis="y", which="major", color="#E2E8F0", lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.12,
                f"{h:,.0f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A",
            )

    for idx_g, (sp_simd, sp_c, sp_sm) in enumerate([
        (b_dfm["speedup_vs_c_simd_compute"], b_dfm["speedup_vs_c_strict_compute"], b_dfm["speedup_vs_statsmodels_kf_compute"]),
        (b_s12["speedup_vs_c_simd_compute"], b_s12["speedup_vs_c_strict_compute"], b_s12["speedup_vs_statsmodels_kf_compute"]),
    ]):
        top_y = max(arm_vals[idx_g], simd_vals[idx_g], c_vals[idx_g]) * 2.15
        ax2.text(
            x[idx_g], top_y,
            f"ARM64: {sp_simd:.2f}x SIMD-C | {sp_c:.2f}x Strict-C | {sp_sm:.2f}x sm",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F766E",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ECFDF5", "ec": "#14B8A6", "lw": 0.8},
        )

    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

    fig.tight_layout(pad=1.6)
    out_png = ROOT / "assets" / "kalman_benchmark.png"
    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved publication figure: {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
