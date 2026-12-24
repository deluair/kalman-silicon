"""Mathematical parity and robustness tests against statsmodels, strict C, NEON-SIMD C, and saved StataNow 19.5 SE receipt.

Tolerances:
  - Stationary DFM, missing-data stress, odd m>=3 with nonzero c/d, synthetic 12-state, Mode 1 sweeps: < 1e-11
  - Approximate-diffuse (P1 = 1e6) Unobserved Components (GDPC1, CPIAUCSL): < 1e-9
  - In-binary NEON Estrin ln(F): < 2.0 ULP against 70-digit Decimal.ln() across [1e-10, 1e10]
"""

from __future__ import annotations

import decimal
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother
from statsmodels.tsa.statespace.structural import UnobservedComponents

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.wire import (
    KALMAN_MAGIC,
    StateSpaceParams,
    read_mode0_output,
    read_mode1_output,
    write_problem_bin,
)

ARM64 = REPO_ROOT / "dist" / "kalman_arm64"
CBIN = REPO_ROOT / "baselines" / "c" / "kalman_c"
CSIMD = REPO_ROOT / "baselines" / "c" / "kalman_c_simd"
ALL_BINS = (ARM64, CBIN, CSIMD)


def _extract_ssm(model, result) -> StateSpaceParams:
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


def _ulp_error_decimal(val: float, x: float) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 70
        exact = decimal.Decimal(x).ln()
        diff = abs(decimal.Decimal(val) - exact)
        ulp = decimal.Decimal(math.ulp(float(exact)))
        return float(diff / ulp)


def _log_f64_replica(x: float) -> float:
    """Bit-exact Python replica of dist/kalman_arm64's ARM64 NEON Estrin _log_f64."""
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


def test_inline_log_f64_ulp_accuracy_against_decimal() -> None:
    """Verify raw ARM64 _log_f64 matches bit-exact Estrin model and achieves < 2.0 ULP vs 70-digit Decimal."""
    grid_main = np.logspace(-10, 10, 401, dtype=np.float64)
    grid_unit = np.linspace(0.70, 1.42, 1000, dtype=np.float64)
    probes = np.array([0.16104, 1.031, 1.03125, math.sqrt(0.5), 1.0, math.sqrt(2.0), 1e-14, 1e14], dtype=np.float64)
    f_vals = np.unique(np.concatenate([grid_main, grid_unit, probes]))

    Y = np.zeros((1, 1), dtype=np.float64)
    prms = [
        StateSpaceParams(
            Z=np.zeros((1, 1)),
            d=np.zeros(1),
            H=np.array([float(fv)]),
            T_mat=np.zeros((1, 1)),
            c=np.zeros(1),
            Q_star=np.zeros((1, 1)),
            a1=np.zeros(1),
            P1=np.zeros((1, 1)),
        )
        for fv in f_vals
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prob = write_problem_bin(tdp / "logtest.bin", Y, prms, mode=1)
        out_arm = tdp / "out_arm.bin"
        out_c = tdp / "out_c.bin"
        subprocess.run([str(ARM64), str(prob), str(out_arm)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(prob), str(out_c)], check=True, capture_output=True)
        ll_arm = read_mode1_output(out_arm)["logliks"]
        ll_c = read_mode1_output(out_c)["logliks"]

    log2pi = math.log(2.0 * math.pi)
    ln_rep = np.array([_log_f64_replica(float(fv)) for fv in f_vals], dtype=np.float64)
    ll_rep = -0.5 * (log2pi + ln_rep)
    max_bit_diff = float(np.max(np.abs(ll_arm - ll_rep)))
    max_ll_err = float(np.max(np.abs(ll_arm - ll_c)))

    # Exact 70-digit Decimal ULP bound on _log_f64 directly (no log(2*pi) cancellation)
    max_ulp = max(
        _ulp_error_decimal(float(lv), float(fv))
        for fv, lv in zip(f_vals, ln_rep, strict=True)
        if float(fv) != 1.0
    )
    assert max_bit_diff == 0.0 and max_ll_err < 1e-14 and max_ulp < 2.0, (
        f"_log_f64 accuracy breach: max_bit_diff={max_bit_diff:.3e}, "
        f"max_ll_err={max_ll_err:.3e}, max_ulp={max_ulp:.4f}"
    )


def test_stock_watson_dfm_parity_statsmodels_c_simd_and_stata() -> None:
    """Verify <1e-11 parity on FRED 4-series coincident DFM (T=717, p=4, m=6) across all oracles."""
    df = pd.read_csv(REPO_ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_bal = df.dropna(subset=cols)[cols].to_numpy(dtype=np.float64)

    mod = DynamicFactor(Y_bal, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    fit_res = mod.fit(maxiter=200, disp=False)
    mod.ssm.tolerance = 0.0
    mod.ssm.filter_univariate = True
    res = mod.smooth(fit_res.params, cov_type="none")
    prm = _extract_ssm(mod, res)

    stata_meta = json.loads(
        (REPO_ROOT / "baselines" / "stata" / "stata_dfm_params.json").read_text(encoding="utf-8")
    )
    stata_states = pd.read_csv(REPO_ROOT / "baselines" / "stata" / "stata_dfm_oracle.csv")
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
        p_sm = write_problem_bin(tdp / "sm.bin", Y_bal, [prm], mode=0)
        oa, oc, osimd = tdp / "oa.bin", tdp / "oc.bin", tdp / "osimd.bin"
        subprocess.run([str(ARM64), str(p_sm), str(oa)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(p_sm), str(oc)], check=True, capture_output=True)
        subprocess.run([str(CSIMD), str(p_sm), str(osimd)], check=True, capture_output=True)
        o_arm = read_mode0_output(oa)
        o_c = read_mode0_output(oc)
        o_simd = read_mode0_output(osimd)

        p_st = write_problem_bin(tdp / "st.bin", Y_bal, [prm_stata], mode=0)
        ost = tdp / "ost.bin"
        subprocess.run([str(ARM64), str(p_st), str(ost)], check=True, capture_output=True)
        o_st = read_mode0_output(ost)

    ll_err_sm = abs(o_arm["loglik"] - float(res.llf))
    ll_err_c = abs(o_arm["loglik"] - o_c["loglik"])
    ll_err_simd = abs(o_arm["loglik"] - o_simd["loglik"])
    filt_err_sm = float(np.max(np.abs(o_arm["a_filt"] - res.filtered_state.T)))
    smth_err_sm = float(np.max(np.abs(o_arm["a_smooth"] - res.smoothed_state.T)))
    smth_err_c = float(np.max(np.abs(o_arm["a_smooth"] - o_c["a_smooth"])))
    smth_err_simd = float(np.max(np.abs(o_arm["a_smooth"] - o_simd["a_smooth"])))

    ll_err_st = abs(o_st["loglik"] - float(stata_meta["loglik"]))
    filt_err_st = float(np.max(np.abs(o_st["a_filt"][:, 0] - stata_states["f_filt"].to_numpy())))
    smth_err_st = float(np.max(np.abs(o_st["a_smooth"][:, 0] - stata_states["f_smooth"].to_numpy())))

    assert (
        ll_err_sm < 1e-11
        and ll_err_c < 1e-11
        and ll_err_simd < 1e-11
        and filt_err_sm < 1e-12
        and smth_err_sm < 1e-12
        and smth_err_c < 1e-12
        and smth_err_simd < 1e-12
        and ll_err_st < 1e-11
        and filt_err_st < 1e-12
        and smth_err_st < 1e-12
    ), (
        f"Parity failure: sm=({ll_err_sm:.2e}, {filt_err_sm:.2e}, {smth_err_sm:.2e}), "
        f"c=({ll_err_c:.2e}, {smth_err_c:.2e}), simd=({ll_err_simd:.2e}, {smth_err_simd:.2e}), "
        f"stata=({ll_err_st:.2e}, {filt_err_st:.2e}, {smth_err_st:.2e})"
    )


def test_ragged_edge_and_missing_observations_parity() -> None:
    """Verify exact univariate missing-observation parity on real ragged edge + full missing month."""
    df = pd.read_csv(REPO_ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_miss = df[cols].to_numpy(dtype=np.float64).copy()
    assert np.isnan(Y_miss[-1, 3]), "Expected natural trailing FRED CMRMTSPL ragged-edge NaN"
    Y_miss[50, 0] = np.nan
    Y_miss[120, 2] = np.nan
    Y_miss[300, :] = np.nan
    Y_miss[500, 1] = np.nan
    Y_miss[500, 3] = np.nan

    Y_bal = df.dropna(subset=cols)[cols].to_numpy(dtype=np.float64)
    mod_fit = DynamicFactor(Y_bal, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    fit_res = mod_fit.fit(maxiter=200, disp=False)

    mod_m = DynamicFactor(Y_miss, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    mod_m.ssm.tolerance = 0.0
    mod_m.ssm.filter_univariate = True
    res_m = mod_m.smooth(fit_res.params, cov_type="none")
    prm_m = _extract_ssm(mod_m, res_m)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prob = write_problem_bin(tdp / "miss.bin", Y_miss, [prm_m], mode=0)
        for idx, b in enumerate(ALL_BINS):
            outp = tdp / f"o_{idx}.bin"
            subprocess.run([str(b), str(prob), str(outp)], check=True, capture_output=True)
            o = read_mode0_output(outp)
            expected_obs = int(np.sum(~np.isnan(Y_miss)))
            assert (
                o["n_obs"] == expected_obs
                and abs(o["loglik"] - float(res_m.llf)) < 1e-11
                and float(np.max(np.abs(o["a_filt"] - res_m.filtered_state.T))) < 1e-12
                and float(np.max(np.abs(o["a_smooth"] - res_m.smoothed_state.T))) < 1e-12
            ), f"Missing-data parity breach for {b.name}"


def test_unobserved_components_gdpc1_llt_and_cpiaucsl_ll_with_oct2025_gap() -> None:
    """Verify GDPC1 (m=2) and CPIAUCSL (m=1, T=959 with preserved Oct-2025 BLS lapse NaN)."""
    gdp = pd.read_csv(REPO_ROOT / "data" / "gdpc1_log.csv")["log100_GDPC1"].to_numpy(dtype=np.float64)
    cpi_df = pd.read_csv(REPO_ROOT / "data" / "cpiaucsl_log.csv")
    cpi = cpi_df["log100_CPIAUCSL"].to_numpy(dtype=np.float64)

    # Verify Oct 2025 calendar row is preserved as NaN (never silently deleted)
    oct_row = cpi_df.loc[cpi_df["date"] == "2025-10-01", "log100_CPIAUCSL"]
    assert len(oct_row) == 1 and np.isnan(oct_row.iloc[0]), "Expected preserved Oct 2025 CPI NaN row"
    assert len(cpi) == 959 and int(np.sum(~np.isnan(cpi))) == 958

    uc_gdp = UnobservedComponents(gdp, level="local linear trend", loglikelihood_burn=0)
    uc_gdp.initialize_approximate_diffuse(1e6)
    uc_gdp.ssm.tolerance = 0.0
    res_gdp = uc_gdp.smooth(uc_gdp.fit(disp=False).params, cov_type="none")
    prm_gdp = _extract_ssm(uc_gdp, res_gdp)

    uc_cpi = UnobservedComponents(cpi, level="local level", loglikelihood_burn=0)
    uc_cpi.initialize_approximate_diffuse(1e6)
    uc_cpi.ssm.tolerance = 0.0
    res_cpi = uc_cpi.smooth(uc_cpi.fit(disp=False).params, cov_type="none")
    prm_cpi = _extract_ssm(uc_cpi, res_cpi)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        pg = write_problem_bin(tdp / "g.bin", gdp[:, None], [prm_gdp], mode=0)
        pc = write_problem_bin(tdp / "c.bin", cpi[:, None], [prm_cpi], mode=0)
        for idx, b in enumerate(ALL_BINS):
            og, oc = tdp / f"og_{idx}.bin", tdp / f"oc_{idx}.bin"
            subprocess.run([str(b), str(pg), str(og)], check=True, capture_output=True)
            subprocess.run([str(b), str(pc), str(oc)], check=True, capture_output=True)
            o_gdp = read_mode0_output(og)
            o_cpi = read_mode0_output(oc)
            assert o_cpi["n_obs"] == 958
            assert (
                abs(o_gdp["loglik"] - float(res_gdp.llf)) < 1e-9
                and float(np.max(np.abs(o_gdp["a_filt"] - res_gdp.filtered_state.T))) < 1e-9
                and float(np.max(np.abs(o_gdp["a_smooth"] - res_gdp.smoothed_state.T))) < 1e-9
                and abs(o_cpi["loglik"] - float(res_cpi.llf)) < 1e-9
                and float(np.max(np.abs(o_cpi["a_filt"] - res_cpi.filtered_state.T))) < 1e-9
                and float(np.max(np.abs(o_cpi["a_smooth"] - res_cpi.smoothed_state.T))) < 1e-9
            ), f"UC parity breach for {b.name}"


def test_odd_state_dimensions_and_nonzero_intercepts() -> None:
    """Verify odd m >= 3 (m=3, m=5) AND nonzero c, d intercepts + missing values across all binaries."""
    rng = np.random.default_rng(42)
    for m, p in ((3, 2), (5, 3)):
        T = 120
        A = rng.normal(0.0, 0.25, size=(m, m))
        T_mat = A * (0.72 / np.max(np.abs(np.linalg.eigvals(A))))
        Z = rng.normal(0.0, 0.5, size=(p, m))
        d = rng.normal(0.3, 0.4, size=(p,))
        c = rng.normal(-0.2, 0.3, size=(m,))
        H = rng.uniform(0.1, 0.6, size=(p,))
        Q_half = rng.normal(0.0, 0.3, size=(m, m))
        Q_star = Q_half @ Q_half.T + 0.05 * np.eye(m)
        a1 = rng.normal(0.0, 0.5, size=(m,))
        P1 = solve_discrete_lyapunov(T_mat, Q_star)
        Y = rng.normal(0.5, 1.2, size=(T, p))
        Y[17, 0] = np.nan
        Y[64, :] = np.nan

        kf = KalmanSmoother(k_endog=p, k_states=m)
        kf.bind(Y)
        kf.tolerance = 0.0
        kf.filter_univariate = True
        kf["design"] = Z
        kf["obs_intercept"] = d
        kf["obs_cov"] = np.diag(H)
        kf["transition"] = T_mat
        kf["state_intercept"] = c
        kf["selection"] = np.eye(m)
        kf["state_cov"] = Q_star
        kf.initialize_known(a1, P1)
        res = kf.smooth()

        prm = StateSpaceParams(Z=Z, d=d, H=H, T_mat=T_mat, c=c, Q_star=Q_star, a1=a1, P1=P1)
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            p0 = write_problem_bin(tdp / "odd0.bin", Y, [prm], mode=0)
            p1 = write_problem_bin(tdp / "odd1.bin", Y, [prm, prm], mode=1)
            for idx, b in enumerate(ALL_BINS):
                o0p, o1p = tdp / f"o0_{idx}.bin", tdp / f"o1_{idx}.bin"
                subprocess.run([str(b), str(p0), str(o0p)], check=True, capture_output=True)
                subprocess.run([str(b), str(p1), str(o1p)], check=True, capture_output=True)
                o0 = read_mode0_output(o0p)
                o1 = read_mode1_output(o1p)
                assert abs(o0["loglik"] - float(res.llf)) < 1e-11
                assert float(np.max(np.abs(o0["a_filt"] - res.filtered_state.T))) < 1e-11
                assert float(np.max(np.abs(o0["a_smooth"] - res.smoothed_state.T))) < 1e-11
                assert float(np.max(np.abs(o1["logliks"] - float(res.llf)))) < 1e-11


def test_synthetic_12state_mode0_and_mode1_parity() -> None:
    """Verify 12-state synthetic system (T=150, p=6, m=12) filter, smoother, and sweep parity."""
    rng = np.random.default_rng(2026)
    T, p, m = 150, 6, 12
    A = rng.normal(0.0, 0.12, size=(m, m))
    T_mat = A * (0.78 / np.max(np.abs(np.linalg.eigvals(A))))
    Z = rng.normal(0.0, 0.35, size=(p, m))
    d = np.zeros(p)
    H = np.full(p, 0.15)
    c = np.zeros(m)
    Q_star = np.eye(m) * 0.25 + 0.02 * np.ones((m, m))
    a1 = np.zeros(m)
    P1 = solve_discrete_lyapunov(T_mat, Q_star)
    Y = rng.normal(0.0, 1.0, size=(T, p))
    Y[40, 4] = np.nan

    kf = KalmanSmoother(k_endog=p, k_states=m)
    kf.bind(Y)
    kf.tolerance = 0.0
    kf.filter_univariate = True
    kf["design"] = Z
    kf["obs_cov"] = np.diag(H)
    kf["transition"] = T_mat
    kf["selection"] = np.eye(m)
    kf["state_cov"] = Q_star
    kf.initialize_known(a1, P1)
    res0 = kf.smooth()

    prms = [
        StateSpaceParams(Z=Z * (1.0 + 0.03 * k), d=d, H=H, T_mat=T_mat, c=c, Q_star=Q_star, a1=a1, P1=P1)
        for k in range(10)
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        p0 = write_problem_bin(tdp / "s12_0.bin", Y, [prms[0]], mode=0)
        p1 = write_problem_bin(tdp / "s12_1.bin", Y, prms, mode=1)
        outs1 = []
        for idx, b in enumerate(ALL_BINS):
            o0p, o1p = tdp / f"s0_{idx}.bin", tdp / f"s1_{idx}.bin"
            subprocess.run([str(b), str(p0), str(o0p)], check=True, capture_output=True)
            subprocess.run([str(b), str(p1), str(o1p)], check=True, capture_output=True)
            o0 = read_mode0_output(o0p)
            o1 = read_mode1_output(o1p)
            outs1.append(o1["logliks"])
            assert abs(o0["loglik"] - float(res0.llf)) < 1e-11
            assert float(np.max(np.abs(o0["a_filt"] - res0.filtered_state.T))) < 1e-11
            assert float(np.max(np.abs(o0["a_smooth"] - res0.smoothed_state.T))) < 1e-11
        assert float(np.max(np.abs(outs1[0] - outs1[1]))) < 1e-11
        assert float(np.max(np.abs(outs1[0] - outs1[2]))) < 1e-11


def test_invalid_variance_and_special_float_printing() -> None:
    """Reject F <= 0, NaN variance, +Inf variance, and tiny F with nonzero residual with -Inf (never 0!)."""
    Y_bad = np.array([[1.0]], dtype=np.float64)
    # 1. Contradictory deterministic observation: F = 0, v = 1
    p_zero = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.zeros(1), H=np.array([0.0]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )
    # 2. Negative variance: F = -1.0
    p_neg = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.zeros(1), H=np.array([-1.0]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )
    # 3. NaN variance
    p_nan = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.zeros(1), H=np.array([float("nan")]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )
    # 4. Tiny variance (F = 1e-20) with nonzero residual (v = 1.0)
    p_tiny = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.zeros(1), H=np.array([1e-20]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )
    # 5. Valid draw: F = 1.0, v = 1.0 -> loglik = -0.5 * (ln(2*pi) + 1.0)
    p_ok = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.zeros(1), H=np.array([1.0]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )
    expected_ok_ll = -0.5 * (math.log(2.0 * math.pi) + 1.0)

    # 6. NaN loglik via d = NaN with valid F = 1.0 (verifies NaN stdout printer guard!)
    p_dnan = StateSpaceParams(
        Z=np.zeros((1, 1)), d=np.array([float("nan")]), H=np.array([1.0]),
        T_mat=np.zeros((1, 1)), c=np.zeros(1), Q_star=np.zeros((1, 1)),
        a1=np.zeros(1), P1=np.zeros((1, 1)),
    )

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for name, prm in (("zero", p_zero), ("neg", p_neg), ("nan", p_nan), ("tiny", p_tiny)):
            prob = write_problem_bin(tdp / f"{name}.bin", Y_bad, [prm], mode=0)
            for idx, b in enumerate(ALL_BINS):
                outp = tdp / f"{name}_{idx}.bin"
                proc = subprocess.run([str(b), str(prob), str(outp)], check=True, capture_output=True, text=True)
                o = read_mode0_output(outp)
                assert math.isinf(o["loglik"]) and o["loglik"] < 0, f"{b.name} {name}: got {o['loglik']}"
                assert "loglik=-inf" in proc.stdout, f"{b.name} {name}: bad stdout {proc.stdout!r}"

        # Mode 1 mixed batch: valid + invalid + valid
        prob_m1 = write_problem_bin(tdp / "mixed.bin", Y_bad, [p_ok, p_zero, p_neg, p_nan, p_tiny, p_ok], mode=1)
        for idx, b in enumerate(ALL_BINS):
            outp = tdp / f"mixed_{idx}.bin"
            subprocess.run([str(b), str(prob_m1), str(outp)], check=True, capture_output=True)
            lls = read_mode1_output(outp)["logliks"]
            assert abs(lls[0] - expected_ok_ll) < 1e-13
            assert all(math.isinf(x) and x < 0 for x in lls[1:5]), f"{b.name} failed invalid batch draws: {lls}"
            assert abs(lls[5] - expected_ok_ll) < 1e-13

        # NaN stdout printer guard on ARM64
        prob_dnan = write_problem_bin(tdp / "dnan.bin", Y_bad, [p_dnan], mode=0)
        out_dnan = tdp / "out_dnan.bin"
        proc_dnan = subprocess.run([str(ARM64), str(prob_dnan), str(out_dnan)], check=True, capture_output=True, text=True)
        assert math.isnan(read_mode0_output(out_dnan)["loglik"])
        assert "loglik=nan" in proc_dnan.stdout, f"ARM64 NaN printer failed: {proc_dnan.stdout!r}"


def test_bad_headers_overflow_and_invalid_modes_rejected() -> None:
    """Verify crafted/corrupt headers, invalid modes, and overflow dimensions exit cleanly with non-zero status."""
    bad_headers = [
        ("bad_magic", struct.pack("<8Q", 0xDEADBEEF, 1, 1, 1, 0, 1, 0, 0) + b"\x00" * 128),
        ("zero_T", struct.pack("<8Q", KALMAN_MAGIC, 0, 1, 1, 0, 1, 0, 0) + b"\x00" * 128),
        ("zero_p", struct.pack("<8Q", KALMAN_MAGIC, 1, 0, 1, 0, 1, 0, 0) + b"\x00" * 128),
        ("zero_m", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 0, 0, 1, 0, 0) + b"\x00" * 128),
        ("zero_evals", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 1, 1, 0, 0, 0) + b"\x00" * 128),
        ("invalid_mode_2", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 1, 2, 1, 0, 0) + b"\x00" * 128),
        ("mode0_nevals_2", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 1, 0, 2, 0, 0) + b"\x00" * 256),
        ("overflow_T", struct.pack("<8Q", KALMAN_MAGIC, 1 << 60, 16, 1, 0, 1, 0, 0) + b"\x00" * 128),
        ("overflow_m", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 1 << 32, 0, 1, 0, 0) + b"\x00" * 128),
        ("overflow_evals", struct.pack("<8Q", KALMAN_MAGIC, 1, 1, 1, 1, 1 << 60, 0, 0) + b"\x00" * 128),
        ("truncated", struct.pack("<8Q", KALMAN_MAGIC, 10, 4, 6, 0, 1, 0, 0) + b"\x00" * 16),
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for name, raw in bad_headers:
            inp = tdp / f"{name}.bin"
            inp.write_bytes(raw)
            for idx, b in enumerate(ALL_BINS):
                outp = tdp / f"{name}_{idx}.out"
                res = subprocess.run([str(b), str(inp), str(outp)], check=False, capture_output=True)
                assert res.returncode != 0, f"{b.name} unexpectedly accepted bad header {name}"


def test_mode1_batch_sweep_parity_vs_c_and_simd() -> None:
    """Verify Mode 1 batch profile-likelihood sweep (200 evals) matches strict C & SIMD C to <1e-11."""
    df = pd.read_csv(REPO_ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_bal = df.dropna(subset=cols)[cols].to_numpy(dtype=np.float64)

    stata_meta = json.loads(
        (REPO_ROOT / "baselines" / "stata" / "stata_dfm_params.json").read_text(encoding="utf-8")
    )
    phi1, phi2 = stata_meta["params"]["phi"]
    psi = np.array(stata_meta["params"]["psi"])
    lam = np.array(stata_meta["params"]["lambda"])
    sig2 = np.array(stata_meta["params"]["sigma2"])
    Z0 = np.zeros((4, 6))
    Z0[:, 0] = lam
    for i in range(4):
        Z0[i, 2 + i] = 1.0
    T0 = np.zeros((6, 6))
    T0[0, 0], T0[0, 1], T0[1, 0] = phi1, phi2, 1.0
    for i in range(4):
        T0[2 + i, 2 + i] = psi[i]
    Q0 = np.zeros((6, 6))
    Q0[0, 0] = 1.0
    for i in range(4):
        Q0[2 + i, 2 + i] = sig2[i]

    n_evals = 200
    grid = []
    for k in range(n_evals):
        Zk = Z0.copy()
        Zk[:, 0] *= 1.0 + 0.06 * math.sin(2.0 * math.pi * k / n_evals)
        Tk = T0.copy()
        Tk[0, 0] = max(-0.85, min(0.85, phi1 + 0.1 * math.cos(2.0 * math.pi * k / n_evals)))
        P1k = solve_discrete_lyapunov(Tk, Q0)
        grid.append(
            StateSpaceParams(Z=Zk, d=np.zeros(4), H=np.zeros(4), T_mat=Tk, c=np.zeros(6), Q_star=Q0, a1=np.zeros(6), P1=P1k)
        )

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prob = write_problem_bin(tdp / "sweep.bin", Y_bal, grid, mode=1)
        oa, oc, osimd = tdp / "oa.bin", tdp / "oc.bin", tdp / "osimd.bin"
        subprocess.run([str(ARM64), str(prob), str(oa)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(prob), str(oc)], check=True, capture_output=True)
        subprocess.run([str(CSIMD), str(prob), str(osimd)], check=True, capture_output=True)
        o_arm = read_mode1_output(oa)
        o_c = read_mode1_output(oc)
        o_simd = read_mode1_output(osimd)

    max_err_c = float(np.max(np.abs(o_arm["logliks"] - o_c["logliks"])))
    max_err_simd = float(np.max(np.abs(o_arm["logliks"] - o_simd["logliks"])))
    assert o_arm["n_evals"] == n_evals and max_err_c < 1e-11 and max_err_simd < 1e-11, (
        f"Mode 1 sweep mismatch: max_err_c={max_err_c:.3e}, max_err_simd={max_err_simd:.3e}"
    )
