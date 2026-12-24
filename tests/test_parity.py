"""Class A (<1e-11) mathematical parity tests against statsmodels, clang -O3, and StataNow 19.5 SE."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.structural import UnobservedComponents

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.wire import (
    StateSpaceParams,
    read_mode0_output,
    read_mode1_output,
    write_problem_bin,
)

ARM64 = REPO_ROOT / "dist" / "kalman_arm64"
CBIN = REPO_ROOT / "baselines" / "c" / "kalman_c"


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


def test_inline_log_f64_accuracy_across_20_orders_of_magnitude() -> None:
    """Verify raw ARM64 _log_f64 achieves <1e-13 accuracy vs IEEE libm across F in [1e-10, 1e+10]."""
    f_vals = np.logspace(-10, 10, 81, dtype=np.float64)
    # Single-observation T=1, p=1, m=1 with y=0, a1=0, Z=0, H=F -> loglik = -0.5*(ln(2*pi) + ln(F))
    Y = np.zeros((1, 1), dtype=np.float64)
    prms = [
        StateSpaceParams(
            Z=np.zeros((1, 1)),
            d=np.zeros(1),
            H=np.array([fv]),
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
    ln_arm = -2.0 * ll_arm - log2pi
    ln_ref = np.log(f_vals)
    max_err_ref = float(np.max(np.abs(ln_arm - ln_ref)))
    max_err_c = float(np.max(np.abs(ll_arm - ll_c)))
    assert max_err_ref < 1e-13 and max_err_c < 1e-13, (
        f"_log_f64 accuracy breach: max_err_ref={max_err_ref:.3e}, max_err_c={max_err_c:.3e}"
    )


def test_stock_watson_dfm_parity_statsmodels_c_and_stata() -> None:
    """Verify Class A parity on real FRED Stock-Watson (1989) DFM (T=717, p=4, m=6)."""
    df = pd.read_csv(REPO_ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_bal = df.dropna(subset=cols)[cols].to_numpy(dtype=np.float64)

    # 1. statsmodels oracle
    mod = DynamicFactor(Y_bal, k_factors=1, factor_order=2, error_order=1, error_cov_type="diagonal")
    fit_res = mod.fit(maxiter=200, disp=False)
    mod.ssm.tolerance = 0.0
    mod.ssm.filter_univariate = True
    res = mod.smooth(fit_res.params)
    prm = _extract_ssm(mod, res)

    # 2. Live StataNow 19.5 SE oracle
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
        oa, oc = tdp / "oa.bin", tdp / "oc.bin"
        subprocess.run([str(ARM64), str(p_sm), str(oa)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(p_sm), str(oc)], check=True, capture_output=True)
        o_arm = read_mode0_output(oa)
        o_c = read_mode0_output(oc)

        p_st = write_problem_bin(tdp / "st.bin", Y_bal, [prm_stata], mode=0)
        ost = tdp / "ost.bin"
        subprocess.run([str(ARM64), str(p_st), str(ost)], check=True, capture_output=True)
        o_st = read_mode0_output(ost)

    ll_err_sm = abs(o_arm["loglik"] - float(res.llf))
    ll_err_c = abs(o_arm["loglik"] - o_c["loglik"])
    filt_err_sm = float(np.max(np.abs(o_arm["a_filt"] - res.filtered_state.T)))
    smth_err_sm = float(np.max(np.abs(o_arm["a_smooth"] - res.smoothed_state.T)))
    smth_err_c = float(np.max(np.abs(o_arm["a_smooth"] - o_c["a_smooth"])))

    ll_err_st = abs(o_st["loglik"] - float(stata_meta["loglik"]))
    filt_err_st = float(np.max(np.abs(o_st["a_filt"][:, 0] - stata_states["f_filt"].to_numpy())))
    smth_err_st = float(np.max(np.abs(o_st["a_smooth"][:, 0] - stata_states["f_smooth"].to_numpy())))

    assert (
        ll_err_sm < 1e-11
        and ll_err_c < 1e-11
        and filt_err_sm < 1e-12
        and smth_err_sm < 1e-12
        and smth_err_c < 1e-12
        and ll_err_st < 1e-11
        and filt_err_st < 1e-12
        and smth_err_st < 1e-12
    ), (
        f"Parity failure: sm=({ll_err_sm:.2e}, {filt_err_sm:.2e}, {smth_err_sm:.2e}), "
        f"c=({ll_err_c:.2e}, {smth_err_c:.2e}), "
        f"stata=({ll_err_st:.2e}, {filt_err_st:.2e}, {smth_err_st:.2e})"
    )


def test_ragged_edge_and_missing_observations_parity() -> None:
    """Verify exact univariate missing-observation parity on real ragged edge + full missing month."""
    df = pd.read_csv(REPO_ROOT / "data" / "coincident_panel.csv")
    cols = ["z_INDPRO", "z_PAYEMS", "z_RPI", "z_CMRMTSPL"]
    Y_miss = df[cols].to_numpy(dtype=np.float64).copy()
    assert np.isnan(Y_miss[-1, 3]), "Expected natural trailing FRED CMRMTSPL ragged-edge NaN"
    # Add scattered missing indicators + one completely missing month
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
    res_m = mod_m.smooth(fit_res.params)
    prm_m = _extract_ssm(mod_m, res_m)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prob = write_problem_bin(tdp / "miss.bin", Y_miss, [prm_m], mode=0)
        oa, oc = tdp / "oa.bin", tdp / "oc.bin"
        subprocess.run([str(ARM64), str(prob), str(oa)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(prob), str(oc)], check=True, capture_output=True)
        o_arm = read_mode0_output(oa)
        o_c = read_mode0_output(oc)

    expected_obs = int(np.sum(~np.isnan(Y_miss)))
    ll_err_sm = abs(o_arm["loglik"] - float(res_m.llf))
    ll_err_c = abs(o_arm["loglik"] - o_c["loglik"])
    filt_err = float(np.max(np.abs(o_arm["a_filt"] - res_m.filtered_state.T)))
    smth_err = float(np.max(np.abs(o_arm["a_smooth"] - res_m.smoothed_state.T)))

    assert (
        o_arm["n_obs"] == expected_obs
        and ll_err_sm < 1e-11
        and ll_err_c < 1e-11
        and filt_err < 1e-12
        and smth_err < 1e-12
    ), f"Missing-data parity breach: n_obs={o_arm['n_obs']}/{expected_obs}, ll={ll_err_sm:.2e}, filt={filt_err:.2e}, smth={smth_err:.2e}"


def test_unobserved_components_gdpc1_llt_and_cpiaucsl_ll() -> None:
    """Verify odd (m=1) and even (m=2) state dimensions on real FRED GDPC1 & CPIAUCSL."""
    gdp = pd.read_csv(REPO_ROOT / "data" / "gdpc1_log.csv")["log100_GDPC1"].to_numpy(dtype=np.float64)
    cpi = pd.read_csv(REPO_ROOT / "data" / "cpiaucsl_log.csv")["log100_CPIAUCSL"].to_numpy(dtype=np.float64)

    uc_gdp = UnobservedComponents(gdp, level="local linear trend", loglikelihood_burn=0)
    uc_gdp.initialize_approximate_diffuse(1e6)
    uc_gdp.ssm.tolerance = 0.0
    res_gdp = uc_gdp.smooth(uc_gdp.fit(disp=False).params)
    prm_gdp = _extract_ssm(uc_gdp, res_gdp)

    uc_cpi = UnobservedComponents(cpi, level="local level", loglikelihood_burn=0)
    uc_cpi.initialize_approximate_diffuse(1e6)
    uc_cpi.ssm.tolerance = 0.0
    res_cpi = uc_cpi.smooth(uc_cpi.fit(disp=False).params)
    prm_cpi = _extract_ssm(uc_cpi, res_cpi)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        pg = write_problem_bin(tdp / "g.bin", gdp[:, None], [prm_gdp], mode=0)
        og = tdp / "og.bin"
        subprocess.run([str(ARM64), str(pg), str(og)], check=True, capture_output=True)
        o_gdp = read_mode0_output(og)

        pc = write_problem_bin(tdp / "c.bin", cpi[:, None], [prm_cpi], mode=0)
        oc = tdp / "oc.bin"
        subprocess.run([str(ARM64), str(pc), str(oc)], check=True, capture_output=True)
        o_cpi = read_mode0_output(oc)

    # Note: approximate diffuse P1 = 1e6 has ~1e-10 numerical conditioning at t=0
    assert (
        abs(o_gdp["loglik"] - float(res_gdp.llf)) < 1e-9
        and float(np.max(np.abs(o_gdp["a_filt"] - res_gdp.filtered_state.T))) < 1e-9
        and float(np.max(np.abs(o_gdp["a_smooth"] - res_gdp.smoothed_state.T))) < 1e-9
        and abs(o_cpi["loglik"] - float(res_cpi.llf)) < 1e-9
        and float(np.max(np.abs(o_cpi["a_filt"] - res_cpi.filtered_state.T))) < 1e-9
        and float(np.max(np.abs(o_cpi["a_smooth"] - res_cpi.smoothed_state.T))) < 1e-9
    )


def test_mode1_batch_sweep_parity_vs_c() -> None:
    """Verify Mode 1 batch profile-likelihood sweep (200 evals) matches clang -O3 to <1e-11."""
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
    P10 = solve_discrete_lyapunov(T0, Q0)

    n_evals = 200
    grid = []
    for k in range(n_evals):
        Zk = Z0.copy()
        Zk[:, 0] *= 1.0 + 0.06 * math.sin(2.0 * math.pi * k / n_evals)
        Tk = T0.copy()
        Tk[0, 0] = max(-0.85, min(0.85, phi1 + 0.1 * math.cos(2.0 * math.pi * k / n_evals)))
        grid.append(
            StateSpaceParams(Z=Zk, d=np.zeros(4), H=np.zeros(4), T_mat=Tk, c=np.zeros(6), Q_star=Q0, a1=np.zeros(6), P1=P10)
        )

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prob = write_problem_bin(tdp / "sweep.bin", Y_bal, grid, mode=1)
        oa, oc = tdp / "oa.bin", tdp / "oc.bin"
        subprocess.run([str(ARM64), str(prob), str(oa)], check=True, capture_output=True)
        subprocess.run([str(CBIN), str(prob), str(oc)], check=True, capture_output=True)
        o_arm = read_mode1_output(oa)
        o_c = read_mode1_output(oc)

    max_err = float(np.max(np.abs(o_arm["logliks"] - o_c["logliks"])))
    assert o_arm["n_evals"] == n_evals and max_err < 1e-11, f"Mode 1 sweep mismatch: max_err={max_err:.3e}"
