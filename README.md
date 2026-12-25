<p align="center">
  <img src="assets/header.jpg" alt="kalman-silicon — Raw ARM64 NEON State-Space Kalman Filter & Smoother" width="100%" />
</p>

# kalman-silicon

**Exact Univariate State-Space Kalman Filter, Durbin-Koopman Smoother, and Dynamic Factor Nowcasting in Raw ARM64 NEON Machine Code.**

`dist/kalman_arm64` is a **16,633-byte (16.2 KiB)** Apple Silicon Mach-O executable emitted directly from a pure-Python ARM64 instruction encoder (`silicon/build_kalman.py`). It uses **zero compiler, zero assembler, zero linker, zero `libc` calls, and zero `libm` calls** (`nm -u` is empty; all I/O runs via direct XNU `svc #0x80` traps; `ln(F_t)` is evaluated in-binary via a 128-bit NEON Estrin polynomial measured at **1.79 ULP**, `< 2 ULP` observed against 70-digit `Decimal.ln()`), with an inline SHA-256 `LC_CODE_SIGNATURE`. *(Per macOS Mach-O loader convention, the binary still declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` but resolves zero symbols from it.)*

It implements the **Koopman & Durbin (2000) univariate sequential Kalman filter** and **Durbin & Koopman (2012, §6.4.2) exact univariate state smoother** with **zero matrix inversions** — natively handling arbitrary missing observations and real-time ragged edges (`y_{t,i} = NaN`), and rejecting invalid innovation variances (`F_t <= 0`, `NaN`, or degenerate `F_t < 1e-15` with nonzero residual) with `-Inf` for safe MLE/MCMC optimization.

---

## U.S. Coincident Dynamic Factor & Apple M5 Max Throughput

<p align="center">
  <img src="assets/kalman_benchmark.png" alt="U.S. Coincident Dynamic Factor (1967-2026) and 4-Engine Batch Log-Likelihood Throughput on Apple M5 Max" width="100%" />
</p>

---

## Mathematical Verification & ~15-Digit Likelihood Parity

All numerical outputs are verified on public Federal Reserve Economic Data (**FRED**) against four independent oracles (full machine-readable receipts in [`benchmarks/results.json`](benchmarks/results.json)):
1. **Python `statsmodels.tsa.statespace`** (`DynamicFactor`, `UnobservedComponents`, `KalmanFilter`/`KalmanSmoother` with `tolerance=0.0`, `filter_univariate=True`)
2. **Strict IEEE-754 C Baseline** (`baselines/c/kalman_c.c`, compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`)
3. **Reassociated 2-Row NEON-Intrinsics C Baseline** (`baselines/c/kalman_c_simd.c`, compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, `<arm_neon.h>` + `restrict`, isolating reassociation/blocking from hand-encoded assembly)
4. **Saved StataNow 19.5 SE Receipt** (`dfactor` on the balanced 4-series panel; reproducible do-file in [`baselines/stata/verify_dfactor.do`](baselines/stata/verify_dfactor.do); Gate 4 verifies against the saved receipt `baselines/stata/stata_dfm_oracle.csv` & `stata_dfm_params.json`)

| Model & Dataset | Dimensions `(T, p, m)` | Oracle | `|Δ ln L|` | `max |Δ a_{t\|t}|` | `max |Δ a_{t\|T}|` | Notes |
|---|---:|---|---:|---:|---:|---|
| Coincident DFM (balanced FRED panel) | `(717, 4, 6)` | Strict C (`kalman_c`) | **`0.00e+00`** | `2.22e-16` | `7.11e-15` | Stationary (`< 1e-11`) |
| Coincident DFM (balanced FRED panel) | `(717, 4, 6)` | NEON-SIMD C (`kalman_c_simd`) | **`0.00e+00`** | **`0.00e+00`** | `1.33e-15` | Stationary (`< 1e-11`) |
| Coincident DFM (balanced FRED panel) | `(717, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`3.18e-12`** | **`2.22e-16`** | **`8.88e-16`** | ~15 digits on `ln L = -3,424` |
| Coincident DFM (balanced FRED panel) | `(717, 4, 6)` | Saved StataNow 19.5 SE (`dfactor`) | **`2.27e-12`** | `1.07e-14` | `3.55e-15` | Factor 1 receipt (`f_filt`, `f_smooth`) |
| Nov-2026 Ragged-Edge Nowcast (`CMRMTSPL` lag) | `(718, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`3.64e-12`** | **`2.22e-16`** | **`8.88e-16`** | 1 trailing `NaN` |
| Missing-Data Stress (9 `NaN`s incl. full month) | `(718, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`4.09e-12`** | **`2.22e-16`** | **`8.88e-16`** | Arbitrary missingness |
| U.S. Real GDP Local Linear Trend (`GDPC1`) | `(319, 1, 2)` | `statsmodels` (`UnobservedComponents`) | `3.15e-11` | `2.37e-11` | `3.85e-11` | Approx. diffuse `P_1 = 10^6 I` (`<= 3.85e-11`) |
| U.S. CPI Local Level (`CPIAUCSL`, odd `m=1`) | `(959, 1, 1)` | `statsmodels` (`UnobservedComponents`) | **`9.09e-13`** | **`0.00e+00`** | `1.46e-10` | 958 obs + Oct-2025 `NaN`; diffuse `P_1 = 10^6 I` |
| Synthetic 12-State System (Mode 0) | `(300, 6, 12)` | `statsmodels` (`KalmanSmoother`) | **`9.09e-13`** | `5.33e-15` | `5.33e-15` | Random stable `(T, Z)` + 2 CPI `NaN`s |
| Coincident DFM 2,000-eval Sweep (Mode 1) | `(717, 4, 6)` | Strict C / SIMD C / `statsmodels` | `2.27e-12` / `2.27e-12` / `1.68e-11` | — | — | Max `|Δ ln L|` across all 2,000 draws |
| Synthetic 12-State 500-eval Sweep (Mode 1) | `(300, 6, 12)` | Strict C / SIMD C / `statsmodels` | `2.73e-12` / `2.73e-12` / `1.36e-11` | — | — | Max `|Δ ln L|` across all 500 draws |
| In-Binary NEON Estrin `ln(F)` (`F ∈ [10⁻¹⁰, 10¹⁰]`) | `15,005` grid pts | 70-digit `Decimal.ln()` / `libm` | **`1.79 ULP`** (`< 2 ULP`) | — | — | `1.78e-15` max `|Δ ln L|` vs `libm` (`504` probes) |

---

## Performance Benchmarks (Apple M5 Max, Zero Extrapolation)

Every benchmark runs the **exact full evaluation count** on **identical parameter grids** across all four engines (no extrapolation). Native compute latency is measured inside each binary using Apple Silicon's `MRS CNTVCT_EL0` hardware counter converted to integer nanoseconds via `CNTFRQ_EL0`; end-to-end wall-clock latency is the median across repeated process invocations. All figures trace directly to [`benchmarks/results.json`](benchmarks/results.json):

| Workload | `kalman_arm64` (Raw ARM64) | `kalman_c_simd` (NEON-Intrinsics C) | `kalman_c` (Strict IEEE C) | `statsmodels` (Cython/BLAS) | ARM64 vs NEON-C | ARM64 vs Strict-C | ARM64 vs `statsmodels` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 0:** Single Filter + Smoother (`T=717, p=4, m=6`) | **126 µs** comp / 3.58 ms wall | 144 µs comp / 3.60 ms wall | 241 µs comp / 3.65 ms wall | **0.83 ms** state-only (`ssm.smooth`)<br>1.69 ms (`cov_type='none'`) | **1.14×** (comp) | **1.91×** (comp) | **6.57×** (state-only)<br>**13.39×** (`cov_type='none'`) |
| **Mode 1:** 2,000-eval Coincident DFM Sweep (`T=717, p=4, m=6`, 5 varied params + Lyapunov `P_1`) | **131.7 ms** (`15,185/s`)<br>136.5 ms wall | 153.0 ms (`13,072/s`)<br>158.1 ms wall | 332.1 ms (`6,021/s`)<br>337.1 ms wall | **848.6 ms** (`2,357/s`, `DynamicFactor`)<br>830.0 ms (`2,410/s`, `KalmanFilter`) | **1.16×** (comp) | **2.52×** (comp) | **6.44×** (`DynamicFactor`)<br>**6.30×** (`KalmanFilter`) |
| **Mode 1:** 500-eval Synthetic 12-State Sweep (`T=300, p=6, m=12`, random stable matrices) | **47.9 ms** (`10,431/s`)<br>52.9 ms wall | 64.2 ms (`7,794/s`)<br>68.9 ms wall | 131.5 ms (`3,803/s`)<br>136.7 ms wall | **288.8 ms** (`1,731/s`, `KalmanFilter`) | **1.34×** (comp) | **2.74×** (comp) | **6.03×** (comp) / **5.46×** (wall) |

**What this isolation experiment reveals:**
- **Raw ARM64 vs Strict IEEE-754 C (`kalman_c`):** Compiler-free `kalman_arm64` runs **`1.91×–2.74×`** faster than strict ordered-sum `clang -O3 -mcpu=native` while delivering **`6.03×–6.57×`** compute speedup over `statsmodels` Cython/BLAS (`13.39×` vs `mod.smooth(cov_type='none')`). *(Default `mod.smooth(params)` takes `16.28 ms` because it computes 14-parameter numerical-derivative covariances; it is excluded from headline ratios.)*
- **Raw ARM64 vs Reassociated NEON-Intrinsics C (`kalman_c_simd`):** After fixing the assembly-side microarchitectural handicaps documented in the audit receipt below (`eor.16b` false dependency serialization on Apple Silicon, top-tested loops, explicit `dup.2d`, narrow-store forwarding stalls, and out-of-line `_log_f64`), `kalman_arm64` leads `baselines/c/kalman_c_simd` (`clang -O3 -mcpu=native -lm`, strict IEEE-754, zero `-ffast-math`) by **`1.14×–1.34×`** (`1.18×–1.35×` in 15-trial interleaved benchmarks). Even when `kalman_c_simd` is additionally given the identical inlined Estrin `ln(F)` and matched 4-col/2x-k/4-acc blocking as a controlled sensitivity check, `kalman_arm64` still retains a modest **`1.07×–1.20×`** edge via zero-spill constant pinning (`v18..v31`) and explicit 2-`fdiv` pipeline overlap.
- **Process Launch Overhead:** On Mode 0, end-to-end wall time is dominated by ~3.5 ms macOS process launch + `mmap` + output write (`3.58 ms` ARM64 vs `3.60 ms` SIMD-C). Amortized across Mode 1 batch sweeps, process overhead drops to `3.5%` (DFM 2,000 evals) and `9.4%` (Synthetic 12-State 500 evals).

---

## Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

Audited on **Apple M5 Max** (Apple clang 21.0.0, `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, 15 interleaved trials per workload, median `CNTVCT_EL0` compute ms) to close the lower-tail (`< 0.95×`) assembly-handicap caveat:

| Audit Field | Value |
|---|---|
| **Prior Published Ratio (Apple M5)** | `0.579×` (`428.3 ms` ARM64 vs `248.0 ms` NEON-C on Mode 1 DFM 2,000-eval; `0.514×` on 12-state 500-eval) |
| **Pre-Fix Live Ratio (Apple M5 Max, 11 interleaved trials)** | `0.503×` (`305.838 ms` ARM64 vs `153.926 ms` NEON-C on DFM 2k; `0.471×` on 12-state 500-eval; `0.638×` on Mode 0) |
| **`c_ffast_math_check`** | **CLEAN** — `baselines/c/kalman_c_simd.c` compiles with strict IEEE-754 `-O3 -mcpu=native -Wall -Wextra -Werror -lm` (zero `-ffast-math` / `-Ofast`). Controlling `-fno-unroll-loops` changed C-SIMD by only `0.3%`, refuting the prior "LLVM unrolling" explanation. |
| **`asm_handicap_found`** | **YES (Case B — 5 fixable assembly-side handicaps in `silicon/build_kalman.py`):** (1) `eor.16b vX, vX, vX` does **not** break false rename dependencies on Apple Silicon (unlike x86 `pxor`), serializing consecutive tiles by **`2.1×–2.4×`** (`W=T*P` dropped `29.91 -> 12.72 ms` and `g=P*z_i` `65.66 -> 31.24 ms` from changing only `eor.16b` -> `movi.2d #0`); (2) top-tested loops (`cmp; b.lo; ...; b`) doubled branch overhead vs bottom-tested (`g=P*z_i` dropped `31.24 -> 18.36 ms`); (3) explicit `dup.2d` instead of native indexed-element NEON (`fmla/fmls/fmul Vd, Vn, Vm[lane]`); (4) narrow 64-bit `stp d`/`str d` writes to `g` and `P` followed by 128-bit `ldr q`/`ldp q` reads (store-to-load forwarding stalls; fixed via `faddp.2d` + `str q` and 128-bit `ldr q` of `K`); (5) out-of-line branching `_log_f64` (`bl` call, data-dependent `b.le`, `umov+fmov` cross-domain stalls, serialized behind `1/F`; fixed by inlining bit-exact branchless `fcsel`+`cinc` Estrin `ln(F)` with constants pinned in `v18..v31` and `u=(m-1)/(m+1)` overlapped across `P -= K*g^T`). |
| **Post-Fix Live `arm64_ms` (DFM 2,000-eval, 15 interleaved)** | **`125.492 ms`** (min `124.579 ms`, IQR `5.102 ms`; Mode 1 12-state: **`45.357 ms`**; Mode 0: **`121.71 µs`**) |
| **Post-Fix Live `fair_c_ms` (DFM 2,000-eval, 15 interleaved)** | **`147.856 ms`** repo `kalman_c_simd` (`libm log`) · **`133.760 ms`** sensitivity control `c_simd_matched_estrin` (identical inline Estrin `ln` + matched 4-col/2x-k/4-acc blocking) · `320.156 ms` strict scalar `kalman_c` |
| **Post-Fix `live_ratio` (`fair_c_ms / arm64_ms`)** | **`1.178×`** vs repo `kalman_c_simd` (**`1.066×`** vs Estrin+alg-matched C-SIMD) on DFM 2k · **`1.350×`** (**`1.204×`** vs Estrin+alg-matched) on 12-state 500-eval · **`1.158×`** (**`1.116×`** vs Estrin+alg-matched) on Mode 0 |
| **Verdict** | **CASE B HANDICAP FIXED — MODEST ARM64 WIN (`1.178×` vs repo fair NEON-C; `1.066×` when C also uses inline Estrin `ln` and matched blocking).** Strict IEEE-754 parity preserved (`0.00e+00` bit-exact `_log_f64` replica, `1.79 ULP`, `< 1e-11` across all 4 oracles, `scripts/verify.sh` 6/6 PASS). |

---

## Raw ARM64 + 128-Bit NEON Disassembly (`otool -tvj dist/kalman_arm64`)

Binary footprint: **16,633 bytes total** (`6,112 B` text / `1,528` instructions, `368 B` rodata, **140 NEON `.2d`/`.16b` SIMD opcodes / 239 total NEON+Q ops**, `0` `eor.16b`, `0` external symbols, `0` `mov x*, sp/xzr` instructions):

| Address | Machine Word | Disassembly | Kernel Role |
|---|---|---|---|
| `0x10000101c` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_open`/`SYS_mmap`/`SYS_write`/`SYS_exit`, 0 libc) |
| `0x100001374` | `d53be054` | `mrs x20, CNTVCT_EL0` | Zero-syscall Apple Silicon hardware counter |
| `0x100001b54` | `1e692120` | `fcmp d9, d9` | IEEE-754 `NaN` self-comparison for ragged-edge detection |
| `0x100001b58` | `540023e6` | `b.vs 0x100001fd4` | Branch on unordered (`VS`) to missing-observation skip |
| `0x100001c0c` | `6f00e400` | `movi.2d v0, #0000000000000000` | True Apple Silicon dependency-breaking zeroing idiom |
| `0x100001c30` | `4e61cc40` | `fmla.2d v0, v2, v1` | 2-row x 4-col shared-`z_i` NEON `g = P * z_i` mat-vec product |
| `0x100001c74` | `6e63d400` | `faddp.2d v0, v0, v3` | Dual-row horizontal reduction into 128-bit `Q0` for stall-free `str q0` |
| `0x100001d98` | `1e6ecc0e` | `fcsel d14, d0, d14, gt` | Branchless `m > sqrt(2)` range reduction inside inlined Estrin `ln(F_t)` |
| `0x100001dc4` | `4fcb9042` | `fmul.2d v2, v2, v11[0]` | Indexed-element NEON Kalman gain `K = g * (1 / F)` (zero `dup.2d`) |
| `0x100001dd0` | `4fc91043` | `fmla.2d v3, v2, v9[0]` | Fused indexed-element NEON state update `a <- a + K * v` |
| `0x100001e78` | `4fc05086` | `fmls.2d v6, v4, v0[0]` | 2-row x 4-col indexed NEON rank-1 covariance downdate `P <- P - K * g^T` |
| `0x100001e84` | `4fc05890` | `fmls.2d v16, v4, v0[1]` | Concurrent second row using high lane `v0[1]` (`K[r+1]`) |
| `0x100001f50` | `4fc31364` | `fmla.2d v4, v27, v3[0]` | Register-pinned (`v26..v30`) inlined NEON Estrin `ln(F_t)` (`1.79 ULP`, 0 `libm`) |
| `0x100002218` | `4fc11040` | `fmla.2d v0, v2, v1[0]` | 2-row x 4-col, 2x `k`-unrolled indexed NEON `W = T * P` GEMM |
| `0x100002444` | `4e62cc20` | `fmla.2d v0, v1, v2` | 4-accumulator dual-`j` shared-`W` symmetric `P_{t+1} = W * T^T + Q*` GEMM |

---

## Primary-Source FRED Datasets (`data/manifest.json`)

All datasets are fetched from the Federal Reserve Bank of St. Louis (**FRED**) with LF-normalized CSVs and full SHA-256 checksums tracked in [`data/manifest.json`](data/manifest.json):

| FRED Series | Description & Units | Frequency | Valid Obs | Date Span | Role |
|---|---|---|---:|---|---|
| `INDPRO` | Industrial Production: Total Index (`2022=100`, SA) | Monthly | 1,295 | `1919-01` .. `2026-11` | Coincident Indicator #1 |
| `PAYEMS` | All Employees, Total Nonfarm (Thousands, SA) | Monthly | 1,055 | `1939-01` .. `2026-11` | Coincident Indicator #2 (payroll count) |
| `RPI` | Real Personal Income (Chained 2017 $, SAAR) | Monthly | 815 | `1959-01` .. `2026-11` | Coincident Indicator #3 (total income incl. transfers) |
| `CMRMTSPL` | Real Mfg. & Trade Industries Sales (Chained 2017 $, SA) | Monthly | 718 | `1967-01` .. `2026-10` | Coincident Indicator #4 (1-mo release lag -> ragged edge) |
| `USREC` | NBER Based Recession Indicators (+1 / 0) | Monthly | 2,064 | `1854-12` .. `2026-11` | Official NBER recession shading |
| `GDPC1` | Real Gross Domestic Product (Chained 2017 $, SAAR) | Quarterly | 319 | `1947-01` .. `2026-07` | Local Linear Trend verification (`m=2`) |
| `CPIAUCSL` | Consumer Price Index, All Urban (`1982-84=100`, SA) | Monthly | 958 (`959` rows) | `1947-01` .. `2026-11` | Local Level verification (`m=1`); **Oct 2025 preserved as `NaN`** |

### Data Provenance Notes
- **Coincident Panel vs. Stock & Watson (1989):** Our 4-series coincident panel follows the Commerce-Department / Conference-Board FRED variant (`INDPRO`, `PAYEMS`, `RPI`, `CMRMTSPL`) within the Stock & Watson (1989) DFM framework. It differs from Stock & Watson's original specification in two respects: we use total nonfarm payrolls (`PAYEMS`) rather than employee-hours, and total real personal income (`RPI`) rather than personal income less transfer payments (`W875RX1`). Because total `RPI` includes large countercyclical transfer surges (notably the 2020–2021 CARES Act and ARPA stimulus spikes during pandemic contractions), its estimated loading on the common cyclical factor is slightly negative (`-0.063`, recorded in `baselines/stata/stata_dfm_params.json`).
- **October 2025 CPI Calendar Gap:** BLS did not publish October 2025 CPI due to the 2025 federal funding lapse. `data/cpiaucsl_log.csv` and `data/cpiaucsl_y.bin` preserve `2025-10-01` as a missing (`NaN`) row (`T=959` calendar months, `958` valid observations) so the Kalman filter maintains exact 1-month state transitions rather than compressing September–November into a single step.
- **Latest-Vintage Nowcast:** The November 2026 ragged-edge nowcast reflects latest-vintage FRED releases (`2026-12-24`) rather than historical ALFRED real-time data vintages.

### References
- Koopman, S. J., & Durbin, J. (2000). *Fast filtering and smoothing for multivariate state space models*. Journal of Time Series Analysis, 21(3), 281–296.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Stock, J. H., & Watson, M. W. (1989). *New Indexes of Coincident and Leading Economic Indicators*. NBER Macroeconomics Annual, 4, 351–394.

---

## Reproducibility & Local 6-Gate Verification

```bash
# Run all 6 mandatory local verification gates (build ARM64 + strict C + SIMD C,
# Mach-O hygiene, SHA-256 data check, statsmodels/C/Stata receipt parity + edge-case tests,
# ruff lint, and zero-spend CI guard):
./scripts/verify.sh

# Refresh live FRED data from St. Louis Fed (optional; add --local to rebuild from data/raw):
python3 scripts/fetch_fred_data.py

# Re-run full 4-engine Apple Silicon benchmarks and regenerate assets/kalman_benchmark.png:
uv run --with statsmodels --with numpy --with pandas --with scipy --with matplotlib \
  python3 scripts/benchmark_and_plot.py

# Re-run the StataNow 19.5 SE balanced-panel oracle from the repository root (requires Stata):
stata-se -b do baselines/stata/verify_dfactor.do
```

---

## Scope, Limitations & Where We Lose

Transparency matters as much as speed. `kalman-silicon` is engineered specifically for **small-to-medium linear Gaussian state-space models** with diagonal observation noise covariance $H = \operatorname{diag}(h_1, \dots, h_p)$.

Where `kalman-silicon` is **not** the right tool and where other implementations compete closely or beat us:
1. **Narrow Margin Against Fully Matched SIMD C/Rust:** Once `kalman_c_simd` is also given the identical inlined Estrin `ln(F)` and 4-col/2x-k/4-acc blocking, the speedup narrows to **`1.07×–1.20×`** (`1.18×–1.35×` against the repo's standard `libm log` NEON-C baseline). For production systems needing cross-platform portability or multi-core parallelism, Rust/C with `<arm_neon.h>` captures ~85–95% of the gain with far lower maintenance cost.
2. **Single-Evaluation Wall Time:** Calling `kalman_arm64` once via `subprocess` pays ~3.5 ms of macOS process spawn and file I/O overhead on top of 0.12 ms of compute (`3.58 ms` ARM64 vs `3.60 ms` SIMD-C). Real wins over in-process Cython/BLAS require amortizing launch overhead across Mode 1 parameter sweeps.
3. **No Smoothed/Filtered State Covariances Output:** Mode 0 outputs filtered and smoothed state means ($a_{t|t}, a_{t|T}$), innovations ($v_{t,i}$), and innovation variances ($F_{t,i}$), but does **not** store or output smoothed state covariance matrices ($P_{t|T}$) or confidence intervals.
4. **No Steady-State Kalman Gain Shortcut:** Every time step executes the full covariance prediction and rank-1 downdate without checking for Riccati steady-state convergence (`tolerance=0.0` exact recursion).
5. **High-Dimensional Factor Panels & Non-Diagonal $H$:** For large observation panels (e.g., FRED-MD with 120+ indicators), collapsed-observation methods (Jungbacker & Koopman 2015) and dense BLAS/LAPACK are architecturally better suited than scalar-loop univariate updates. For non-diagonal $H$, a one-time full-matrix Cholesky/LDL whitening works only on complete observations; under arbitrary missingness, whitening must be applied per observed submatrix $H_{t,\text{obs}}$ with the corresponding log-determinant Jacobian term.
6. **Exact Diffuse Initialization, Time-Varying Matrices, & Platform Scope:** `kalman_arm64` supports stationary/known initialization and approximate diffuse initialization (e.g., $P_1 = 10^6 I$, verified to `<= 1.46e-10` on CPI smoothing), not the exact two-matrix diffuse recursion $(P_{*,t}, P_{\infty,t})$. System matrices are time-invariant within an evaluation, and the binary targets macOS ARM64 Mach-O (Apple Silicon M1–M5) exclusively.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (kalman-silicon, post Dec 25, 2026 M5 Max lower-tail audit):** **Modest raw ARM64 win (`1.18×` vs repo fair NEON-C / `1.07×` vs Estrin+alg-matched NEON-C on DFM 2k; `1.35×` / `1.20×` on 12-state), but Rust / C (LLVM) with explicit NEON intrinsics remains the pragmatic default for portable production code.** The prior `0.58×` loss was **not** LLVM scheduling superiority — it was a fixable assembly-side handicap (`eor.16b` false rename dependency serialization on Apple Silicon + top-tested loops + `dup.2d` + store-forwarding + out-of-line `_log_f64`). Removing those handicaps accelerated `kalman_arm64` by `2.4×–3.0×`, edging even fully matched Clang `-O3 -mcpu=native` via zero-spill register pinning (`v18..v31`) and explicit 2-`fdiv` overlap. Still, because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) / C captures ~85%–94% of the raw ASM throughput with compile-time safety, `x86_64`/Linux portability, and trivial multi-core scaling, raw machine code here is best justified for tight zero-dependency embedded kernels rather than general econometrics software.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Repo Fair NEON-C / LLVM (`-O3 -mcpu=native`, `libm log`) | Strict IEEE-754 C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`2,000-eval Coincident DFM Sweep (T=717, p=4, m=6)`, 15 interleaved trials) | **`125.5 ms`** (`1.00×`) | `147.9 ms` (**`1.18×`**; `133.8 ms` / **`1.07×`** with inline Estrin `ln` + matched blocking) | `320.2 ms` (`2.55×`) | `830.0 ms` (`6.3×` vs `statsmodels` `KalmanFilter` in `results.json`) |
| **Binary Footprint & Imports** | **`16,633 B`**, `239` NEON/Q ops, **`0` libc/libm imports** | `34,208 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — see [`LICENSE`](LICENSE).
