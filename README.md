<p align="center">
  <img src="assets/header.jpg" alt="kalman-silicon — Raw ARM64 NEON State-Space Kalman Filter & Smoother" width="100%" />
</p>

# kalman-silicon

**Exact Univariate State-Space Kalman Filter, Durbin-Koopman Smoother, and Dynamic Factor Nowcasting in Raw ARM64 NEON Machine Code.**

`dist/kalman_arm64` is a **16,633-byte (16.2 KiB)** Apple Silicon Mach-O executable emitted directly from a pure-Python ARM64 instruction encoder (`silicon/build_kalman.py`). It uses **zero compiler, zero assembler, zero linker, zero `libc` calls, and zero `libm` calls** (`nm -u` is empty; all I/O runs via direct XNU `svc #0x80` traps; `ln(F_t)` is evaluated in-binary via a 128-bit NEON Estrin polynomial measured at **1.79 ULP**, `< 2 ULP` observed against 70-digit `Decimal.ln()`), with an inline SHA-256 `LC_CODE_SIGNATURE`. *(Per macOS Mach-O loader convention, the binary still declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` but resolves zero symbols from it.)*

It implements the **Koopman & Durbin (2000) univariate sequential Kalman filter** and **Durbin & Koopman (2012, §6.4.2) exact univariate state smoother** with **zero matrix inversions** — natively handling arbitrary missing observations and real-time ragged edges (`y_{t,i} = NaN`), and rejecting invalid innovation variances (`F_t <= 0`, `NaN`, or degenerate `F_t < 1e-15` with nonzero residual) with `-Inf` for safe MLE/MCMC optimization.

---

## U.S. Coincident Dynamic Factor & Apple M5 Throughput

<p align="center">
  <img src="assets/kalman_benchmark.png" alt="U.S. Coincident Dynamic Factor (1967-2026) and 4-Engine Batch Log-Likelihood Throughput on Apple M5" width="100%" />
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
| Synthetic 12-State System (Mode 0) | `(300, 6, 12)` | `statsmodels` (`KalmanSmoother`) | **`0.00e+00`** | `3.89e-15` | `6.22e-15` | Random stable `(T, Z)` + 2 CPI `NaN`s |
| Coincident DFM 2,000-eval Sweep (Mode 1) | `(717, 4, 6)` | Strict C / SIMD C / `statsmodels` | `2.27e-12` / `1.68e-11` | — | — | Max `|Δ ln L|` across all 2,000 draws |
| Synthetic 12-State 500-eval Sweep (Mode 1) | `(300, 6, 12)` | Strict C / SIMD C / `statsmodels` | `2.73e-12` / `1.82e-12` / `1.36e-11` | — | — | Max `|Δ ln L|` across all 500 draws |
| In-Binary NEON Estrin `ln(F)` (`F ∈ [10⁻¹⁰, 10¹⁰]`) | `15,005` grid pts | 70-digit `Decimal.ln()` / `libm` | **`1.79 ULP`** (`< 2 ULP`) | — | — | `1.78e-15` max `|Δ ln L|` vs `libm` (`504` probes) |

---

## Performance Benchmarks (Apple M5, Zero Extrapolation)

Every benchmark runs the **exact full evaluation count** on **identical parameter grids** across all four engines (no extrapolation). Native compute latency is measured inside each binary using Apple Silicon's `MRS CNTVCT_EL0` hardware counter (**24 MHz clock, ~41.7 ns tick resolution**, converted to integer nanoseconds via `CNTFRQ_EL0`); end-to-end wall-clock latency is the median across repeated process invocations. All figures trace directly to [`benchmarks/results.json`](benchmarks/results.json):

| Workload | `kalman_arm64` (Raw ARM64) | `kalman_c_simd` (NEON-Intrinsics C) | `kalman_c` (Strict IEEE C) | `statsmodels` (Cython/BLAS) | ARM64 vs NEON-C | ARM64 vs Strict-C | ARM64 vs `statsmodels` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 0:** Single Filter + Smoother (`T=717, p=4, m=6`) | **301 µs** comp / 4.27 ms wall | **189 µs** comp / 3.97 ms wall | 323 µs comp / 4.19 ms wall | **1.19 ms** state-only (`ssm.smooth`)<br>2.46 ms (`cov_type='none'`) | **0.63×** (comp) | **1.07×** (comp) | **3.97×** (state-only)<br>**8.20×** (`cov_type='none'`) |
| **Mode 1:** 2,000-eval Coincident DFM Sweep (`T=717, p=4, m=6`, 5 varied params + Lyapunov `P_1`) | **428.3 ms** (`4,670/s`)<br>433.7 ms wall | **248.0 ms** (`8,066/s`)<br>253.6 ms wall | 709.8 ms (`2,818/s`)<br>719.4 ms wall | **1,626.1 ms** (`1,230/s`, `DynamicFactor`)<br>1,815.0 ms (`1,102/s`, `KalmanFilter`) | **0.58×** (comp) | **1.66×** (comp) | **3.80×** (`DynamicFactor`)<br>**4.24×** (`KalmanFilter`) |
| **Mode 1:** 500-eval Synthetic 12-State Sweep (`T=300, p=6, m=12`, random stable matrices) | **324.4 ms** (`1,541/s`)<br>336.9 ms wall | **166.7 ms** (`3,000/s`)<br>178.7 ms wall | 311.0 ms (`1,608/s`)<br>323.8 ms wall | **637.7 ms** (`784/s`, `KalmanFilter`) | **0.51×** (comp) | **0.96×** (comp) | **1.97×** (comp) / **1.89×** (wall) |

**What this isolation experiment reveals:**
- **Raw ARM64 vs Strict IEEE-754 C (`kalman_c`):** Compiler-free `kalman_arm64` matches or beats strict ordered-sum `clang -O3` (`0.96×–1.66×` compute) while delivering `1.97×–4.24×` speedup over `statsmodels` Cython/BLAS (`3.97×` vs state-only `ssm.smooth`, `8.20×` vs `mod.smooth(cov_type='none')`). *(Note: default `mod.smooth(params)` takes `23.15 ms` because it computes 14-parameter numerical-derivative covariances; it is excluded from headline ratios.)*
- **Raw ARM64 vs Reassociated NEON-Intrinsics C (`kalman_c_simd`):** Giving `clang -O3` the same 2-row blocking, `restrict` aliasing guarantees, and `<arm_neon.h>` FP64 reassociation runs **1.6×–1.9× faster than our hand-encoded binary** (`0.51×–0.63×` ratio). The compiler's out-of-order instruction scheduling, register renaming, and loop unrolling outperform unscheduled hand-emitted AArch64 — proving that reassociation + blocking (not bypassing the compiler) drives the win over strict C.
- **Process Launch Overhead:** On Mode 0, end-to-end wall time is dominated by ~4.0 ms macOS process launch + `mmap` + output write, where both C binaries edge `kalman_arm64` (`3.97 ms` / `4.19 ms` vs `4.27 ms`). Amortized across Mode 1 batch sweeps, process overhead drops to `1.2%` (DFM 2,000 evals) and `3.7%` (Synthetic 12-State 500 evals).

---

## Raw ARM64 + 128-Bit NEON Disassembly (`otool -tvj dist/kalman_arm64`)

Binary footprint: **16,633 bytes total** (`5,680 B` text / `1,420` instructions, `368 B` rodata, **107 NEON `.2d`/`.16b` SIMD opcodes**, `0` external symbols, `0` `mov x*, sp/xzr` instructions):

| Address | Machine Word | Disassembly | Kernel Role |
|---|---|---|---|
| `0x10000101c` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_open`/`SYS_mmap`/`SYS_write`/`SYS_exit`, 0 libc) |
| `0x100001374` | `d53be054` | `mrs x20, CNTVCT_EL0` | Zero-syscall Apple Silicon hardware counter (24 MHz, ~41.7 ns tick) |
| `0x10000195c` | `4e63cce4` | `fmla.2d v4, v7, v3` | 128-bit NEON Estrin degree-19 `ln(F_t)` polynomial (0 `libm`, `1.79 ULP` max) |
| `0x100001974` | `6e66dcc7` | `fmul.2d v7, v6, v6` | Vectorized `s^4 = s^2 * s^2` inside `_log_f64` |
| `0x1000019f0` | `7e70d800` | `faddp.2d d0, v0` | Pairwise horizontal FP64 reduction of 128-bit accumulator |
| `0x100001bd0` | `1e692120` | `fcmp d9, d9` | IEEE-754 `NaN` self-comparison for ragged-edge detection |
| `0x100001bd4` | `54001c86` | `b.vs 0x100001f64` | Branch on unordered (`VS`) to missing-observation skip |
| `0x100001ca0` | `4e61cc40` | `fmla.2d v0, v2, v1` | 2-row shared-`z_i` NEON `g = P * z_i` mat-vec product |
| `0x100001de4` | `6e64dc42` | `fmul.2d v2, v2, v4` | Fused NEON univariate Kalman gain `K = g * (1 / F)` |
| `0x100001df0` | `4e65cc43` | `fmla.2d v3, v2, v5` | Fused NEON state update `a <- a + K * v` |
| `0x100001e64` | `4ee2cc86` | `fmls.2d v6, v4, v2` | 2-row x 4-col NEON rank-1 covariance downdate `P <- P - K * g^T` |
| `0x100001e78` | `4ee3ccb1` | `fmls.2d v17, v5, v3` | Second concurrent row `fmls.2d` sharing `g` loads across FMA pipes |
| `0x1000022b8` | `4e66cca0` | `fmla.2d v0, v5, v6` | Dual-`j` shared-`W` symmetric `P_{t+1} = W * T^T + Q*` prediction GEMM |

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

Where `kalman-silicon` is **not** the right tool and where other implementations beat us:
1. **Compiler-Scheduled SIMD C Wins Raw Throughput:** As demonstrated directly in the benchmark table above, giving `clang -O3` the same 2-row blocking and `<arm_neon.h>` reassociation (`baselines/c/kalman_c_simd.c`) runs **1.6×–1.9× faster** than our hand-encoded ARM64 binary on Apple M5.
2. **Single-Evaluation Wall Time:** Calling `kalman_arm64` once via `subprocess` pays ~4.0 ms of macOS process spawn and file I/O overhead on top of 0.30 ms of compute, and both C binaries (`3.97 ms` / `4.19 ms`) beat `kalman_arm64` (`4.27 ms`) on Mode 0 wall time. Real wins over in-process Cython/BLAS require amortizing launch overhead across Mode 1 parameter sweeps.
3. **No Smoothed/Filtered State Covariances Output:** Mode 0 outputs filtered and smoothed state means ($a_{t|t}, a_{t|T}$), innovations ($v_{t,i}$), and innovation variances ($F_{t,i}$), but does **not** store or output smoothed state covariance matrices ($P_{t|T}$) or confidence intervals.
4. **No Steady-State Kalman Gain Shortcut:** Every time step executes the full covariance prediction and rank-1 downdate without checking for Riccati steady-state convergence (`tolerance=0.0` exact recursion).
5. **High-Dimensional Factor Panels & Non-Diagonal $H$:** For large observation panels (e.g., FRED-MD with 120+ indicators), collapsed-observation methods (Jungbacker & Koopman 2015) and dense BLAS/LAPACK are architecturally better suited than scalar-loop univariate updates. For non-diagonal $H$, a one-time full-matrix Cholesky/LDL whitening works only on complete observations; under arbitrary missingness, whitening must be applied per observed submatrix $H_{t,\text{obs}}$ with the corresponding log-determinant Jacobian term.
6. **Exact Diffuse Initialization, Time-Varying Matrices, & Platform Scope:** `kalman_arm64` supports stationary/known initialization and approximate diffuse initialization (e.g., $P_1 = 10^6 I$, verified to `<= 1.46e-10` on CPI smoothing), not the exact two-matrix diffuse recursion $(P_{*,t}, P_{\infty,t})$. System matrices are time-invariant within an evaluation, and the binary targets macOS ARM64 Mach-O (Apple Silicon M1–M5) exclusively.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (kalman-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is strictly better here (`0.58×` vs matched NEON-C / LLVM).** Clear LLVM win: matched NEON-C is 1.73× faster than raw ASM (248 vs 428 ms; 1.95× on 12-state) because Clang aggressively unrolls & pipelines small fixed-size matrix products. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers faster execution, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Strict IEEE-754 C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`2,000-eval Coincident DFM Sweep (T=717, p=4, m=6)`) | **`428.3 ms`** (`1.00×`) | `248.0 ms` (**`0.58×`**) | `709.8 ms` (`1.66×`) | 1,815.0 ms (`4.2×` vs statsmodels KalmanFilter) |
| **Binary Footprint & Imports** | **`16,633 B`**, `179` NEON/Q ops, **`0` libc/libm imports** | `34,208 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — see [`LICENSE`](LICENSE).
