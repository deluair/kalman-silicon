<p align="center">
  <img src="assets/header.jpg" alt="kalman-silicon — Raw ARM64 NEON State-Space Kalman Filter & Smoother" width="100%" />
</p>

# kalman-silicon

**Exact Univariate State-Space Kalman Filter, Durbin-Koopman Smoother, and Dynamic Factor Nowcasting in Raw ARM64 NEON Machine Code.**

`dist/kalman_arm64` is a **16,633-byte (16.2 KiB)** standalone Apple Silicon Mach-O executable emitted directly from a pure-Python ARM64 instruction encoder (`silicon/build_kalman.py`). It uses **zero compiler, zero assembler, zero linker, zero `libc`, and zero `libm`** (`nm -u` is empty; all I/O runs via direct XNU `svc #0x80` traps; `ln(F_t)` is evaluated in-binary via a 128-bit NEON Estrin polynomial accurate to `< 1 ULP`), with an inline SHA-256 `LC_CODE_SIGNATURE`.

It implements the **Koopman & Durbin (2000) univariate sequential Kalman filter** and **Durbin & Koopman (2012, §6.4.2) exact univariate state smoother** with **zero matrix inversions** — natively handling arbitrary missing observations and real-time ragged edges (`y_{t,i} = NaN`), serving both real-time macroeconomic nowcasting and high-throughput MLE/MCMC likelihood inner loops.

---

## Live U.S. Macroeconomic Nowcast & Apple M5 Throughput

<p align="center">
  <img src="assets/kalman_benchmark.png" alt="Stock-Watson Coincident Dynamic Factor (1967-2026) and Batch Log-Likelihood Throughput on Apple M5" width="100%" />
</p>

---

## Class A Verification & 17-Digit Parity

All numerical outputs are verified on real public Federal Reserve Economic Data (**FRED**) against three independent oracles:
1. **Python `statsmodels.tsa.statespace`** (`DynamicFactor`, `UnobservedComponents`, `KalmanFilter` with `tolerance=0.0`, `filter_univariate=True`)
2. **Matched-Algorithm C Baseline** (`baselines/c/kalman_c.c`, compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`)
3. **Live StataNow 19.5 SE** (`dfactor` run natively on Apple Silicon macOS; reproducible do-file in [`baselines/stata/verify_dfactor.do`](baselines/stata/verify_dfactor.do))

| Model & Real FRED Dataset | Dimensions `(T, p, m)` | Oracle | `|Δ ln L|` | `max |Δ a_{t\|t}|` | `max |Δ a_{t\|T}|` | Parity Class |
|---|---:|---|---:|---:|---:|---|
| Stock-Watson Coincident DFM (balanced) | `(717, 4, 6)` | `clang -O3 -mcpu=native` | **`0.00e+00`** | `2.66e-15` | `7.11e-15` | **Class A** |
| Stock-Watson Coincident DFM (balanced) | `(717, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`3.18e-12`** | **`2.22e-16`** | **`8.88e-16`** | **Class A** |
| Stock-Watson Coincident DFM (balanced) | `(717, 4, 6)` | **StataNow 19.5 SE** (`dfactor`) | **`2.27e-12`** | **`1.07e-14`** | **`3.55e-15`** | **Class A** |
| Real-Time Nov-2026 Ragged-Edge Nowcast (`CMRMTSPL` lag) | `(718, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`3.64e-12`** | **`2.22e-16`** | **`8.88e-16`** | **Class A** |
| Missing-Data Stress (9 `NaN`s incl. full missing month) | `(718, 4, 6)` | `statsmodels` (`DynamicFactor`) | **`4.09e-12`** | **`2.22e-16`** | **`8.88e-16`** | **Class A** |
| U.S. Real GDP Local Linear Trend (`GDPC1`, diffuse `1e6`) | `(319, 1, 2)` | `statsmodels` (`UnobservedComponents`) | `3.15e-11` | `2.37e-11` | `3.85e-11` | **Class A** |
| U.S. CPI Local Level (`CPIAUCSL`, odd `m=1`, diffuse `1e6`) | `(958, 1, 1)` | `statsmodels` (`UnobservedComponents`) | **`1.02e-12`** | `5.68e-14` | `1.46e-10` | **Class A** |
| DSGE-Scale 12-State System (500-eval sweep) | `(300, 6, 12)` | `statsmodels` / `clang -O3` | **`9.09e-13`** | — | `2.73e-12` (max sweep) | **Class A** |
| In-Binary NEON Estrin `ln(F)` (`F ∈ [10⁻¹⁰, 10¹⁰]`) | `81` grid pts | IEEE-754 `math.log` / `libm` | **`< 1e-13`** | — | — | **Class A** |

---

## Performance Benchmarks (Apple M5)

Both **compute-only** latency (measured directly inside each native binary via hardware `MRS CNTVCT_EL0` at 1 ns resolution) and **end-to-end process wall-clock** latency (median across repeated runs) are reported from [`benchmarks/results.json`](benchmarks/results.json):

| Workload | `kalman_arm64` Compute | `kalman_arm64` Wall | `clang -O3` Compute | `clang -O3` Wall | `statsmodels` (Cython/BLAS) | Speedup vs `clang -O3` | Speedup vs `statsmodels` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 0:** Single Filter + Smoother (`T=717, p=4, m=6`) | **507 us** | 7.70 ms | 599 us | 7.27 ms | 42.14 ms | **1.18x** (compute) | **83.1x** (compute) |
| **Mode 1:** 2,000-eval DFM Sweep (`T=717, p=4, m=6`) | **682.7 ms** (`2,929/s`) | **691.5 ms** | 866.1 ms (`2,309/s`) | 875.1 ms | 1,997.4 ms (`1,001/s`) | **1.27x** (comp & wall) | **2.93x** (comp) / **2.89x** (wall) |
| **Mode 1:** 500-eval DSGE Sweep (`T=300, p=6, m=12`) | **285.8 ms** (`1,750/s`) | **292.7 ms** | 365.3 ms (`1,369/s`) | 374.1 ms | 660.0 ms (`758/s`) | **1.28x** (comp & wall) | **2.31x** (comp) / **2.25x** (wall) |

*(Note: For a single 507 us evaluation in Mode 0, end-to-end wall time is dominated by ~6.7 ms macOS process spawn + `mmap` + output file write. Amortized across MLE/MCMC batch sweeps in Mode 1, process overhead drops below 1.3%.)*

---

## Raw ARM64 + 128-Bit NEON Disassembly (`otool -tvj dist/kalman_arm64`)

Binary footprint: **16,633 bytes total** (`5,360 B` text / `1,340` instructions, `288 B` rodata, **107 NEON `.2d`/`.16b` SIMD opcodes**, `0` external symbols, `0` `mov x*, sp` instructions):

| Address | Machine Word | Disassembly | Kernel Role |
|---|---|---|---|
| `0x10000101c` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_open`/`SYS_mmap`/`SYS_write`/`SYS_exit`, 0 libc) |
| `0x10000132c` | `d53be054` | `mrs x20, CNTVCT_EL0` | Zero-syscall Apple Silicon hardware nanosecond counter |
| `0x10000184c` | `4e63cce4` | `fmla.2d v4, v7, v3` | 128-bit NEON Estrin degree-19 `ln(F_t)` polynomial (0 `libm`, `< 1 ULP`) |
| `0x100001864` | `6e66dcc7` | `fmul.2d v7, v6, v6` | Vectorized `s^4 = s^2 * s^2` inside `_log_f64` |
| `0x100001ac0` | `1e692120` | `fcmp d9, d9` | IEEE-754 `NaN` self-comparison for ragged-edge detection |
| `0x100001ac4` | `54001ae6` | `b.vs 0x100001e20` | Branch on unordered (`VS`) to zero-cost missing-observation skip |
| `0x100001b90` | `4e61cc40` | `fmla.2d v0, v2, v1` | 2-row shared-`z_i` NEON `g = P * z_i` mat-vec product |
| `0x100001ba0` | `7e70d800` | `faddp.2d d0, v0` | Pairwise horizontal FP64 reduction of 128-bit accumulator |
| `0x100001ca0` | `6e64dc42` | `fmul.2d v2, v2, v4` | Fused NEON univariate Kalman gain `K = g * (1 / F)` |
| `0x100001cac` | `4e65cc43` | `fmla.2d v3, v2, v5` | Fused NEON state update `a <- a + K * v` |
| `0x100001d20` | `4ee2cc86` | `fmls.2d v6, v4, v2` | 2-row x 4-col NEON rank-1 covariance downdate `P <- P - K * g^T` |
| `0x100001d34` | `4ee3ccb1` | `fmls.2d v17, v5, v3` | Second concurrent row `fmls.2d` sharing `g` loads across 4 FMA pipes |
| `0x100002174` | `4e66cca0` | `fmla.2d v0, v5, v6` | Dual-`j` shared-`W` symmetric `P_{t+1} = W * T^T + Q*` prediction GEMM |

---

## Primary-Source FRED Datasets (`data/manifest.json`)

All datasets are fetched live from the Federal Reserve Bank of St. Louis (**FRED**) with full SHA-256 checksums tracked in [`data/manifest.json`](data/manifest.json):

| FRED Series | Description | Frequency | Observations | Date Span | Role |
|---|---|---|---:|---|---|
| `INDPRO` | Industrial Production: Total Index | Monthly | 1,295 | `1919-01` .. `2026-11` | Stock-Watson Coincident #1 |
| `PAYEMS` | All Employees, Total Nonfarm | Monthly | 1,055 | `1939-01` .. `2026-11` | Stock-Watson Coincident #2 |
| `RPI` | Real Personal Income | Monthly | 815 | `1959-01` .. `2026-11` | Stock-Watson Coincident #3 |
| `CMRMTSPL` | Real Mfg. & Trade Industries Sales | Monthly | 718 | `1967-01` .. `2026-10` | Stock-Watson Coincident #4 (1-mo release lag -> real ragged edge) |
| `USREC` | NBER Based Recession Indicators | Monthly | 2,064 | `1854-12` .. `2026-11` | Official NBER recession shading |
| `GDPC1` | Real Gross Domestic Product | Quarterly | 319 | `1947-01` .. `2026-07` | Local Linear Trend verification (`m=2`) |
| `CPIAUCSL` | Consumer Price Index (All Urban) | Monthly | 958 | `1947-01` .. `2026-11` | Local Level verification (`m=1`) |

### References
- Koopman, S. J., & Durbin, J. (2000). *Fast filtering and smoothing for multivariate state space models*. Journal of Time Series Analysis, 21(3), 281–296.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Stock, J. H., & Watson, M. W. (1989). *New Indexes of Coincident and Leading Economic Indicators*. NBER Macroeconomics Annual, 4, 351–394.

---

## Reproducibility & Local 6-Gate Verification

```bash
# Run all 6 mandatory local verification gates (build, Mach-O hygiene, SHA-256 data check,
# statsmodels/clang/StataNow parity, ruff lint, and zero-spend CI guard):
./scripts/verify.sh

# Refresh live FRED data from St. Louis Fed (optional):
python3 scripts/fetch_fred_data.py

# Re-run full Apple Silicon benchmarks and regenerate assets/kalman_benchmark.png:
uv run --with statsmodels --with numpy --with pandas --with scipy --with matplotlib \
  python3 scripts/benchmark_and_plot.py
```

---

## Scope, Limitations & Where We Lose

Transparency matters as much as speed. `kalman-silicon` is engineered specifically for **small-to-medium linear Gaussian state-space models** (`m <= 32`, `p <= 32`) with diagonal observation noise covariance $H = \operatorname{diag}(h_1, \dots, h_p)$ — the exact regime of Stock-Watson dynamic factor nowcasting, unobserved components, ARMA/SARIMA, and linearized medium-scale DSGE likelihood evaluation.

Where `kalman-silicon` is **not** the right tool and where vendor libraries beat us:
1. **High-Dimensional Factor Panels (`p > 100` or `m > 48`):** For large-scale nowcasting panels (e.g., FRED-MD with 120+ monthly indicators), the **Jungbacker & Koopman (2015) collapsed observation transformation** and **Apple AMX / Accelerate `dgemm`/`dpotrf`** outperform scalar-loop univariate updates and 128-bit NEON registers.
2. **Non-Diagonal Measurement Covariance ($H$):** The Koopman-Durbin univariate recursion assumes diagonal $H$. Models with dense contemporaneous measurement correlation require a one-time $p \times p$ Cholesky/LDL orthogonalization of $(y_t, Z, d)$ on the host before invoking `kalman_arm64`.
3. **Exact Diffuse Initialization (`P_\infty` / `P_*`):** `kalman_arm64` handles standard stationary/known initialization and approximate diffuse initialization (e.g., $P_1 = 10^6 I$, verified to `3e-11` against `statsmodels`). It does **not** implement the exact Koopman (1997) / Durbin-Koopman two-matrix diffuse recursion $(P_{*,t}, P_{\infty,t})$ for exact rank-deficient infinite initial variance.
4. **Time-Varying System Matrices & Nonlinear Filters:** System matrices $(Z, d, H, T, c, Q^*)$ are assumed time-invariant within each evaluation (varying across batch evaluations in Mode 1). Time-varying parameter models (TVP-VAR), Extended/Unscented Kalman Filters, and Sequential Monte Carlo / Particle Filters for nonlinear DSGE models are out of scope.
5. **Single-Evaluation CLI Overhead:** Calling `kalman_arm64` once via `subprocess` pays ~6–7 ms of macOS process launch and file I/O overhead on top of 0.5 ms of compute. Real speedups over in-process Cython/BLAS require batching parameter evaluations through Mode 1 (profile likelihoods, grid searches, MCMC/SMC batches) or embedding the machine code in-process.
6. **Platform Specificity:** `dist/kalman_arm64` emits macOS ARM64 Mach-O (`svc #0x80` XNU syscalls + Apple Silicon `CNTVCT_EL0`). It runs natively on Apple Silicon Macs (M1–M5) and is not portable to x86_64 or Linux without an ELF/syscall backend.

## License

MIT License — see [`LICENSE`](LICENSE).
