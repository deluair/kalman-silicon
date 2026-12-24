#!/usr/bin/env python3
"""Download real public US macroeconomic time series from FRED and build clean datasets.

Primary-source series (Federal Reserve Economic Data, Federal Reserve Bank of St. Louis):
  - INDPRO   : Industrial Production: Total Index (Index 2022=100, Monthly, SA)
  - PAYEMS   : All Employees, Total Nonfarm (Thousands of Persons, Monthly, SA)
  - RPI      : Real Personal Income (Billions of Chained 2017 Dollars, Monthly, SAAR)
  - CMRMTSPL : Real Manufacturing and Trade Industries Sales (Millions of Chained 2017 Dollars, Monthly, SA)
  - USREC    : NBER based Recession Indicators for the United States (Monthly, 0/1)
  - GDPC1    : Real Gross Domestic Product (Billions of Chained 2017 Dollars, Quarterly, SAAR)
  - CPIAUCSL : Consumer Price Index for All Urban Consumers: All Items (Monthly, SA)

Saves raw CSVs, merged Commerce-Department-style 4-series coincident indicator panel
(Stock-Watson 1989 DFM framework), univariate macro series (GDPC1, CPIAUCSL with calendar
gaps preserved as NaN), packed FP64 binaries, and LF-normalized SHA-256 manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import struct
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

SERIES_META = {
    "INDPRO": {
        "title": "Industrial Production: Total Index",
        "units": "Index 2022=100, Seasonally Adjusted",
        "frequency": "Monthly",
        "role": "Commerce-Department-style Coincident Indicator #1 (Stock-Watson DFM panel)",
    },
    "PAYEMS": {
        "title": "All Employees, Total Nonfarm",
        "units": "Thousands of Persons, Seasonally Adjusted",
        "frequency": "Monthly",
        "role": "Commerce-Department-style Coincident Indicator #2 (payroll employment; Stock-Watson 1989 used employee-hours)",
    },
    "RPI": {
        "title": "Real Personal Income",
        "units": "Billions of Chained 2017 Dollars, Seasonally Adjusted Annual Rate",
        "frequency": "Monthly",
        "role": "Commerce-Department-style Coincident Indicator #3 (total RPI incl. transfers; Stock-Watson 1989 used W875RX1 less transfers)",
    },
    "CMRMTSPL": {
        "title": "Real Manufacturing and Trade Industries Sales",
        "units": "Millions of Chained 2017 Dollars, Seasonally Adjusted",
        "frequency": "Monthly",
        "role": "Commerce-Department-style Coincident Indicator #4 (1-month release lag -> real-time ragged edge)",
    },
    "USREC": {
        "title": "NBER based Recession Indicators for the United States",
        "units": "+1 or 0",
        "frequency": "Monthly",
        "role": "Official NBER recession dating indicator",
    },
    "GDPC1": {
        "title": "Real Gross Domestic Product",
        "units": "Billions of Chained 2017 Dollars, Seasonally Adjusted Annual Rate",
        "frequency": "Quarterly",
        "role": "Local Linear Trend / Unobserved Components verification",
    },
    "CPIAUCSL": {
        "title": "Consumer Price Index for All Urban Consumers: All Items in U.S. City Average",
        "units": "Index 1982-1984=100, Seasonally Adjusted",
        "frequency": "Monthly",
        "role": "Local Level state-space verification (Oct 2025 missing due to BLS lapse; preserved as NaN)",
    },
}

COINCIDENT_COLS = ["INDPRO", "PAYEMS", "RPI", "CMRMTSPL"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fred_csv(series_id: str, path: pathlib.Path) -> list[tuple[str, float | None]]:
    rows: list[tuple[str, float | None]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != 2 or header[1] != series_id:
            raise ValueError(f"Unexpected FRED header for {series_id}: {header}")
        for date_str, val_str in reader:
            s = val_str.strip()
            if s in ("", "."):
                rows.append((date_str.strip(), None))
            else:
                rows.append((date_str.strip(), float(s)))
    return rows


def download_fred_csv(series_id: str, dst: pathlib.Path) -> list[tuple[str, float | None]]:
    url = f"{FRED_BASE}{series_id}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "30", "-A", "curl/8.7", url, "-o", str(dst)],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_fred_csv(series_id, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch FRED CSVs and build LF-normalized datasets.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Rebuild derived datasets and manifest.json from existing data/raw/*.csv without downloading.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "manifest.json"
    if args.local and manifest_path.is_file():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fetched_at = old_manifest.get("fetched_at_utc", dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    else:
        fetched_at = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    series_data: dict[str, dict[str, float | None]] = {}
    raw_manifest: dict[str, dict] = {}

    for sid, meta in SERIES_META.items():
        dst = RAW_DIR / f"{sid}.csv"
        rows = parse_fred_csv(sid, dst) if args.local else download_fred_csv(sid, dst)
        valid_rows = [(d, v) for d, v in rows if v is not None]
        series_data[sid] = dict(rows)
        raw_manifest[sid] = {
            **meta,
            "url": f"{FRED_BASE}{sid}",
            "path": f"data/raw/{sid}.csv",
            "sha256": sha256_file(dst),
            "n_rows": len(rows),
            "n_valid": len(valid_rows),
            "start_date": valid_rows[0][0],
            "end_date": valid_rows[-1][0],
        }
        print(
            f"[FRED] {sid:9s}: {len(valid_rows):4d} valid obs ({valid_rows[0][0]} .. {valid_rows[-1][0]})"
        )

    # 1. Build Stock & Watson (1989) 4-indicator monthly coincident panel (1967-01 onward)
    # Start at the common start date where all 4 coincident indicators are observed.
    common_start = max(raw_manifest[c]["start_date"] for c in COINCIDENT_COLS)
    # End at the latest date observed in ANY of the 4 coincident indicators (preserves real-time ragged edge!).
    latest_any = max(raw_manifest[c]["end_date"] for c in COINCIDENT_COLS)
    latest_all = min(raw_manifest[c]["end_date"] for c in COINCIDENT_COLS)

    all_dates = sorted(
        {
            d
            for c in COINCIDENT_COLS
            for d in series_data[c]
            if common_start <= d <= latest_any
        }
    )

    # Compute 100 * diff(ln(X_t)) for each indicator (starting from index 1 -> common_start + 1 month)
    growth_rows: list[dict[str, str | float | None]] = []
    for idx in range(1, len(all_dates)):
        d_prev = all_dates[idx - 1]
        d_cur = all_dates[idx]
        rec: dict[str, str | float | None] = {"date": d_cur}
        rec["USREC"] = series_data["USREC"].get(d_cur, 0.0)
        for c in COINCIDENT_COLS:
            v_prev = series_data[c].get(d_prev)
            v_cur = series_data[c].get(d_cur)
            if v_prev is not None and v_cur is not None and v_prev > 0 and v_cur > 0:
                rec[f"dlog_{c}"] = 100.0 * (math.log(v_cur) - math.log(v_prev))
            else:
                rec[f"dlog_{c}"] = None
        growth_rows.append(rec)

    # Compute balanced-sample mean and sample std (ddof=0 for exact scaling reproducibility)
    bal_rows = [r for r in growth_rows if all(r[f"dlog_{c}"] is not None for c in COINCIDENT_COLS)]
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for c in COINCIDENT_COLS:
        vals = [float(r[f"dlog_{c}"]) for r in bal_rows]  # type: ignore[arg-type]
        mu = sum(vals) / len(vals)
        var = sum((x - mu) ** 2 for x in vals) / len(vals)
        means[c] = mu
        stds[c] = math.sqrt(var)

    # Write coincident_panel.csv (both raw 100*dlog and standardized z_*)
    panel_csv = DATA_DIR / "coincident_panel.csv"
    fieldnames = (
        ["date", "USREC"]
        + [f"dlog_{c}" for c in COINCIDENT_COLS]
        + [f"z_{c}" for c in COINCIDENT_COLS]
    )
    with panel_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fieldnames)
        for r in growth_rows:
            row_out: list[str] = [str(r["date"]), f"{int(r['USREC'] or 0)}"]
            for c in COINCIDENT_COLS:
                v = r[f"dlog_{c}"]
                row_out.append("" if v is None else f"{v:.12f}")
            for c in COINCIDENT_COLS:
                v = r[f"dlog_{c}"]
                row_out.append("" if v is None else f"{(float(v) - means[c]) / stds[c]:.12f}")
            w.writerow(row_out)

    # Also write packed FP64 observation binaries for balanced and full ragged-edge panels:
    # Format: [T (u64), p (u64)] + T*p FP64 row-major (NaN for missing)
    bal_bin = DATA_DIR / "coincident_balanced_y.bin"
    with bal_bin.open("wb") as f:
        f.write(struct.pack("<QQ", len(bal_rows), 4))
        for r in bal_rows:
            vals = [(float(r[f"dlog_{c}"]) - means[c]) / stds[c] for c in COINCIDENT_COLS]  # type: ignore[arg-type]
            f.write(struct.pack("<4d", *vals))

    ragged_bin = DATA_DIR / "coincident_ragged_y.bin"
    n_missing_ragged = 0
    with ragged_bin.open("wb") as f:
        f.write(struct.pack("<QQ", len(growth_rows), 4))
        for r in growth_rows:
            vals = []
            for c in COINCIDENT_COLS:
                v = r[f"dlog_{c}"]
                if v is None:
                    vals.append(float("nan"))
                    n_missing_ragged += 1
                else:
                    vals.append((float(v) - means[c]) / stds[c])
            f.write(struct.pack("<4d", *vals))

    # 2. Write GDPC1 (quarterly 100*ln(GDPC1)) & CPIAUCSL (monthly 100*ln(CPIAUCSL)) CSV + binaries
    gdpc1_rows = [(d, 100.0 * math.log(v)) for d, v in sorted(series_data["GDPC1"].items()) if v is not None and v > 0]
    gdpc1_csv = DATA_DIR / "gdpc1_log.csv"
    with gdpc1_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["date", "log100_GDPC1"])
        for d, v in gdpc1_rows:
            w.writerow([d, f"{v:.12f}"])

    gdpc1_bin = DATA_DIR / "gdpc1_y.bin"
    with gdpc1_bin.open("wb") as f:
        f.write(struct.pack("<QQ", len(gdpc1_rows), 1))
        for _, v in gdpc1_rows:
            f.write(struct.pack("<d", v))

    # Preserve every monthly calendar row in CPIAUCSL (including Oct 2025 BLS lapse as NaN!)
    # so the Kalman filter maintains strict 1-month state transitions without compressing Sep->Nov.
    cpi_rows: list[tuple[str, float | None]] = [
        (d, (100.0 * math.log(v)) if (v is not None and v > 0) else None)
        for d, v in sorted(series_data["CPIAUCSL"].items())
    ]
    n_cpi_missing = sum(1 for _, v in cpi_rows if v is None)
    cpi_csv = DATA_DIR / "cpiaucsl_log.csv"
    with cpi_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["date", "log100_CPIAUCSL"])
        for d, v in cpi_rows:
            w.writerow([d, "" if v is None else f"{v:.12f}"])

    cpi_bin = DATA_DIR / "cpiaucsl_y.bin"
    with cpi_bin.open("wb") as f:
        f.write(struct.pack("<QQ", len(cpi_rows), 1))
        for _, v in cpi_rows:
            f.write(struct.pack("<d", float("nan") if v is None else v))

    manifest = {
        "fetched_at_utc": fetched_at,
        "source": "Federal Reserve Economic Data (FRED), Federal Reserve Bank of St. Louis",
        "citations": [
            "Koopman, S. J., & Durbin, J. (2000). Fast filtering and smoothing for multivariate state space models. Journal of Time Series Analysis, 21(3), 281-296.",
            "Durbin, J., & Koopman, S. J. (2012). Time Series Analysis by State Space Methods (2nd ed.). Oxford University Press.",
            "Stock, J. H., & Watson, M. W. (1989). New Indexes of Coincident and Leading Economic Indicators. NBER Macroeconomics Annual, 4, 351-394.",
        ],
        "series": raw_manifest,
        "derived_datasets": {
            "coincident_panel_csv": {
                "path": "data/coincident_panel.csv",
                "sha256": sha256_file(panel_csv),
                "n_periods_total": len(growth_rows),
                "n_periods_balanced": len(bal_rows),
                "n_missing_cells_in_ragged_edge": n_missing_ragged,
                "balanced_span": [str(bal_rows[0]["date"]), str(bal_rows[-1]["date"])],
                "ragged_span": [str(growth_rows[0]["date"]), str(growth_rows[-1]["date"])],
                "latest_all_observed_date": latest_all,
                "latest_any_observed_date": latest_any,
                "standardization_means": means,
                "standardization_stds": stds,
            },
            "coincident_balanced_y_bin": {
                "path": "data/coincident_balanced_y.bin",
                "sha256": sha256_file(bal_bin),
                "shape": [len(bal_rows), 4],
            },
            "coincident_ragged_y_bin": {
                "path": "data/coincident_ragged_y.bin",
                "sha256": sha256_file(ragged_bin),
                "shape": [len(growth_rows), 4],
                "n_missing_cells": n_missing_ragged,
            },
            "gdpc1_log_csv": {
                "path": "data/gdpc1_log.csv",
                "sha256": sha256_file(gdpc1_csv),
                "n_periods": len(gdpc1_rows),
                "span": [gdpc1_rows[0][0], gdpc1_rows[-1][0]],
            },
            "gdpc1_y_bin": {
                "path": "data/gdpc1_y.bin",
                "sha256": sha256_file(gdpc1_bin),
                "shape": [len(gdpc1_rows), 1],
            },
            "cpiaucsl_log_csv": {
                "path": "data/cpiaucsl_log.csv",
                "sha256": sha256_file(cpi_csv),
                "n_periods": len(cpi_rows),
                "n_valid": len(cpi_rows) - n_cpi_missing,
                "n_missing_cells": n_cpi_missing,
                "span": [cpi_rows[0][0], cpi_rows[-1][0]],
            },
            "cpiaucsl_y_bin": {
                "path": "data/cpiaucsl_y.bin",
                "sha256": sha256_file(cpi_bin),
                "shape": [len(cpi_rows), 1],
                "n_missing_cells": n_cpi_missing,
            },
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {manifest_path}")
    print(
        f"Coincident balanced: T={len(bal_rows)} ({bal_rows[0]['date']}..{bal_rows[-1]['date']}) | "
        f"Ragged: T={len(growth_rows)} ({growth_rows[0]['date']}..{growth_rows[-1]['date']}, missing_cells={n_missing_ragged})"
    )


if __name__ == "__main__":
    main()
