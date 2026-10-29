"""
GMST covariate for the October 2026 revision (shared by the *_oct2026 stage-2 scripts)
=====================================================================================
The v1 analysis used the Berkeley Earth Land+Ocean annual anomaly directly. That
series is relative to Jan 1951–Dec 1980 (file header), not 1850–1900, so the v1
"pre-industrial" counterfactual (GMST = 0) was really the 1951–1980 climate.

Here the series is rebased to 1850–1900 by adding
    Δ = −mean(annual anomaly, 1850–1900)
computed from the Berkeley Earth source file itself, then turned into one of
these variants:

  annual     rebased annual series; 2025 = 2024 value carried forward (as in v1)
  2025final  as `annual`, but 2025 = finalized Berkeley Earth 2025 value + Δ
             (refuses to run until GMST_2025_FINAL_1951_1980 is set)
  smooth4    `annual`, then trailing 4-yr running mean (years t-3..t)
  smooth5    `annual`, then trailing 5-yr running mean (years t-4..t)
  v1check    NOT rebased (v1 1951–1980 covariate, 2024 carried forward); only for
             re-running v1 with code fixes to measure their effect

No synthetic fallback: any missing file or parse problem raises.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Berkeley Earth Land+Ocean annual summary, Jan-2025 release. Verified 2026-10-27
# to be identical (all 175 years, 1850–2024) to the berkeley_gmst.csv cache used in v1.
BERKELEY_FILE = Path("data/gmst/Land_and_Ocean_summary.txt")
BASELINE_HEADER = "Jan 1951-Dec 1980"
PI_START, PI_END = 1850, 1900

# Finalized Berkeley Earth Land+Ocean 2025 annual anomaly (°C, rel. 1951–1980).
# Leave as None until a finalized value from Berkeley Earth is confirmed.
GMST_2025_FINAL_1951_1980 = None
GMST_2025_FINAL_SOURCE    = None

VARIANTS = ("annual", "2025final", "smooth4", "smooth5", "v1check")

# WMO consolidated 2024 GMST: 1.55 ± 0.13 °C above 1850–1900 (sanity check only)
WMO_2024, WMO_2024_UNC = 1.55, 0.13


def read_berkeley_summary(path=BERKELEY_FILE):
    """Annual anomaly (air temperature over sea ice, column 2) as a Series by year."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Berkeley Earth file not found: {path}")
    text = path.read_text(encoding="latin-1")
    if BASELINE_HEADER not in text:
        raise ValueError(f"{path}: header does not state the '{BASELINE_HEADER}' baseline")
    rows = {}
    for line in text.splitlines():
        if line.startswith("%") or not line.strip():
            continue
        parts = line.split()
        rows[int(parts[0])] = float(parts[1])
    gmst = pd.Series(rows, name="gmst").sort_index()
    if gmst.empty or gmst.isna().any():
        raise ValueError(f"{path}: no data rows parsed, or NaN in annual column")
    return gmst


def baseline_offset(gmst_1951_1980):
    """Δ such that gmst + Δ is relative to 1850–1900."""
    pi = gmst_1951_1980.loc[PI_START:PI_END]
    if len(pi) != PI_END - PI_START + 1:
        raise ValueError(f"expected {PI_END - PI_START + 1} years in {PI_START}–{PI_END}, got {len(pi)}")
    return -float(pi.mean())


def prepare_output_dir(path, force=False):
    """No-overwrite guard: never write into a *_v1_ORIGINAL folder, and refuse an
    existing non-empty folder unless force=True."""
    path = Path(path)
    if "_v1_ORIGINAL" in str(path):
        raise PermissionError(f"refusing to write into frozen original folder: {path}")
    if path.exists() and any(p for p in path.iterdir() if not p.name.startswith(".")):
        if not force:
            raise FileExistsError(
                f"output folder {path} exists and is not empty; pass --force to overwrite")
        print(f"  WARNING: --force given, overwriting files in {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_gmst(variant, out_dir):
    """
    Return (gmst Series rebased to 1850–1900 for `variant`, factual 2025 value).
    Writes the covariate to out_dir/gmst_rebased_1850-1900_<variant>.csv
    (never to berkeley_gmst.csv, so the v1 cache cannot be touched).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown GMST variant {variant!r}; choose from {VARIANTS}")

    raw   = read_berkeley_summary()
    delta = baseline_offset(raw)
    print(f"  GMST source:   {BERKELEY_FILE} (baseline {BASELINE_HEADER})")
    print(f"  Δ(1951–1980 → 1850–1900) = {delta:+.4f} °C  "
          f"[= −mean of {PI_END - PI_START + 1} annual anomalies {PI_START}–{PI_END} in that file]")

    if 2025 in raw.index:
        raise ValueError("source file already contains 2025; revisit the carry-forward rule")
    if variant == "v1check":
        delta = 0.0
        print("  v1check: Δ NOT applied — covariate stays on the 1951–1980 baseline (v1)")
    gmst = raw + delta
    gmst.loc[2025] = gmst.loc[2024]          # v1 rule: 2024 carried forward
    rule_2025 = "2024 value carried forward"

    if variant == "2025final":
        if GMST_2025_FINAL_1951_1980 is None:
            raise RuntimeError("variant 2025final: no finalized Berkeley Earth 2025 value set "
                               "(GMST_2025_FINAL_1951_1980 is None)")
        gmst.loc[2025] = GMST_2025_FINAL_1951_1980 + delta
        rule_2025 = f"finalized 2025 value {GMST_2025_FINAL_1951_1980:.3f} + Δ ({GMST_2025_FINAL_SOURCE})"
    elif variant.startswith("smooth"):
        window = int(variant[len("smooth"):])
        gmst = gmst.rolling(window, min_periods=window).mean()   # trailing: t-(w-1)..t
        rule_2025 += f"; then trailing {window}-yr mean"

    gmst = gmst.dropna()
    gmst_2025 = float(gmst.loc[2025])
    gmst_2024_annual = float(raw.loc[2024] + delta)

    print(f"  Variant:       {variant}  (2025: {rule_2025})")
    print(f"  GMST 2025 factual covariate: {gmst_2025:.3f} °C above 1850–1900 "
          f"(v1 used {raw.loc[2024]:.3f} on the 1951–1980 baseline)")
    ok = abs(gmst_2024_annual - WMO_2024) <= WMO_2024_UNC
    print(f"  Sanity check:  rebased 2024 annual = {gmst_2024_annual:.3f} °C vs WMO 2024 "
          f"{WMO_2024:.2f} ± {WMO_2024_UNC:.2f} → {'OK' if ok else 'OUTSIDE RANGE'}")
    if not ok and variant != "v1check":
        raise ValueError("rebased 2024 GMST outside WMO range — check Δ / source file")

    out = Path(out_dir) / (f"gmst_v1_1951-1980_{variant}.csv" if variant == "v1check"
                           else f"gmst_rebased_1850-1900_{variant}.csv")
    gmst.rename_axis("year").to_csv(out, header=["gmst"])
    print(f"  Covariate written to {out}")
    return gmst, gmst_2025


def attach_gmst(regional, gmst):
    """Map GMST onto regional['year']; raise (no interpolation) if any year is missing."""
    regional = regional.copy()
    regional["gmst"] = regional["year"].map(gmst)
    missing = regional.loc[regional["gmst"].isna(), "year"].tolist()
    if missing:
        raise ValueError(f"GMST missing for years {missing}")
    return regional


def add_sensitivity_args(ap):
    """--start-year / --outroot options shared by the *_oct2026 stage-2 scripts."""
    ap.add_argument("--start-year", type=int, default=None,
                    help="restrict the fit to years >= this (e.g. 1985 common period)")
    ap.add_argument("--outroot", default="rebased",
                    help="parent folder for the output folder (e.g. rebased/sensitivity_tests)")


# Runs fitted with the xi >= -1 bound (all runs from here on) go to *_xibound folders,
# next to the earlier unbounded runs.
FIT_TAG = "_xibound"


def output_dir_for(args, name):
    """<outroot>/outputs_<name>_rebased_<variant>[_from<start-year>]_xibound"""
    tail = f"_from{args.start_year}" if args.start_year else ""
    return Path(args.outroot) / f"outputs_{name}_rebased_{args.variant}{tail}{FIT_TAG}"


def restrict_years(regional, start_year):
    if start_year is None:
        return regional
    out = regional[regional["year"] >= start_year].reset_index(drop=True)
    print(f"  Restricted to {start_year}–{out['year'].max()}: n={len(out)} "
          f"(dropped {len(regional) - len(out)} earlier years)")
    return out


def load_saved_series(path, value_col):
    """Load a regional series (year + value column) from a *_v1_ORIGINAL folder, or a
    derived series built from v1 inputs (rebased/derived_oct2026/)."""
    path = Path(path)
    derived = ("rebased/derived_oct2026/", "rebased/sensitivity_tests/derived/")
    if "_v1_ORIGINAL" not in str(path) and not str(path).startswith(derived):
        raise ValueError(f"inputs must come from *_v1_ORIGINAL or {derived}, got {path}")
    df = pd.read_csv(path)
    regional = df[["year", value_col]].rename(columns={value_col: "value"})
    regional = regional.sort_values("year").reset_index(drop=True)
    if regional["value"].isna().any() or 2025 not in regional["year"].values:
        raise ValueError(f"{path}: NaN values or no 2025 row")
    print(f"  Regional series: {path} ({regional['year'].min()}–{regional['year'].max()}, "
          f"n={len(regional)}, 2025 = {regional.loc[regional['year'] == 2025, 'value'].item():.3f} °C)")
    return regional
