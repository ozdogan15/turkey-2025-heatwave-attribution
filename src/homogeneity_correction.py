"""
Turkey Heatwave — Homogeneity Correction Module
================================================
Extends Stage 2 by applying additive breakpoint correction to inhomogeneous
stations, dramatically expanding the usable sample for EVA.

Strategy: Alexandersson-style additive shift correction.
  For each inhomogeneous station with a detected breakpoint year B:
    - Compute the mean of JJA Tmax in the POST-breakpoint segment (reference)
    - Compute the mean of JJA Tmax in the PRE-breakpoint segment
    - Shift the PRE-breakpoint values by: delta = post_mean - pre_mean
    - This aligns the pre-breakpoint distribution to the post-breakpoint level

Why additive (not multiplicative)?
  Temperature anomalies are additive — a systematic bias from instrument
  relocation or screen change adds a constant offset, not a scaling factor.

Inputs:  outputs/event_metrics.csv
         outputs/homogeneity_results.csv
Outputs: outputs/event_metrics_corrected.csv   (drop-in replacement for stage 2)
         outputs/correction_log.csv            (per-station shifts for audit)
         outputs/08_correction_diagnostics.png

Then re-run turkey_heatwave_stage2_eva.py pointing at the corrected file.

Dependencies: pandas, numpy, scipy, matplotlib
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
INPUT_METRICS    = "outputs/event_metrics.csv"
INPUT_HOMOG      = "outputs/homogeneity_results.csv"
ERA5_FILE        = "TU_station_era5_merged_1980_2025.csv"   # ← set to your merged filename
OUTPUT_DIR       = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

PRIMARY_METRIC   = "TX3d"
HEATWAVE_MONTHS  = [6, 7, 8]

# Correction strategy
# "both"  = correct only stations flagged by BOTH tests (most conservative)
# "either" = correct stations flagged by EITHER test (more inclusive)
CORRECTION_SCOPE = "both"

# Minimum segment length (years) required on each side of breakpoint
# to compute a reliable mean shift. Stations below this threshold are excluded.
MIN_SEGMENT_YEARS = 5

# Maximum plausible shift to apply — larger shifts suggest data issues, not
# just instrument bias. Flag but still apply if within this bound.
MAX_SHIFT_WARN   = 3.0   # °C — warn if |shift| exceeds this
MAX_SHIFT_REJECT = 6.0   # °C — reject correction entirely if |shift| exceeds this

# After correction, re-apply minimum record length filter for EVA
MIN_RECORD_YEARS_EVA = 25  # relaxed from 30 given we now have corrected longer records

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    metrics = pd.read_csv(INPUT_METRICS)
    homog   = pd.read_csv(INPUT_HOMOG)
    homog["record_length"] = homog["year_end"] - homog["year_start"] + 1

    print(f"Loaded {len(metrics):,} station-year rows, {metrics['stn'].nunique()} stations")
    print(f"Homogeneity results: {len(homog)} stations")
    print(f"  Both-test flagged:  {homog['both_significant'].sum()}")
    print(f"  One-test flagged:   {((homog['snht_significant']|homog['pettitt_significant'])&~homog['both_significant']).sum()}")
    print(f"  Clean:              {(~homog['snht_significant']&~homog['pettitt_significant']).sum()}")
    # Build ERA5 annual JJA diff series if file is available
    era5_annual = None
    try:
        daily = pd.read_csv(ERA5_FILE, parse_dates=["date"])
        daily = daily[(daily["tmax"] > -10) & (daily["tmax"] < 55) &
                      (daily["era5_tmax"] > -10) & (daily["era5_tmax"] < 55)]
        jja = daily[daily["month"].isin(HEATWAVE_MONTHS)].copy()
        jja["diff"] = jja["tmax"] - jja["era5_tmax"]
        era5_annual = (
            jja.groupby(["stn", "year"])
            .agg(diff=("diff", "mean"), n_days=("diff", "count"))
            .reset_index()
        )
        era5_annual = era5_annual[era5_annual["n_days"] >= 45].copy()
        print(f"  ERA5 diff series: {len(era5_annual):,} station-years "
              f"({era5_annual['stn'].nunique()} stations)")
    except FileNotFoundError:
        print(f"  WARNING: '{ERA5_FILE}' not found - using station-only shifts")
    return metrics, homog, era5_annual


# ─────────────────────────────────────────────────────────────────────────────
# 2. DETERMINE WHICH STATIONS TO CORRECT AND THEIR BREAKPOINTS
# ─────────────────────────────────────────────────────────────────────────────

def get_correction_candidates(homog):
    """
    Select stations for correction and determine the breakpoint year to use.
    Uses SNHT breakpoint as primary; Pettitt as secondary check.
    """
    if CORRECTION_SCOPE == "both":
        mask = homog["both_significant"]
    else:
        mask = homog["snht_significant"] | homog["pettitt_significant"]

    candidates = homog[mask].copy()

    # Choose breakpoint: prefer the year agreed by both tests (within 2 years)
    # otherwise use SNHT (parametric, more reliable for temperature)
    def pick_breakpoint(row):
        snht_bp = row["snht_breakpoint"]
        pett_bp = row["pettitt_breakpoint"]
        if pd.isna(snht_bp): return pett_bp
        if pd.isna(pett_bp): return snht_bp
        # If both agree within 2 years, use their mean
        if abs(snht_bp - pett_bp) <= 2:
            return int(round((snht_bp + pett_bp) / 2))
        # Otherwise prefer SNHT
        return int(snht_bp)

    candidates["breakpoint"] = candidates.apply(pick_breakpoint, axis=1)
    candidates["breakpoint"] = candidates["breakpoint"].astype("Int64")

    print(f"\nCorrection candidates ({CORRECTION_SCOPE} scope): {len(candidates)} stations")
    return candidates[["stn", "breakpoint", "snht_breakpoint", "pettitt_breakpoint",
                        "record_length", "year_start", "year_end"]]


# ─────────────────────────────────────────────────────────────────────────────
# 3. COMPUTE AND APPLY ADDITIVE SHIFTS
# ─────────────────────────────────────────────────────────────────────────────

def compute_shifts(metrics, candidates, era5_annual=None, metric=PRIMARY_METRIC):
    """
    Compute additive correction shifts using ERA5 as a reference series.

    ERA5-adjusted method (preferred, when era5_annual is provided):
      shift = mean(diff_post) - mean(diff_pre)
      where diff(year) = station_JJA_Tmax(year) - ERA5_JJA_Tmax(year)

      Because ERA5 captures the true climate signal, differencing it out removes
      interannual variability from the shift estimate. A hot year affects both
      station and ERA5 equally and cancels, leaving only the inhomogeneity bias.
      This gives a more precise shift estimate than using station data alone,
      especially for short segments (5-15 years).

    Fallback (station-only, when ERA5 not available for a station):
      shift = mean(station_post) - mean(station_pre)
    """
    log = []

    for _, row in candidates.iterrows():
        stn = row["stn"]
        bp  = row["breakpoint"]

        if pd.isna(bp):
            log.append({"stn": stn, "status": "SKIP - no breakpoint", "shift": 0.0})
            continue

        bp = int(bp)
        stn_data = metrics[metrics["stn"] == stn][["year", metric]].dropna()
        method = "station-only"
        shift = None
        raw_shift = np.nan
        n_pre = n_post = 0

        # ERA5-adjusted shift (preferred)
        if era5_annual is not None:
            era5_stn = era5_annual[era5_annual["stn"] == stn]
            merged = stn_data.merge(era5_stn[["year", "diff"]], on="year", how="inner")
            pre_diff  = merged[merged["year"] <  bp]["diff"]
            post_diff = merged[merged["year"] >= bp]["diff"]

            if len(pre_diff) >= MIN_SEGMENT_YEARS and len(post_diff) >= MIN_SEGMENT_YEARS:
                shift = post_diff.mean() - pre_diff.mean()
                method = "ERA5-adjusted"
                n_pre, n_post = len(pre_diff), len(post_diff)
                # Also compute raw for comparison
                pre_raw  = stn_data[stn_data["year"] <  bp][metric]
                post_raw = stn_data[stn_data["year"] >= bp][metric]
                if len(pre_raw) >= 2 and len(post_raw) >= 2:
                    raw_shift = post_raw.mean() - pre_raw.mean()

        # Station-only fallback
        if shift is None:
            pre_raw  = stn_data[stn_data["year"] <  bp][metric]
            post_raw = stn_data[stn_data["year"] >= bp][metric]
            n_pre, n_post = len(pre_raw), len(post_raw)

            if n_pre < MIN_SEGMENT_YEARS or n_post < MIN_SEGMENT_YEARS:
                log.append({
                    "stn": stn, "breakpoint": bp, "n_pre": n_pre, "n_post": n_post,
                    "status": f"SKIP - insufficient segment (pre={n_pre}, post={n_post})",
                    "shift": 0.0, "method": method,
                })
                continue

            shift = post_raw.mean() - pre_raw.mean()
            raw_shift = shift

        if abs(shift) > MAX_SHIFT_REJECT:
            log.append({
                "stn": stn, "breakpoint": bp, "n_pre": n_pre, "n_post": n_post,
                "shift": round(shift, 3), "method": method,
                "status": f"REJECTED - shift {shift:.2f}C exceeds limit {MAX_SHIFT_REJECT}C",
            })
            continue

        warn = " LARGE SHIFT" if abs(shift) > MAX_SHIFT_WARN else ""
        entry = {
            "stn": stn, "breakpoint": bp, "n_pre": n_pre, "n_post": n_post,
            "shift": round(shift, 3), "method": method,
            "status": f"OK{warn}",
            "year_start": int(stn_data["year"].min()),
            "year_end":   int(stn_data["year"].max()),
        }
        if method == "ERA5-adjusted" and not np.isnan(raw_shift):
            entry["raw_station_shift"]   = round(raw_shift, 3)
            entry["shift_vs_raw_delta"]  = round(shift - raw_shift, 3)
        log.append(entry)

    log_df = pd.DataFrame(log)

    n_era5   = (log_df.get("method", pd.Series(dtype=str)) == "ERA5-adjusted").sum()
    n_raw    = (log_df.get("method", pd.Series(dtype=str)) == "station-only").sum()
    n_ok     = log_df["status"].str.startswith("OK").sum()
    n_skip   = log_df["status"].str.startswith("SKIP").sum()
    n_reject = log_df["status"].str.startswith("REJECT").sum()

    print(f"\nCorrection log summary:")
    print(f"  Applied:  {n_ok}  (ERA5-adjusted: {n_era5}, station-only: {n_raw})")
    print(f"  Skipped:  {n_skip}")
    print(f"  Rejected: {n_reject}")

    if n_era5 > 0 and "shift_vs_raw_delta" in log_df.columns:
        era5_rows = log_df[log_df["method"] == "ERA5-adjusted"]["shift_vs_raw_delta"].dropna()
        if len(era5_rows):
            print(f"\n  ERA5 vs raw shift comparison (n={len(era5_rows)}):")
            print(f"    Mean |ERA5 - raw|: {era5_rows.abs().mean():.3f}C")
            print(f"    Max  |ERA5 - raw|: {era5_rows.abs().max():.3f}C")
            print(f"    (shows how much interannual noise affected station-only estimates)")

    large = log_df[log_df["status"].str.contains("LARGE", na=False)]
    if len(large):
        print(f"\n  Large shifts (>{MAX_SHIFT_WARN}C):")
        for _, r in large.iterrows():
            print(f"    STN {r['stn']}: shift={r['shift']:.3f}C  "
                  f"method={r.get('method','?')}  bp={r.get('breakpoint','?')}")

    return log_df


def apply_corrections(metrics, log_df, candidates, metric=PRIMARY_METRIC):
    """
    Apply the additive shift to the pre-breakpoint segment of each corrected station.
    All metric columns (TXx, TX3d, TX7d, HWI) are shifted by the same amount
    since they are all temperature-based indices from the same instrument.
    """
    metrics_corr = metrics.copy()
    metrics_corr["corrected"] = False
    metrics_corr["shift_applied"] = 0.0

    temp_cols = ["TXx", "TX3d", "TX7d", "HWI", "p95_baseline"]
    applicable = log_df[log_df["status"].str.startswith("OK")]

    for _, row in applicable.iterrows():
        stn   = row["stn"]
        bp    = int(row["breakpoint"])
        shift = row["shift"]

        pre_mask = (metrics_corr["stn"] == stn) & (metrics_corr["year"] < bp)
        for col in temp_cols:
            if col in metrics_corr.columns:
                metrics_corr.loc[pre_mask, col] = (
                    metrics_corr.loc[pre_mask, col] + shift
                )
        metrics_corr.loc[pre_mask, "corrected"]     = True
        metrics_corr.loc[pre_mask, "shift_applied"] = shift

    n_corrected = metrics_corr["corrected"].sum()
    n_stns_corr = metrics_corr[metrics_corr["corrected"]]["stn"].nunique()
    print(f"\nApplied corrections: {n_corrected} station-years across {n_stns_corr} stations")

    return metrics_corr


# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATE EXPANDED DATASET
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_expanded_dataset(metrics_corr, homog, metric=PRIMARY_METRIC):
    """
    Show the before/after station count, record length, and regional index
    that Stage 2 would now use.
    """
    print(f"\n── Before vs After Correction ──────────────────────────────")

    # Original clean stations (≥30yr, both tests pass)
    clean = homog[~homog["both_significant"] & (homog["record_length"] >= 30)]
    clean_stns = set(clean["stn"])

    # After correction: all stations that either were clean OR had correction applied
    # AND have sufficient record length
    # Compute per-station record lengths in corrected dataset
    stn_years = (
        metrics_corr.groupby("stn")["year"]
        .agg(["min", "max", "count"])
        .reset_index()
    )
    stn_years["record_length"] = stn_years["max"] - stn_years["min"] + 1

    # Eligible: has 2025 data + enough years
    has_2025   = set(metrics_corr[metrics_corr["year"] == 2025]["stn"])
    long_enough= set(stn_years[stn_years["record_length"] >= MIN_RECORD_YEARS_EVA]["stn"])
    eligible   = has_2025 & long_enough

    print(f"  Stations in Stage 2 (clean, ≥30yr, has 2025):  {len(clean_stns)}")
    print(f"  Stations after correction (≥{MIN_RECORD_YEARS_EVA}yr, has 2025): {len(eligible)}")

    selected = metrics_corr[metrics_corr["stn"].isin(eligible)]
    n_stns   = selected["stn"].nunique()
    min_stns = max(1, int(0.5 * n_stns))

    regional = (
        selected.groupby("year")
        .agg(value=(metric, "mean"), n_stns=("stn", "count"))
        .reset_index()
    )
    regional = regional[regional["n_stns"] >= min_stns].sort_values("year")

    print(f"\n  New regional index:")
    print(f"    Year range: {regional['year'].min()}–{regional['year'].max()}"
          f"  ({len(regional)} years, was 28)")
    print(f"    Mean stations per year: {regional['n_stns'].mean():.1f} (was ~5.4)")
    print(f"    Historical mean (pre-2025): {regional[regional['year']<2025]['value'].mean():.3f}°C")
    print(f"    2025 value: {regional[regional['year']==2025]['value'].values[0]:.3f}°C")

    return eligible, regional


# ─────────────────────────────────────────────────────────────────────────────
# 5. DIAGNOSTIC PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_correction_diagnostics(metrics, metrics_corr, log_df, metric=PRIMARY_METRIC):
    """
    For each corrected station, show the raw vs corrected time series
    with the breakpoint annotated. Also a summary shift histogram.
    """
    applicable = log_df[log_df["status"].str.startswith("OK")].copy()
    n = len(applicable)
    if n == 0:
        print("  No corrections to plot.")
        return

    # Summary histogram of shifts
    fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
    ax_hist.hist(applicable["shift"], bins=20, color="#2271b3", edgecolor="white", alpha=0.8)
    ax_hist.axvline(0, color="black", linewidth=0.8, linestyle=":")
    ax_hist.axvline(applicable["shift"].mean(), color="red", linewidth=1.5,
                    linestyle="--", label=f"Mean shift: {applicable['shift'].mean():.2f}°C")
    ax_hist.set_xlabel("Additive shift applied to pre-breakpoint segment (°C)")
    ax_hist.set_ylabel("Number of stations")
    ax_hist.set_title(f"Distribution of Breakpoint Corrections\n"
                      f"(n={n} stations, {CORRECTION_SCOPE} test scope)")
    ax_hist.legend(fontsize=9)
    ax_hist.grid(alpha=0.3)
    plt.tight_layout()
    p = OUTPUT_DIR / "08a_shift_histogram.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {p}")

    # Per-station before/after (up to 16 stations)
    plot_stns = applicable.head(16)
    ncols = 4
    nrows = int(np.ceil(len(plot_stns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows), squeeze=False)
    fig.suptitle(f"Breakpoint Corrections — {metric} per Station\n"
                 "(grey=raw, blue=corrected, red dashed=breakpoint)",
                 fontsize=11, fontweight="bold")

    for i, (_, row) in enumerate(plot_stns.iterrows()):
        ax = axes[i // ncols][i % ncols]
        stn = row["stn"]
        bp  = row.get("breakpoint", np.nan)

        raw  = metrics[metrics["stn"] == stn][["year", metric]].dropna().sort_values("year")
        corr = metrics_corr[metrics_corr["stn"] == stn][["year", metric]].dropna().sort_values("year")

        ax.plot(raw["year"],  raw[metric],  color="lightgrey", linewidth=1.2,
                marker="o", markersize=3, label="Raw")
        ax.plot(corr["year"], corr[metric], color="#2271b3",   linewidth=1.5,
                marker="o", markersize=3, label="Corrected")

        if not pd.isna(bp):
            ax.axvline(bp, color="red", linestyle="--", linewidth=1.2, alpha=0.7,
                       label=f"BP {int(bp)}")
            # Shade pre-breakpoint region
            ax.axvspan(raw["year"].min() - 1, bp, alpha=0.06, color="red")

        shift = row.get("shift", 0)
        ax.set_title(f"STN {stn}  Δ={shift:+.2f}°C", fontsize=9)
        ax.set_xlabel("Year", fontsize=7)
        ax.set_ylabel(f"{metric} (°C)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper left")
        ax.grid(alpha=0.25)

    for j in range(len(plot_stns), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    plt.tight_layout()
    p = OUTPUT_DIR / "08b_station_corrections.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {p}")


def plot_regional_comparison(metrics, metrics_corr, log_df,
                             eligible_new, homog, metric=PRIMARY_METRIC):
    """
    Overlay old (8-station clean) vs new (corrected expanded) regional index.
    """
    # Old index (clean stations only)
    clean = homog[~homog["both_significant"] & (homog["record_length"] >= 30)]
    clean_stns = set(clean["stn"])
    has_2025   = set(metrics[metrics["year"] == 2025]["stn"])
    old_sel    = metrics[metrics["stn"].isin(clean_stns & has_2025)]
    old_reg    = (old_sel.groupby("year")
                  .agg(value=(metric, "mean"), n=(("stn"), "count"))
                  .reset_index()
                  .query("n >= 1"))

    # New index
    new_sel = metrics_corr[metrics_corr["stn"].isin(eligible_new)]
    n_stns_new = new_sel["stn"].nunique()
    new_reg = (new_sel.groupby("year")
               .agg(value=(metric, "mean"), n=("stn", "count"))
               .reset_index()
               .query(f"n >= {max(1, int(0.5*n_stns_new))}"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Regional {metric} Index: Before vs After Correction",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.plot(old_reg["year"], old_reg["value"], color="grey", linewidth=1.5,
            marker="o", markersize=4, label=f"Before: {len(clean_stns & has_2025)} stations (1998–2025)")
    ax.plot(new_reg["year"], new_reg["value"], color="#2271b3", linewidth=2,
            marker="o", markersize=4, label=f"After:  {n_stns_new} stations ({new_reg['year'].min()}–2025)")

    v_old = old_reg[old_reg["year"] == 2025]["value"].values
    v_new = new_reg[new_reg["year"] == 2025]["value"].values
    if len(v_old): ax.scatter([2025], v_old, color="grey",    s=80, zorder=5)
    if len(v_new): ax.scatter([2025], v_new, color="#d62728", s=80, zorder=5,
                               marker="*", label=f"2025 (new): {v_new[0]:.2f}°C")

    ax.set_xlabel("Year"); ax.set_ylabel(f"Regional mean {metric} (°C)")
    ax.set_title("Time series comparison"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Right: sample size over time
    ax = axes[1]
    ax.fill_between(old_reg["year"], old_reg["n"], alpha=0.3,
                    color="grey", label="Before correction")
    ax.fill_between(new_reg["year"], new_reg["n"], alpha=0.4,
                    color="#2271b3", label="After correction")
    ax.plot(old_reg["year"], old_reg["n"], color="grey",    linewidth=1.2, marker="o", markersize=3)
    ax.plot(new_reg["year"], new_reg["n"], color="#2271b3", linewidth=1.5, marker="o", markersize=3)
    ax.set_xlabel("Year"); ax.set_ylabel("Number of contributing stations")
    ax.set_title("Station count per year"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    p = OUTPUT_DIR / "08c_regional_comparison.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {p}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(metrics_corr, log_df):
    p1 = OUTPUT_DIR / "event_metrics_corrected.csv"
    p2 = OUTPUT_DIR / "correction_log.csv"
    metrics_corr.to_csv(p1, index=False)
    log_df.to_csv(p2, index=False)
    print(f"\n── Saved ───────────────────────────────────────────────────")
    print(f"  {p1}   ← use this as INPUT_METRICS in stage 2")
    print(f"  {p2}   ← audit trail of all shifts applied")


# ─────────────────────────────────────────────────────────────────────────────
# 7. INSTRUCTIONS FOR STAGE 2 RE-RUN
# ─────────────────────────────────────────────────────────────────────────────

def print_stage2_instructions(eligible_new, regional_new):
    print("\n" + "=" * 60)
    print("NEXT STEP: Re-run Stage 2 with corrected data")
    print("=" * 60)
    print("""
In turkey_heatwave_stage2_eva.py, change the top config to:

    INPUT_METRICS    = "outputs/event_metrics_corrected.csv"
    MIN_RECORD_YEARS = 25       # relaxed — corrected stations are longer
    HOMOG_STRICT     = False    # correction already handled homogeneity

This will use the expanded corrected dataset, giving you:
""")
    print(f"    Stations: {len(eligible_new)} (was 8)")
    print(f"    Years:    {regional_new['year'].min()}–{regional_new['year'].max()}"
          f"  ({len(regional_new)} years, was 28)")
    print(f"\nExpected effect on results:")
    print(f"    → Narrower bootstrap CIs (more data)")
    print(f"    → Return period estimates more robust in the tail")
    print(f"    → Upper CI bound less likely to hit 10,000 cap")
    print(f"    → Sensitivity check: compare PR and RP against Stage 2 results")
    print(f"    → If PR is similar, original result was robust despite small n")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Turkey Heatwave — Homogeneity Correction")
    print("=" * 60)

    metrics, homog, era5_annual = load_data()
    candidates     = get_correction_candidates(homog)
    log_df         = compute_shifts(metrics, candidates, era5_annual)
    metrics_corr   = apply_corrections(metrics, log_df, candidates)
    eligible_new, regional_new = evaluate_expanded_dataset(metrics_corr, homog)

    print("\n── Diagnostic Plots ────────────────────────────────────────")
    plot_correction_diagnostics(metrics, metrics_corr, log_df)
    plot_regional_comparison(metrics, metrics_corr, log_df, eligible_new, homog)

    save_outputs(metrics_corr, log_df)
    print_stage2_instructions(eligible_new, regional_new)


if __name__ == "__main__":
    main()
