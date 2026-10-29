"""
Area-mean-first regional TX3d index (October 2026 revision, sensitivity test)
=============================================================================
Primary index (v1):   regional TX3d = mean over stations of each station's JJA max 3-day mean
Area-mean-first:      regional TX3d = JJA max of the 3-day running mean of the daily
                      network-mean Tmax

To isolate the order of operations, the area-mean-first index uses exactly the
primary index's network:
  - same eligible stations (GSOD: homogeneity list ∩ ≥25-yr record ∩ has 2025;
    CERRA: ≥25-yr record ∩ has 2025)
  - same station-years (those passing the JJA-completeness test in v1)
  - same years (≥50% of stations present)
  - GSOD: same additive homogeneity shifts (pre-breakpoint years), applied to daily Tmax

Daily network mean: calendar days; a day is valid if ≥ DAY_COVERAGE of that year's
network stations report. 3-day centred mean requires all 3 days valid.

Checks (abort on failure):
  1. station TX3d recomputed from daily data (v1 row-based rolling) == v1 event metrics
  2. primary regional index rebuilt from v1 event metrics == saved v1 regional series

Inputs (read-only):  outputs_GSOD_v1_ORIGINAL/, outputs_cerra_v1_ORIGINAL/
Outputs:             rebased/derived_oct2026/<dataset>_areamean_tx3d.csv
Usage:               python build_areamean_index_oct2026.py [--cerra]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR       = Path("rebased/derived_oct2026")
DAY_COVERAGE  = 0.75
JJA           = [6, 7, 8]
MIN_RECORD    = 25


def primary_network(metrics, homog=None):
    """Replicate v1 station selection and regional-year filter; return selected station-years."""
    if homog is not None:   # GSOD: select_stations() with HOMOG_STRICT = False
        homog = homog.assign(record_length=homog["year_end"] - homog["year_start"] + 1)
        eligible = set(homog["stn"]) & set(homog.loc[homog["record_length"] >= MIN_RECORD, "stn"])
    else:                   # CERRA: build_regional_index()
        span = metrics.groupby("stn")["year"].agg(["min", "max"])
        eligible = set(span.index[(span["max"] - span["min"] + 1) >= MIN_RECORD])
    eligible &= set(metrics.loc[metrics["year"] == 2025, "stn"])
    sel = metrics[metrics["stn"].isin(eligible)]
    n_yr = sel.groupby("year")["stn"].count()
    keep_years = n_yr.index[n_yr >= max(1, int(0.5 * len(eligible)))]
    return sel[sel["year"].isin(keep_years)], sorted(eligible)


def check_station_tx3d(daily, sel, label):
    """v1 definition: centred 3-row rolling mean over the station's full daily record, max over JJA days."""
    worst = 0.0
    for stn, g in daily.groupby("stn"):
        g = g.sort_values("date").set_index("date")
        roll = g["tmax"].rolling(3, min_periods=3, center=True).mean()
        jja = g[g.index.month.isin(JJA)]
        mine = roll[roll.index.isin(jja.index)].groupby(jja.index.year).max()
        ref = sel[sel["stn"] == stn].set_index("year")["TX3d"]
        worst = max(worst, (mine.reindex(ref.index) - ref).abs().max())
    print(f"  Check 1 ({label}): max |station TX3d from daily − v1 TX3d| = {worst:.4f} °C")
    if not worst < 0.0011:     # v1 values are rounded to 0.001
        raise AssertionError(f"{label}: daily data do not reproduce v1 station TX3d")


def area_mean_index(daily, sel):
    """JJA max of the centred 3-day mean of the daily network-mean Tmax, per year."""
    sy = set(zip(sel["stn"], sel["year"]))
    d = daily[[(s, y) in sy for s, y in zip(daily["stn"], daily["date"].dt.year)]]
    d = d[d["date"].dt.month.isin([5] + JJA + [9])]          # May 31 / Sep 1 for edge windows
    n_net = sel.groupby("year")["stn"].nunique()
    rows = []
    for year, g in d.groupby(d["date"].dt.year):
        if year not in n_net.index:
            continue
        days = pd.date_range(f"{year}-05-31", f"{year}-09-01", freq="D")
        piv = g.pivot(index="date", columns="stn", values="tmax").reindex(days)
        n_rep = piv.notna().sum(axis=1)
        net = piv.mean(axis=1).where(n_rep >= DAY_COVERAGE * n_net[year])
        tx3 = net.rolling(3, min_periods=3, center=True).mean()
        jja = tx3[tx3.index.month.isin(JJA)]
        cov = (n_rep[n_rep.index.month.isin(JJA)] / n_net[year])
        rows.append({"year": year, "tx3d": jja.max(), "n_stns": int(n_net[year]),
                     "peak_date": jja.idxmax().date().isoformat(),
                     "jja_days_valid": int(jja.notna().sum()),
                     "mean_daily_coverage": round(float(cov.mean()), 3),
                     "min_daily_coverage": round(float(cov.min()), 3)})
    return pd.DataFrame(rows)


def run(label, daily, metrics, homog, v1_regional, v1_col):
    print(f"\n── {label} ─────────────────────────────────────────────")
    sel, stns = primary_network(metrics, homog)
    print(f"  Network: {len(stns)} stations, {sel['year'].nunique()} years, {len(sel)} station-years")
    daily = daily[daily["stn"].isin(stns)]
    check_station_tx3d(daily, sel, label)

    prim = sel.groupby("year")["TX3d"].mean()
    ref = pd.read_csv(v1_regional).set_index("year")[v1_col]
    diff = (prim - ref).abs().max()
    print(f"  Check 2 ({label}): max |rebuilt primary index − saved v1 index| = {diff:.2e} °C")
    if not diff < 1e-9:
        raise AssertionError(f"{label}: cannot reproduce the saved v1 regional index")

    am = area_mean_index(daily, sel)
    am["primary_tx3d"] = am["year"].map(prim)
    am["diff_vs_primary"] = am["tx3d"] - am["primary_tx3d"]
    if am["tx3d"].isna().any() or (am["jja_days_valid"] < 0.75 * 92).any():
        raise AssertionError(f"{label}: area-mean index has years with insufficient coverage")
    out = OUT_DIR / f"{label}_areamean_tx3d.csv"
    am.to_csv(out, index=False)
    r25 = am.loc[am["year"] == 2025].iloc[0]
    print(f"  Daily coverage (fraction of that year's network): mean {am['mean_daily_coverage'].mean():.3f}, "
          f"worst day {am['min_daily_coverage'].min():.3f}")
    print(f"  Area-mean-first − primary: mean {am['diff_vs_primary'].mean():+.2f} °C "
          f"(range {am['diff_vs_primary'].min():+.2f} to {am['diff_vs_primary'].max():+.2f}); "
          f"r = {am['tx3d'].corr(am['primary_tx3d']):.3f}")
    print(f"  2025: area-mean-first {r25['tx3d']:.2f} °C (peak 3-day window centred {r25['peak_date']}) "
          f"vs primary {r25['primary_tx3d']:.2f} °C")
    print(f"  Written: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cerra", action="store_true", help="also build the CERRA index")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    g = "outputs_GSOD_v1_ORIGINAL"
    daily = pd.read_csv(f"{g}/gsod_qc_clean.csv", usecols=["stn", "date", "tmax"], parse_dates=["date"])
    log = pd.read_csv(f"{g}/correction_log.csv")
    for _, c in log[log["status"].str.startswith("OK")].iterrows():   # v1 apply_corrections()
        pre = (daily["stn"] == c["stn"]) & (daily["date"].dt.year < int(c["breakpoint"]))
        daily.loc[pre, "tmax"] += c["shift"]
    run("GSOD", daily, pd.read_csv(f"{g}/event_metrics_corrected.csv"),
        pd.read_csv(f"{g}/homogeneity_results.csv"), f"{g}/regional_index.csv", "value")

    if args.cerra:
        c = "outputs_cerra_v1_ORIGINAL"
        daily = pd.read_csv(f"{c}/cerra_daily_tmax.csv", usecols=["stn", "date", "tmax"], parse_dates=["date"])
        run("cerra", daily, pd.read_csv(f"{c}/cerra_event_metrics.csv"), None,
            f"{c}/cerra_tx3d.csv", "tx3d")


if __name__ == "__main__":
    main()
