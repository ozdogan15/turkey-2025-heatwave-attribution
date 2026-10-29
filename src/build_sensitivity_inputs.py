"""
Inputs for the R1-M4 sensitivity tests (October 2026 revision)
==============================================================
1. Year-coverage tables (reviewer request): for each dataset, per year, the number of
   eligible stations with a valid TX3d, the ≥50% threshold, and whether the year is
   excluded from the regional index.
2. GSOD fixed-station indices: regional TX3d over a fixed subset of the 74 eligible
   (homogeneity-corrected) stations
     fixed90  — stations with a valid TX3d in ≥90% of 1980–2025 (≥42 of 46 years)
     fixed100 — stations with a valid TX3d in every year 1980–2025 (strict check)
   Check: the full-network index rebuilt here equals the saved v1 regional series.

Inputs (read-only): outputs_*_v1_ORIGINAL/
Outputs:            rebased/sensitivity_tests/derived/
Usage:              python build_sensitivity_inputs_oct2026.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from build_areamean_index_oct2026 import MIN_RECORD

OUT = Path("rebased/sensitivity_tests/derived")
YEARS = (1980, 2025)

DATASETS = {   # label -> (event metrics, homogeneity results or None, saved regional series, value col)
    "GSOD":             ("outputs_GSOD_v1_ORIGINAL/event_metrics_corrected.csv",
                         "outputs_GSOD_v1_ORIGINAL/homogeneity_results.csv",
                         "outputs_GSOD_v1_ORIGINAL/regional_index.csv", "value"),
    "GSOD_uncorrected": ("outputs_GSOD_v1_ORIGINAL/event_metrics.csv",
                         "outputs_GSOD_v1_ORIGINAL/homogeneity_results.csv",
                         "outputs_GSOD_uncorrected_v1_ORIGINAL/regional_index.csv", "value"),
    "cerra":            ("outputs_cerra_v1_ORIGINAL/cerra_event_metrics.csv", None,
                         "outputs_cerra_v1_ORIGINAL/cerra_tx3d.csv", "tx3d"),
    "cpc":              ("outputs_cpc_v1_ORIGINAL/cpc_event_metrics.csv", None,
                         "outputs_cpc_v1_ORIGINAL/cpc_tx3d.csv", "tx3d"),
}


def eligible_stations(metrics, homog):
    """v1 station eligibility (GSOD: select_stations, HOMOG_STRICT=False; CERRA/CPC: build_regional_index)."""
    if homog is not None:
        rec = homog["year_end"] - homog["year_start"] + 1
        elig = set(homog["stn"]) & set(homog.loc[rec >= MIN_RECORD, "stn"])
    else:
        span = metrics.groupby("stn")["year"].agg(["min", "max"])
        elig = set(span.index[(span["max"] - span["min"] + 1) >= MIN_RECORD])
    return sorted(elig & set(metrics.loc[metrics["year"] == 2025, "stn"]))


def coverage_table(label, metrics, homog, saved, col):
    elig = eligible_stations(metrics, homog)
    sel = metrics[metrics["stn"].isin(elig) & metrics["TX3d"].notna()]
    thresh = max(1, int(0.5 * len(elig)))
    years = range(int(metrics["year"].min()), int(metrics["year"].max()) + 1)
    cov = (sel.groupby("year")["stn"].nunique().reindex(years, fill_value=0)
           .rename("n_stations").reset_index())
    cov.insert(0, "dataset", label)
    cov["n_eligible"] = len(elig)
    cov["threshold_50pct"] = thresh
    cov["excluded"] = cov["n_stations"] < thresh
    kept = cov.loc[~cov["excluded"], "year"]
    ref = pd.read_csv(saved)["year"]
    if set(kept) != set(ref):
        raise AssertionError(f"{label}: kept years differ from the saved v1 regional series")
    exc = cov.loc[cov["excluded"], "year"].tolist()
    print(f"  {label:17s} eligible={len(elig):3d}  threshold={thresh:3d}  years in data "
          f"{cov['year'].min()}–{cov['year'].max()}  min stations/yr={cov['n_stations'].min()}  "
          f"excluded: {exc if exc else 'none'}")
    return cov


def fixed_station_index(metrics, homog, saved):
    elig = eligible_stations(metrics, homog)
    sel = metrics[metrics["stn"].isin(elig) & metrics["TX3d"].notna()
                  & metrics["year"].between(*YEARS)]
    n_years = YEARS[1] - YEARS[0] + 1
    frac = sel.groupby("stn")["year"].nunique() / n_years

    full = sel.groupby("year")["TX3d"].mean()
    ref = pd.read_csv(saved).set_index("year")["value"]
    if (full - ref).abs().max() > 1e-9:
        raise AssertionError("GSOD full-network index does not reproduce the saved v1 series")
    print(f"  Check: full-network GSOD index rebuilt = saved v1 index (max diff "
          f"{(full - ref).abs().max():.1e})")

    for name, cut in [("fixed90", 0.9), ("fixed100", 1.0)]:
        stns = frac.index[frac >= cut - 1e-12]
        sub = sel[sel["stn"].isin(stns)]
        reg = sub.groupby("year").agg(tx3d=("TX3d", "mean"), n_stns=("stn", "nunique")).reset_index()
        reg["full_network_tx3d"] = reg["year"].map(full)
        reg.to_csv(OUT / f"GSOD_{name}_tx3d.csv", index=False)
        pd.Series(sorted(stns), name="stn").to_csv(OUT / f"GSOD_{name}_stations.csv", index=False)
        r25 = reg.loc[reg["year"] == 2025].iloc[0]
        print(f"  GSOD {name}: {len(stns)} of {len(elig)} stations; stations/yr {reg['n_stns'].min()}–"
              f"{reg['n_stns'].max()}; years {reg['year'].min()}–{reg['year'].max()} (n={len(reg)}); "
              f"2025 = {r25['tx3d']:.2f} °C vs full {r25['full_network_tx3d']:.2f}; "
              f"r(full) = {reg['tx3d'].corr(reg['full_network_tx3d']):.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("── Year coverage (≥50%-of-eligible-stations rule) ─────────────")
    tabs = []
    for label, (m, h, saved, col) in DATASETS.items():
        tabs.append(coverage_table(label, pd.read_csv(m), pd.read_csv(h) if h else None, saved, col))
    pd.concat(tabs).to_csv(OUT / "year_coverage_by_dataset.csv", index=False)
    print(f"  Written: {OUT / 'year_coverage_by_dataset.csv'}")

    print("\n── GSOD fixed-station subsets ─────────────────────────────────")
    m, h, saved, _ = DATASETS["GSOD"]
    fixed_station_index(pd.read_csv(m), pd.read_csv(h), saved)

    # Uncorrected counterpart on the SAME fixed stations (Table 2 on the fixed network).
    # Completeness is identical (the correction only shifts values), so this is a check.
    m_u, h_u, saved_u, _ = DATASETS["GSOD_uncorrected"]
    mu = pd.read_csv(m_u)
    stns = pd.read_csv(OUT / "GSOD_fixed90_stations.csv")["stn"]
    sub = mu[mu["stn"].isin(stns) & mu["TX3d"].notna() & mu["year"].between(*YEARS)]
    reg = sub.groupby("year").agg(tx3d=("TX3d", "mean"), n_stns=("stn", "nunique")).reset_index()
    corr = pd.read_csv(OUT / "GSOD_fixed90_tx3d.csv")
    if not reg[["year", "n_stns"]].equals(corr[["year", "n_stns"]]):
        raise AssertionError("uncorrected fixed90 station-years differ from corrected fixed90")
    reg.to_csv(OUT / "GSOD_uncorrected_fixed90_tx3d.csv", index=False)
    r25 = reg.loc[reg["year"] == 2025, "tx3d"].item()
    print(f"  GSOD_uncorrected fixed90: same {len(stns)} stations and station-years as corrected; "
          f"2025 = {r25:.2f} °C; mean(corrected − uncorrected) = {(corr['tx3d'] - reg['tx3d']).mean():+.3f} °C")


if __name__ == "__main__":
    main()
