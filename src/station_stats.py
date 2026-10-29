"""
§4.3 / Figure 6 statistics from the oct2026 station-level attribution, side by side with v1.

Reads (read-only):
  outputs_cerra_stations_v1_ORIGINAL/station_attribution.csv            (v1, as in v9 §4.3)
  rebased/outputs_cerra_stations_rebased_annual/station_attribution.csv (oct2026, unbounded)
  rebased/outputs_cerra_stations_rebased_annual_xibound/station_attribution.csv (xi >= -1)
  TUstations.csv (coordinates)
Writes:
  rebased/outputs_cerra_stations_rebased_annual_xibound/section43_stats.csv
  rebased/outputs_cerra_stations_rebased_annual_xibound/xi_bound_by_station.csv
Usage: python station_stats_oct2026.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

V1  = "outputs_cerra_stations_v1_ORIGINAL/station_attribution.csv"
UNB = "rebased/outputs_cerra_stations_rebased_annual/station_attribution.csv"
NEW = "rebased/outputs_cerra_stations_rebased_annual_xibound/station_attribution.csv"
POINT_COLS = ["event_value", "rp_factual", "rp_counter", "prob_ratio", "intensity_shift",
              "delta_aic", "alpha"]
SW_COAST = {172320, 172345, 172953, 172950, 172960, 173800, 173750, 173020, 173000, 170674, 173200}


def stats_for(path):
    df = pd.read_csv(path)
    ok = df[df["status"] == "OK"]
    n = len(ok)
    neg = ok[ok["intensity_shift"] < 0]
    s = {
        "stations total": len(df),
        "converged fits": n,
        "median RP factual (yr)": ok["rp_factual"].median(),
        "RP factual p10 (yr)": ok["rp_factual"].quantile(0.1),
        "RP factual p90 (yr)": ok["rp_factual"].quantile(0.9),
        "median RP counterfactual (yr)": ok["rp_counter"].median(),
        "RP counterfactual > 1000 yr (n)": int((ok["rp_counter"] > 1000).sum()),
        "RP counterfactual > 1000 yr (%)": 100 * (ok["rp_counter"] > 1000).mean(),
        "median PR": ok["prob_ratio"].median(),
        "PR > 10 (n)": int((ok["prob_ratio"] > 10).sum()),
        "PR > 10 (%)": 100 * (ok["prob_ratio"] > 10).mean(),
        "median intensity shift (°C)": ok["intensity_shift"].median(),
        "min intensity shift (°C)": ok["intensity_shift"].min(),
        "max intensity shift (°C)": ok["intensity_shift"].max(),
        "ΔAIC > 2 (n)": int((ok["delta_aic"] > 2).sum()),
        "ΔAIC > 2 (%)": 100 * (ok["delta_aic"] > 2).mean(),
        "negative intensity shift (n)": len(neg),
        "negative intensity shift (%)": 100 * len(neg) / n,
        "negative set == v1 SW-coastal 11": set(neg["stn"]) == SW_COAST,
        "median alpha": ok["alpha"].median(),
        "alpha > 3 (n)": int((ok["alpha"] > 3).sum()),
    }
    if "n_boot_converged" in ok:
        s["bootstrap converged, min per station"] = int(ok["n_boot_converged"].min())
        s["bootstrap converged, median per station"] = float(ok["n_boot_converged"].median())
    return s, ok


def main():
    has_unb = Path(UNB).exists()           # unbounded-rebased station run may not exist
    v1, _ = stats_for(V1)
    new, ok = stats_for(NEW)
    cols = {"v1 (v9 §4.3)": pd.Series(v1)}
    if has_unb:
        unb, _ = stats_for(UNB)
        cols["oct2026 unbounded"] = pd.Series(unb)
    else:
        print(f"NOTE: {UNB} not found — unbounded-rebased column skipped "
              f"(0 point fits touch xi = -1, so bounded point estimates equal the unbounded ones).")
    cols["oct2026 xi >= -1"] = pd.Series(new)
    tab = pd.DataFrame(cols)
    out = Path(NEW).parent / "section43_stats.csv"
    tab.to_csv(out)
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(tab.to_string(float_format=lambda x: f"{x:,.2f}"))
    print(f"\nWritten: {out}")

    # Point estimates: bounded vs unbounded run, as written to disk
    if has_unb:
        u = pd.read_csv(UNB, dtype=str).set_index("stn")
        b = pd.read_csv(NEW, dtype=str).set_index("stn")
        diff = [stn for stn in b.index if not (u.loc[stn, POINT_COLS] == b.loc[stn, POINT_COLS]).all()]
        print(f"\nPoint estimates identical (text) to the unbounded run: "
              f"{len(b) - len(diff)}/{len(b)} stations" + (f"; differ: {diff}" if diff else ""))
    print(f"Point fits that touched xi = -1: {int(ok['point_touch_xi_bound'].sum())}")

    # Resamples touching the bound, per station
    tb = ok[["stn", "n_boot_touch_xi_bound", "n_boot_touch_xi_bound_ns", "n_boot_xi_at_bound",
             "n_boot_converged"]].copy()
    tb["name"] = tb["stn"].map(pd.read_csv("TUstations.csv").drop_duplicates("usaf").set_index("usaf")["name"])
    tb = tb.sort_values("n_boot_touch_xi_bound", ascending=False)
    tb.to_csv(Path(NEW).parent / "xi_bound_by_station.csv", index=False)
    t = tb["n_boot_touch_xi_bound"]
    print(f"\nResamples touching xi = -1: total {t.sum()} of {2000 * len(tb)} "
          f"({100 * t.sum() / (2000 * len(tb)):.2f}%); stations with any: {(t > 0).sum()}/{len(tb)}; "
          f"median per station {t.median():.0f}; max {t.max()}")
    print(f"  count bins (stations): 0: {(t == 0).sum()}, 1–10: {t.between(1, 10).sum()}, "
          f"11–100: {t.between(11, 100).sum()}, 101–500: {t.between(101, 500).sum()}, >500: {(t > 500).sum()}")
    print(tb.head(20).to_string(index=False))

    # Negative-shift stations in the new run, with v1 values for comparison
    old = pd.read_csv(V1).set_index("stn")
    coords = pd.read_csv("TUstations.csv").drop_duplicates("usaf").set_index("usaf")
    neg = ok[ok["intensity_shift"] < 0].copy()
    neg["name"] = neg["stn"].map(coords["name"])
    neg["lon"] = neg["stn"].map(coords["lon"])
    neg["v1_intensity_shift"] = neg["stn"].map(old["intensity_shift"])
    print("\nNegative-ΔT stations (oct2026):")
    print(neg[["stn", "name", "lon", "alpha", "alpha_lo", "alpha_hi", "intensity_shift", "di_lo", "di_hi",
               "v1_intensity_shift", "delta_aic", "n_boot_converged"]].sort_values("lon").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
