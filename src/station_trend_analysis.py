"""
R2 station-trend analysis (October 2026 revision)
==================================================
From the v1 CERRA station-level attribution (outputs_cerra_stations_v1_ORIGINAL/
station_attribution.csv) and per-station TX3d series:
  1. OLS TX3d trend per station (°C/decade, 1985–2025)
  2. Spearman ρ of trend vs prob_ratio, intensity_shift (and alpha), status == OK stations
  3. Scatter of trend vs intensity shift; map of the negative-intensity-shift stations;
     clustering tests (south-west quadrant count, permutation tests on mean pairwise and
     nearest-neighbour great-circle distance vs random equal-size subsets of the network)
  4. Check: refit every station's NS-GEV point estimate with the fixed oct2026 code and the
     rebased GMST, to see whether the v1 FAILED stations change the negative-shift set.
Note: in the v1 file intensity_shift = alpha × 1.311 exactly (v1 GMST covariate), so it
ranks identically to alpha; rebasing scales it by 1.617/1.311 and leaves ranks and signs.

Inputs (read-only): outputs_cerra_stations_v1_ORIGINAL/, outputs_cerra_v1_ORIGINAL/, TUstations.csv
Output:             rebased/sensitivity_tests/R2_station_trends/
Usage:              python station_trend_analysis_oct2026.py [--force]
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy import stats

import gmst_covariate as gc26
import stage2_attribution as eva26

ATTR    = "outputs_cerra_stations_v1_ORIGINAL/station_attribution.csv"
METRICS = "outputs_cerra_v1_ORIGINAL/cerra_event_metrics.csv"
COORDS  = "TUstations.csv"
GMST    = "rebased/outputs_cerra_rebased_annual/gmst_rebased_1850-1900_annual.csv"
N_PERM  = 10000
SEED    = 42

FOCUS, CONTEXT, INK, MUTED = "#eb6834", "#898781", "#2b2b2b", "#898781"


def gc_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return 6371.0 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


def dist_matrix(df):
    la, lo = df["lat"].values, df["lon"].values
    return gc_km(la[:, None], lo[:, None], la[None, :], lo[None, :])


def cluster_stats(D, idx):
    sub = D[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), 1)
    nn = np.where(np.eye(len(idx), dtype=bool), np.inf, sub).min(axis=1)
    return sub[iu].mean(), nn.mean()


def station_trends(metrics):
    rows = []
    for stn, g in metrics.groupby("stn"):
        g = g.dropna(subset=["TX3d"])
        lr = stats.linregress(g["year"], g["TX3d"])
        rows.append({"stn": stn, "trend_C_per_decade": 10 * lr.slope, "trend_p": lr.pvalue,
                     "n_years_tx3d": len(g), "first_year": g["year"].min(), "last_year": g["year"].max()})
    return pd.DataFrame(rows)


def refit_all(metrics, gmst):
    """Point-estimate NS-GEV per station with the fixed oct2026 fit (no bootstrap)."""
    rows = []
    for stn, g in metrics.groupby("stn"):
        g = g.dropna(subset=["TX3d"]).sort_values("year")
        with contextlib.redirect_stdout(io.StringIO()):
            f = eva26.fit_nonstationary_gev(g["TX3d"].values, g["year"].map(gmst).values)
        rows.append({"stn": stn, "refit_converged": bool(f["converged"]), "refit_alpha": f["alpha"],
                     "refit_xi": f["xi"], "refit_delta_aic": f["delta_aic"]})
    return pd.DataFrame(rows)


def analyze(d, label):
    neg = (d["intensity_shift"] < 0).values
    print(f"\n── {label}: n = {len(d)}, negative ΔT = {int(neg.sum())} ──")
    rho = []
    for col in ["prob_ratio", "intensity_shift", "alpha"]:
        r, p = stats.spearmanr(d["trend_C_per_decade"], d[col])
        rho.append({"set": label, "x": "trend_C_per_decade", "y": col, "n": len(d), "spearman_rho": r, "p_value": p})
        print(f"  Spearman: trend vs {col:16s} ρ = {r:+.3f}   p = {p:.2g}")
    D = dist_matrix(d)
    idx = np.flatnonzero(neg)
    obs_pair, obs_nn = cluster_stats(D, idx)
    rng = np.random.default_rng(SEED)
    sims = np.array([cluster_stats(D, rng.choice(len(d), len(idx), replace=False)) for _ in range(N_PERM)])
    p_pair = (np.sum(sims[:, 0] <= obs_pair) + 1) / (N_PERM + 1)
    p_nn = (np.sum(sims[:, 1] <= obs_nn) + 1) / (N_PERM + 1)
    lon_med, lat_med = d["lon"].median(), d["lat"].median()
    sw = ((d["lon"] < lon_med) & (d["lat"] < lat_med)).values
    sw_p = stats.binomtest(int((sw & neg).sum()), len(idx), sw.mean(), alternative="greater").pvalue
    print(f"  SW quadrant (lon < {lon_med:.2f}°E, lat < {lat_med:.2f}°N): {int((sw & neg).sum())} of {len(idx)} "
          f"(expected {len(idx) * sw.mean():.1f}; one-sided binomial p = {sw_p:.2g})")
    print(f"  Mean pairwise distance {obs_pair:.0f} km vs random median {np.median(sims[:, 0]):.0f} km "
          f"(5th pct {np.percentile(sims[:, 0], 5):.0f}); permutation p = {p_pair:.2g}")
    print(f"  Mean nearest-neighbour {obs_nn:.0f} km vs random median {np.median(sims[:, 1]):.0f} km "
          f"(5th pct {np.percentile(sims[:, 1], 5):.0f}); permutation p = {p_nn:.2g}")
    clus = {"set": label, "n": len(d), "n_negative": len(idx), "lon_median": lon_med, "lat_median": lat_med,
            "sw_count": int((sw & neg).sum()), "sw_expected": len(idx) * sw.mean(), "sw_binom_p": sw_p,
            "mean_pairwise_km": obs_pair, "random_median_pairwise_km": np.median(sims[:, 0]), "p_pairwise": p_pair,
            "mean_nn_km": obs_nn, "random_median_nn_km": np.median(sims[:, 1]), "p_nn": p_nn, "n_perm": N_PERM}
    return rho, clus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = gc26.prepare_output_dir(Path("rebased/sensitivity_tests/R2_station_trends"), args.force)

    attr = pd.read_csv(ATTR)
    metrics = pd.read_csv(METRICS)
    coords = (pd.read_csv(COORDS)[["usaf", "name", "lat", "lon", "elev"]]
              .drop_duplicates("usaf").rename(columns={"usaf": "stn"}))
    df = attr.merge(station_trends(metrics), on="stn", how="left").merge(coords, on="stn", how="left")
    if df[["lat", "lon", "trend_C_per_decade"]].isna().any().any():
        raise ValueError("missing coordinates or trends for some stations")
    ok = df[df["status"] == "OK"].reset_index(drop=True)
    neg = ok["intensity_shift"] < 0
    print(f"Stations: {len(df)} total, {len(ok)} OK, {int((df['status'] != 'OK').sum())} FAILED; "
          f"negative intensity shift: {int(neg.sum())}")
    print(f"Record length (years): all stations {df['n_years_tx3d'].min()}–{df['n_years_tx3d'].max()} (TX3d series)")

    # 2–3. Spearman and clustering, on all OK stations and on unique series only
    # (17 groups of CERRA "stations" share an identical TX3d series, i.e. the same grid cell)
    key = metrics.sort_values("year").groupby("stn")["TX3d"].apply(lambda v: tuple(np.round(v.values, 3)))
    ok["series_group"] = ok["stn"].map(key.map({k: i for i, k in enumerate(pd.unique(key))}))
    ok_u = ok.sort_values("stn").drop_duplicates("series_group").reset_index(drop=True)
    rho_rows, clus_rows = [], []
    for label, d in [("all OK stations", ok), ("unique series", ok_u)]:
        rho, clus = analyze(d, label)
        rho_rows += rho; clus_rows.append(clus)
    rho_dt = [r for r in rho_rows if r["y"] == "intensity_shift" and r["set"] == "all OK stations"][0]
    c0 = clus_rows[0]
    lon_med, lat_med, p_pair = c0["lon_median"], c0["lat_median"], c0["p_pairwise"]
    sw = (ok["lon"] < lon_med) & (ok["lat"] < lat_med)
    idx = np.flatnonzero(neg.values)

    # Negative stations vs network
    g_neg, g_rest = ok.loc[neg, "trend_C_per_decade"], ok.loc[~neg, "trend_C_per_decade"]
    mw = stats.mannwhitneyu(g_neg, g_rest, alternative="two-sided")
    print(f"  Trend (°C/decade): negative-shift median {g_neg.median():+.3f} vs others {g_rest.median():+.3f} "
          f"(Mann–Whitney p = {mw.pvalue:.2g}); all OK stations median {ok['trend_C_per_decade'].median():+.3f}")
    cols = ["stn", "name", "lat", "lon", "elev", "intensity_shift", "alpha", "prob_ratio",
            "trend_C_per_decade", "trend_p", "n_years_tx3d", "delta_aic"]
    negtab = ok.loc[neg, cols + ["series_group"]].sort_values("lon")
    print("\n" + negtab.round(3).to_string(index=False))

    # 4. Refit check (fixed code, rebased GMST)
    gmst = pd.read_csv(GMST, index_col=0)["gmst"]
    rf = df[["stn", "status", "intensity_shift", "alpha"]].merge(refit_all(metrics, gmst), on="stn")
    rf["refit_dT_rebased"] = rf["refit_alpha"] * float(gmst.loc[2025])
    okr = rf[rf["status"] == "OK"]
    print("\n── Refit check: fixed oct2026 fit, rebased GMST (point estimates, all 190) ──")
    print(f"  converged: {int(rf['refit_converged'].sum())}/190 "
          f"(v1 FAILED stations now converged: {int(rf.loc[rf['status'] != 'OK', 'refit_converged'].sum())}"
          f"/{int((rf['status'] != 'OK').sum())})")
    print(f"  v1-OK stations: max |refit α − v1 α| = {(okr['refit_alpha'] - okr['alpha']).abs().max():.3f}")
    newneg = rf[rf["refit_converged"] & (rf["refit_alpha"] < 0)]
    same = set(newneg["stn"]) == set(ok.loc[neg, "stn"])
    print(f"  refit negative set identical to the v1 negative set: {same}")
    print(f"  negative α (⇔ negative ΔT): {len(newneg)} of {int(rf['refit_converged'].sum())} "
          f"(of which previously FAILED: {int((newneg['status'] != 'OK').sum())})")

    # Outputs
    df.merge(rf.drop(columns=["status", "intensity_shift", "alpha"]), on="stn").to_csv(out / "station_trends_attribution.csv", index=False)
    negtab.to_csv(out / "negative_shift_stations.csv", index=False)
    pd.DataFrame(rho_rows).to_csv(out / "spearman.csv", index=False)
    pd.DataFrame(clus_rows).to_csv(out / "clustering.csv", index=False)

    # Figure 1: trend vs intensity shift
    r_dt = rho_dt
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.scatter(ok.loc[~neg, "trend_C_per_decade"], ok.loc[~neg, "intensity_shift"], s=26, color=CONTEXT,
               alpha=0.65, edgecolor="white", linewidth=0.6, label=f"ΔT ≥ 0 (n = {int((~neg).sum())})", zorder=2)
    ax.scatter(ok.loc[neg, "trend_C_per_decade"], ok.loc[neg, "intensity_shift"], s=40, color=FOCUS,
               edgecolor="white", linewidth=0.8, label=f"ΔT < 0 (n = {int(neg.sum())})", zorder=3)
    ax.set_xlabel("TX3d trend 1985–2025 (°C per decade)", color=INK)
    ax.set_ylabel("Station intensity shift ΔT (°C, v1 file)", color=INK)
    ax.set_title(f"CERRA stations: trend vs intensity shift  (Spearman ρ = {r_dt['spearman_rho']:.2f}, "
                 f"n = {r_dt['n']})", fontsize=10, color=INK, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "R2_trend_vs_intensity_shift.png", dpi=300)
    plt.close(fig)

    # Figure 2: map
    fig = plt.figure(figsize=(8.6, 4.4))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([25.5, 45.2, 35.6, 42.4], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"),
                   facecolor="none", edgecolor=MUTED, linewidth=0.5)
    ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "10m"),
                   facecolor="none", edgecolor=MUTED, linewidth=0.4, linestyle=":")
    fail = df[df["status"] != "OK"]
    ax.scatter(fail["lon"], fail["lat"], s=14, facecolor="none", edgecolor=CONTEXT, linewidth=0.6,
               label=f"v1 fit FAILED (n = {len(fail)})", transform=ccrs.PlateCarree(), zorder=2)
    ax.scatter(ok.loc[~neg, "lon"], ok.loc[~neg, "lat"], s=14, color=CONTEXT, alpha=0.7,
               label=f"ΔT ≥ 0 (n = {int((~neg).sum())})", transform=ccrs.PlateCarree(), zorder=3)
    ax.scatter(ok.loc[neg, "lon"], ok.loc[neg, "lat"], s=46, color=FOCUS, edgecolor="white", linewidth=0.8,
               label=f"ΔT < 0 (n = {int(neg.sum())})", transform=ccrs.PlateCarree(), zorder=4)
    ax.plot([lon_med, lon_med], [35.6, lat_med], color=MUTED, lw=0.6, ls="--", transform=ccrs.PlateCarree())
    ax.plot([25.5, lon_med], [lat_med, lat_med], color=MUTED, lw=0.6, ls="--", transform=ccrs.PlateCarree())
    ax.set_title(f"Negative-intensity-shift stations  (SW quadrant: {int((sw & neg).sum())}/{len(idx)}; "
                 f"pairwise-distance permutation p = {p_pair:.2g})", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, -0.22), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "R2_negative_shift_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
