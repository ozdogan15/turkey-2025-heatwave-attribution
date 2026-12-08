"""
Turkey Heatwave Attribution — CPC Global Temperature Pipeline
=============================================================
OCT-2026 REVISION COPY (original: turkey_cpc_pipeline.py, unchanged)
  - GMST covariate rebased from 1951–1980 to 1850–1900 (gmst_covariate.py)
  - Regional TX3d series read from outputs_cpc_v1_ORIGINAL/cpc_tx3d.csv;
    steps 1–4 below are NOT re-run, so only the covariate changes vs Table 1
  - Three-dataset comparison plot (step 8) disabled
  - Output: rebased/outputs_cpc_rebased_<variant>/ (no-overwrite guard)
  Usage: python turkey_cpc_pipeline_oct2026.py --variant annual

Third independent line of evidence alongside GSOD and CERRA.

Dataset: NOAA/PSL CPC Global Temperature (0.5° gridded, 1979–present)
         https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html
         Pre-extracted at station locations → single CSV file

Key advantages over other datasets:
  - Starts 1979 → longest record (46 years)
  - Fully observational (not reanalysis)
  - No homogeneity correction needed (spatially consistent gridded product)
  - No sub-daily aggregation needed (already daily Tmax)
  - Global coverage → same pipeline works anywhere

Input CSV format:
  YYYYMMDD,country,elev,lat,lon,name,tmax,id,wban

Steps:
  1. Load + parse single CSV
  2. QC (hard limits + spike detection)
  3. Compute annual JJA event metrics (TX3d, TXx, TX7d, HWD)
  4. Build regional index
  5. GMST covariate
  6. Non-stationary GEV + bootstrap
  7. Attribution metrics
  8. Three-dataset comparison (GSOD + CERRA + CPC)

Outputs: outputs_cpc/
  cpc_event_metrics.csv
  cpc_regional_index.csv
  cpc_ns_gev_params.csv
  cpc_attribution_results.csv
  cpc_01_coverage.png
  cpc_02_event_metrics.png
  cpc_03_return_levels.png
  cpc_04_three_dataset_comparison.png

Dependencies: pandas, numpy, scipy, matplotlib, requests
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma
import argparse

import gmst_covariate as gc26

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CPC_FILE     = "CPC_tu_station_tmax_clean.csv"      # your extracted CPC CSV
INPUT_REGIONAL = "outputs_cpc_v1_ORIGINAL/cpc_tx3d.csv"   # saved v1 regional series (read-only)
OUTPUT_DIR   = None    # set in main(): rebased/outputs_cpc_rebased_<variant>
# oct2026: xi >= -1 (the GEV likelihood is unbounded for xi < -1, so no MLE exists there).
# Passed to Nelder-Mead as bounds: points are clipped only if they cross xi = -1, so
# fits that never reach the bound are unchanged.
XI_MIN       = -1.0
BOUNDS_STAT  = [(None, None), (None, None), (XI_MIN, None)]                 # mu, log sigma, xi
BOUNDS_NS    = [(None, None), (None, None), (None, None), (XI_MIN, None)]   # mu0, alpha, log sigma, xi

# Filter to Turkey only (country code) — set None to use all rows
COUNTRY_FILTER = None    # None = use all stations (no country filter)

# QC
TMAX_HARD_MIN  = -5.0
TMAX_HARD_MAX  = 55.0
Z_SCORE_THRESH = 4.5

# Season and metrics
JJA_MONTHS   = [6, 7, 8]
MIN_JJA_DAYS = 60
ROLLING_DAYS = 3
PRIMARY_METRIC = "TX3d"

# Station selection for EVA
MIN_RECORD_YEARS = 25    # 13 stations have 25-30yr records; lowered to include all
REQUIRE_2025     = True

# EVA settings
PREINDUSTRIAL_GMST = 0.0
N_BOOTSTRAP        = 2000
CI_LEVEL           = 0.95
RANDOM_SEED        = 42
RP_RANGE           = np.logspace(0, 3, 500)
RP_CAP             = 10000

# Paths to other dataset results for comparison (set None to skip)
GSOD_ATTR_FILE   = "outputs/attribution_results.csv"
GSOD_PARAMS_FILE = "outputs/ns_gev_params.csv"
GSOD_REG_FILE    = "outputs/regional_index.csv"
CERRA_ATTR_FILE  = "outputs_cerra/cerra_attribution_results.csv"
CERRA_PARAMS_FILE= "outputs_cerra/cerra_ns_gev_params.csv"
CERRA_REG_FILE   = "outputs_cerra/cerra_regional_index.csv"

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD AND PARSE CPC DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_cpc(filepath, country_filter=COUNTRY_FILTER):
    """
    Load CPC CSV. Handles the YYYYMMDD date format.
    Filters to country if specified.
    Returns long-format DataFrame with columns:
      stn, date, year, month, tmax, lat, lon, name
    """
    print(f"Loading {filepath}...")

    df = pd.read_csv(
        filepath,
        dtype={"YYYYMMDD": str},
        low_memory=False
    )

    # Normalise column names
    df.columns = df.columns.str.strip().str.lower()

    # Map column names — CPC format
    col_map = {}
    for c in df.columns:
        # YYYYMMDD is the literal column header name in CPC data
        if c in ("yyyymmdd","date","datestr","date_str"): col_map[c] = "datestr"
        elif c in ("tmax","tx","temperature_max"):        col_map[c] = "tmax"
        elif c in ("lat","latitude"):                     col_map[c] = "lat"
        elif c in ("lon","longitude","lng"):              col_map[c] = "lon"
        elif c in ("country","ctry","iso"):               col_map[c] = "country"
        elif c in ("name","station_name"):                col_map[c] = "name"
        # Note: "id" and "wban" handled separately below
    df = df.rename(columns=col_map)

    # Parse YYYYMMDD date
    # Handle both int64 (19790601) and string ("19790601") date formats
    df["date"]  = pd.to_datetime(df["datestr"].astype(str).str.strip().str[:8], format="%Y%m%d")
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Build station ID: use "id" column directly if present (your CPC format has it)
    # Combine with country to ensure uniqueness across countries
    cols_lower = {c.lower(): c for c in df.columns}
    if "id" in cols_lower:
        id_col = cols_lower["id"]
        if "country" in df.columns:
            # country+id is globally unique
            df["stn"] = (df["country"].astype(str).str.strip() + "_" +
                         df[id_col].astype(str).str.strip())
        else:
            df["stn"] = df[id_col].astype(str).str.strip()
    elif "wban" in cols_lower:
        wban_col = cols_lower["wban"]
        # Only use wban if it is not all 99999
        wban_vals = df[wban_col].astype(str).str.strip()
        if (wban_vals == "99999").mean() < 0.9:
            df["stn"] = wban_vals
        else:
            df["stn"] = (df["lat"].round(3).astype(str) + "_" +
                         df["lon"].round(3).astype(str))
    else:
        # Fallback: lat_lon as unique identifier
        df["stn"] = (df["lat"].round(3).astype(str) + "_" +
                     df["lon"].round(3).astype(str))

    df["stn"]  = df["stn"].astype(str).str.strip()
    df["tmax"] = pd.to_numeric(df["tmax"], errors="coerce")

    # Filter to country
    if country_filter and "country" in df.columns:
        before = df["stn"].nunique()
        df = df[df["country"].str.upper() == country_filter.upper()].copy()
        after = df["stn"].nunique()
        print(f"  Country filter '{country_filter}': "
              f"{before} → {after} stations")

    # Remove missing tmax
    df = df.dropna(subset=["tmax"])

    print(f"  Rows:     {len(df):,}")
    print(f"  Stations: {df['stn'].nunique()}")
    print(f"  Sample station IDs: {df['stn'].unique()[:5].tolist()}")
    print(f"  Years:    {df['year'].min()}–{df['year'].max()}")
    print(f"  Tmax range: {df['tmax'].min():.1f}–{df['tmax'].max():.1f}°C")

    return df[["stn","date","year","month","tmax","lat","lon",
               "name" if "name" in df.columns else "stn"]
              ].copy()


# ─────────────────────────────────────────────────────────────────────────────
# 2. QC
# ─────────────────────────────────────────────────────────────────────────────

def qc_cpc(df):
    """
    QC for gridded CPC data — same approach as CERRA:
    hard limits + spike detection. No homogeneity needed.
    """
    n0 = len(df)
    df = df.copy()

    # Hard limits
    hard = (df["tmax"] < TMAX_HARD_MIN) | (df["tmax"] > TMAX_HARD_MAX)
    df.loc[hard, "tmax"] = np.nan
    n_hard = hard.sum()

    # Spike detection within (station, month)
    n_spike = 0
    for (stn, month), grp in df.groupby(["stn", "month"]):
        if len(grp) < 10:
            continue
        mean  = grp["tmax"].mean()
        std   = grp["tmax"].std()
        q25, q75 = grp["tmax"].quantile([0.25, 0.75])
        iqr   = q75 - q25
        if std == 0 or iqr == 0:
            continue
        z_flag   = ((grp["tmax"] - mean).abs() / std) > Z_SCORE_THRESH
        iqr_flag = (grp["tmax"] - grp["tmax"].median()).abs() > 4.0 * iqr
        spike    = z_flag & iqr_flag
        df.loc[spike[spike].index, "tmax"] = np.nan
        n_spike += spike.sum()

    print(f"\nQC: {n_hard} hard limit, {n_spike} spike flags "
          f"({100*(n_hard+n_spike)/n0:.2f}% of {n0:,} rows)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. EVENT METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_event_metrics(df):
    """Compute annual JJA TX3d, TXx, TX7d, HWD per station."""
    print("\nComputing annual event metrics...")
    jja_days_expected = 92
    records = []

    for stn, grp in df.groupby("stn"):
        grp = grp.sort_values("date").set_index("date")

        # Baseline p95 (1981–2010)
        baseline = grp[
            (grp.index.year >= 1981) &
            (grp.index.year <= 2010)]["tmax"]
        p95 = baseline.quantile(0.95) if len(baseline) >= 20 else np.nan

        # Rolling means
        tx3d_roll = grp["tmax"].rolling(
            ROLLING_DAYS, min_periods=ROLLING_DAYS, center=True).mean()
        tx7d_roll = grp["tmax"].rolling(
            7, min_periods=7, center=True).mean()

        for year, yr_grp in grp[grp["month"].isin(JJA_MONTHS)].groupby("year"):
            n_valid = yr_grp["tmax"].notna().sum()
            if n_valid < MIN_JJA_DAYS:
                continue

            yr_idx = yr_grp.index
            txx  = yr_grp["tmax"].max()
            tx3d = tx3d_roll[tx3d_roll.index.isin(yr_idx)].max()
            tx7d = tx7d_roll[tx7d_roll.index.isin(yr_idx)].max()
            hwd  = int((yr_grp["tmax"] > p95).sum()) \
                   if not np.isnan(p95) else np.nan

            records.append({
                "stn":          stn,
                "year":         year,
                "TXx":          round(float(txx),  3),
                "TX3d":         round(float(tx3d), 3) if not np.isnan(tx3d) else np.nan,
                "TX7d":         round(float(tx7d), 3) if not np.isnan(tx7d) else np.nan,
                "HWD":          hwd,
                "p95_baseline": round(float(p95),  3) if not np.isnan(p95) else np.nan,
                "completeness": round(n_valid / jja_days_expected, 3),
            })

    metrics_df = pd.DataFrame(records)

    print(f"  {len(metrics_df):,} station-years  "
          f"({metrics_df['stn'].nunique()} stations, "
          f"{metrics_df['year'].min()}–{metrics_df['year'].max()})")

    e25 = metrics_df[metrics_df["year"] == 2025]
    if len(e25):
        print(f"\n  2025: {len(e25)} stations")
        print(f"    TX3d mean={e25['TX3d'].mean():.2f}°C  "
              f"max={e25['TX3d'].max():.2f}°C")

    return metrics_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. REGIONAL INDEX
# ─────────────────────────────────────────────────────────────────────────────

def build_regional_index(metrics_df, metric=PRIMARY_METRIC):
    stn_summary = (
        metrics_df.groupby("stn")["year"]
        .agg(year_min="min", year_max="max", n_years="count")
        .reset_index()
    )
    stn_summary["record_length"] = (
        stn_summary["year_max"] - stn_summary["year_min"] + 1)

    # ── Diagnostics: show exactly where stations are being lost ──
    total        = len(stn_summary)
    long_enough  = stn_summary[stn_summary["record_length"] >= MIN_RECORD_YEARS]
    has_2025_set = set(metrics_df[metrics_df["year"] == 2025]["stn"])

    print(f"\nStation selection diagnostics:")
    print(f"  Total stations with JJA data:     {total}")
    print(f"  Pass record_length >= {MIN_RECORD_YEARS}yr:       {len(long_enough)}")
    print(f"  Have 2025 data:                   {len(has_2025_set)}")
    print(f"  Pass BOTH filters:                "
          f"{len(set(long_enough['stn']) & has_2025_set)}")

    short = stn_summary[stn_summary["record_length"] < MIN_RECORD_YEARS]
    if len(short):
        print(f"\n  Record length breakdown (stations failing length filter):")
        for lo, hi in [(0,5),(5,10),(10,15),(15,20),(20,25),(25,30)]:
            n = ((short["record_length"] >= lo) &
                 (short["record_length"] < hi)).sum()
            if n: print(f"    {lo:>2}--{hi:>2} yrs: {n} stations")

    no_2025 = set(long_enough["stn"]) - has_2025_set
    if no_2025:
        print(f"  Long-record stations missing 2025 data: {len(no_2025)}")
        print(f"  (these are excluded by REQUIRE_2025=True)")

    eligible = set(long_enough["stn"])
    if REQUIRE_2025:
        eligible = eligible & has_2025_set

    print(f"\nStation selection: {len(eligible)} eligible "
          f"(>={MIN_RECORD_YEARS}yr, has 2025)")

    selected = metrics_df[metrics_df["stn"].isin(eligible)]
    n_stns   = selected["stn"].nunique()
    min_stns = max(1, int(0.5 * n_stns))

    regional = (
        selected.groupby("year")
        .agg(value=(metric, "mean"), n_stns=("stn", "count"))
        .reset_index()
    )
    regional = (regional[regional["n_stns"] >= min_stns]
                .sort_values("year").reset_index(drop=True))

    hist = regional[regional["year"] < 2025]["value"]
    v25  = regional[regional["year"] == 2025]["value"].values
    print(f"  Years: {regional['year'].min()}--{regional['year'].max()} "
          f"(n={len(regional)})")
    print(f"  Historical mean: {hist.mean():.3f}C")
    if len(v25):
        print(f"  2025 value:      {v25[0]:.3f}C  "
              f"(+{v25[0]-hist.mean():.3f}C anomaly, "
              f"rank #{(hist > v25[0]).sum()+1}/{len(hist)+1})")
    return regional, sorted(eligible)

# ─────────────────────────────────────────────────────────────────────────────
# 5–7. GEV + ATTRIBUTION (identical functions reused from other pipelines)
# ─────────────────────────────────────────────────────────────────────────────

def gev_cdf(x, mu, sigma, xi):
    if abs(xi) < 1e-8:
        return np.exp(-np.exp(-(x - mu) / sigma))
    t = np.maximum(1 + xi * (x - mu) / sigma, 1e-300)
    return np.exp(-t ** (-1 / xi))


def gev_quantile(p, mu, sigma, xi):
    if abs(xi) < 1e-8:
        return mu - sigma * np.log(-np.log(p))
    return mu + sigma * ((-np.log(p)) ** (-xi) - 1) / xi


def neg_ll_stat(params, data):
    mu, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    if abs(xi) < 1e-8:
        z = (data - mu) / sigma
        return len(data) * np.log(sigma) + np.sum(z + np.exp(-z))
    t = 1 + xi * (data - mu) / sigma
    if np.any(t <= 0): return 1e12
    return (len(data) * np.log(sigma)
            + (1 + 1/xi) * np.sum(np.log(t))
            + np.sum(t ** (-1 / xi)))


def neg_ll_ns(params, data, gmst_vals):
    mu0, alpha, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    mu_t  = mu0 + alpha * gmst_vals
    nll   = 0.0
    for i, x in enumerate(data):
        if np.isnan(x): continue
        mu = mu_t[i]
        if abs(xi) < 1e-8:
            z = (x - mu) / sigma
            nll += np.log(sigma) + z + np.exp(-z)
        else:
            t = 1 + xi * (x - mu) / sigma
            if t <= 0: return 1e12
            nll += np.log(sigma) + (1+1/xi)*np.log(t) + t**(-1/xi)
    return nll


def fit_stationary_gev(data):
    data = np.array(data)[~np.isnan(data)]
    d = np.sort(data); n = len(d)
    b0 = np.mean(d)
    b1 = np.mean(d * np.arange(n) / max(n-1,1))
    b2 = np.mean(d * np.arange(n) * np.maximum(np.arange(n)-1,0) /
                 max((n-1)*(n-2),1))
    lam2 = 2*b1-b0; lam3 = 6*b2-6*b1+b0
    tau3 = lam3/(lam2+1e-9)
    c    = 2/(3+tau3)-np.log(2)/np.log(3)
    xi0  = 7.859*c+2.9554*c**2
    sig0 = abs(lam2*xi0/(gamma(1-xi0)*(2**xi0-1)+1e-9))
    mu0  = b0-sig0*(gamma(1-xi0)-1)/(xi0+1e-9)
    x0   = [mu0, np.log(max(sig0,0.1)), np.clip(xi0,-0.5,0.5)]
    res  = minimize(neg_ll_stat, x0, args=(data,), method="Nelder-Mead", bounds=BOUNDS_STAT,
                    options={"maxiter":10000,"xatol":1e-6,"fatol":1e-6})
    # oct2026: the L-moment start can be infeasible (xi0 has Hosking's sign, k = -xi),
    # leaving the fit stuck at the 1e12 penalty; refit from a Gumbel moment start (xi = 0)
    if res.fun >= 1e11:
        s0  = np.sqrt(6) * data.std() / np.pi
        res = minimize(neg_ll_stat, [data.mean() - 0.5772*s0, np.log(s0), 0.0],
                       args=(data,), method="Nelder-Mead", bounds=BOUNDS_STAT,
                       options={"maxiter":10000,"xatol":1e-6,"fatol":1e-6})
    return res.x[0], np.exp(res.x[1]), res.x[2]


def fit_nonstationary_gev(data, gmst_vals):
    data = np.array(data); gmst_vals = np.array(gmst_vals)
    mu0_s, sigma_s, xi_s = fit_stationary_gev(data)
    x0  = [mu0_s, 1.0, np.log(max(sigma_s,0.1)), np.clip(xi_s,-0.5,0.5)]
    # oct2026: if the alpha = 1 start is infeasible, start from alpha = 0 (stationary fit)
    if neg_ll_ns(x0, data, gmst_vals) >= 1e12:
        x0[1] = 0.0
    res = minimize(neg_ll_ns, x0, args=(data, gmst_vals),
                   method="Nelder-Mead", bounds=BOUNDS_NS,
                   options={"maxiter":50000,"xatol":1e-7,"fatol":1e-7})
    mu0, alpha, sigma, xi = res.x[0], res.x[1], np.exp(res.x[2]), res.x[3]
    d     = data[~np.isnan(data)]
    nll_s = neg_ll_stat([mu0_s, np.log(sigma_s), xi_s], d)
    delta_aic = (2*3 + 2*nll_s) - (2*4 + 2*res.fun)
    print(f"  ΔAIC: {delta_aic:.1f}  "
          f"({'NS preferred' if delta_aic > 2 else 'marginal'})")
    return {"mu0": mu0, "alpha": alpha, "sigma": sigma, "xi": xi,
            "delta_aic": delta_aic, "converged": res.fun < 1e11}


def bootstrap_ns_gev(data, gmst_vals):
    rng  = np.random.default_rng(RANDOM_SEED)
    n    = len(data)
    boot = []
    print(f"  Running {N_BOOTSTRAP} bootstrap iterations...")
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        try:
            res = fit_nonstationary_gev(data[idx], gmst_vals[idx])
            if res["converged"]:
                boot.append([res["mu0"], res["alpha"],
                             res["sigma"], res["xi"]])
        except Exception:
            pass
        if (i+1) % 500 == 0:
            print(f"    {i+1}/{N_BOOTSTRAP} ({len(boot)} converged)")
    print(f"  Bootstrap: {len(boot)}/{N_BOOTSTRAP} converged")
    return np.array(boot)


def compute_rp(value, mu, sigma, xi):
    p = gev_cdf(value, mu, sigma, xi)
    return min(1.0 / max(1-p, 1e-12), RP_CAP)


def attribution_analysis(regional, ns_fit, gmst_2025, boot_params,
                          event_value):
    mu0, alpha, sigma, xi = (ns_fit["mu0"], ns_fit["alpha"],
                              ns_fit["sigma"], ns_fit["xi"])
    mu_f = mu0 + alpha * gmst_2025
    mu_c = mu0 + alpha * PREINDUSTRIAL_GMST

    rp_f = compute_rp(event_value, mu_f, sigma, xi)
    rp_c = compute_rp(event_value, mu_c, sigma, xi)
    pr   = min((1/max(rp_f,1)) / max(1/max(rp_c,1), 1e-12), RP_CAP)
    far  = 1.0 - 1.0 / max(pr, 1e-12)
    p_ev = 1.0 - 1.0 / max(rp_f, 1.0)
    di   = event_value - gev_quantile(p_ev, mu_c, sigma, xi)

    a    = (1 - CI_LEVEL) / 2
    rps_f, rps_c, prs, dis = [], [], [], []
    for p in boot_params:
        b0, ba, bs, bx = p
        bf = b0+ba*gmst_2025; bc = b0+ba*PREINDUSTRIAL_GMST
        rf = compute_rp(event_value, bf, bs, bx)
        rc = compute_rp(event_value, bc, bs, bx)
        rps_f.append(rf); rps_c.append(rc)
        pr_b = min((1/max(rf,1))/max(1/max(rc,1),1e-12), RP_CAP)
        prs.append(pr_b)
        p_b = 1.0 - 1.0/max(rf,1)
        dis.append(event_value - gev_quantile(p_b, bc, bs, bx))

    def ci(arr):
        a2 = np.array(arr); a2 = a2[np.isfinite(a2)]
        return float(np.percentile(a2, 100*a)), float(np.percentile(a2, 100*(1-a)))

    return {
        "event_value":        event_value,
        "rp_factual":         rp_f,  "rp_factual_ci":      ci(rps_f),
        "rp_counterfactual":  rp_c,  "rp_counter_ci":      ci(rps_c),
        "prob_ratio":         pr,    "prob_ratio_ci":       ci(prs),
        "far":                far,
        "intensity_shift":    di,    "intensity_shift_ci":  ci(dis),
        "gmst_factual":       gmst_2025,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. THREE-DATASET COMPARISON PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_three_dataset_comparison(cpc_reg, cpc_attr, cpc_ns, n_stns=173):
    """
    Side-by-side regional index time series and attribution table
    for all three datasets: GSOD, CERRA, CPC.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Turkey 2025 Heatwave — Three Independent Lines of Evidence\n"
        "GSOD Station Network  |  CERRA Reanalysis  |  CPC Gridded Observations",
        fontsize=11, fontweight="bold"
    )

    # Left: regional index overlays
    ax = axes[0]
    datasets = [
        (GSOD_REG_FILE,  "#888780", "--", "GSOD (corrected stations)"),
        (CERRA_REG_FILE, "#2271b3", "-",  "CERRA (reanalysis)"),
    ]
    for path, color, ls, label in datasets:
        try:
            reg = pd.read_csv(path)
            ax.plot(reg["year"], reg["value"],
                    color=color, linewidth=1.5, linestyle=ls,
                    marker="o", markersize=2, label=label)
        except FileNotFoundError:
            pass

    ax.plot(cpc_reg["year"], cpc_reg["value"],
            color="#d62728", linewidth=2, marker="o", markersize=3,
            label="CPC (gridded observations)")

    # Mark 2025 on all
    for path, color in [(GSOD_REG_FILE,"#888780"),
                        (CERRA_REG_FILE,"#2271b3"),
                        (None, "#d62728")]:
        if path:
            try:
                reg = pd.read_csv(path)
                v = reg[reg["year"]==2025]["value"].values
                if len(v): ax.scatter([2025], v, color=color, s=60, zorder=5)
            except FileNotFoundError:
                pass
        else:
            v = cpc_reg[cpc_reg["year"]==2025]["value"].values
            if len(v): ax.scatter([2025], v, color=color, s=80, zorder=5,
                                   marker="*")

    ax.set_xlabel("Year"); ax.set_ylabel("Regional TX3d (°C)")
    ax.set_title("Regional TX3d Index Comparison")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Right: attribution table
    ax2 = axes[1]
    ax2.axis("off")

    def fmt_rp(v):
        if v is None or np.isnan(v): return "N/A"
        return f"{v:.0f}" if v < 9999 else ">9,999"

    def get_attr(path):
        try:
            d = pd.read_csv(path, index_col=0)["value"].to_dict()
            return d
        except FileNotFoundError:
            return {}

    gsod  = get_attr(GSOD_ATTR_FILE)
    cerra = get_attr(CERRA_ATTR_FILE)

    rows = [
        ["Metric", "GSOD", "CERRA", "CPC"],
        ["Record start",
         "1980", "1985", str(int(cpc_reg["year"].min()))],
        ["N stations",
         "74", "190", str(n_stns)],
        ["2025 TX3d (°C)",
         f"{gsod.get('event_value','N/A'):.2f}" if gsod else "N/A",
         f"{cerra.get('event_value','N/A'):.2f}" if cerra else "N/A",
         f"{cpc_attr['event_value']:.2f}"],
        ["RP factual (yrs)",
         fmt_rp(gsod.get("rp_factual")),
         fmt_rp(cerra.get("rp_factual")),
         fmt_rp(cpc_attr["rp_factual"])],
        ["RP counter (yrs)",
         fmt_rp(gsod.get("rp_counterfactual")),
         fmt_rp(cerra.get("rp_counterfactual")),
         fmt_rp(cpc_attr["rp_counterfactual"])],
        ["Prob ratio (×)",
         f"{gsod.get('prob_ratio',0):.0f}" if gsod else "N/A",
         f"{cerra.get('prob_ratio',0):.0f}" if cerra else "N/A",
         f"{cpc_attr['prob_ratio']:.0f}"],
        ["Intensity shift (°C)",
         f"+{gsod.get('intensity_shift',0):.1f}" if gsod else "N/A",
         f"+{cerra.get('intensity_shift',0):.1f}" if cerra else "N/A",
         f"+{cpc_attr['intensity_shift']:.1f}"],
        ["GEV α (°C/°C GMST)",
         "1.91", "—",
         f"{cpc_ns['alpha']:.3f}"],
        ["ΔAIC",
         "13.4", "10.9",
         f"{cpc_ns['delta_aic']:.1f}"],
    ]

    table = ax2.table(cellText=rows[1:], colLabels=rows[0],
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.3, 2.0)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2271b3")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:  # CPC column highlighted
            cell.set_facecolor("#fde8e8" if r % 2 else "#fff0f0")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
    ax2.set_title("Three-Dataset Attribution Comparison",
                  fontsize=10, fontweight="bold", pad=20)

    plt.tight_layout()
    out = OUTPUT_DIR / "cpc_04_three_dataset_comparison.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# GMST + SAVE + REPORT (reused pattern)
# ─────────────────────────────────────────────────────────────────────────────

# The v1 load_gmst() was removed in this copy: it treated the 1951–1980-based
# Berkeley series as 1850–1900 and fell back to a synthetic GMST trend on download
# failure. The covariate now comes from gmst_covariate.build_gmst(),
# which rebases and raises on any failure.


def plot_coverage(metrics_df):
    pivot = (metrics_df.groupby(["stn","year"])["TX3d"]
             .first().unstack(fill_value=np.nan))
    fig, ax = plt.subplots(figsize=(14, max(5, len(pivot)*0.06)))
    im = ax.imshow(pivot.notna().astype(float), aspect="auto",
                   cmap="Blues", vmin=0, vmax=1,
                   extent=[pivot.columns.min(), pivot.columns.max(),
                           0, len(pivot)])
    ax.set_title("CPC Station Coverage (JJA TX3d)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Station")
    plt.colorbar(im, ax=ax, label="Data present")
    plt.tight_layout()
    out = OUTPUT_DIR / "cpc_01_coverage.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_event_metrics(metrics_df, regional):
    fig, ax = plt.subplots(figsize=(13, 5))
    for _, grp in metrics_df.groupby("stn"):
        ax.plot(grp["year"], grp["TX3d"],
                color="lightgrey", linewidth=0.5, alpha=0.4)
    ax.plot(regional["year"], regional["value"],
            color="#d62728", linewidth=2.2, label="Regional mean")
    v25 = regional[regional["year"]==2025]["value"].values
    if len(v25):
        ax.scatter([2025], v25, color="red", s=80, zorder=5,
                   label=f"2025: {v25[0]:.2f}°C")
    slope, intercept, *_ = stats.linregress(regional["year"],
                                            regional["value"])
    ax.plot(regional["year"], slope*regional["year"]+intercept,
            "r--", linewidth=1.5, alpha=0.7,
            label=f"Trend: +{slope*10:.2f}°C/decade")
    ax.set_xlabel("Year"); ax.set_ylabel("TX3d (°C)")
    ax.set_title("CPC Regional TX3d Index — Turkey JJA",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "cpc_02_event_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_return_levels(ns_fit, gmst_2025, boot_params, event_value, attr):
    mu0, alpha, sigma, xi = (ns_fit["mu0"], ns_fit["alpha"],
                              ns_fit["sigma"], ns_fit["xi"])
    probs = 1.0 - 1.0 / RP_RANGE
    rl_f  = [gev_quantile(p, mu0+alpha*gmst_2025, sigma, xi) for p in probs]
    rl_c  = [gev_quantile(p, mu0+alpha*0,         sigma, xi) for p in probs]
    a_ci  = (1-CI_LEVEL)/2
    brf, brc = [], []
    for p in boot_params:
        b0,ba,bs,bx = p
        brf.append([gev_quantile(pp, b0+ba*gmst_2025, bs, bx) for pp in probs])
        brc.append([gev_quantile(pp, b0+ba*0,         bs, bx) for pp in probs])
    brf, brc = np.array(brf), np.array(brc)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(RP_RANGE, rl_f, color="#d62728", linewidth=2,
            label="Factual (2025)")
    ax.fill_between(RP_RANGE,
                    np.percentile(brf, 100*a_ci, axis=0),
                    np.percentile(brf, 100*(1-a_ci), axis=0),
                    color="#d62728", alpha=0.15)
    ax.plot(RP_RANGE, rl_c, color="#1f77b4", linewidth=2, linestyle="--",
            label="Counterfactual (pre-industrial)")
    ax.fill_between(RP_RANGE,
                    np.percentile(brc, 100*a_ci, axis=0),
                    np.percentile(brc, 100*(1-a_ci), axis=0),
                    color="#1f77b4", alpha=0.15)
    ax.axhline(event_value, color="black", linewidth=1.5, linestyle=":",
               label=f"2025: {event_value:.1f}°C")
    ax.set_xscale("log")
    rp_c = attr["rp_counterfactual"]
    ax.set_title(
        f"CPC Return Level Curves — Turkey JJA TX3d\n"
        f"2025: {attr['rp_factual']:.0f}-yr (current) | "
        f"{'> 9,999' if rp_c >= 9999 else f'{rp_c:.0f}'}-yr (pre-industrial) | "
        f"PR={attr['prob_ratio']:.0f}× | ΔT=+{attr['intensity_shift']:.1f}°C",
        fontsize=10)
    ax.set_xlabel("Return Period (years)")
    ax.set_ylabel("Regional TX3d (°C)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "cpc_03_return_levels.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def save_outputs(regional, ns_fit, attr):
    regional.to_csv(OUTPUT_DIR / "cpc_regional_index.csv", index=False)
    params = {k: v for k, v in ns_fit.items() if k != "result"}
    pd.Series(params).to_csv(
        OUTPUT_DIR / "cpc_ns_gev_params.csv", header=["value"])
    attr_flat = {}
    for k, v in attr.items():
        if isinstance(v, tuple):
            attr_flat[k+"_lo"] = v[0]; attr_flat[k+"_hi"] = v[1]
        else:
            attr_flat[k] = v
    pd.Series(attr_flat).to_csv(
        OUTPUT_DIR / "cpc_attribution_results.csv", header=["value"])
    print(f"\nOutputs saved to {OUTPUT_DIR}/")


def print_report(ns_fit, attr, gmst_2025):
    rp_f = attr["rp_factual"];  rp_c = attr["rp_counterfactual"]
    pr   = attr["prob_ratio"];  di   = attr["intensity_shift"]
    rp_f_lo, rp_f_hi = attr["rp_factual_ci"]
    rp_c_lo, rp_c_hi = attr["rp_counter_ci"]
    pr_lo,   pr_hi   = attr["prob_ratio_ci"]
    di_lo,   di_hi   = attr["intensity_shift_ci"]
    print("\n" + "="*65)
    print("CPC ATTRIBUTION REPORT — TURKEY 2025 HEATWAVE")
    print("="*65)
    print(f"\n  Dataset:    CPC Global Temperature (0.5° gridded, 1979–2025)")
    print(f"  Metric:     Regional mean TX3d (JJA)")
    print(f"  Event:      {attr['event_value']:.2f}°C  (2025)")
    print(f"  GMST 2025:  +{gmst_2025:.3f}°C")
    print(f"\n  GEV: μ₀={ns_fit['mu0']:.3f}  α={ns_fit['alpha']:.3f}  "
          f"σ={ns_fit['sigma']:.3f}  ξ={ns_fit['xi']:.4f}  "
          f"ΔAIC={ns_fit['delta_aic']:.1f}")
    print(f"\n  RP factual:       {rp_f:.0f} yrs  [{rp_f_lo:.0f}–{rp_f_hi:.0f}]")
    print(f"  RP counter:       {'> 9,999' if rp_c>=9999 else f'{rp_c:.0f}'} yrs"
          f"  [{rp_c_lo:.0f}–{rp_c_hi:.0f}]")
    print(f"  Prob ratio:       {pr:.0f}×  [{pr_lo:.1f}–{pr_hi:.0f}]")
    print(f"  Intensity shift:  +{di:.1f}°C  [{di_lo:.1f}–{di_hi:.1f}]")
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global OUTPUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=gc26.VARIANTS, required=True)
    ap.add_argument("--force", action="store_true",
                    help="allow writing into an existing non-empty output folder")
    gc26.add_sensitivity_args(ap)
    args = ap.parse_args()
    OUTPUT_DIR = gc26.prepare_output_dir(gc26.output_dir_for(args, "cpc"), args.force)

    print("Turkey Heatwave Attribution — CPC Pipeline  [oct2026 rebased]")
    print(f"GMST variant: {args.variant}   Output: {OUTPUT_DIR}")
    print("=" * 65)

    # 1–4. Saved v1 regional TX3d series (not re-derived from stations)
    regional = gc26.load_saved_series(INPUT_REGIONAL, "tx3d")

    # 5. GMST
    print("\n── GMST (rebased to 1850–1900) ──────────────────────────────")
    gmst, gmst_2025 = gc26.build_gmst(args.variant, OUTPUT_DIR)
    regional = gc26.attach_gmst(regional, gmst)
    regional = gc26.restrict_years(regional, args.start_year)

    data      = regional["value"].values
    gmst_vals = regional["gmst"].values

    # 6. GEV
    print("\n── Non-Stationary GEV ───────────────────────────────────────")
    ns_fit = fit_nonstationary_gev(data, gmst_vals)
    print(f"  μ₀={ns_fit['mu0']:.3f}  α={ns_fit['alpha']:.3f}  "
          f"σ={ns_fit['sigma']:.3f}  ξ={ns_fit['xi']:.4f}")

    print("\n── Bootstrap ────────────────────────────────────────────────")
    boot_params = bootstrap_ns_gev(data, gmst_vals)
    np.save(OUTPUT_DIR / "bootstrap_params.npy", boot_params)   # columns: mu0, alpha, sigma, xi

    # 7. Attribution
    print("\n── Attribution ──────────────────────────────────────────────")
    event_value = regional[regional["year"] == 2025]["value"].values[0]
    attr = attribution_analysis(regional, ns_fit, gmst_2025,
                                boot_params, event_value)

    # 8. Plots
    print("\n── Plots ────────────────────────────────────────────────────")
    plot_return_levels(ns_fit, gmst_2025, boot_params, event_value, attr)

    # Save + report
    save_outputs(regional, ns_fit, attr)
    print_report(ns_fit, attr, gmst_2025)


if __name__ == "__main__":
    main()
