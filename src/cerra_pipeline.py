"""
Turkey Heatwave Attribution — CERRA Parallel Pipeline
======================================================
OCT-2026 REVISION COPY (original: turkey_cerra_pipeline.py, unchanged)
  - GMST covariate rebased from 1951–1980 to 1850–1900 (gmst_covariate.py)
  - Regional TX3d series read from outputs_cerra_v1_ORIGINAL/cerra_tx3d.csv;
    Steps 0–3 below are NOT re-run, so only the covariate changes vs Table 1
  - Output: rebased/outputs_cerra_rebased_<variant>/ (no-overwrite guard)
  Usage: python cerra_pipeline.py --variant annual

Runs the full Stage 1 + Stage 2 analysis on CERRA reanalysis data
as an independent line of evidence alongside the GSOD station analysis.

No homogeneity correction needed — CERRA is a reanalysis with no
station moves or instrument changes.

Steps:
  0. Load 4-hourly station CSVs → compute daily Tmax per station
  1. QC (hard limits + spike detection)
  2. Compute annual JJA event metrics: TX3d, TXx, TX7d, HWD
  3. Build regional index (mean across all stations)
  4. Download Berkeley Earth GMST covariate
  5. Fit stationary + non-stationary GEV (MLE + bootstrap)
  6. Attribution: return periods, PR, FAR, intensity shift
  7. Diagnostic plots + comparison with GSOD results

Input:
  CERRA_DIR/  — folder of per-station CSVs named {stn}.csv
  Each CSV has columns: datetime (or time/date), temp (or value/t2m)

Output:
  CERRA_OUTPUT_DIR/
    cerra_daily_tmax.csv
    cerra_event_metrics.csv
    cerra_regional_index.csv
    cerra_ns_gev_params.csv
    cerra_attribution_results.csv
    cerra_01_coverage.png
    cerra_02_event_metrics.png
    cerra_03_return_levels.png
    cerra_04_attribution_summary.png
    cerra_05_gsod_comparison.png   (if GSOD results provided)

Dependencies: pandas, numpy, scipy, matplotlib, requests
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma
import argparse

import gmst_covariate as gc26

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CERRA_DIR    = "cerra_stations"       # folder containing 170200.csv etc. (not used in oct2026 copy)
INPUT_REGIONAL = {   # regional TX3d series (read-only), selected with --index
    "primary":  "outputs_cerra_v1_ORIGINAL/cerra_tx3d.csv",
    # area-mean-first index from build_areamean_index_oct2026.py (sensitivity test)
    "areamean": "rebased/derived_oct2026/cerra_areamean_tx3d.csv",
}
OUTPUT_DIR   = None    # set in main(): rebased/outputs_cerra_rebased_<variant>
# oct2026: xi >= -1 (the GEV likelihood is unbounded for xi < -1, so no MLE exists there).
# Passed to Nelder-Mead as bounds: points are clipped only if they cross xi = -1, so
# fits that never reach the bound are unchanged.
XI_MIN       = -1.0
BOUNDS_STAT  = [(None, None), (None, None), (XI_MIN, None)]                 # mu, log sigma, xi
BOUNDS_NS    = [(None, None), (None, None), (None, None), (XI_MIN, None)]   # mu0, alpha, log sigma, xi

# Column names in your CERRA CSVs (case-insensitive, auto-detected)
# Set explicitly if auto-detection fails:
DATETIME_COL = 'time'   # None = auto-detect (looks for datetime/time/date)
TEMP_COL     = 'value'   # None = auto-detect (looks for temp/value/t2m/temperature)

# QC thresholds for CERRA (reanalysis — tighter than station data)
TMAX_HARD_MIN  = -5.0    # °C  Turkey JJA lower bound (reanalysis won't go lower)
TMAX_HARD_MAX  = 55.0    # °C  absolute upper bound
Z_SCORE_THRESH = 4.5     # spike detection z-score within station-month

# JJA season
JJA_MONTHS = [6, 7, 8]

# Minimum JJA days present per year for a valid annual metric
MIN_JJA_DAYS = 60        # out of ~92

# Rolling window for TX3d (days)
ROLLING_DAYS = 3

# Minimum years of data per station for inclusion in regional index
MIN_RECORD_YEARS = 25

# Must have 2025 data?
REQUIRE_2025 = True

# EVA settings
PRIMARY_METRIC     = "TX3d"
PREINDUSTRIAL_GMST = 0.0
CURRENT_GMST_2025  = None   # None = taken from Berkeley Earth dataset
N_BOOTSTRAP        = 2000
CI_LEVEL           = 0.95
RANDOM_SEED        = 42
RP_RANGE           = np.logspace(0, 3, 500)

# Optional: path to GSOD attribution results for comparison plot
# Set to None to skip comparison
# oct2026: comparison plot disabled (it would mix in v1-baseline GSOD results)
GSOD_ATTR_FILE   = None
GSOD_PARAMS_FILE = None
GSOD_REG_FILE    = None

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — Load 4-hourly CSVs and compute daily Tmax
# ─────────────────────────────────────────────────────────────────────────────

def detect_columns(df, filepath):
    """Auto-detect datetime and temperature column names."""
    cols_lower = {c.lower(): c for c in df.columns}

    dt_candidates   = ["datetime", "time", "date", "timestamp"]
    temp_candidates = ["temp", "temperature", "t2m", "value", "tmax", "t"]

    dt_col   = DATETIME_COL
    temp_col = TEMP_COL

    if dt_col is None:
        for c in dt_candidates:
            if c in cols_lower:
                dt_col = cols_lower[c]
                break

    if temp_col is None:
        for c in temp_candidates:
            if c in cols_lower:
                temp_col = cols_lower[c]
                break

    if dt_col is None or temp_col is None:
        raise ValueError(
            f"Could not detect columns in {filepath}.\n"
            f"Available: {list(df.columns)}\n"
            f"Set DATETIME_COL and TEMP_COL explicitly in CONFIG."
        )

    return dt_col, temp_col


def load_cerra_stations(cerra_dir):
    """
    Load all per-station CSV files, compute daily Tmax from 4-hourly data,
    return a single long DataFrame with columns:
      stn, date, year, month, tmax
    """
    cerra_path = Path(cerra_dir)
    csv_files  = sorted(cerra_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {cerra_dir}. "
            f"Check CERRA_DIR in CONFIG."
        )

    print(f"Found {len(csv_files)} station files in {cerra_dir}")

    daily_records = []
    failed = []

    for csv_file in csv_files:
        stn = csv_file.stem   # filename without .csv = station ID

        try:
            df = pd.read_csv(csv_file)
            dt_col, temp_col = detect_columns(df, csv_file)

            df[dt_col] = pd.to_datetime(df[dt_col])
            df["date"]  = df[dt_col].dt.date
            df["month"] = df[dt_col].dt.month
            df["year"]  = df[dt_col].dt.year

            # Filter to JJA only before daily max (saves memory)
            df_jja = df[df["month"].isin(JJA_MONTHS)].copy()

            if len(df_jja) == 0:
                print(f"  {stn}: no JJA data — skipping")
                continue

            # Daily maximum from sub-daily values
            daily = (
                df_jja.groupby("date")[temp_col]
                .max()
                .reset_index()
                .rename(columns={temp_col: "tmax"})
            )
            daily["date"]  = pd.to_datetime(daily["date"])
            daily["year"]  = daily["date"].dt.year
            daily["month"] = daily["date"].dt.month
            daily["stn"]   = stn

            daily_records.append(daily)

        except Exception as e:
            print(f"  {stn}: ERROR — {e}")
            failed.append(stn)

    if not daily_records:
        raise ValueError("No station data loaded successfully.")

    daily_df = pd.concat(daily_records, ignore_index=True)

    print(f"\nDaily Tmax computed:")
    print(f"  Stations loaded:  {daily_df['stn'].nunique()} "
          f"({len(failed)} failed)")
    print(f"  Date range:       {daily_df['date'].min().date()} → "
          f"{daily_df['date'].max().date()}")
    print(f"  Total rows:       {len(daily_df):,}")

    return daily_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Quality Control
# ─────────────────────────────────────────────────────────────────────────────

def qc_cerra(daily_df):
    """
    Apply QC to CERRA daily Tmax.
    CERRA is cleaner than station data so only two checks:
      1. Hard physical limits
      2. Statistical spike detection (IQR + z-score, both must agree)
    No internal consistency check (no tmin to compare against).
    No homogeneity check (not needed for reanalysis).
    """
    df = daily_df.copy()
    n0 = len(df)

    # Hard limits
    hard_flag = (df["tmax"] < TMAX_HARD_MIN) | (df["tmax"] > TMAX_HARD_MAX)
    df.loc[hard_flag, "tmax"] = np.nan

    # Spike detection within (station, month)
    spike_count = 0
    for (stn, month), grp in df.groupby(["stn", "month"]):
        if len(grp) < 10:
            continue
        mean  = grp["tmax"].mean()
        std   = grp["tmax"].std()
        q25, q75 = grp["tmax"].quantile([0.25, 0.75])
        iqr   = q75 - q25
        if iqr == 0 or std == 0:
            continue
        z_flag   = ((grp["tmax"] - mean).abs() / std) > Z_SCORE_THRESH
        iqr_flag = (grp["tmax"] - grp["tmax"].median()).abs() > 4.0 * iqr
        spike    = z_flag & iqr_flag
        df.loc[spike[spike].index, "tmax"] = np.nan
        spike_count += spike.sum()

    n_hard  = hard_flag.sum()
    n_total = n_hard + spike_count
    print(f"\nQC summary:")
    print(f"  Hard limit flags → NaN: {n_hard}")
    print(f"  Spike flags → NaN:      {spike_count}")
    print(f"  Total affected:         {n_total} / {n0} rows "
          f"({100*n_total/n0:.2f}%)")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Compute annual event metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_event_metrics(daily_df):
    """
    Compute annual JJA event metrics per station:
      TXx  — annual max daily Tmax
      TX3d — annual max 3-day running mean of Tmax  (primary EVA metric)
      TX7d — annual max 7-day running mean of Tmax
      HWD  — days above station 95th percentile (1985-2010 baseline)
    """
    print("\nComputing annual event metrics...")
    jja_days_expected = 92
    records = []

    for stn, grp in daily_df.groupby("stn"):
        grp = grp.sort_values("date").set_index("date")

        # 95th percentile baseline (1985–2010)
        baseline = grp[
            (grp.index.year >= 1985) & (grp.index.year <= 2010)
        ]["tmax"]
        p95 = baseline.quantile(0.95) if len(baseline) >= 20 else np.nan

        # Rolling means over full record (avoids year-boundary edge effects)
        tx3d_roll = grp["tmax"].rolling(
            ROLLING_DAYS, min_periods=ROLLING_DAYS, center=True).mean()
        tx7d_roll = grp["tmax"].rolling(
            7, min_periods=7, center=True).mean()

        for year, yr_grp in grp[grp["month"].isin(JJA_MONTHS)].groupby("year"):
            n_valid = yr_grp["tmax"].notna().sum()
            completeness = n_valid / jja_days_expected

            if completeness < (MIN_JJA_DAYS / jja_days_expected):
                continue

            yr_idx = yr_grp.index
            txx    = yr_grp["tmax"].max()
            tx3d   = tx3d_roll[tx3d_roll.index.isin(yr_idx)].max()
            tx7d   = tx7d_roll[tx7d_roll.index.isin(yr_idx)].max()

            if not np.isnan(p95):
                hwd = int((yr_grp["tmax"] > p95).sum())
            else:
                hwd = np.nan

            records.append({
                "stn":          stn,
                "year":         year,
                "TXx":          round(float(txx),  3),
                "TX3d":         round(float(tx3d), 3) if not np.isnan(tx3d) else np.nan,
                "TX7d":         round(float(tx7d), 3) if not np.isnan(tx7d) else np.nan,
                "HWD":          hwd,
                "p95_baseline": round(float(p95),  3) if not np.isnan(p95) else np.nan,
                "completeness": round(completeness, 3),
            })

    metrics_df = pd.DataFrame(records)
    print(f"  {len(metrics_df):,} station-years  "
          f"({metrics_df['stn'].nunique()} stations, "
          f"{metrics_df['year'].min()}–{metrics_df['year'].max()})")

    # 2025 summary
    e25 = metrics_df[metrics_df["year"] == 2025]
    if len(e25):
        print(f"\n  2025 summary ({len(e25)} stations):")
        print(f"    TX3d — mean: {e25['TX3d'].mean():.2f}°C  "
              f"max: {e25['TX3d'].max():.2f}°C")
        print(f"    TXx  — mean: {e25['TXx'].mean():.2f}°C  "
              f"max: {e25['TXx'].max():.2f}°C")

    return metrics_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Regional index
# ─────────────────────────────────────────────────────────────────────────────

def build_regional_index(metrics_df, metric=PRIMARY_METRIC):
    """
    Select stations with sufficient record length and 2025 data,
    then compute the annual regional mean.
    """
    # Station eligibility
    stn_summary = (
        metrics_df.groupby("stn")["year"]
        .agg(year_min="min", year_max="max", n_years="count")
        .reset_index()
    )
    stn_summary["record_length"] = (
        stn_summary["year_max"] - stn_summary["year_min"] + 1)

    eligible = set(stn_summary[
        stn_summary["record_length"] >= MIN_RECORD_YEARS]["stn"])

    if REQUIRE_2025:
        has_2025 = set(metrics_df[metrics_df["year"] == 2025]["stn"])
        eligible = eligible & has_2025

    print(f"\nStation selection: {len(eligible)} eligible "
          f"(≥{MIN_RECORD_YEARS}yr record"
          f"{', has 2025' if REQUIRE_2025 else ''})")

    selected  = metrics_df[metrics_df["stn"].isin(eligible)]
    n_stns    = selected["stn"].nunique()
    min_stns  = max(1, int(0.5 * n_stns))

    regional = (
        selected.groupby("year")
        .agg(value=(metric, "mean"), n_stns=("stn", "count"))
        .reset_index()
    )
    regional = (regional[regional["n_stns"] >= min_stns]
                .sort_values("year").reset_index(drop=True))

    hist = regional[regional["year"] < 2025]["value"]
    v25  = regional[regional["year"] == 2025]["value"].values
    print(f"  Regional index: {regional['year'].min()}–"
          f"{regional['year'].max()}  ({len(regional)} years)")
    print(f"  Historical mean (pre-2025): {hist.mean():.3f}°C")
    if len(v25):
        print(f"  2025 value:                 {v25[0]:.3f}°C  "
              f"(+{v25[0]-hist.mean():.3f}°C anomaly)")

    return regional, sorted(eligible)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — GMST covariate (reused from Stage 2)
# ─────────────────────────────────────────────────────────────────────────────

# The v1 load_gmst()/merge_gmst() were removed in this copy: they treated the
# 1951–1980-based Berkeley series as 1850–1900, interpolated a missing 2025, and
# fell back to a synthetic GMST trend on download failure. The covariate now comes
# from gmst_covariate.build_gmst(), which rebases and raises on any failure.


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — GEV fitting (reused from Stage 2 — identical functions)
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


def neg_ll_stationary(params, data):
    mu, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    if abs(xi) < 1e-8:
        z = (data - mu) / sigma
        return len(data) * np.log(sigma) + np.sum(z + np.exp(-z))
    t = 1 + xi * (data - mu) / sigma
    if np.any(t <= 0):
        return 1e12
    return (len(data) * np.log(sigma)
            + (1 + 1 / xi) * np.sum(np.log(t))
            + np.sum(t ** (-1 / xi)))


def neg_ll_nonstationary(params, data, gmst_vals):
    mu0, alpha, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    mu_t  = mu0 + alpha * gmst_vals
    nll   = 0.0
    for i, x in enumerate(data):
        if np.isnan(x):
            continue
        mu = mu_t[i]
        if abs(xi) < 1e-8:
            z    = (x - mu) / sigma
            nll += np.log(sigma) + z + np.exp(-z)
        else:
            t = 1 + xi * (x - mu) / sigma
            if t <= 0:
                return 1e12
            nll += np.log(sigma) + (1 + 1/xi)*np.log(t) + t**(-1/xi)
    return nll


def fit_stationary_gev(data):
    data = np.array(data)[~np.isnan(data)]
    data_s = np.sort(data)
    n = len(data_s)
    b0 = np.mean(data_s)
    b1 = np.mean(data_s * np.arange(n) / (n - 1))
    b2 = np.mean(data_s * np.arange(n) *
                 np.maximum(np.arange(n)-1, 0) / ((n-1)*(n-2)+1e-9))
    lam2 = 2*b1 - b0
    lam3 = 6*b2 - 6*b1 + b0
    tau3  = lam3 / (lam2 + 1e-9)
    c     = 2/(3+tau3) - np.log(2)/np.log(3)
    xi0   = 7.859*c + 2.9554*c**2
    sig0  = lam2*xi0 / (gamma(1-xi0)*(2**xi0-1)+1e-9)
    mu0   = b0 - sig0*(gamma(1-xi0)-1)/(xi0+1e-9)
    x0    = [mu0, np.log(max(sig0, 0.1)), np.clip(xi0, -0.5, 0.5)]
    res   = minimize(neg_ll_stationary, x0, args=(data,), method="Nelder-Mead", bounds=BOUNDS_STAT,
                     options={"maxiter":10000,"xatol":1e-6,"fatol":1e-6})
    # oct2026: the L-moment start can be infeasible (xi0 has Hosking's sign, k = -xi),
    # leaving the fit stuck at the 1e12 penalty; refit from a Gumbel moment start (xi = 0)
    if res.fun >= 1e11:
        s0  = np.sqrt(6) * data.std() / np.pi
        res = minimize(neg_ll_stationary, [data.mean() - 0.5772*s0, np.log(s0), 0.0],
                       args=(data,), method="Nelder-Mead", bounds=BOUNDS_STAT,
                       options={"maxiter":10000,"xatol":1e-6,"fatol":1e-6})
    return res.x[0], np.exp(res.x[1]), res.x[2]


def fit_nonstationary_gev(data, gmst_vals):
    data      = np.array(data)
    gmst_vals = np.array(gmst_vals)
    mu0_s, sigma_s, xi_s = fit_stationary_gev(data)
    x0  = [mu0_s, 1.0, np.log(max(sigma_s, 0.1)), np.clip(xi_s, -0.5, 0.5)]
    # oct2026: if the alpha = 1 start is infeasible, start from alpha = 0 (stationary fit)
    if neg_ll_nonstationary(x0, data, gmst_vals) >= 1e12:
        x0[1] = 0.0
    res = minimize(neg_ll_nonstationary, x0, args=(data, gmst_vals),
                   method="Nelder-Mead", bounds=BOUNDS_NS,
                   options={"maxiter":50000,"xatol":1e-7,"fatol":1e-7})
    mu0, alpha, sigma, xi = res.x[0], res.x[1], np.exp(res.x[2]), res.x[3]
    n    = np.sum(~np.isnan(data))
    nll_s  = neg_ll_stationary([mu0_s, np.log(sigma_s), xi_s], data[~np.isnan(data)])
    nll_ns = res.fun
    aic_s  = 2*3  + 2*nll_s
    aic_ns = 2*4  + 2*nll_ns
    delta_aic = aic_s - aic_ns
    print(f"  Stationary GEV:     AIC={aic_s:.1f}")
    print(f"  Non-stationary GEV: AIC={aic_ns:.1f}")
    print(f"  ΔAIC: {delta_aic:.1f}  "
          f"({'NS preferred' if delta_aic > 2 else 'marginal'})")
    return {"mu0": mu0, "alpha": alpha, "sigma": sigma, "xi": xi,
            "aic_stationary": aic_s, "aic_nonstationary": aic_ns,
            # oct2026: v1 also accepted res.success, which let refits stuck at the
            # infeasible start (fun = 1e12, alpha = 1.0) count as converged
            "delta_aic": delta_aic, "converged": res.fun < 1e11}


def bootstrap_ns_gev(data, gmst_vals,
                     n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED):
    rng  = np.random.default_rng(seed)
    n    = len(data)
    boot = []
    print(f"  Running {n_bootstrap} bootstrap iterations...")
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            res = fit_nonstationary_gev(data[idx], gmst_vals[idx])
            if res["converged"]:
                boot.append([res["mu0"], res["alpha"],
                             res["sigma"], res["xi"]])
        except Exception:
            pass
        if (i+1) % 500 == 0:
            print(f"    {i+1}/{n_bootstrap} ({len(boot)} converged)")
    print(f"  Bootstrap: {len(boot)}/{n_bootstrap} converged")
    return np.array(boot)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Attribution (identical logic to Stage 2)
# ─────────────────────────────────────────────────────────────────────────────

def compute_return_period(value, mu, sigma, xi):
    p = gev_cdf(value, mu, sigma, xi)
    p_exceed = 1.0 - p
    return 1.0 / p_exceed if p_exceed > 0 else np.inf


def attribution_analysis(regional, ns_fit, gmst_2025,
                          boot_params, event_value, ci=CI_LEVEL):
    mu0, alpha, sigma, xi = (ns_fit["mu0"], ns_fit["alpha"],
                              ns_fit["sigma"], ns_fit["xi"])
    mu_fact  = mu0 + alpha * gmst_2025
    mu_count = mu0 + alpha * PREINDUSTRIAL_GMST

    rp_fact  = compute_return_period(event_value, mu_fact,  sigma, xi)
    rp_count = compute_return_period(event_value, mu_count, sigma, xi)
    p_fact   = 1.0 / max(rp_fact,  1.0)
    p_count  = 1.0 / max(rp_count, 1.0)
    pr       = p_fact  / max(p_count, 1e-12)
    far      = 1.0 - 1.0 / max(pr, 1e-12)

    p_event  = 1.0 - 1.0 / max(rp_fact, 1.0)
    t_counter = gev_quantile(p_event, mu_count, sigma, xi)
    delta_i   = event_value - t_counter

    alpha_ci = (1.0 - ci) / 2
    rps_f, rps_c, prs, dis = [], [], [], []

    for p in boot_params:
        b_mu0, b_alpha, b_sigma, b_xi = p
        b_mf = b_mu0 + b_alpha * gmst_2025
        b_mc = b_mu0 + b_alpha * PREINDUSTRIAL_GMST
        rp_f = compute_return_period(event_value, b_mf, b_sigma, b_xi)
        rp_c = compute_return_period(event_value, b_mc, b_sigma, b_xi)
        rps_f.append(min(rp_f, 10000))
        rps_c.append(min(rp_c, 10000))
        pf   = 1.0 / max(rp_f, 1.0)
        pc   = 1.0 / max(rp_c, 1.0)
        pr_b = min(pf / max(pc, 1e-12), 10000)
        prs.append(pr_b)
        p_ev_b = 1.0 - 1.0 / max(rp_f, 1.0)
        t_c_b  = gev_quantile(p_ev_b, b_mc, b_sigma, b_xi)
        dis.append(event_value - t_c_b)

    def ci_bounds(arr):
        a = np.array(arr)
        a = a[np.isfinite(a)]
        return (np.percentile(a, 100*alpha_ci),
                np.percentile(a, 100*(1-alpha_ci)))

    return {
        "event_value":        event_value,
        "gmst_factual":       gmst_2025,
        "gmst_counter":       PREINDUSTRIAL_GMST,
        "mu_factual":         mu_fact,
        "mu_counter":         mu_count,
        "rp_factual":         rp_fact,
        "rp_factual_ci":      ci_bounds(rps_f),
        "rp_counterfactual":  rp_count,
        "rp_counter_ci":      ci_bounds(rps_c),
        "prob_ratio":         pr,
        "prob_ratio_ci":      ci_bounds(prs),
        "far":                far,
        "intensity_shift":    delta_i,
        "intensity_shift_ci": ci_bounds(dis),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_coverage(metrics_df):
    """Station × year data coverage heatmap."""
    pivot = (metrics_df.groupby(["stn", "year"])["TX3d"]
             .first().unstack(fill_value=np.nan))
    has_data = pivot.notna().astype(float)

    fig, ax = plt.subplots(figsize=(14, max(6, len(pivot)*0.08)))
    im = ax.imshow(has_data.values, aspect="auto", cmap="Blues",
                   vmin=0, vmax=1,
                   extent=[pivot.columns.min(), pivot.columns.max(),
                            0, len(pivot)])
    ax.set_title("CERRA Station Coverage (JJA TX3d available)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Station")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=5)
    plt.colorbar(im, ax=ax, label="Data present")
    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_01_coverage.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_event_metrics(metrics_df, regional):
    """Regional TX3d time series with individual stations in grey."""
    fig, ax = plt.subplots(figsize=(13, 5))
    for _, grp in metrics_df.groupby("stn"):
        grp = grp.sort_values("year")
        ax.plot(grp["year"], grp["TX3d"],
                color="lightgrey", linewidth=0.5, alpha=0.5)

    ax.plot(regional["year"], regional["value"],
            color="#2271b3", linewidth=2.2, label="Regional mean")

    v25 = regional[regional["year"] == 2025]["value"].values
    if len(v25):
        ax.scatter([2025], v25, color="red", s=80, zorder=5,
                   label=f"2025: {v25[0]:.2f}°C")

    slope, intercept, *_ = stats.linregress(
        regional["year"], regional["value"])
    trend_y = slope * regional["year"] + intercept
    ax.plot(regional["year"], trend_y, "r--", linewidth=1.5, alpha=0.7,
            label=f"Trend: +{slope*10:.2f}°C/decade")

    ax.set_xlabel("Year"); ax.set_ylabel("TX3d (°C)")
    ax.set_title("CERRA Regional TX3d Index — Turkey JJA",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_02_event_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_return_levels(ns_fit, gmst_2025, boot_params,
                       event_value, attr):
    mu0, alpha, sigma, xi = (ns_fit["mu0"], ns_fit["alpha"],
                              ns_fit["sigma"], ns_fit["xi"])
    mu_f = mu0 + alpha * gmst_2025
    mu_c = mu0 + alpha * PREINDUSTRIAL_GMST
    probs = 1.0 - 1.0 / RP_RANGE
    rl_f  = [gev_quantile(p, mu_f, sigma, xi) for p in probs]
    rl_c  = [gev_quantile(p, mu_c, sigma, xi) for p in probs]

    a_ci = (1 - CI_LEVEL) / 2
    brf, brc = [], []
    for p in boot_params:
        b0, ba, bs, bx = p
        brf.append([gev_quantile(pp, b0+ba*gmst_2025, bs, bx) for pp in probs])
        brc.append([gev_quantile(pp, b0+ba*0,         bs, bx) for pp in probs])
    brf, brc = np.array(brf), np.array(brc)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(RP_RANGE, rl_f, color="#d62728", linewidth=2, label="Factual (2025)")
    ax.fill_between(RP_RANGE,
                    np.percentile(brf, 100*a_ci,   axis=0),
                    np.percentile(brf, 100*(1-a_ci), axis=0),
                    color="#d62728", alpha=0.15)
    ax.plot(RP_RANGE, rl_c, color="#1f77b4", linewidth=2,
            linestyle="--", label="Counterfactual (pre-industrial)")
    ax.fill_between(RP_RANGE,
                    np.percentile(brc, 100*a_ci,   axis=0),
                    np.percentile(brc, 100*(1-a_ci), axis=0),
                    color="#1f77b4", alpha=0.15)
    ax.axhline(event_value, color="black", linewidth=1.5,
               linestyle=":", label=f"2025 event: {event_value:.1f}°C")
    ax.set_xscale("log")
    rp_c = attr["rp_counterfactual"]
    rp_c_str = f"{rp_c:.0f}" if rp_c < 9999 else ">9,999"
    ax.set_title(
        f"CERRA Return Level Curves — Turkey JJA TX3d\n"
        f"2025: {attr['rp_factual']:.0f}-yr event (current) | "
        f"{rp_c_str}-yr event (pre-industrial) | "
        f"PR={attr['prob_ratio']:.0f}× | ΔT=+{attr['intensity_shift']:.1f}°C",
        fontsize=10)
    ax.set_xlabel("Return Period (years)")
    ax.set_ylabel("Regional TX3d (°C)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_03_return_levels.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_gsod_comparison(cerra_reg, cerra_attr, cerra_ns,
                          gsod_attr_file, gsod_params_file, gsod_reg_file):
    """Side-by-side comparison of CERRA vs GSOD regional indices and results."""
    try:
        gsod_attr   = pd.read_csv(gsod_attr_file,  index_col=0)["value"].to_dict()
        gsod_params = pd.read_csv(gsod_params_file, index_col=0)["value"].to_dict()
        gsod_reg    = pd.read_csv(gsod_reg_file)
    except FileNotFoundError:
        print("  GSOD results not found — skipping comparison plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CERRA vs GSOD-Station: Regional TX3d Index Comparison",
                 fontsize=11, fontweight="bold")

    # Left: regional index overlay
    ax = axes[0]
    ax.plot(gsod_reg["year"], gsod_reg["value"],
            color="#888780", linewidth=1.5, marker="o", markersize=3,
            label=f"GSOD stations (corrected)")
    ax.plot(cerra_reg["year"], cerra_reg["value"],
            color="#2271b3", linewidth=1.5, marker="s", markersize=3,
            label="CERRA reanalysis")
    for yr, col in [(2025, "red")]:
        g25 = gsod_reg[gsod_reg["year"] == yr]["value"].values
        c25 = cerra_reg[cerra_reg["year"] == yr]["value"].values
        if len(g25): ax.scatter([yr], g25, color=col, s=80, zorder=5)
        if len(c25): ax.scatter([yr], c25, color=col, s=80, marker="s", zorder=5)
    ax.set_xlabel("Year"); ax.set_ylabel("Regional TX3d (°C)")
    ax.set_title("Regional Index"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Right: attribution metrics comparison table
    ax = axes[1]
    ax.axis("off")

    def fmt_rp(v):
        return f"{v:.0f}" if v < 9999 else ">9,999"

    rows = [
        ["Metric", "GSOD", "CERRA"],
        ["Event value (°C)",
         f"{gsod_attr.get('event_value', 'N/A'):.2f}",
         f"{cerra_attr['event_value']:.2f}"],
        ["RP factual (yrs)",
         fmt_rp(gsod_attr.get("rp_factual", 0)),
         fmt_rp(cerra_attr["rp_factual"])],
        ["RP counter (yrs)",
         fmt_rp(gsod_attr.get("rp_counterfactual", 0)),
         fmt_rp(cerra_attr["rp_counterfactual"])],
        ["Prob ratio (×)",
         f"{gsod_attr.get('prob_ratio', 0):.0f}",
         f"{cerra_attr['prob_ratio']:.0f}"],
        ["Intensity shift (°C)",
         f"+{gsod_attr.get('intensity_shift', 0):.1f}",
         f"+{cerra_attr['intensity_shift']:.1f}"],
        ["GEV α (°C/°C GMST)",
         f"{float(gsod_params.get('alpha', 0)):.3f}",
         f"{cerra_ns['alpha']:.3f}"],
        ["ΔAIC",
         f"{float(gsod_params.get('delta_aic', 0)):.1f}",
         f"{cerra_ns['delta_aic']:.1f}"],
    ]

    table = ax.table(cellText=rows[1:], colLabels=rows[0],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2271b3")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
    ax.set_title("Attribution Results Comparison", fontsize=10,
                 fontweight="bold", pad=20)

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_05_gsod_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(regional, ns_fit, attr):
    regional.to_csv(OUTPUT_DIR / "cerra_regional_index.csv", index=False)

    params = {k: v for k, v in ns_fit.items() if k != "result"}
    pd.Series(params).to_csv(
        OUTPUT_DIR / "cerra_ns_gev_params.csv", header=["value"])

    attr_flat = {}
    for k, v in attr.items():
        if isinstance(v, tuple):
            attr_flat[k + "_lo"] = v[0]
            attr_flat[k + "_hi"] = v[1]
        else:
            attr_flat[k] = v
    pd.Series(attr_flat).to_csv(
        OUTPUT_DIR / "cerra_attribution_results.csv", header=["value"])

    print(f"\nAll outputs saved to {OUTPUT_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────
# PRINT REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_report(ns_fit, attr, gmst_2025):
    rp_f  = attr["rp_factual"]
    rp_c  = attr["rp_counterfactual"]
    rp_f_lo, rp_f_hi = attr["rp_factual_ci"]
    rp_c_lo, rp_c_hi = attr["rp_counter_ci"]
    pr    = attr["prob_ratio"]
    pr_lo, pr_hi = attr["prob_ratio_ci"]
    di    = attr["intensity_shift"]
    di_lo, di_hi = attr["intensity_shift_ci"]
    rp_c_str = f"{rp_c:.0f}" if rp_c < 9999 else ">9,999"

    print("\n" + "="*65)
    print("CERRA ATTRIBUTION REPORT — TURKEY 2025 HEATWAVE")
    print("="*65)
    print(f"\n  Metric:     Regional mean TX3d (JJA, CERRA reanalysis)")
    print(f"  Event:      {attr['event_value']:.2f}°C  (2025)")
    print(f"  GMST 2025:  +{gmst_2025:.3f}°C\n")
    print(f"  GEV:  μ₀={ns_fit['mu0']:.3f}  α={ns_fit['alpha']:.3f}  "
          f"σ={ns_fit['sigma']:.3f}  ξ={ns_fit['xi']:.4f}  "
          f"ΔAIC={ns_fit['delta_aic']:.1f}")
    print(f"\n  Return period (factual):       "
          f"{rp_f:.0f} yrs  [{rp_f_lo:.0f}–{rp_f_hi:.0f}]")
    print(f"  Return period (counterfactual):"
          f" {rp_c_str} yrs  [{rp_c_lo:.0f}–{rp_c_hi:.0f}]")
    print(f"  Probability ratio:             "
          f"{pr:.0f}×  [{pr_lo:.1f}–{pr_hi:.0f}]")
    print(f"  Intensity shift:               "
          f"+{di:.1f}°C  [{di_lo:.1f}–{di_hi:.1f}]")
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global OUTPUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=gc26.VARIANTS, required=True)
    ap.add_argument("--index", choices=sorted(INPUT_REGIONAL), default="primary",
                    help="regional TX3d series to fit (default: primary v1 index)")
    ap.add_argument("--force", action="store_true",
                    help="allow writing into an existing non-empty output folder")
    gc26.add_sensitivity_args(ap)
    args = ap.parse_args()
    name = "cerra" if args.index == "primary" else f"cerra_{args.index}"
    OUTPUT_DIR = gc26.prepare_output_dir(gc26.output_dir_for(args, name), args.force)

    print("Turkey Heatwave Attribution — CERRA Parallel Pipeline  [oct2026 rebased]")
    print(f"Index: {args.index}   GMST variant: {args.variant}   Output: {OUTPUT_DIR}")
    print("=" * 65)

    # Steps 0–3: saved regional TX3d series (not re-derived from stations)
    print("\n── Steps 0–3: Saved regional index ──────────────────────────")
    regional = gc26.load_saved_series(INPUT_REGIONAL[args.index], "tx3d")

    # Step 4: GMST
    print("\n── Step 4: GMST Covariate (rebased to 1850–1900) ────────────")
    gmst, gmst_2025 = gc26.build_gmst(args.variant, OUTPUT_DIR)
    regional = gc26.attach_gmst(regional, gmst)
    regional = gc26.restrict_years(regional, args.start_year)

    data      = regional["value"].values
    gmst_vals = regional["gmst"].values

    # Step 5: GEV fitting
    print("\n── Step 5: GEV Fitting ──────────────────────────────────────")
    ns_fit = fit_nonstationary_gev(data, gmst_vals)
    print(f"  μ₀={ns_fit['mu0']:.3f}  α={ns_fit['alpha']:.3f}  "
          f"σ={ns_fit['sigma']:.3f}  ξ={ns_fit['xi']:.4f}")

    print("\n── Step 5b: Bootstrap ───────────────────────────────────────")
    boot_params = bootstrap_ns_gev(data, gmst_vals)
    np.save(OUTPUT_DIR / "bootstrap_params.npy", boot_params)   # columns: mu0, alpha, sigma, xi

    # Step 6: attribution
    print("\n── Step 6: Attribution ──────────────────────────────────────")
    event_value = regional[regional["year"] == 2025]["value"].values[0]
    attr = attribution_analysis(regional, ns_fit, gmst_2025,
                                boot_params, event_value)

    # Step 7: plots
    print("\n── Step 7: Plots ────────────────────────────────────────────")
    plot_return_levels(ns_fit, gmst_2025, boot_params, event_value, attr)

    if (GSOD_ATTR_FILE and Path(GSOD_ATTR_FILE).exists()):
        plot_gsod_comparison(regional, attr, ns_fit,
                             GSOD_ATTR_FILE, GSOD_PARAMS_FILE, GSOD_REG_FILE)

    # Save + report
    save_outputs(regional, ns_fit, attr)
    print_report(ns_fit, attr, gmst_2025)


if __name__ == "__main__":
    main()
