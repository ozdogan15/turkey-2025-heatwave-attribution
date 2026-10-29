"""
Turkey Heatwave — Station-Level Attribution Analysis
=====================================================
OCT-2026 REVISION COPY (original: turkey_cerra_station_attribution.py, unchanged)
  - GMST covariate rebased to 1850–1900 (gmst_covariate, variant `annual`)
  - NS-GEV fits use the fixed regional CERRA fit (cerra_pipeline:
    Gumbel-start fallback, alpha = 0 restart, failed fits not counted as converged)
  - Bootstrap resamples drawn per station (seed = [42, station index]) and run in
    parallel; n_boot_converged recorded per station
  - Input: outputs_cerra_v1_ORIGINAL/cerra_event_metrics.csv (read-only)
  - xi >= -1 bound in all GEV fits (cerra_pipeline.XI_MIN); per resample,
    records whether the stationary or non-stationary search touched xi = -1
    (n_boot_touch_xi_bound) and saves all bootstrap parameters (bootstrap_params.npz)
  - Output: rebased/outputs_cerra_stations_rebased_annual_xibound/ (no-overwrite guard)
  Usage: python turkey_cerra_station_attribution_oct2026.py [--workers 8] [--force]

Fits a non-stationary GEV independently at each CERRA station,
producing spatially explicit attribution metrics for mapping.

For each station:
  - Fit NS-GEV: μ(t) = μ₀ + α·GMST(t)
  - Return period in current climate (2025 GMST)
  - Return period in counterfactual (pre-industrial GMST = 0)
  - Probability Ratio (PR)
  - Intensity shift (ΔT)
  - Bootstrap 95% CIs on all metrics

Outputs:
  outputs_cerra/station_attribution.csv   ← main result, one row per station
  outputs_cerra/station_gev_params.csv    ← GEV parameters per station
  outputs_cerra/cerra_06_station_rp_map.png
  outputs_cerra/cerra_07_station_pr_map.png
  outputs_cerra/cerra_08_station_alpha_map.png
  outputs_cerra/cerra_09_station_ci_width.png

Inputs:
  outputs_cerra/cerra_event_metrics.csv   (from CERRA pipeline)
  outputs_cerra/cerra_regional_index.csv  (for GMST merge)
  outputs_cerra/berkeley_gmst.csv         (GMST covariate)

Dependencies: pandas, numpy, scipy, matplotlib
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import gamma
from scipy import stats
import argparse
import contextlib
import io
import os
import json
import time
from multiprocessing import Pool

import gmst_covariate as gc26
import cerra_pipeline as cp
from cerra_pipeline import fit_nonstationary_gev as _fit_fixed

# Record whether an optimizer search evaluated a point on the xi = -1 bound. Nelder-Mead
# clips to the bound, so xi <= XI_MIN is seen only for points that crossed it. The wrapper
# replaces the module-level likelihoods that fit_nonstationary_gev looks up at call time;
# values returned are unchanged.
_TOUCH = {"stat": False, "ns": False}


def _track(fn, key, xi_pos):
    def wrapped(params, *a):
        if params[xi_pos] <= cp.XI_MIN:
            _TOUCH[key] = True
        return fn(params, *a)
    return wrapped


cp.neg_ll_stationary    = _track(cp.neg_ll_stationary, "stat", 2)
cp.neg_ll_nonstationary = _track(cp.neg_ll_nonstationary, "ns", 3)


def _reset_touch():
    _TOUCH["stat"] = _TOUCH["ns"] = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
METRICS_FILE  = "outputs_cerra_v1_ORIGINAL/cerra_event_metrics.csv"
GMST_VARIANT  = "annual"
OUTPUT_DIR    = None    # set in main(): rebased/outputs_cerra_stations_rebased_annual_xibound
CKPT_DIR      = None    # set in main(): OUTPUT_DIR / "stations" (one npz per station, resumable)

PRIMARY_METRIC     = "TX3d"
PREINDUSTRIAL_GMST = 0.0
#N_BOOTSTRAP        = 500    # lower than regional — 190 stations × 500 = 95,000 fits
N_BOOTSTRAP        = 2000    # same as regional — 190 stations × 2000 = 380,000 fits
CI_LEVEL           = 0.95
RANDOM_SEED        = 42

# Minimum years per station for EVA (all CERRA stations have 41 — this is a safety check)
MIN_YEARS = 20

# Cap return periods at this value for display (avoids inf distorting maps)
RP_CAP = 10000

# Turkey approximate bounding box for map plots
LAT_MIN, LAT_MAX = 35.5, 43.0
LON_MIN, LON_MAX = 25.5, 45.0

# ─────────────────────────────────────────────────────────────────────────────
# GEV UTILITIES (same as pipeline)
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


def neg_ll_ns(params, data, gmst_vals):
    mu0, alpha, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    mu_t  = mu0 + alpha * gmst_vals
    nll   = 0.0
    for i, x in enumerate(data):
        if np.isnan(x):
            continue
        mu = mu_t[i]
        if abs(xi) < 1e-8:
            z = (x - mu) / sigma
            nll += np.log(sigma) + z + np.exp(-z)
        else:
            t = 1 + xi * (x - mu) / sigma
            if t <= 0:
                return 1e12
            nll += np.log(sigma) + (1+1/xi)*np.log(t) + t**(-1/xi)
    return nll


def neg_ll_stat(params, data):
    mu, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    if abs(xi) < 1e-8:
        z = (data - mu) / sigma
        return len(data)*np.log(sigma) + np.sum(z + np.exp(-z))
    t = 1 + xi*(data - mu)/sigma
    if np.any(t <= 0): return 1e12
    return (len(data)*np.log(sigma)
            + (1+1/xi)*np.sum(np.log(t))
            + np.sum(t**(-1/xi)))


def fit_ns_gev(data, gmst_vals):
    """Fit non-stationary GEV with the fixed oct2026 regional CERRA fit.
    Returns dict of params, or None if too few years or not converged."""
    data      = np.array(data, dtype=float)
    gmst_vals = np.array(gmst_vals, dtype=float)
    if (~np.isnan(data)).sum() < MIN_YEARS:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        f = _fit_fixed(data, gmst_vals)
    return f if f["converged"] else None


def compute_rp(value, mu, sigma, xi):
    p = gev_cdf(value, mu, sigma, xi)
    p_ex = 1.0 - p
    return min(1.0 / p_ex if p_ex > 0 else np.inf, RP_CAP)


def compute_metrics_at_gmst(value, params, gmst):
    """Return RP and intensity shift at a given GMST."""
    mu = params["mu0"] + params["alpha"] * gmst
    rp = compute_rp(value, mu, params["sigma"], params["xi"])
    return rp


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_inputs():
    metrics = pd.read_csv(METRICS_FILE)
    gmst, gmst_2025 = gc26.build_gmst(GMST_VARIANT, OUTPUT_DIR)
    metrics["gmst"] = metrics["year"].map(gmst)
    if metrics["gmst"].isna().any():
        raise ValueError("GMST missing for some station-years")
    print(f"Loaded {len(metrics):,} station-years, "
          f"{metrics['stn'].nunique()} stations")
    print(f"GMST 2025: +{gmst_2025:.3f}°C (rel. 1850–1900)")
    return metrics, gmst_2025


# ─────────────────────────────────────────────────────────────────────────────
# STATION COORDINATES
# ─────────────────────────────────────────────────────────────────────────────

def get_station_coords(metrics):
    """
    Extract station lat/lon from event_metrics if available,
    otherwise return None (maps will use station index ordering).
    """
    if "lat" in metrics.columns and "lon" in metrics.columns:
        coords = (metrics.groupby("stn")[["lat","lon"]]
                  .first().reset_index())
        return coords
    # Try loading from the original CERRA station files
    return None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN STATION-LEVEL LOOP
# ─────────────────────────────────────────────────────────────────────────────

def _ci(arr):
    a = np.array(arr)
    a = a[np.isfinite(a)]
    if len(a) < 10:
        return np.nan, np.nan
    lo = (1 - CI_LEVEL) / 2
    return float(np.percentile(a, 100*lo)), float(np.percentile(a, 100*(1-lo)))


def process_station(task):
    """Point fit + bootstrap for one station (top level so it can run in a Pool)."""
    i, stn, years, data, gmst_vals, gmst_2025 = task
    n = len(data)
    event_val = float(data[years == 2025][0])
    _reset_touch()
    fit = fit_ns_gev(data, gmst_vals)
    point_touch = _TOUCH["stat"] or _TOUCH["ns"]
    if fit is None:
        return {"stn": stn, "status": "FAILED", "event_value": event_val}, None

    rp_fact  = compute_metrics_at_gmst(event_val, fit, gmst_2025)
    rp_count = compute_metrics_at_gmst(event_val, fit, PREINDUSTRIAL_GMST)
    pr       = min((1/max(rp_fact,1)) / max(1/max(rp_count,1), 1e-12), RP_CAP)
    mu_count = fit["mu0"] + fit["alpha"] * PREINDUSTRIAL_GMST
    p_event  = 1.0 - 1.0 / max(rp_fact, 1.0)
    delta_i  = event_val - gev_quantile(p_event, mu_count, fit["sigma"], fit["xi"])

    rng = np.random.default_rng([RANDOM_SEED, i])
    boot_rp_f, boot_rp_c, boot_pr, boot_di, boot_alpha = [], [], [], [], []
    boot_par = []   # mu0, alpha, sigma, xi, touched stationary, touched NS, converged
    for _ in range(N_BOOTSTRAP):
        idx   = rng.integers(0, n, size=n)
        _reset_touch()
        b_fit = fit_ns_gev(data[idx], gmst_vals[idx])
        t_s, t_ns = _TOUCH["stat"], _TOUCH["ns"]
        if b_fit is None:
            boot_par.append([np.nan] * 4 + [t_s, t_ns, False])
            continue
        boot_par.append([b_fit["mu0"], b_fit["alpha"], b_fit["sigma"], b_fit["xi"], t_s, t_ns, True])
        rp_f_b = compute_metrics_at_gmst(event_val, b_fit, gmst_2025)
        rp_c_b = compute_metrics_at_gmst(event_val, b_fit, PREINDUSTRIAL_GMST)
        pr_b   = min((1/max(rp_f_b,1))/max(1/max(rp_c_b,1),1e-12), RP_CAP)
        mu_c_b = b_fit["mu0"] + b_fit["alpha"] * PREINDUSTRIAL_GMST
        p_ev_b = 1.0 - 1.0 / max(rp_f_b, 1.0)
        boot_rp_f.append(min(rp_f_b, RP_CAP))
        boot_rp_c.append(min(rp_c_b, RP_CAP))
        boot_pr.append(pr_b)
        boot_di.append(event_val - gev_quantile(p_ev_b, mu_c_b, b_fit["sigma"], b_fit["xi"]))
        boot_alpha.append(b_fit["alpha"])

    (rp_f_lo, rp_f_hi), (rp_c_lo, rp_c_hi) = _ci(boot_rp_f), _ci(boot_rp_c)
    (pr_lo, pr_hi), (di_lo, di_hi), (a_lo, a_hi) = _ci(boot_pr), _ci(boot_di), _ci(boot_alpha)
    r = lambda v, k: round(v, k) if not np.isnan(v) else np.nan
    result = {
        "stn": stn, "status": "OK", "n_years": n, "n_boot_converged": len(boot_alpha),
        "point_touch_xi_bound": point_touch,
        "n_boot_touch_xi_bound": int(sum(p[4] or p[5] for p in boot_par)),
        "n_boot_touch_xi_bound_ns": int(sum(p[5] for p in boot_par)),
        "n_boot_xi_at_bound": int(sum(p[3] <= cp.XI_MIN + 1e-6 for p in boot_par if p[6])),
        "event_value": round(event_val, 3),
        "rp_factual": round(rp_fact, 1), "rp_fact_lo": r(rp_f_lo, 1), "rp_fact_hi": r(rp_f_hi, 1),
        "rp_counter": round(rp_count, 1), "rp_count_lo": r(rp_c_lo, 1), "rp_count_hi": r(rp_c_hi, 1),
        "prob_ratio": round(pr, 1), "pr_lo": r(pr_lo, 1), "pr_hi": r(pr_hi, 1),
        "intensity_shift": round(delta_i, 3), "di_lo": r(di_lo, 3), "di_hi": r(di_hi, 3),
        "delta_aic": round(fit["delta_aic"], 2), "alpha": round(fit["alpha"], 4),
        "alpha_lo": r(a_lo, 4), "alpha_hi": r(a_hi, 4),
    }
    params = {"stn": stn, "mu0": round(fit["mu0"], 4), "alpha": round(fit["alpha"], 4),
              "sigma": round(fit["sigma"], 4), "xi": round(fit["xi"], 4),
              "delta_aic": round(fit["delta_aic"], 2),
              "boot": np.array(boot_par, dtype=float)}
    return result, params


def _ckpt_path(stn):
    return CKPT_DIR / f"station_{stn}.npz"


def _json_default(o):
    if isinstance(o, np.integer):  return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_):    return bool(o)
    return str(o)


def _save_ckpt(res, par):
    """Atomically checkpoint one station: scalar result+params as JSON, boot array raw.
    Writes to a temp file then os.replace() so a crash never leaves a half-written .npz
    that would be mistaken for a completed station."""
    stn  = res["stn"]
    boot = par.pop("boot") if par is not None else np.empty((0, 7))
    meta = np.array(json.dumps({"result": res, "params": par}, default=_json_default))
    tmp  = CKPT_DIR / f".tmp_{stn}_{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, boot=boot, meta=meta)
    os.replace(tmp, _ckpt_path(stn))


def _load_ckpt(stn):
    d    = np.load(_ckpt_path(stn), allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return meta["result"], meta["params"], d["boot"]


def run_station_attribution(metrics, gmst_2025, workers=3):
    """
    Fit NS-GEV and compute attribution metrics for every station, with per-station
    checkpointing. Each station's result and its per-resample parameters (mu0, alpha,
    sigma, xi, touch_stat, touch_ns, converged) are written to
    CKPT_DIR/station_<id>.npz as it completes (atomic temp+rename); stations already on
    disk are skipped. A crash therefore loses only the in-flight station, and re-running
    resumes. Bootstrap CIs use N_BOOTSTRAP resamples per station.
    """
    stations = sorted(metrics["stn"].unique())
    tasks = []
    for i, stn in enumerate(stations):
        d = metrics[metrics["stn"] == stn].sort_values("year").dropna(subset=[PRIMARY_METRIC, "gmst"])
        if 2025 not in d["year"].values:
            continue
        tasks.append((i, stn, d["year"].values, d[PRIMARY_METRIC].values, d["gmst"].values, gmst_2025))
    n_stns = len(tasks)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    done    = {t[1] for t in tasks if _ckpt_path(t[1]).exists()}
    pending = [t for t in tasks if t[1] not in done]
    print(f"\nFitting NS-GEV: {n_stns} stations total, {len(done)} already checkpointed, "
          f"{len(pending)} to run ({N_BOOTSTRAP} resamples each, {workers} workers).", flush=True)

    t0, n_new = time.time(), 0
    if pending:
        with Pool(workers) as pool:
            for res, par in pool.imap_unordered(process_station, pending):
                _save_ckpt(res, par)
                n_new += 1
                el   = time.time() - t0
                rate = el / n_new
                left = len(pending) - n_new
                print(f"  [{len(done)+n_new}/{n_stns}] stn {res['stn']} {res['status']}  "
                      f"elapsed {el/60:.1f} min  {rate:.1f} s/stn  "
                      f"ETA {left*rate/60:.0f} min ({left} left)", flush=True)

    # assemble from every checkpoint on disk (correct after any number of resumes)
    results, params_list, boot = [], [], {}
    for _, stn, *_ in tasks:
        res, par, b = _load_ckpt(stn)
        results.append(res)
        if par is not None:
            boot[str(stn)] = b
            params_list.append(par)
    # per station: rows = resamples; columns mu0, alpha, sigma, xi,
    # touched xi = -1 (stationary search), touched (NS search), converged
    np.savez_compressed(OUTPUT_DIR / "bootstrap_params.npz", **boot)
    results_df = pd.DataFrame(results)
    params_df  = pd.DataFrame(params_list)

    ok = results_df[results_df["status"] == "OK"]
    print(f"\nCompleted: {len(ok)}/{n_stns} stations fitted successfully")
    print(f"  Bootstrap refits converged per station: min {ok['n_boot_converged'].min()}, "
          f"median {ok['n_boot_converged'].median():.0f} (of {N_BOOTSTRAP})")
    print(f"\nSummary of station-level results:")
    print(f"  RP factual   — median: {ok['rp_factual'].median():.1f}yr  "
          f"range: [{ok['rp_factual'].min():.1f}, {ok['rp_factual'].max():.1f}]")
    print(f"  RP counter   — median: {ok['rp_counter'].median():.1f}yr  "
          f"range: [{ok['rp_counter'].min():.1f}, {ok['rp_counter'].max():.1f}]")
    print(f"  Prob ratio   — median: {ok['prob_ratio'].median():.0f}×  "
          f"range: [{ok['prob_ratio'].min():.0f}, {ok['prob_ratio'].max():.0f}]")
    print(f"  Intensity Δ  — median: {ok['intensity_shift'].median():+.2f}°C  "
          f"range: [{ok['intensity_shift'].min():+.2f}, "
          f"{ok['intensity_shift'].max():+.2f}]")
    print(f"  NS preferred (ΔAIC>2): "
          f"{(ok['delta_aic']>2).sum()}/{len(ok)} stations")
    print(f"  Resamples touching xi = -1: {ok['n_boot_touch_xi_bound'].sum()} in total, "
          f"{(ok['n_boot_touch_xi_bound'] > 0).sum()} stations; point fits touching: "
          f"{ok['point_touch_xi_bound'].sum()}")

    return results_df, params_df


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def _scatter_map(ax, lons, lats, values, title, cmap, vmin, vmax,
                 label, log_scale=False):
    """Helper: scatter plot coloured by value over Turkey bounds."""
    if log_scale:
        norm = mcolors.LogNorm(vmin=max(vmin,1), vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    sc = ax.scatter(lons, lats, c=values, cmap=cmap, norm=norm,
                    s=30, alpha=0.85, edgecolors="white", linewidths=0.3)
    plt.colorbar(sc, ax=ax, label=label, shrink=0.8)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)


def make_map_plots(results_df, params_df, coords):
    """
    Four spatial maps:
      1. RP factual (current climate)
      2. RP counterfactual (pre-industrial)
      3. Probability ratio
      4. GEV α (GMST sensitivity)
    """
    ok = results_df[results_df["status"] == "OK"].copy()
    ok["stn"] = ok["stn"].astype(str)

    if coords is not None:
        coords["stn"] = coords["stn"].astype(str)
        ok = ok.merge(coords, on="stn", how="left")
        has_coords = ok["lat"].notna().all()
    else:
        has_coords = False

    if not has_coords:
        print("  Station lat/lon not available — making distribution "
              "plots instead of maps")
        make_distribution_plots(ok, params_df)
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Turkey 2025 Heatwave — Station-Level Attribution (CERRA)\n"
                 "Non-stationary GEV fitted independently at each station",
                 fontsize=12, fontweight="bold")

    # 1. RP factual
    _scatter_map(axes[0,0], ok["lon"], ok["lat"],
                 np.clip(ok["rp_factual"], 1, 200),
                 "Return Period — Current Climate (yrs)",
                 "RdYlBu_r", 1, 100, "Return period (yrs)", log_scale=True)

    # 2. RP counterfactual
    _scatter_map(axes[0,1], ok["lon"], ok["lat"],
                 np.clip(ok["rp_counter"], 1, RP_CAP),
                 "Return Period — Pre-Industrial (yrs)",
                 "Blues", 1, RP_CAP, "Return period (yrs)", log_scale=True)

    # 3. Probability ratio
    _scatter_map(axes[1,0], ok["lon"], ok["lat"],
                 np.clip(ok["prob_ratio"], 1, RP_CAP),
                 "Probability Ratio (PR) — Climate Change Effect",
                 "YlOrRd", 1, 1000, "PR (×)", log_scale=True)

    # 4. Intensity shift
    _scatter_map(axes[1,1], ok["lon"], ok["lat"],
                 ok["intensity_shift"],
                 "Intensity Shift ΔT (°C) — How Much Hotter CC Made It",
                 "RdYlBu_r", 0, 6, "ΔT (°C)")

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_06_station_attribution_maps.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # Second figure: alpha map + ΔAIC map
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 5))
    fig2.suptitle("CERRA Station-Level GEV Parameters",
                  fontsize=11, fontweight="bold")

    params_df["stn"] = params_df["stn"].astype(str)
    ok2 = ok.merge(params_df[["stn","alpha","delta_aic"]], on="stn", how="left")

    _scatter_map(axes2[0], ok2["lon"], ok2["lat"],
                 ok2["alpha"],
                 "GEV α — GMST Sensitivity (°C per °C GMST)",
                 "RdYlGn", 0, 4, "α (°C/°C)")

    _scatter_map(axes2[1], ok2["lon"], ok2["lat"],
                 np.clip(ok2["delta_aic"], -5, 20),
                 "ΔAIC (positive = NS model preferred)",
                 "PuOr", -5, 20, "ΔAIC")

    plt.tight_layout()
    out2 = OUTPUT_DIR / "cerra_07_station_gev_params_map.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out2}")


def make_distribution_plots(ok, params_df):
    """Fallback when no coordinates: histogram distributions of key metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Station-Level Attribution Results — Distribution Across 190 Stations",
                 fontsize=11, fontweight="bold")

    panels = [
        (axes[0,0], "rp_factual",     "Return Period — Current Climate (yrs)",
         "RdYlBu_r", True),
        (axes[0,1], "rp_counter",     "Return Period — Pre-Industrial (yrs)",
         "Blues",    True),
        (axes[1,0], "prob_ratio",     "Probability Ratio (PR)",
         "YlOrRd",   True),
        (axes[1,1], "intensity_shift","Intensity Shift ΔT (°C)",
         "RdYlBu_r", False),
    ]

    for ax, col, title, _, log in panels:
        vals = ok[col].dropna()
        if log:
            vals_plot = np.log10(np.clip(vals, 1, RP_CAP))
            ax.hist(vals_plot, bins=30, color="#2271b3", edgecolor="white",
                    alpha=0.8)
            ax.axvline(np.log10(vals.median()), color="red", linewidth=2,
                       label=f"Median: {vals.median():.1f}")
            ax.set_xlabel(f"log₁₀({col})")
        else:
            ax.hist(vals, bins=30, color="#2271b3", edgecolor="white",
                    alpha=0.8)
            ax.axvline(vals.median(), color="red", linewidth=2,
                       label=f"Median: {vals.median():.2f}")
            ax.set_xlabel(col)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Number of stations")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_06_station_distributions.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # Alpha distribution
    params_ok = params_df[params_df["stn"].isin(ok["stn"])]
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(params_ok["alpha"], bins=30, color="#d62728",
             edgecolor="white", alpha=0.8)
    ax2.axvline(params_ok["alpha"].median(), color="black",
                linewidth=2, label=f"Median α = {params_ok['alpha'].median():.3f}")
    ax2.axvline(0, color="grey", linewidth=0.8, linestyle=":")
    ax2.set_xlabel("α — GMST sensitivity (°C per °C GMST)")
    ax2.set_ylabel("Number of stations")
    ax2.set_title("Distribution of GEV GMST Sensitivity Across Stations\n"
                  "(positive = warming trend in distribution)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    out3 = OUTPUT_DIR / "cerra_07_alpha_distribution.png"
    plt.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out3}")


# ─────────────────────────────────────────────────────────────────────────────
# SAVE + REPORT
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(results_df, params_df):
    p1 = OUTPUT_DIR / "station_attribution.csv"
    p2 = OUTPUT_DIR / "station_gev_params.csv"
    results_df.to_csv(p1, index=False)
    params_df.to_csv(p2,  index=False)
    print(f"\nSaved:")
    print(f"  {p1}")
    print(f"  {p2}")


def print_report(results_df):
    ok = results_df[results_df["status"] == "OK"]
    print("\n" + "="*65)
    print("STATION-LEVEL ATTRIBUTION REPORT")
    print("="*65)
    print(f"\n  Stations with successful GEV fit: {len(ok)}")
    print(f"\n  Return period in current climate:")
    print(f"    Median:  {ok['rp_factual'].median():.1f} yrs")
    print(f"    10th–90th pctile: "
          f"[{ok['rp_factual'].quantile(0.1):.1f}, "
          f"{ok['rp_factual'].quantile(0.9):.1f}]")
    print(f"\n  Return period pre-industrial:")
    print(f"    Median:  {ok['rp_counter'].median():.1f} yrs")
    print(f"    Stations with RP > 1000yr: "
          f"{(ok['rp_counter'] > 1000).sum()} / {len(ok)}")
    print(f"\n  Probability ratio:")
    print(f"    Median:  {ok['prob_ratio'].median():.0f}×")
    print(f"    Stations with PR > 10: "
          f"{(ok['prob_ratio'] > 10).sum()} / {len(ok)}")
    print(f"\n  Intensity shift (°C):")
    print(f"    Median:  {ok['intensity_shift'].median():+.2f}°C")
    print(f"    All positive: "
          f"{(ok['intensity_shift'] > 0).sum() == len(ok)}")
    print(f"\n  NS model preferred (ΔAIC > 2): "
          f"{(ok['delta_aic'] > 2).sum()} / {len(ok)} stations")
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global OUTPUT_DIR, CKPT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3,
                    help="parallel workers (kept low to limit CPU/thermal load)")
    ap.add_argument("--nice", type=int, default=19,
                    help="process niceness (higher = gentler scheduling; 0-19)")
    ap.add_argument("--force", action="store_true",
                    help="(kept for compatibility; checkpointing always resumes in place)")
    args = ap.parse_args()
    try:
        os.nice(args.nice)   # children inherit this; keeps the laptop cool
    except (OSError, AttributeError):
        pass
    # Checkpointing resumes into an existing folder, so the no-overwrite guard is relaxed
    # to force=True here; the _v1_ORIGINAL guard inside prepare_output_dir still applies.
    OUTPUT_DIR = gc26.prepare_output_dir(
        Path("rebased") / f"outputs_cerra_stations_rebased_{GMST_VARIANT}{gc26.FIT_TAG}", force=True)
    CKPT_DIR = OUTPUT_DIR / "stations"

    print("Turkey Heatwave — Station-Level Attribution (CERRA)  [oct2026 rebased]")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 65)

    metrics, gmst_2025 = load_inputs()
    coords = get_station_coords(metrics)

    results_df, params_df = run_station_attribution(metrics, gmst_2025, args.workers)

    print("\n── Plots ───────────────────────────────────────────────────")
    make_map_plots(results_df, params_df, coords)

    save_outputs(results_df, params_df)
    print_report(results_df)


if __name__ == "__main__":
    main()
