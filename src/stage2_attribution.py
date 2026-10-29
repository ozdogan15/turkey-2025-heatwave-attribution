#!/usr/bin/env python3
"""
stage2_attribution.py
=====================
Non-stationary GEV attribution of the 2025 Turkey heatwave (public repo version).

This is the self-contained *quick-reproduction* entry point: it reads a regional
index CSV (columns: year, value|tx3d, gmst) and runs the full fit + 2,000-sample
bootstrap + attribution, reproducing the Table 1 numbers directly from the
included regional-index CSVs. All four bootstrap fixes and the GEV shape bound
are active:
  * convergence judged by the objective value (fun < 1e11), not optimizer flags;
  * alpha = 0 restart when the primary non-stationary fit is infeasible;
  * Gumbel (xi = 0) fallback start for the stationary fit;
  * GEV shape parameter bounded at xi >= -1 (the GEV MLE does not exist below).
The GMST covariate in the included CSVs is already rebased to an 1850-1900
pre-industrial baseline (see data/gmst/). The core fitting functions below are
copied verbatim from the analysis pipeline (turkey_heatwave_stage2_eva, oct2026
revision); only the I/O (main) differs, to read a precomputed index.

Usage:
    python stage2_attribution.py                 # runs the three bundled indices
    python stage2_attribution.py --index path.csv --label CERRA --event-year 2025
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma

# --- configuration (from the oct2026 revision) ---
XI_MIN       = -1.0
BOUNDS_STAT  = [(None, None), (None, None), (XI_MIN, None)]
BOUNDS_NS    = [(None, None), (None, None), (None, None), (XI_MIN, None)]
PREINDUSTRIAL_GMST = 0.0
N_BOOTSTRAP  = 2000
CI_LEVEL     = 0.95
RANDOM_SEED  = 42

def gev_cdf(x, mu, sigma, xi):
    """GEV CDF: handles Gumbel (xi≈0), Fréchet (xi>0), Weibull (xi<0)."""
    if abs(xi) < 1e-8:
        return np.exp(-np.exp(-(x - mu) / sigma))
    t = 1 + xi * (x - mu) / sigma
    # Where t <= 0 the distribution has no support
    t = np.maximum(t, 1e-300)
    return np.exp(-t ** (-1 / xi))


def gev_pdf(x, mu, sigma, xi):
    """GEV PDF."""
    if abs(xi) < 1e-8:
        z = (x - mu) / sigma
        return (1 / sigma) * np.exp(-z - np.exp(-z))
    t = 1 + xi * (x - mu) / sigma
    mask = t > 0
    out  = np.zeros_like(np.asarray(x, dtype=float))
    if np.any(mask):
        tm = t[mask] if hasattr(t, "__len__") else t
        out[mask] = ((1 / sigma)
                     * tm ** (-1 / xi - 1)
                     * np.exp(-tm ** (-1 / xi)))
    return out


def gev_quantile(p, mu, sigma, xi):
    """GEV inverse CDF (quantile / return level)."""
    if abs(xi) < 1e-8:
        return mu - sigma * np.log(-np.log(p))
    return mu + sigma * ((-np.log(p)) ** (-xi) - 1) / xi


def return_period_to_prob(rp):
    """Convert return period (years) to annual exceedance probability."""
    return 1.0 - 1.0 / rp


def prob_to_return_period(p_exceed):
    """Convert annual exceedance probability to return period."""
    return 1.0 / p_exceed


# ─────────────────────────────────────────────────────────────────────────────
# 5. STATIONARY GEV FIT (MLE)
# ─────────────────────────────────────────────────────────────────────────────

def neg_log_likelihood_stationary(params, data):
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


def fit_stationary_gev(data):
    """Fit stationary GEV by MLE. Returns (mu, sigma, xi, result)."""
    data = np.array(data, dtype=float)
    data = data[~np.isnan(data)]

    # L-moments for initial guess
    data_s = np.sort(data)
    n = len(data_s)
    b0 = np.mean(data_s)
    b1 = np.mean(data_s * np.arange(n) / (n - 1))
    b2 = np.mean(data_s * np.arange(n) * np.maximum(np.arange(n) - 1, 0) / ((n - 1) * (n - 2) + 1e-9))
    lam2 = 2 * b1 - b0
    lam3 = 6 * b2 - 6 * b1 + b0
    tau3 = lam3 / (lam2 + 1e-9)
    # Hosking (1985) approximation for xi from L-skewness
    c = 2 / (3 + tau3) - np.log(2) / np.log(3)
    xi0  = 7.859 * c + 2.9554 * c ** 2
    sig0 = lam2 * xi0 / (gamma(1 - xi0) * (2 ** xi0 - 1) + 1e-9)
    mu0  = b0 - sig0 * (gamma(1 - xi0) - 1) / (xi0 + 1e-9)

    x0 = [mu0, np.log(max(sig0, 0.1)), np.clip(xi0, -0.5, 0.5)]

    result = minimize(
        neg_log_likelihood_stationary,
        x0,
        args=(data,),
        method="Nelder-Mead", bounds=BOUNDS_STAT,
        options={"maxiter": 10000, "xatol": 1e-6, "fatol": 1e-6}
    )
    # oct2026: the L-moment start can be infeasible (xi0 has Hosking's sign, k = -xi),
    # leaving the fit stuck at the 1e12 penalty; refit from a Gumbel moment start (xi = 0)
    if result.fun >= 1e11:
        s0 = np.sqrt(6) * data.std() / np.pi
        result = minimize(
            neg_log_likelihood_stationary,
            [data.mean() - 0.5772 * s0, np.log(s0), 0.0],
            args=(data,),
            method="Nelder-Mead", bounds=BOUNDS_STAT,
            options={"maxiter": 10000, "xatol": 1e-6, "fatol": 1e-6}
        )

    mu    = result.x[0]
    sigma = np.exp(result.x[1])
    xi    = result.x[2]
    return mu, sigma, xi, result


# ─────────────────────────────────────────────────────────────────────────────
# 6. NON-STATIONARY GEV FIT (GMST covariate on mu)
# ─────────────────────────────────────────────────────────────────────────────

def neg_log_likelihood_ns(params, data, gmst_vals):
    """
    Non-stationary GEV: mu(t) = mu0 + alpha * GMST(t)
    sigma and xi are stationary.
    params = [mu0, alpha, log_sigma, xi]
    """
    mu0, alpha, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    mu_t  = mu0 + alpha * gmst_vals

    nll = 0.0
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
            nll += np.log(sigma) + (1 + 1 / xi) * np.log(t) + t ** (-1 / xi)
    return nll


def fit_nonstationary_gev(data, gmst_vals):
    """
    Fit non-stationary GEV by MLE.
    Returns dict with mu0, alpha, sigma, xi, AIC, BIC, result.
    """
    data      = np.array(data, dtype=float)
    gmst_vals = np.array(gmst_vals, dtype=float)

    # Use stationary fit as initial guess
    mu0_s, sigma_s, xi_s, _ = fit_stationary_gev(data)

    x0 = [mu0_s, 1.0, np.log(max(sigma_s, 0.1)), np.clip(xi_s, -0.5, 0.5)]
    # oct2026: if the alpha = 1 start is infeasible, start from alpha = 0 (stationary fit)
    if neg_log_likelihood_ns(x0, data, gmst_vals) >= 1e12:
        x0[1] = 0.0

    result = minimize(
        neg_log_likelihood_ns,
        x0,
        args=(data, gmst_vals),
        method="Nelder-Mead", bounds=BOUNDS_NS,
        options={"maxiter": 50000, "xatol": 1e-7, "fatol": 1e-7}
    )

    mu0   = result.x[0]
    alpha = result.x[1]
    sigma = np.exp(result.x[2])
    xi    = result.x[3]

    n   = np.sum(~np.isnan(data))
    k_s = 3   # stationary GEV params
    k_ns= 4   # non-stationary params
    nll_s = neg_log_likelihood_stationary(
        [mu0_s, np.log(sigma_s), xi_s], data)
    nll_ns = result.fun

    aic_s  = 2 * k_s  + 2 * nll_s
    aic_ns = 2 * k_ns + 2 * nll_ns
    bic_s  = k_s  * np.log(n) + 2 * nll_s
    bic_ns = k_ns * np.log(n) + 2 * nll_ns

    print(f"\n  Stationary GEV:     AIC={aic_s:.1f}  BIC={bic_s:.1f}")
    print(f"  Non-stationary GEV: AIC={aic_ns:.1f}  BIC={bic_ns:.1f}")
    delta_aic = aic_s - aic_ns
    print(f"  ΔAIC (stat - non-stat): {delta_aic:.1f}  "
          f"{'→ non-stationary preferred' if delta_aic > 2 else '→ stationary adequate (caution)'}")

    return {
        "mu0":   mu0,
        "alpha": alpha,
        "sigma": sigma,
        "xi":    xi,
        "aic_stationary":    aic_s,
        "aic_nonstationary": aic_ns,
        "bic_stationary":    bic_s,
        "bic_nonstationary": bic_ns,
        "delta_aic": delta_aic,
        "result": result,
        # oct2026: v1 also accepted result.success, which let refits stuck at the
        # infeasible start (fun = 1e12, alpha = 1.0) count as converged
        "converged": result.fun < 1e11,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. BOOTSTRAP UNCERTAINTY
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ns_gev(data, gmst_vals, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED):
    """
    Parametric bootstrap: resample years with replacement, refit NS-GEV,
    store all parameter estimates for CI computation.
    """
    rng = np.random.default_rng(seed)
    n   = len(data)
    boot_params = []

    print(f"\n  Running {n_bootstrap} bootstrap iterations...")
    for i in range(n_bootstrap):
        idx  = rng.integers(0, n, size=n)
        d_b  = data[idx]
        g_b  = gmst_vals[idx]
        try:
            res = fit_nonstationary_gev(d_b, g_b)
            if res["converged"]:
                boot_params.append([res["mu0"], res["alpha"], res["sigma"], res["xi"]])
        except Exception:
            pass

        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{n_bootstrap} done ({len(boot_params)} converged)")

    boot_params = np.array(boot_params)
    print(f"  Bootstrap complete: {len(boot_params)}/{n_bootstrap} converged")
    return boot_params


# ─────────────────────────────────────────────────────────────────────────────
# 8. RETURN PERIODS & ATTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_return_period(value, mu, sigma, xi):
    """Return period (years) for a given value under GEV(mu, sigma, xi)."""
    p_non_exceed = gev_cdf(value, mu, sigma, xi)
    p_exceed     = 1.0 - p_non_exceed
    if p_exceed <= 0:
        return np.inf
    return prob_to_return_period(p_exceed)


def attribution_analysis(regional, ns_fit, gmst_2025, boot_params,
                          event_value, ci=CI_LEVEL):
    """
    Compute:
      - Return period in current climate (GMST_2025)
      - Return period in counterfactual climate (GMST_PI = 0)
      - Probability Ratio (PR)
      - Fraction of Attributable Risk (FAR)
      - Intensity shift (delta_I): how many °C warmer did CC make it?
    All with bootstrap confidence intervals.
    """
    mu0   = ns_fit["mu0"]
    alpha = ns_fit["alpha"]
    sigma = ns_fit["sigma"]
    xi    = ns_fit["xi"]

    # Point estimates
    mu_fact  = mu0 + alpha * gmst_2025
    mu_count = mu0 + alpha * PREINDUSTRIAL_GMST

    rp_fact  = compute_return_period(event_value, mu_fact,  sigma, xi)
    rp_count = compute_return_period(event_value, mu_count, sigma, xi)

    p_fact   = 1.0 / max(rp_fact,  1.0)
    p_count  = 1.0 / max(rp_count, 1.0)

    pr  = p_fact / max(p_count, 1e-12)
    far = 1.0 - 1.0 / max(pr, 1e-12)

    # Intensity shift: at the same return period as in factual world,
    # what would the temperature have been in the counterfactual?
    rp_event   = rp_fact
    p_event    = 1.0 - 1.0 / max(rp_event, 1.0)
    t_counterfactual = gev_quantile(p_event, mu_count, sigma, xi)
    delta_I = event_value - t_counterfactual

    # Bootstrap CIs
    alpha_ci = 1.0 - ci
    rps_fact_boot  = []
    rps_count_boot = []
    prs_boot       = []
    fars_boot      = []
    di_boot        = []

    for p in boot_params:
        b_mu0, b_alpha, b_sigma, b_xi = p
        b_mu_f = b_mu0 + b_alpha * gmst_2025
        b_mu_c = b_mu0 + b_alpha * PREINDUSTRIAL_GMST

        rp_f = compute_return_period(event_value, b_mu_f, b_sigma, b_xi)
        rp_c = compute_return_period(event_value, b_mu_c, b_sigma, b_xi)

        rps_fact_boot.append(min(rp_f, 10000))
        rps_count_boot.append(min(rp_c, 10000))

        pf = 1.0 / max(rp_f, 1.0)
        pc = 1.0 / max(rp_c, 1.0)
        pr_b = pf / max(pc, 1e-12)
        prs_boot.append(min(pr_b, 10000))
        fars_boot.append(1.0 - 1.0 / max(pr_b, 1e-12))

        t_c_b = gev_quantile(p_event, b_mu_c, b_sigma, b_xi)
        di_boot.append(event_value - t_c_b)

    def ci_bounds(arr):
        a = np.array(arr)
        a = a[np.isfinite(a)]
        lo = np.percentile(a, 100 * alpha_ci / 2)
        hi = np.percentile(a, 100 * (1 - alpha_ci / 2))
        return lo, hi

    results = {
        "event_value":  event_value,
        "gmst_factual": gmst_2025,
        "gmst_counter": PREINDUSTRIAL_GMST,
        "mu_factual":   mu_fact,
        "mu_counter":   mu_count,

        "rp_factual":         rp_fact,
        "rp_factual_ci":      ci_bounds(rps_fact_boot),
        "rp_counterfactual":  rp_count,
        "rp_counter_ci":      ci_bounds(rps_count_boot),

        "prob_ratio":         pr,
        "prob_ratio_ci":      ci_bounds(prs_boot),
        "far":                far,
        "far_ci":             ci_bounds(fars_boot),
        "intensity_shift":    delta_I,
        "intensity_shift_ci": ci_bounds(di_boot),
    }

    return results


# --- public-repo I/O: reproduce the attribution from a regional-index CSV ------
def _dt_ci_per_resample(boot, event_value, gmst_2025):
    """Intensity-shift CI evaluated at a PER-BOOTSTRAP event probability -- the
    convention used by cerra_pipeline.py and cpc_pipeline.py. (attribution_analysis
    above uses a FIXED event probability, the GSOD-pipeline convention.) The point
    estimate is identical; only the CI bounds differ."""
    dis = []
    for p in np.asarray(boot, float):
        b_mu0, b_alpha, b_sigma, b_xi = p
        b_mf = b_mu0 + b_alpha * gmst_2025
        b_mc = b_mu0 + b_alpha * PREINDUSTRIAL_GMST
        rp_f = compute_return_period(event_value, b_mf, b_sigma, b_xi)
        p_ev = 1.0 - 1.0 / max(rp_f, 1.0)
        dis.append(event_value - gev_quantile(p_ev, b_mc, b_sigma, b_xi))
    a = np.asarray(dis); a = a[np.isfinite(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def run_index(path, label=None, event_year=2025, nboot=N_BOOTSTRAP, dt_mode="fixed"):
    d = pd.read_csv(path).sort_values("year").reset_index(drop=True)
    vcol = "value" if "value" in d.columns else "tx3d"
    vals = d[vcol].to_numpy(float)
    gm   = d["gmst"].to_numpy(float)
    row  = d[d["year"] == event_year]
    if row.empty:
        raise SystemExit(f"{path}: no {event_year} row to anchor the event value")
    event_value = float(row.iloc[0][vcol]); gmst_2025 = float(row.iloc[0]["gmst"])
    ns   = fit_nonstationary_gev(vals, gm)
    boot = bootstrap_ns_gev(vals, gm, n_bootstrap=nboot, seed=RANDOM_SEED)
    attr = attribution_analysis(vals, ns, gmst_2025, boot, event_value)
    if dt_mode == "per-resample":
        dt_lo, dt_hi = _dt_ci_per_resample(boot, event_value, gmst_2025)
    else:
        dt_lo, dt_hi = attr["intensity_shift_ci"]
    a_lo, a_hi = np.percentile(np.asarray(boot)[:, 1], [2.5, 97.5])
    def rp(v):
        return ">9,999" if v >= 9999.5 else f"{v:,.0f}"
    name = label or path
    print(f"\n=== {name} (n={len(vals)} yrs, event {event_year}) ===")
    print(f"  2025 event value   : {event_value:.2f}")
    print(f"  GMST 2025 (factual): {gmst_2025:.3f} degC (rel. 1850-1900)")
    print(f"  GEV alpha          : {ns['alpha']:.2f} [{a_lo:.2f}, {a_hi:.2f}] degC per degC GMST")
    print(f"  delta-AIC          : {ns.get('delta_aic', float('nan')):.1f}")
    print(f"  RP factual (yr)    : {attr['rp_factual']:.0f} [{attr['rp_factual_ci'][0]:.0f}, {rp(attr['rp_factual_ci'][1])}]")
    print(f"  RP counterfactual  : {rp(attr['rp_counterfactual'])} [{attr['rp_counter_ci'][0]:.0f}, {rp(attr['rp_counter_ci'][1])}]")
    print(f"  Intensity shift dT : {attr['intensity_shift']:+.1f} [{dt_lo:+.1f}, {dt_hi:+.1f}] degC  (dT-CI convention: {dt_mode})")
    return ns, attr


# Each dataset's PUBLISHED intensity-shift-CI convention (GSOD pipeline = fixed
# event probability; CERRA/CPC pipelines = per-bootstrap event probability).
DEFAULT_INDICES = [
    ("GSOD (fixed network)", "data/regional_indices/gsod_fixed90.csv", "fixed"),
    ("CERRA",                "data/regional_indices/cerra.csv",        "per-resample"),
    ("CPC",                  "data/regional_indices/cpc.csv",          "per-resample"),
]

def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", help="regional-index CSV (year, value|tx3d, gmst)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--event-year", type=int, default=2025)
    ap.add_argument("--nboot", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--dt-ci-mode", choices=["fixed", "per-resample"], default=None,
                    help="intensity-shift CI convention. Default: each bundled "
                         "dataset uses its own published convention.")
    args = ap.parse_args()
    if args.index:
        run_index(args.index, args.label, args.event_year, args.nboot,
                  dt_mode=args.dt_ci_mode or "fixed")
    else:
        print("Reproducing Table 1 from the bundled regional indices "
              "(each dataset uses its published intensity-shift-CI convention)...")
        for label, path, mode in DEFAULT_INDICES:
            run_index(path, label, args.event_year, args.nboot,
                      dt_mode=args.dt_ci_mode or mode)


if __name__ == "__main__":
    main()
