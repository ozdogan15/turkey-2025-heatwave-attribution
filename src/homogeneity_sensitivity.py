#!/usr/bin/env python3
"""
homogeneity_sensitivity.py
--------------------------
Reviewer point M3: quantify how much the ERA5-Land-assisted homogeneity
correction changes the regional attribution, by refitting the *same*
non-stationary GEV on the UN-corrected GSOD annual maxima and comparing
against the corrected GSOD series and the (uncorrected) CERRA and CPC
products.

It reproduces the paper's attribution pipeline:
  - GEV in the Coles (2001) convention, eq. (1)
  - location linear in GMST:  mu(t) = mu0 + alpha * GMST(t)   [eq. (2)]
  - MLE via Nelder-Mead (matches the paper's stated method)
  - factual GMST = +1.311 C, counterfactual GMST = 0 C
  - PR, return periods, intensity shift (eq. 3-4), delta-AIC
  - 2000-sample bootstrap CIs, with RP/PR capped at 1e4

INPUT
-----
One CSV per dataset, each with columns (header names are flexible/auto-detected):
    year , tx3d , gmst
- `tx3d` = the regional-mean annual JJA TX3d used in Section 4.2
- `gmst` = Berkeley Earth annual GMST anomaly vs 1850-1900 for that year
If `gmst` is omitted from a file, pass a shared GMST file via --gmst.

USAGE
-----
    python homogeneity_sensitivity.py \
        --label "GSOD (uncorrected)"  gsod_raw.csv \
        --label "GSOD (corrected)"    gsod_corrected.csv \
        --label "CERRA"               cerra.csv \
        --label "CPC"                 cpc.csv \
        [--gmst gmst.csv] [--nboot 2000] [--x2025 VALUE]

By default the 2025 event magnitude x2025 is read from the row with year==2025
in each file (so each dataset is evaluated at its own 2025 value, exactly as in
the paper). Override with --x2025 to use one common value for all.

Dependencies: numpy, scipy, pandas
"""

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

FACTUAL_GMST = 1.311     # 2025 anomaly vs 1850-1900
COUNTER_GMST = 0.0       # pre-industrial
CAP = 1.0e4              # cap on RP and PR, matching the paper


# ---------------------------------------------------------------- GEV core
def _t(x, mu, sig, xi):
    """1 + xi*(x-mu)/sig, the GEV support term."""
    return 1.0 + xi * (x - mu) / sig


def gev_nll(params, x, cov):
    """Negative log-likelihood. If cov is not None -> non-stationary location."""
    if cov is None:
        mu, logsig, xi = params
        mu_i = np.full_like(x, mu, dtype=float)
    else:
        mu0, alpha, logsig, xi = params
        mu_i = mu0 + alpha * cov
    sig = np.exp(logsig)
    if sig <= 0:
        return 1e12
    if abs(xi) < 1e-8:                      # Gumbel limit
        z = (x - mu_i) / sig
        ll = -np.log(sig) - z - np.exp(-z)
    else:
        tt = 1.0 + xi * (x - mu_i) / sig
        if np.any(tt <= 0):
            return 1e12
        ll = -np.log(sig) - (1.0 / xi + 1.0) * np.log(tt) - tt ** (-1.0 / xi)
    val = -np.sum(ll)
    return val if np.isfinite(val) else 1e12


def fit_gev(x, cov):
    """MLE fit. Returns (params, nll, k). Multi-start over xi and alpha."""
    x = np.asarray(x, float)
    logsig0 = np.log(max(np.std(x) * 0.78, 1e-3))
    best = None
    if cov is None:
        starts = [[np.mean(x), logsig0, xi0] for xi0 in (-0.2, 0.0, 0.15)]
        k = 3
    else:
        cov = np.asarray(cov, float)
        starts = [[np.mean(x) - a * np.mean(cov), logsig0, xi0]
                  for a in (0.0, 2.0) for xi0 in (-0.2, 0.0, 0.15)]
        starts = [[s[0], a, s[1], s[2]]
                  for s, a in zip(starts, [0, 0, 0, 2, 2, 2])]
        k = 4
    for s in starts:
        try:
            r = minimize(gev_nll, s, args=(x, cov), method="Nelder-Mead",
                         options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 8000})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            continue
    if best is None:
        raise RuntimeError("GEV fit failed")
    return best.x, best.fun, k


# ---------------------------------------------------------------- metrics
def gev_sf(x, mu, sig, xi):
    """Survival function 1 - F(x)."""
    if abs(xi) < 1e-8:
        return 1.0 - np.exp(-np.exp(-(x - mu) / sig))
    tt = max(1.0 + xi * (x - mu) / sig, 0.0)
    return 1.0 - np.exp(-tt ** (-1.0 / xi))


def gev_rl(T, mu, sig, xi):
    """Return level for return period T (F = 1 - 1/T)."""
    y = -np.log(1.0 - 1.0 / T)
    if abs(xi) < 1e-8:
        return mu - sig * np.log(y)
    return mu - (sig / xi) * (1.0 - y ** (-xi))


def attribution(params, x2025):
    """From a non-stationary fit, compute the attribution metrics."""
    mu0, alpha, logsig, xi = params
    sig = np.exp(logsig)
    mu_f = mu0 + alpha * FACTUAL_GMST
    mu_c = mu0 + alpha * COUNTER_GMST
    p_f = gev_sf(x2025, mu_f, sig, xi)
    p_c = gev_sf(x2025, mu_c, sig, xi)
    rp_f = min(1.0 / p_f, CAP) if p_f > 0 else CAP
    rp_c = min(1.0 / p_c, CAP) if p_c > 0 else CAP
    pr = min(p_f / p_c, CAP) if p_c > 0 else CAP
    dT = x2025 - gev_rl(rp_f, mu_c, sig, xi)
    return dict(alpha=alpha, rp_fact=rp_f, rp_count=rp_c, pr=pr, dT=dT)


def analyse(years, tx3d, gmst, x2025, nboot):
    tx3d = np.asarray(tx3d, float)
    gmst = np.asarray(gmst, float)
    # non-stationary and stationary fits for delta-AIC
    p_ns, nll_ns, k_ns = fit_gev(tx3d, gmst)
    _,    nll_st, k_st = fit_gev(tx3d, None)
    dAIC = (2 * k_st + 2 * nll_st) - (2 * k_ns + 2 * nll_ns)
    point = attribution(p_ns, x2025)
    point["dAIC"] = dAIC

    # bootstrap (resample year indices with replacement)
    n = len(tx3d)
    keys = ["alpha", "rp_fact", "rp_count", "pr", "dT"]
    boot = {k: [] for k in keys}
    rng = np.random.default_rng(42)
    ok = 0
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        try:
            pb, _, _ = fit_gev(tx3d[idx], gmst[idx])
            m = attribution(pb, x2025)
            for k in keys:
                boot[k].append(m[k])
            ok += 1
        except Exception:
            continue
    ci = {k: (np.nanpercentile(boot[k], 2.5), np.nanpercentile(boot[k], 97.5))
          for k in keys if boot[k]}
    point["ci"] = ci
    point["boot_ok"] = ok
    return point


# ---------------------------------------------------------------- io helpers
def _pick(cols, *cands):
    low = {c.lower().strip(): c for c in cols}
    for cand in cands:
        if cand in low:
            return low[cand]
    return None


def load(path, gmst_df):
    df = pd.read_csv(path)
    yc = _pick(df.columns, "year", "yr", "yyyy")
    tc = _pick(df.columns, "tx3d", "tx3day", "value", "tmax3d", "regional_tx3d")
    gc = _pick(df.columns, "gmst", "gmst_anom", "berkeley", "covariate")
    if yc is None or tc is None:
        raise ValueError(f"{path}: need 'year' and 'tx3d' columns; found {list(df.columns)}")
    out = df[[yc, tc]].rename(columns={yc: "year", tc: "tx3d"}).dropna()
    out["year"] = out["year"].astype(int)
    if gc is not None:
        out["gmst"] = df[gc].values[:len(out)]
    elif gmst_df is not None:
        out = out.merge(gmst_df, on="year", how="left")
    else:
        raise ValueError(f"{path}: no GMST column and no --gmst file supplied")
    return out.dropna().sort_values("year").reset_index(drop=True)


def fmt(v, ci, kind):
    lo, hi = ci
    if kind == "int":
        return f"{v:,.0f} [{lo:,.0f}\u2013{hi:,.0f}]"
    if kind == "pr":
        return f"{v:,.0f}\u00d7 [{lo:,.0f}\u2013{hi:,.0f}]"
    if kind == "signed":
        return f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(
        description="Homogeneity-correction sensitivity (M3)",
        epilog="Each dataset is given as  LABEL=path.csv  (quote labels with spaces). "
               "Example:  python homogeneity_sensitivity.py "
               "'GSOD (uncorrected)=gsod_raw.csv' 'GSOD (corrected)=gsod_corrected.csv' "
               "CERRA=cerra.csv CPC=cpc.csv")
    ap.add_argument("datasets", nargs="+", help="LABEL=path.csv tokens (or bare path.csv)")
    ap.add_argument("--gmst", help="optional shared GMST csv (year,gmst)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--x2025", type=float, default=None,
                    help="common 2025 event value; default reads year==2025 per file")
    args = ap.parse_args()

    labels, paths = [], []
    for i, tok in enumerate(args.datasets):
        if "=" in tok:
            lab, path = tok.split("=", 1)
        else:
            lab, path = f"dataset{i+1}", tok
        labels.append(lab.strip()); paths.append(path.strip())
    args.csvs = paths

    gmst_df = None
    if args.gmst:
        g = pd.read_csv(args.gmst)
        yc = _pick(g.columns, "year", "yr"); gc = _pick(g.columns, "gmst", "anom", "value")
        gmst_df = g[[yc, gc]].rename(columns={yc: "year", gc: "gmst"})
        gmst_df["year"] = gmst_df["year"].astype(int)

    rows = []
    for lab, path in zip(labels, args.csvs):
        d = load(path, gmst_df)
        if args.x2025 is not None:
            x25 = args.x2025
        else:
            sel = d.loc[d["year"] == 2025, "tx3d"]
            x25 = float(sel.iloc[0]) if len(sel) else float(d["tx3d"].max())
        r = analyse(d["year"].values, d["tx3d"].values, d["gmst"].values, x25, args.nboot)
        r["label"] = lab; r["x2025"] = x25; r["n"] = len(d)
        rows.append(r)
        print(f"[{lab}] n={len(d)}  x2025={x25:.2f}  bootstrap_ok={r['boot_ok']}/{args.nboot}")

    # ---- print a Table-3-ready block ----
    print("\n" + "=" * 78)
    print("Table 3 values (paste into the manuscript):")
    print("=" * 78)
    hdr = f"{'Metric':<26}" + "".join(f"{r['label']:>26}" for r in rows)
    print(hdr)
    def line(name, key, kind):
        s = f"{name:<26}"
        for r in rows:
            s += f"{fmt(r[key], r['ci'].get(key, (float('nan'),)*2), kind):>26}"
        return s
    print(f"{'GEV alpha (C/C GMST)':<26}" +
          "".join(f"{fmt(r['alpha'], r['ci']['alpha'], 'plain'):>26}" for r in rows))
    print(f"{'delta-AIC':<26}" + "".join(f"{r['dAIC']:>26.1f}" for r in rows))
    print(line("RP factual (yr)", "rp_fact", "int"))
    print(line("RP counterfactual (yr)", "rp_count", "int"))
    print(line("Probability ratio", "pr", "pr"))
    print(line("Intensity shift (C)", "dT", "signed"))
    print("=" * 78)
    print("Note: brackets are 95% bootstrap CIs; RP/PR capped at 10,000.")


if __name__ == "__main__":
    main()
