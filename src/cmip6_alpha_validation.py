#!/usr/bin/env python3
"""
cmip6_alpha_validation.py
=========================
Downstream of the NEX-GDDP export. For each model CSV (model, scenario, year,
tx3d, gmst) this fits the SAME non-stationary GEV used for the observations
(location linear in GMST) and reports, per model:

    alpha  = GEV location sensitivity dTX3d/dGMST  (deg C per deg C GMST)
    sigma  = GEV scale
    xi     = GEV shape
    dAIC   = AIC(stationary) - AIC(non-stationary)   (>0 favours warming signal)

then compares the CMIP6 alpha range against the observed value(s) to answer:
"is the observed sensitivity (2.6-2.9) consistent with the CMIP6 ensemble?"

Notes
-----
* alpha is a SLOPE, so it is invariant to the covariate baseline/offset -> the
  models' absolute GMST (which is biased ~+2 C by the missing Antarctic band)
  does not affect alpha. GMST is mean-centred here only for numerical stability.
* Default fit uses the full 1950-2100 transient (widest GMST range -> best-
  constrained alpha, consistent with the paper's linear-in-GMST assumption).
  --hist-only restricts to <=2014 as a robustness check.
* This is a "consistency with" check: NEX-GDDP is bias-corrected toward obs, so
  the models are not fully independent of the observational record.

Usage:
    python cmip6_alpha_validation.py /path/to/csv_dir
    python cmip6_alpha_validation.py /path/to/csv_dir --hist-only
    python cmip6_alpha_validation.py /path/to/csv_dir --obs-alpha 2.60 2.94

Dependencies: numpy, scipy, pandas, matplotlib
"""

import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ----------------------------- GEV core (Coles convention) ------------------
def gev_nll(params, x, cov):
    if cov is None:
        mu, logsig, xi = params; mu_i = np.full_like(x, mu, float)
    else:
        mu0, alpha, logsig, xi = params; mu_i = mu0 + alpha * cov
    sig = np.exp(logsig)
    if sig <= 0:
        return 1e12
    if abs(xi) < 1e-8:
        z = (x - mu_i) / sig
        ll = -np.log(sig) - z - np.exp(-z)
    else:
        tt = 1.0 + xi * (x - mu_i) / sig
        if np.any(tt <= 0):
            return 1e12
        ll = -np.log(sig) - (1.0 / xi + 1.0) * np.log(tt) - tt ** (-1.0 / xi)
    v = -np.sum(ll)
    return v if np.isfinite(v) else 1e12


def fit_gev(x, cov, x0=None):
    x = np.asarray(x, float)
    logs0 = np.log(max(np.std(x) * 0.78, 1e-3))
    if cov is None:
        starts = [[np.mean(x), logs0, xi0] for xi0 in (-0.2, 0.0, 0.15)]; k = 3
    else:
        cov = np.asarray(cov, float)
        starts = [[np.mean(x), a, logs0, xi0] for a in (0.0, 2.0) for xi0 in (-0.2, 0.0, 0.15)]; k = 4
    # warm-start fast path (used by the bootstrap): try x0 alone, accept if good
    if x0 is not None:
        try:
            r = minimize(gev_nll, list(x0), args=(x, cov), method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
            if r.success and r.fun < 1e11:
                return r.x, r.fun, k
        except Exception:
            pass
    best = None
    for s in starts:
        try:
            r = minimize(gev_nll, s, args=(x, cov), method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 8000})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            continue
    if best is None:
        raise RuntimeError("GEV fit failed")
    return best.x, best.fun, k


def fit_model(df, hist_only=False, nboot=500, year_range=None):
    d = df.copy()
    if year_range:
        d = d[(d["year"] >= year_range[0]) & (d["year"] <= year_range[1])]
    elif hist_only:
        d = d[d["year"] <= 2014]
    d = d.dropna(subset=["tx3d", "gmst"]).sort_values("year")
    x = d["tx3d"].values.astype(float)
    g = d["gmst"].values.astype(float)
    gc = g - g.mean()                      # centre covariate (alpha unchanged)

    p_ns, nll_ns, k_ns = fit_gev(x, gc)
    _,   nll_st, k_st = fit_gev(x, None)
    mu0, alpha, logsig, xi = p_ns
    dAIC = (2 * k_st + 2 * nll_st) - (2 * k_ns + 2 * nll_ns)

    # bootstrap CI on alpha
    rng = np.random.default_rng(0); n = len(x); al = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        try:
            pb, _, _ = fit_gev(x[idx], gc[idx], x0=p_ns)
            al.append(pb[1])
        except Exception:
            pass
    lo, hi = (np.nanpercentile(al, 2.5), np.nanpercentile(al, 97.5)) if al else (np.nan, np.nan)

    return dict(n=n, gmst_min=g.min(), gmst_max=g.max(),
                alpha=alpha, alpha_lo=lo, alpha_hi=hi,
                sigma=np.exp(logsig), xi=xi, dAIC=dAIC)


# ----------------------------- driver ---------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir", help="folder containing cmip6_tx3d_*.csv")
    ap.add_argument("--hist-only", action="store_true", help="fit only years <=2014")
    ap.add_argument("--years", type=int, nargs=2, default=None, metavar=("START","END"),
                    help="fit models over this year range instead, e.g. --years 1980 2025 "
                         "to match the observational record (uses the historical+ssp splice)")
    ap.add_argument("--obs-alpha", type=float, nargs="+", default=[2.60, 2.94],
                    help="observed alpha value(s) to overlay (default GSOD 2.60, CPC 2.94)")
    ap.add_argument("--nboot", type=int, default=500)
    ap.add_argument("--out", default="cmip6_alpha")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.csv_dir, "cmip6_tx3d_*.csv")))
    if not files:
        raise SystemExit(f"No cmip6_tx3d_*.csv found in {args.csv_dir}")

    rows = []
    for f in files:
        df = pd.read_csv(f)
        df["year"] = df["year"].astype(float).astype(int)
        model = str(df["model"].iloc[0])
        try:
            r = fit_model(df, hist_only=args.hist_only, nboot=args.nboot,
                          year_range=tuple(args.years) if args.years else None)
            r["model"] = model
            rows.append(r)
            print(f"{model:18s} alpha={r['alpha']:.2f} [{r['alpha_lo']:.2f},{r['alpha_hi']:.2f}]  "
                  f"sigma={r['sigma']:.2f}  xi={r['xi']:+.2f}  dAIC={r['dAIC']:.1f}  "
                  f"(GMST {r['gmst_min']:.1f}->{r['gmst_max']:.1f})")
        except Exception as e:
            print(f"{model:18s} FIT FAILED: {e}")

    res = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
    tag = (f"_{args.years[0]}_{args.years[1]}" if args.years
           else ("_histonly" if args.hist_only else ""))
    out_csv = args.out + tag + "_fits.csv"
    res.to_csv(out_csv, index=False)

    a = res["alpha"].values
    print("\n" + "=" * 70)
    print(f"CMIP6 ensemble alpha (n={len(a)} models): "
          f"min={a.min():.2f}  median={np.median(a):.2f}  mean={a.mean():.2f}  max={a.max():.2f}")
    print(f"  5-95th percentile: [{np.percentile(a,5):.2f}, {np.percentile(a,95):.2f}]")
    for oa in args.obs_alpha:
        pct = 100.0 * (a < oa).mean()
        inside = a.min() <= oa <= a.max()
        print(f"  observed alpha {oa:.2f}: {'WITHIN' if inside else 'OUTSIDE'} model range "
              f"(exceeds {pct:.0f}% of models)")
    print("=" * 70)

    # ---- plot: alpha per model, observed band overlaid ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))
        y = np.arange(len(res))
        ax.errorbar(res["alpha"], y,
                    xerr=[res["alpha"] - res["alpha_lo"], res["alpha_hi"] - res["alpha"]],
                    fmt="o", color="#33548c", ecolor="#9bb0d0", capsize=3, label="CMIP6 model")
        ax.set_yticks(y); ax.set_yticklabels(res["model"], fontsize=8)
        lo, hi = min(args.obs_alpha), max(args.obs_alpha)
        ax.axvspan(lo, hi, color="#d9534f", alpha=0.15,
                   label=f"observed alpha {lo:.2f}-{hi:.2f}")
        for oa in args.obs_alpha:
            ax.axvline(oa, color="#d9534f", ls="--", lw=1)
        ax.set_xlabel("GEV location sensitivity  alpha  (\u00b0C per \u00b0C GMST)")
        ax.set_title("Turkey JJA TX3d sensitivity: CMIP6 vs observations"
                     + (f" ({args.years[0]}\u2013{args.years[1]})" if args.years
                        else (" (historical only)" if args.hist_only else "")))
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        out_png = args.out + tag + "_comparison.png"
        fig.savefig(out_png, dpi=150)
        print(f"Wrote {out_csv} and {out_png}")
    except Exception as e:
        print(f"Wrote {out_csv} (plot skipped: {e})")


if __name__ == "__main__":
    main()
