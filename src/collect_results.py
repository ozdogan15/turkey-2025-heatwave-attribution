"""
Collect stage-2 results (v1 and oct2026 rebased runs) into one table for Tables 1–2.

Reads (read-only):
  outputs_<ds>_v1_ORIGINAL/                 v1 results (1951–1980-based GMST)
  rebased/outputs_<ds>_rebased_<variant>/   oct2026 runs
Writes:
  rebased/summary_oct2026.csv

Also checks the rebase invariance for variant `annual`: adding a constant Δ to
GMST is absorbed by μ₀, so α, σ, ξ, ΔAIC and RP factual must match v1.

Usage: python collect_results_oct2026.py [--xibound]
  --xibound  read the xi >= -1 bounded runs (*_xibound folders) and write
             rebased/summary_oct2026_xibound.csv instead
"""

import argparse
from pathlib import Path

import pandas as pd

import gmst_covariate as gc26

DATASETS = {   # dataset -> (file prefix, v1 folder)
    "GSOD":             ("",       "outputs_GSOD_v1_ORIGINAL"),
    "GSOD_uncorrected": ("",       "outputs_GSOD_uncorrected_v1_ORIGINAL"),
    "cerra":            ("cerra_", "outputs_cerra_v1_ORIGINAL"),
    "cpc":              ("cpc_",   "outputs_cpc_v1_ORIGINAL"),
    # PRIMARY GSOD from oct2026: fixed network, 41 stations (no v1 counterpart)
    "GSOD_fixed90":             ("", None),
    "GSOD_uncorrected_fixed90": ("", None),
    # area-mean-first sensitivity indices (no v1 counterpart)
    "GSOD_areamean":    ("",       None),
    "cerra_areamean":   ("cerra_", None),
}
VARIANTS = ["annual", "2025final", "smooth4", "smooth5", "v1check"]
RP_CAP   = 9999     # values at/above this are reported as ">9,999" (as in the manuscript)
TOL      = {"alpha": 0.01, "sigma": 0.005, "xi": 0.005, "delta_aic": 0.05, "rp_factual": 0.05}


def read_run(folder, prefix):
    folder = Path(folder)
    attr = folder / f"{prefix}attribution_results.csv"
    pars = folder / f"{prefix}ns_gev_params.csv"
    if not (attr.exists() and pars.exists()):
        return None
    a = pd.read_csv(attr, index_col=0)["value"]
    p = pd.read_csv(pars, index_col=0)["value"]
    g = lambda s, k: float(s[k]) if k in s.index else float("nan")
    return {
        "gmst_2025": g(a, "gmst_factual"),
        "event_value": g(a, "event_value"),
        "mu0": g(p, "mu0"), "alpha": g(p, "alpha"), "sigma": g(p, "sigma"),
        "xi": g(p, "xi"), "delta_aic": g(p, "delta_aic"),
        "rp_factual": g(a, "rp_factual"),
        "rp_factual_lo": g(a, "rp_factual_ci_lo"), "rp_factual_hi": g(a, "rp_factual_ci_hi"),
        "rp_counter": g(a, "rp_counterfactual"),
        "rp_counter_lo": g(a, "rp_counter_ci_lo"), "rp_counter_hi": g(a, "rp_counter_ci_hi"),
        "pr": g(a, "prob_ratio"), "pr_lo": g(a, "prob_ratio_ci_lo"), "pr_hi": g(a, "prob_ratio_ci_hi"),
        "dT": g(a, "intensity_shift"),
        "dT_lo": g(a, "intensity_shift_ci_lo"), "dT_hi": g(a, "intensity_shift_ci_hi"),
    }


def fmt_big(x):
    return ">9,999" if x >= RP_CAP else f"{x:,.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xibound", action="store_true")
    args = ap.parse_args()
    tag = gc26.FIT_TAG if args.xibound else ""
    rows = []
    for ds, (prefix, v1_dir) in DATASETS.items():
        runs = [("v1 (1951–1980 base)", v1_dir)] if v1_dir else []
        for run, folder in runs + [
                (v, f"rebased/outputs_{ds}_rebased_{v}{tag}") for v in VARIANTS]:
            r = read_run(folder, prefix)
            if r is None:
                continue
            rows.append({"run": run, "dataset": ds, "folder": folder, **r})
    df = pd.DataFrame(rows)
    out = Path(f"rebased/summary_oct2026{tag}.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows)\n")

    for _, r in df.iterrows():
        print(f"{r.dataset:16s} {r.run:20s} GMST25={r.gmst_2025:.3f}  α={r.alpha:.2f}  σ={r.sigma:.2f}  "
              f"ξ={r.xi:+.2f}  ΔAIC={r.delta_aic:.1f}  "
              f"RPf={r.rp_factual:.0f} [{r.rp_factual_lo:.0f}–{r.rp_factual_hi:.0f}]  "
              f"RPc={fmt_big(r.rp_counter)} [{fmt_big(r.rp_counter_lo)}–{fmt_big(r.rp_counter_hi)}]  "
              f"PR={fmt_big(r.pr)} [{fmt_big(r.pr_lo)}–{fmt_big(r.pr_hi)}]  "
              f"ΔT=+{r.dT:.1f} [+{r.dT_lo:.1f}, +{r.dT_hi:.1f}]")

    print("\nRebase invariance check (variant annual vs v1):")
    for ds in DATASETS:
        v1 = df[(df.dataset == ds) & (df.run.str.startswith("v1"))]
        an = df[(df.dataset == ds) & (df.run == "annual")]
        if v1.empty or an.empty:
            print(f"  {ds:16s} (not available)")
            continue
        diffs = {k: abs(an.iloc[0][k] - v1.iloc[0][k]) for k in TOL}
        bad = [f"{k} Δ={d:.4g}" for k, d in diffs.items() if d > TOL[k]]
        print(f"  {ds:16s} {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}")


if __name__ == "__main__":
    main()
