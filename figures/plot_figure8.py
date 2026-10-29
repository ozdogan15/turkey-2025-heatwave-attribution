#!/usr/bin/env python3
"""
plot_figure11_alpha_comparison.py
=================================
Figure 11: Turkey JJA TX3d warming sensitivity (GEV location parameter alpha)
in the CMIP6/NEX-GDDP ensemble versus observations.

Two panels, built from two `*_fits.csv` files written by
cmip6_alpha_validation.py:

    LEFT  (primary)   : the observation-matched window, e.g. 1980-2025
    RIGHT (secondary) : the full transient, e.g. 1950-2100

Models appear in the SAME vertical order in both panels (sorted by the primary
window's alpha), so a reader can track individual models across windows.
Observed regional alphas are overlaid as vertical reference lines.

USAGE
-----
    python plot_figure11_alpha_comparison.py \
        --primary   cmip6_alpha_1980_2025_fits.csv \
        --secondary cmip6_alpha_fits.csv \
        --primary-label   "Observation-matched (1980-2025)" \
        --secondary-label "Full transient (1950-2100)" \
        --obs "CERRA=1.89" "GSOD=2.58" "CPC=2.89" \
        --out figure11_alpha_comparison.png

Dependencies: numpy, pandas, matplotlib
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C_MODEL = "#2b4c7e"
C_ERR   = "#9bb0d0"
C_MED   = "#2b4c7e"
OBS_COLORS = ["#6c757d", "#d9534f", "#8b0000", "#4a1010"]


def load(path):
    d = pd.read_csv(path)
    need = {"model", "alpha"}
    if need - set(d.columns):
        raise SystemExit(f"{path}: needs columns {need}; found {list(d.columns)}")
    for c in ("alpha_lo", "alpha_hi"):
        if c not in d.columns:
            d[c] = np.nan
    return d.set_index("model")


def panel(ax, d, order, obs, title, show_names):
    y = np.arange(len(order))
    a = d.loc[order, "alpha"].values
    lo = d.loc[order, "alpha_lo"].values
    hi = d.loc[order, "alpha_hi"].values
    xerr = np.vstack([np.clip(a - lo, 0, None), np.clip(hi - a, 0, None)])
    if np.isnan(xerr).all():
        xerr = None

    for (name, val), col in zip(obs, OBS_COLORS):
        ax.axvline(val, color=col, ls="--", lw=1.3, zorder=1)
    med = np.nanmedian(a)
    ax.axvline(med, color=C_MED, ls=":", lw=1.6, zorder=2)

    ax.errorbar(a, y, xerr=xerr, fmt="o", ms=5, color=C_MODEL, ecolor=C_ERR,
                elinewidth=1.4, capsize=2.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(order if show_names else [], fontsize=8)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlabel("GEV location sensitivity  \u03b1  (\u00b0C per \u00b0C GMST)", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    n_above = sum(1 for _, v in obs if v > np.nanmax(a))
    ax.text(0.985, 0.02,
            f"ensemble median {med:.2f}\nrange {np.nanmin(a):.2f}\u2013{np.nanmax(a):.2f}",
            transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#999"))
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--secondary", default=None)
    ap.add_argument("--primary-label", default="Observation-matched (1980\u20132025)")
    ap.add_argument("--secondary-label", default="Full transient (1950\u20132100)")
    ap.add_argument("--obs", nargs="+", default=["CERRA=1.89", "GSOD=2.58", "CPC=2.89"],
                    help="observed regional alphas as NAME=VALUE")
    ap.add_argument("--out", default="figure11_alpha_comparison.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    obs = []
    for tok in args.obs:
        n, v = tok.split("=")
        obs.append((n.strip(), float(v)))

    P = load(args.primary)
    order = list(P.sort_values("alpha").index)

    if args.secondary:
        S = load(args.secondary)
        missing = [m for m in order if m not in S.index]
        if missing:
            print(f"  note: {len(missing)} models absent from secondary file: {missing[:4]}")
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.8), sharey=True)
        m1 = panel(axes[0], P, order, obs, "(a)  " + args.primary_label, True)
        order2 = [m for m in order if m in S.index]
        m2 = panel(axes[1], S, order2, obs, "(b)  " + args.secondary_label, False)
        axs = axes
    else:
        fig, ax = plt.subplots(figsize=(6.5, 5.8))
        m1 = panel(ax, P, order, obs, args.primary_label, True)
        m2 = None
        axs = [ax]

    lim_lo = min(0.0, min(v for _, v in obs) - 0.5)
    lim_hi = max(max(v for _, v in obs), 3.0) + 0.6
    for ax in axs:
        ax.set_xlim(lim_lo, lim_hi)

    handles = [Line2D([0], [0], marker="o", color=C_MODEL, ls="", label="CMIP6 model (95% CI)"),
               Line2D([0], [0], color=C_MED, ls=":", lw=1.6, label="CMIP6 ensemble median")]
    for (name, val), col in zip(obs, OBS_COLORS):
        handles.append(Line2D([0], [0], color=col, ls="--", lw=1.3,
                              label=f"{name} \u03b1 = {val:.2f}"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Turkey JJA TX3d sensitivity to global warming: "
                 "CMIP6 (NEX-GDDP) versus observations",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")

    print(f"Saved {args.out}")
    print(f"  primary   {args.primary_label}: median {m1:.2f}")
    if m2 is not None:
        print(f"  secondary {args.secondary_label}: median {m2:.2f}")
    for name, val in obs:
        pct = 100.0 * (P["alpha"] < val).mean()
        print(f"  observed {name} ({val:.2f}) exceeds {pct:.0f}% of models "
              f"in the primary window")


if __name__ == "__main__":
    main()
