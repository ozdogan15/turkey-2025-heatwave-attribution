#!/usr/bin/env python3
"""
plot_figure3.py
===============
Regenerate Figure 3 of the Turkey 2025 heatwave paper as a harmonized
three-panel figure (GSOD / CERRA / CPC).

Design fixes relative to the original:
  1. The regional-mean line and its trend line use the SAME colour in all three
     panels (the original drew CPC in red and the others in blue).
  2. The regional-mean line is thicker.
  3. All panels share identical x and y axis limits and ticks.
  4. Each panel keeps its own subtitle and a legend giving the 2025 value and
     the fitted trend (optionally with the p-value).

Trends are ordinary least squares on the regional annual series, reported in
deg C per decade, computed the same way as trend_pvalues.py so the numbers in
the legend match the numbers in the text.

INPUTS
------
Regional series (required), one CSV per dataset with columns: year, tx3d
    --gsod  outputs_GSOD/gsod_corrected.csv
    --cerra outputs_cerra/cerra_tx3d.csv
    --cpc   outputs_cpc/cpc_tx3d.csv

Station-level files (optional) reproduce the faint grey "spaghetti" of
individual station series behind the regional mean. Each needs: stn, year, TX3d
    --gsod-stations  outputs/event_metrics.csv
    --cerra-stations cerra_event_metrics.csv
    --cpc-stations   cpc_event_metrics.csv

USAGE
-----
    python plot_figure3.py \
        --gsod  outputs_GSOD/gsod_corrected.csv \
        --cerra outputs_cerra/cerra_tx3d.csv \
        --cpc   outputs_cpc/cpc_tx3d.csv \
        --gsod-stations outputs/event_metrics.csv \
        --out figure3_tx3d_panels.png

Dependencies: numpy, pandas, scipy, matplotlib
"""

import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ------------------------------- STYLE --------------------------------------
C_MEAN    = "#1f4e9c"    # regional mean  (same in every panel)
C_TREND   = "#c1272d"    # trend line     (same in every panel)
C_2025    = "#c1272d"    # 2025 marker
C_SPAG    = "#9a9a9a"    # individual station series
LW_MEAN   = 2.6          # thicker regional mean
LW_TREND  = 1.8
LW_SPAG   = 0.5
A_SPAG    = 0.22
FS_TITLE  = 10
FS_LABEL  = 9
FS_TICK   = 8
FS_LEGEND = 8


def load_regional(path):
    df = pd.read_csv(path)
    low = {c.lower().strip(): c for c in df.columns}
    yc = low.get("year") or low.get("yr")
    vc = low.get("tx3d") or low.get("value")
    if yc is None or vc is None:
        raise ValueError(f"{path}: need year and tx3d columns; found {list(df.columns)}")
    out = df[[yc, vc]].rename(columns={yc: "year", vc: "tx3d"}).dropna()
    out["year"] = out["year"].astype(float).astype(int)
    return out.sort_values("year").reset_index(drop=True)


def load_stations(path, metric="TX3d"):
    if not path:
        return None
    df = pd.read_csv(path)
    low = {c.lower().strip(): c for c in df.columns}
    sc = low.get("stn") or low.get("station") or low.get("id")
    yc = low.get("year") or low.get("yr")
    vc = low.get(metric.lower()) or low.get("tx3d")
    if not (sc and yc and vc):
        print(f"  warning: {path} missing stn/year/{metric}; skipping spaghetti")
        return None
    out = df[[sc, yc, vc]].rename(columns={sc: "stn", yc: "year", vc: "tx3d"}).dropna()
    out["year"] = out["year"].astype(float).astype(int)
    return out


def ols_trend(years, values):
    x = np.asarray(years, float)
    y = np.asarray(values, float)
    r = stats.linregress(x, y)
    return r.slope * 10.0, r.pvalue


def pstr(p):
    if p < 1e-4:  return "p < 0.0001"
    if p < 1e-3:  return "p < 0.001"
    if p < 1e-2:  return "p < 0.01"
    if p < 0.05:  return "p < 0.05"
    return f"p = {p:.2f}"


def main():
    ap = argparse.ArgumentParser(description="Harmonized three-panel Figure 3")
    ap.add_argument("--gsod",  required=True)
    ap.add_argument("--cerra", required=True)
    ap.add_argument("--cpc",   required=True)
    ap.add_argument("--gsod-stations",  default=None)
    ap.add_argument("--cerra-stations", default=None)
    ap.add_argument("--cpc-stations",   default=None)
    ap.add_argument("--out", default="figure3_tx3d_panels.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--show-p", action="store_true",
                    help="include the p-value in each legend")
    ap.add_argument("--no-spaghetti", action="store_true",
                    help="ignore station files even if supplied")
    ap.add_argument("--ylim", type=float, nargs=2, default=None,
                    help="override shared y-limits, e.g. --ylim 24 48")
    args = ap.parse_args()

    panels = [
        ("GSOD",  "GSOD Regional TX3d Index — Turkey JJA",
         load_regional(args.gsod),
         None if args.no_spaghetti else load_stations(args.gsod_stations)),
        ("CERRA", "CERRA Regional TX3d Index — Turkey JJA",
         load_regional(args.cerra),
         None if args.no_spaghetti else load_stations(args.cerra_stations)),
        ("CPC",   "CPC Regional TX3d Index — Turkey JJA",
         load_regional(args.cpc),
         None if args.no_spaghetti else load_stations(args.cpc_stations)),
    ]

    # ---- shared axis limits across all three panels -------------------------
    xs, ys = [], []
    for _, _, reg, stn in panels:
        xs += [reg["year"].min(), reg["year"].max()]
        ys += [reg["tx3d"].min(), reg["tx3d"].max()]
        if stn is not None and len(stn):
            xs += [stn["year"].min(), stn["year"].max()]
            ys += [np.nanpercentile(stn["tx3d"], 0.5), np.nanpercentile(stn["tx3d"], 99.5)]
    x0, x1 = int(min(xs)), int(max(xs))
    xpad = 1
    if args.ylim:
        y0, y1 = args.ylim
    else:
        y0, y1 = float(min(ys)), float(max(ys))
        pad = 0.06 * (y1 - y0)
        y0, y1 = y0 - pad, y1 + pad

    # ---- draw ---------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True, sharey=True)

    for ax, (key, subtitle, reg, stn) in zip(axes, panels):
        # individual station series (background)
        if stn is not None and len(stn):
            for _, g in stn.groupby("stn"):
                g = g.sort_values("year")
                ax.plot(g["year"], g["tx3d"], color=C_SPAG, lw=LW_SPAG,
                        alpha=A_SPAG, zorder=1)

        yrs, vals = reg["year"].values, reg["tx3d"].values
        slope, pval = ols_trend(yrs, vals)

        ax.plot(yrs, vals, color=C_MEAN, lw=LW_MEAN, zorder=4,
                solid_capstyle="round")

        fit = np.polyfit(yrs, vals, 1)
        ax.plot(yrs, np.polyval(fit, yrs), color=C_TREND, lw=LW_TREND,
                ls="--", dashes=(5, 3), zorder=5)

        v2025 = reg.loc[reg["year"] == 2025, "tx3d"]
        if len(v2025):
            ax.plot([2025], [float(v2025.iloc[0])], "o", ms=7, color=C_2025,
                    mec="white", mew=0.9, zorder=6)

        tlabel = f"Trend: {slope:+.2f} °C/decade"
        if args.show_p:
            tlabel += f" ({pstr(pval)})"
        # GSOD 2025 label at 1 decimal (38.6) to match Table 1 / §4.1; CERRA/CPC
        # keep 2 decimals exactly as in the submitted figure (37.79 / 38.87).
        v2025_dec = 1 if key == "GSOD" else 2
        handles = [
            Line2D([0], [0], color=C_MEAN, lw=LW_MEAN, label="Regional mean"),
            Line2D([0], [0], marker="o", color=C_2025, ls="", ms=6,
                   label=(f"2025: {float(v2025.iloc[0]):.{v2025_dec}f} °C" if len(v2025) else "2025: n/a")),
            Line2D([0], [0], color=C_TREND, lw=LW_TREND, ls="--", label=tlabel),
        ]
        if stn is not None and len(stn):
            handles.insert(0, Line2D([0], [0], color=C_SPAG, lw=1.0,
                                     alpha=0.6, label="Individual stations"))
        ax.legend(handles=handles, loc="lower right", fontsize=FS_LEGEND,
                  framealpha=0.9, borderpad=0.5, handlelength=2.2)

        ax.set_title(subtitle, fontsize=FS_TITLE, fontweight="bold", pad=6)
        ax.set_ylabel("TX3d (°C)", fontsize=FS_LABEL)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_xlim(x0 - xpad, x1 + xpad)
        ax.set_ylim(y0, y1)

    axes[-1].set_xlabel("Year", fontsize=FS_LABEL)
    axes[-1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))

    fig.tight_layout(h_pad=1.4)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.out}")
    print(f"  shared x: {x0}-{x1}   shared y: {y0:.1f}-{y1:.1f} °C")
    for key, _, reg, _ in panels:
        s, p = ols_trend(reg["year"].values, reg["tx3d"].values)
        v = reg.loc[reg["year"] == 2025, "tx3d"]
        v = float(v.iloc[0]) if len(v) else float("nan")
        print(f"  {key:6s} n={len(reg):3d}  {reg['year'].min()}-{reg['year'].max()}  "
              f"trend={s:+.3f} C/dec  {pstr(p):12s}  2025={v:.2f} C")


if __name__ == "__main__":
    main()
