#!/usr/bin/env python3
"""
plot_figure4_pulses.py
======================
Two-panel Figure 4 for the Turkey 2025 heatwave paper.

  (a) Spatial structure of the two heat pulses: each station coloured by which
      pulse contained its seasonal peak (Pulse 1, Pulse 2, or outside).
  (b) NEW: for the Pulse-1 and Pulse-2 stations only, the difference between
      the peak reached in the station's dominant pulse and the peak reached in
      the other pulse:

          dT = max(metric within dominant pulse) - max(metric within other pulse)

      This is >= 0 by construction (the dominant pulse is the one containing the
      seasonal peak). Small dT means BOTH pulses were similarly severe at that
      station -- i.e. a genuine compound event; large dT means one pulse
      dominated. Marker shape shows which pulse dominated.

Metric
------
--metric tx3d  (default) : 3-day centred running mean of daily Tmax, matching
                           the paper's primary TX3d index
--metric tmax            : raw daily Tmax

INPUTS (same files as the original pulse script)
------------------------------------------------
--daily     TU_gsod_2025.csv    (stn, year, month, day, tmax)
--stations  TUstations.xlsx     (id/stn, latitude, longitude)

USAGE
-----
    python plot_figure4_pulses.py \
        --daily TU_gsod_2025.csv --stations TUstations.xlsx \
        --out figure4_pulses_2panel.png

Dependencies: numpy, pandas, matplotlib, openpyxl; cartopy optional.
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

EXTENT = [25.0, 45.5, 35.0, 42.5]
C_P1, C_P2, C_OUT = "#c1272d", "#1f4e9c", "#b0b0b0"
MS = 46


# ------------------------------- data ---------------------------------------
def load_daily(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.lower()
    ren = {}
    for c in df.columns:
        if c in ("stn", "station", "station_id", "id", "stid"): ren[c] = "stn"
        elif c in ("tmax", "tx", "maxtemp", "max_temp", "tmax_c"): ren[c] = "tmax"
        elif c in ("month", "mo"): ren[c] = "month"
        elif c in ("day", "dy"): ren[c] = "day"
        elif c in ("year", "yr"): ren[c] = "year"
    df = df.rename(columns=ren)
    need = {"stn", "year", "month", "day", "tmax"}
    if need - set(df.columns):
        raise ValueError(f"{path}: missing {need - set(df.columns)}; found {list(df.columns)}")
    df["stn"] = df["stn"].astype(str).str.strip()
    for c in ("year", "month", "day"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["tmax"] = pd.to_numeric(df["tmax"], errors="coerce")
    df = df[(df["tmax"] > -10) & (df["tmax"] < 60)]
    df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
    return df.dropna(subset=["date", "tmax"]).sort_values(["stn", "date"])


def load_coords(path):
    co = pd.read_excel(path)
    co.columns = co.columns.str.strip().str.lower()
    ren = {}
    for c in co.columns:
        if c in ("id", "stn", "station", "station_id", "stid", "no"): ren[c] = "stn"
        elif c in ("lat", "latitude"): ren[c] = "lat"
        elif c in ("lon", "longitude", "lng", "long"): ren[c] = "lon"
    co = co.rename(columns=ren)
    co["stn"] = co["stn"].astype(str).str.strip()
    co["lat"] = pd.to_numeric(co["lat"], errors="coerce")
    co["lon"] = pd.to_numeric(co["lon"], errors="coerce")
    return co[["stn", "lat", "lon"]].dropna()


def station_series(g, metric):
    """Daily series indexed by date; tx3d = 3-day centred running mean."""
    s = g.set_index("date")["tmax"].resample("D").mean()
    if metric == "tx3d":
        s = s.rolling(3, center=True, min_periods=2).mean()
    return s.dropna()


def analyse(daily, metric, p1, p2, season=(6, 8)):
    """Per station: seasonal peak date, pulse class, peak in each pulse window."""
    d = daily[daily["month"].between(*season)]
    rows = []
    for stn, g in d.groupby("stn"):
        s = station_series(g, metric)
        if s.empty:
            continue
        pk_date = s.idxmax()
        m1 = s.loc[(s.index >= p1[0]) & (s.index <= p1[1])]
        m2 = s.loc[(s.index >= p2[0]) & (s.index <= p2[1])]
        if m1.empty or m2.empty:
            cls = "outside"
            peak1 = m1.max() if not m1.empty else np.nan
            peak2 = m2.max() if not m2.empty else np.nan
        else:
            peak1, peak2 = m1.max(), m2.max()
            if p1[0] <= pk_date <= p1[1]:
                cls = "P1"
            elif p2[0] <= pk_date <= p2[1]:
                cls = "P2"
            else:
                cls = "outside"
        rows.append(dict(stn=stn, peak_date=pk_date, cls=cls,
                         peak1=peak1, peak2=peak2, seasonal_peak=s.max()))
    r = pd.DataFrame(rows)
    # dominant-minus-other difference (>= 0 for classified stations)
    r["dT"] = np.where(r["cls"] == "P1", r["peak1"] - r["peak2"],
              np.where(r["cls"] == "P2", r["peak2"] - r["peak1"], np.nan))
    return r


# ------------------------------- plotting -----------------------------------
def make_ax(fig, spec):
    """spec may be an int subplot code or a GridSpec SubplotSpec."""
    if HAS_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f5f3ee", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#d6eaf8", zorder=0)
        ax.add_feature(cfeature.LAKES, facecolor="#d6eaf8", zorder=0)
        ax.add_feature(cfeature.COASTLINE, lw=0.6, edgecolor="#555555", zorder=2)
        ax.add_feature(cfeature.BORDERS, lw=0.5, edgecolor="#888888", ls="--", zorder=2)
        gl = ax.gridlines(draw_labels=True, lw=0.4, color="grey", alpha=0.5, ls="--")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": "#444"}
        return ax, dict(transform=ccrs.PlateCarree())
    ax = fig.add_subplot(spec)
    ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_xlabel("Longitude", fontsize=8); ax.set_ylabel("Latitude", fontsize=8)
    ax.grid(alpha=0.3); ax.tick_params(labelsize=7)
    return ax, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--metric", choices=["tx3d", "tmax"], default="tx3d")
    ap.add_argument("--pulse1", nargs=2, default=["2025-07-21", "2025-07-26"])
    ap.add_argument("--pulse2", nargs=2, default=["2025-07-28", "2025-08-13"])
    ap.add_argument("--out", default="figure4_pulses_2panel.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--signed", action="store_true",
                    help="panel (b): signed Pulse1-minus-Pulse2 on a diverging scale "
                         "instead of the dominant-minus-other magnitude")
    ap.add_argument("--vmax", type=float, default=None, help="cap for panel (b) colour scale")
    args = ap.parse_args()

    p1 = (pd.Timestamp(args.pulse1[0]), pd.Timestamp(args.pulse1[1]))
    p2 = (pd.Timestamp(args.pulse2[0]), pd.Timestamp(args.pulse2[1]))

    daily = load_daily(args.daily)
    res = analyse(daily, args.metric, p1, p2)
    res = res.merge(load_coords(args.stations), on="stn", how="left").dropna(subset=["lat", "lon"])

    n1 = (res["cls"] == "P1").sum(); n2 = (res["cls"] == "P2").sum()
    nout = (res["cls"] == "outside").sum()
    sub = res[res["cls"].isin(["P1", "P2"])].dropna(subset=["dT"])

    lab = "TX3d" if args.metric == "tx3d" else "daily Tmax"
    print(f"stations: total {len(res)}  Pulse 1 {n1}  Pulse 2 {n2}  outside {nout}")
    print(f"panel (b) n = {len(sub)}   dT ({lab}): median {sub['dT'].median():.2f} °C, "
          f"IQR {sub['dT'].quantile(.25):.2f}-{sub['dT'].quantile(.75):.2f}, "
          f"max {sub['dT'].max():.2f}")
    print(f"  dT < 1 °C at {(sub['dT'] < 1).mean()*100:.0f}% of stations; "
          f"< 2 °C at {(sub['dT'] < 2).mean()*100:.0f}%")

    # Layout: 2 rows x 2 cols. Column 0 holds both maps (identical width, so the
    # panels render at the same size); column 1 is a narrow strip reserved for
    # the colourbar. The row-0 cell of column 1 is left empty, which keeps
    # panel (a) exactly as wide as panel (b) even though only (b) has a bar.
    fig = plt.figure(figsize=(9.0, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.035],
                          wspace=0.02, hspace=0.16,
                          left=0.06, right=0.93, top=0.95, bottom=0.06)

    # ---------------- panel (a): pulse classification ----------------
    ax1, kw = make_ax(fig, gs[0, 0])
    for cls, col, name, n in [("outside", C_OUT, "Outside pulses", nout),
                              ("P1", C_P1, f"Pulse 1 ({args.pulse1[0][5:]}–{args.pulse1[1][5:]})", n1),
                              ("P2", C_P2, f"Pulse 2 ({args.pulse2[0][5:]}–{args.pulse2[1][5:]})", n2)]:
        m = res[res["cls"] == cls]
        ax1.scatter(m["lon"], m["lat"], s=MS, c=col, alpha=0.9,
                    edgecolors="white", linewidths=0.4, zorder=4,
                    label=f"{name}  (n={n})", **kw)
    ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    ax1.set_title("(a)  Which pulse contained each station's seasonal peak",
                  fontsize=10, fontweight="bold", loc="left")

    # ---------------- panel (b): inter-pulse peak difference ----------------
    ax2, kw2 = make_ax(fig, gs[1, 0])
    if args.signed:
        vals = np.where(sub["cls"] == "P1", sub["dT"], -sub["dT"])
        vmax = args.vmax or np.nanpercentile(np.abs(vals), 97)
        sc = ax2.scatter(sub["lon"], sub["lat"], s=MS, c=vals, cmap="RdBu_r",
                         vmin=-vmax, vmax=vmax, edgecolors="white",
                         linewidths=0.4, zorder=4, **kw2)
        cb_label = f"Pulse 1 − Pulse 2 peak {lab} (°C)"
        ttl = "(b)  Signed difference between pulse peaks"
    else:
        vmax = args.vmax or np.nanpercentile(sub["dT"], 97)
        for cls, mk, name in [("P1", "o", "Pulse 1 hotter"), ("P2", "^", "Pulse 2 hotter")]:
            m = sub[sub["cls"] == cls]
            sc = ax2.scatter(m["lon"], m["lat"], s=MS, c=m["dT"], cmap="YlOrRd",
                             vmin=0, vmax=vmax, marker=mk, edgecolors="#444444",
                             linewidths=0.5, zorder=4, label=f"{name} (n={len(m)})", **kw2)
        ax2.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
        cb_label = f"Dominant − other pulse peak {lab} (°C)"
        ttl = "(b)  How much hotter was the dominant pulse?"
    cax = fig.add_subplot(gs[1, 1])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(cb_label, fontsize=8); cb.ax.tick_params(labelsize=7)
    ax2.set_title(ttl, fontsize=10, fontweight="bold", loc="left")

    stats = (f"n = {len(sub)} stations\nmedian Δ = {sub['dT'].median():.1f} °C\n"
             f"IQR {sub['dT'].quantile(.25):.1f}–{sub['dT'].quantile(.75):.1f} °C")
    ax2.text(0.985, 0.04, stats, transform=ax2.transAxes, fontsize=7,
             ha="right", va="bottom", zorder=8,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", alpha=0.85, ec="#999999"))

    # With a fixed map extent the GeoAxes keeps a fixed aspect, so its drawn box
    # is smaller than its allocated cell. Draw once, then pin the colourbar to
    # panel (b)'s ACTUAL box so the bar matches the map's height and sits just
    # to its right. (tight_layout is avoided: it would undo this positioning.)
    fig.canvas.draw()
    p2 = ax2.get_position()
    cax.set_position([p2.x1 + 0.012, p2.y0, 0.016, p2.height])

    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.out}")
    res.to_csv(args.out.rsplit(".", 1)[0] + "_stationdata.csv", index=False)
    print(f"Saved per-station values to {args.out.rsplit('.', 1)[0]}_stationdata.csv")


if __name__ == "__main__":
    main()
