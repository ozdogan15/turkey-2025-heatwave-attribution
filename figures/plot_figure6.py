#!/usr/bin/env python3
"""
plot_figure6_station_attribution.py
===================================
Four-panel station-level attribution map (Figure 6) for the Turkey 2025
heatwave paper, with two reviewer-requested fixes:

  1. Panels (a) and (b) — factual and counterfactual return period — now share
     a SINGLE common colour scale and one shared colourbar. Because return
     periods span orders of magnitude the shared scale is logarithmic; the
     within-panel contrast in (a) is deliberately compressed so that the
     enormous difference BETWEEN the current and pre-industrial climates is
     the dominant visual signal.

  2. Panel (d) — intensity shift — now uses a SEQUENTIAL colormap anchored at
     zero, not a diverging one. The intensity shift is strictly positive, so a
     diverging map placed its neutral midpoint at an arbitrary value (~2.5 °C)
     and implied a meaningful centre that does not exist.

Panel (c), the probability ratio, is also log-scaled and sequential, for
consistency with the other panels.

INPUT
-----
A station-level results CSV, one row per station. Column names are
auto-detected from these alternatives:

    lat / latitude
    lon / longitude
    rp_factual        / rp_fact / return_period_factual
    rp_counterfactual / rp_count / return_period_counterfactual
    prob_ratio        / pr / probability_ratio
    intensity_shift   / dT / delta_t
    delta_aic         / daic          (optional: '+' marker where > 2)

USAGE
-----
    python plot_figure6_station_attribution.py \
        --stations station_attribution.csv \
        --out figure6_station_attribution.png

Dependencies: numpy, pandas, matplotlib; cartopy optional.
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

EXTENT = [25.0, 45.5, 35.0, 42.5]
MS = 40
CAP = 9999.0

CMAP_RP  = "viridis"     # return period (shared by panels a and b)
CMAP_PR  = "YlOrRd"      # probability ratio
CMAP_DT  = "YlOrRd"      # intensity shift (SEQUENTIAL, anchored at 0)


def pick(df, *names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def norm_id(s):
    """Normalize station IDs so 170220, '170220', 170220.0 and ' 170220 ' all match."""
    s = pd.Series(s).astype(str).str.strip()
    # strip a trailing '.0' left by float round-tripping
    return s.str.replace(r"\.0$", "", regex=True)


def load_coords(path):
    """Read a station list (CSV or Excel) and return stn/lat/lon."""
    p = str(path).lower()
    df = pd.read_excel(path) if p.endswith((".xls", ".xlsx")) else pd.read_csv(path)
    c_id = pick(df, "stn", "id", "station", "station_id", "stid", "no", "wmo")
    c_la = pick(df, "lat", "latitude")
    c_lo = pick(df, "lon", "longitude", "long", "lng")
    if not (c_id and c_la and c_lo):
        raise SystemExit(f"{path}: need station-id, latitude and longitude columns.\n"
                         f"Available: {list(df.columns)}")
    out = pd.DataFrame({
        "stn": norm_id(df[c_id]),
        "lat": pd.to_numeric(df[c_la], errors="coerce"),
        "lon": pd.to_numeric(df[c_lo], errors="coerce"),
    }).dropna()
    return out.drop_duplicates("stn")


def load(path, coords_path=None, status_ok=None):
    df = pd.read_csv(path)
    cols = {
        "lat":  pick(df, "lat", "latitude"),
        "lon":  pick(df, "lon", "longitude", "long", "lng"),
        "rpf":  pick(df, "rp_factual", "rp_fact", "return_period_factual", "rp_f"),
        "rpc":  pick(df, "rp_counterfactual", "rp_count", "rp_counter",
                     "return_period_counterfactual", "rp_c"),
        "pr":   pick(df, "prob_ratio", "pr", "probability_ratio"),
        "dt":   pick(df, "intensity_shift", "dt", "delta_t", "dT", "intensity"),
        "daic": pick(df, "delta_aic", "daic", "d_aic"),
        "stn":  pick(df, "stn", "id", "station", "station_id", "stid"),
    }
    missing = [k for k in ("rpf", "rpc", "pr", "dt") if cols[k] is None]
    if missing:
        raise SystemExit(f"{path}: could not find columns for {missing}.\n"
                         f"Available: {list(df.columns)}")

    out = pd.DataFrame({
        "rpf": pd.to_numeric(df[cols["rpf"]], errors="coerce"),
        "rpc": pd.to_numeric(df[cols["rpc"]], errors="coerce"),
        "pr":  pd.to_numeric(df[cols["pr"]], errors="coerce"),
        "dt":  pd.to_numeric(df[cols["dt"]], errors="coerce"),
    })
    out["daic"] = pd.to_numeric(df[cols["daic"]], errors="coerce") if cols["daic"] else np.nan

    # optional status filter (e.g. keep only converged fits)
    if status_ok and "status" in {c.lower() for c in df.columns}:
        sc = pick(df, "status")
        keep = df[sc].astype(str).str.strip().str.upper().str.startswith(status_ok.upper())
        out = out[keep.values]
        df = df[keep.values]
        print(f"  status filter '{status_ok}': kept {len(out)} rows")

    # coordinates: either already present, or merged in from a station list
    if cols["lat"] and cols["lon"]:
        out["lat"] = pd.to_numeric(df[cols["lat"]], errors="coerce").values
        out["lon"] = pd.to_numeric(df[cols["lon"]], errors="coerce").values
    else:
        if not coords_path:
            raise SystemExit(
                f"{path} has no lat/lon columns (found: {list(df.columns)}).\n"
                f"Supply a station list with --coords (CSV or Excel containing "
                f"station id, latitude, longitude).")
        if cols["stn"] is None:
            raise SystemExit(f"{path}: no station-id column to merge coordinates on.")
        co = load_coords(coords_path)
        out["stn"] = norm_id(df[cols["stn"]]).values
        n_before = len(out)
        out = out.merge(co, on="stn", how="left")
        n_missing = out["lat"].isna().sum()
        print(f"  merged coordinates from {coords_path}: "
              f"{n_before - n_missing}/{n_before} stations matched")
        if n_missing:
            ex = out.loc[out['lat'].isna(), 'stn'].head(5).tolist()
            print(f"  WARNING: {n_missing} unmatched station IDs, e.g. {ex}")
            print(f"           (station-list IDs look like: {co['stn'].head(3).tolist()})")

    return out.dropna(subset=["lat", "lon"])


def make_ax(fig, spec):
    if HAS_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f5f3ee", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#d6eaf8", zorder=0)
        ax.add_feature(cfeature.LAKES, facecolor="#d6eaf8", zorder=0)
        ax.add_feature(cfeature.COASTLINE, lw=0.5, edgecolor="#555", zorder=2)
        ax.add_feature(cfeature.BORDERS, lw=0.4, edgecolor="#888", ls="--", zorder=2)
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="grey", alpha=0.45, ls="--")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 6, "color": "#444"}
        return ax, dict(transform=ccrs.PlateCarree())
    ax = fig.add_subplot(spec)
    ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect("equal")          # mirror cartopy PlateCarree's fixed aspect
    ax.grid(alpha=0.3); ax.tick_params(labelsize=6)
    return ax, {}


def scatter_panel(ax, d, vals, norm, cmap, kw, mark_daic=True):
    v = np.clip(vals, None, CAP)
    sc = ax.scatter(d["lon"], d["lat"], c=v, cmap=cmap, norm=norm, s=MS,
                    edgecolors="white", linewidths=0.35, zorder=4, **kw)
    if mark_daic and d["daic"].notna().any():
        m = d[d["daic"] > 2]
        ax.scatter(m["lon"], m["lat"], marker="+", s=14, c="black",
                   linewidths=0.6, alpha=0.75, zorder=5, **kw)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True,
                    help="station-level attribution results CSV")
    ap.add_argument("--coords", default=None,
                    help="station list (CSV/Excel) with id, latitude, longitude — "
                         "required if the results file has no lat/lon columns")
    ap.add_argument("--status", default=None,
                    help="keep only rows whose 'status' column starts with this "
                         "(e.g. --status OK)")
    ap.add_argument("--out", default="figure6_station_attribution.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--figwidth", type=float, default=11.0)
    ap.add_argument("--figheight", type=float, default=None,
                    help="override the auto-computed figure height")
    ap.add_argument("--cmap-rp", default=CMAP_RP)
    ap.add_argument("--cmap-pr", default=CMAP_PR)
    ap.add_argument("--cmap-dt", default=CMAP_DT)
    ap.add_argument("--dt-mode", choices=["auto","sequential","diverging"],
                    default="auto",
                    help="auto (default): diverging centred on zero if any "
                         "negative intensity shifts exist, else sequential")
    ap.add_argument("--dt-vmax", type=float, default=None,
                    help="upper limit for the intensity-shift scale (default: data max)")
    args = ap.parse_args()

    d = load(args.stations, coords_path=args.coords, status_ok=args.status)
    n = len(d)

    # ---- shared log scale for panels (a) and (b) ---------------------------
    rp_all = np.concatenate([d["rpf"].values, np.clip(d["rpc"].values, None, CAP)])
    rp_all = rp_all[np.isfinite(rp_all) & (rp_all > 0)]
    rp_vmin = max(np.nanmin(rp_all), 1.0)
    rp_vmax = np.nanmax(rp_all)
    norm_rp = mcolors.LogNorm(vmin=rp_vmin, vmax=rp_vmax)

    pr = np.clip(d["pr"].values, 1e-3, CAP)
    norm_pr = mcolors.LogNorm(vmin=max(np.nanmin(pr[pr > 0]), 1.0), vmax=np.nanmax(pr))

    # ---- intensity shift: anchor on a MEANINGFUL zero -----------------------
    dt_min = float(np.nanmin(d["dt"])); dt_max = float(np.nanmax(d["dt"]))
    dt_vmax = args.dt_vmax if args.dt_vmax else dt_max
    mode = args.dt_mode
    if mode == "auto":
        mode = "diverging" if dt_min < 0 else "sequential"
    if mode == "diverging":
        # centre on TRUE zero: the boundary between warming having made the
        # event hotter (>0) and cooler (<0). Not an arbitrary midpoint.
        lim = max(abs(dt_min), abs(dt_vmax))
        norm_dt = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        cmap_dt = args.cmap_dt if args.cmap_dt != CMAP_DT else "RdBu_r"
        dt_note = "diverging, centred on zero"
    else:
        norm_dt = mcolors.Normalize(vmin=0.0, vmax=dt_vmax)
        cmap_dt = args.cmap_dt
        dt_note = "sequential, anchored at zero"
    if dt_min < 0 and mode == "sequential":
        print(f"  WARNING: {(d['dt'] < 0).sum()} stations have NEGATIVE intensity "
              f"shift (min {dt_min:.2f} °C) but the scale starts at 0, so they "
              f"render identically to zero. Use --dt-mode diverging.")

    # ---- layout: 4 equal maps, narrow colourbar columns --------------------
    # The map extent is wide and short, and cartopy fixes the aspect, so a
    # hard-coded figure height leaves a large empty band between the rows.
    # Derive the height from the map aspect instead, so the rows sit snugly.
    L, R, T, B = 0.05, 0.94, 0.935, 0.05
    WR = [1.0, 0.045, 1.0, 0.045]
    HSPACE = 0.10
    fig_w = args.figwidth
    map_ar = (EXTENT[3] - EXTENT[2]) / (EXTENT[1] - EXTENT[0])   # height / width
    map_w_in = fig_w * (R - L) * (WR[0] / sum(WR))
    map_h_in = map_w_in * map_ar
    title_in = 0.62                      # two-line panel titles + suptitle room
    fig_h = (2 * map_h_in * (1 + HSPACE) + 2 * title_in) / (T - B)
    if args.figheight:
        fig_h = args.figheight

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(2, 4, width_ratios=WR,
                          wspace=0.06, hspace=HSPACE,
                          left=L, right=R, top=T, bottom=B)

    axA, kwA = make_ax(fig, gs[0, 0])
    axB, kwB = make_ax(fig, gs[0, 2])
    axC, kwC = make_ax(fig, gs[1, 0])
    axD, kwD = make_ax(fig, gs[1, 2])

    scA = scatter_panel(axA, d, d["rpf"].values, norm_rp, args.cmap_rp, kwA)
    scB = scatter_panel(axB, d, d["rpc"].values, norm_rp, args.cmap_rp, kwB)
    scC = scatter_panel(axC, d, pr,              norm_pr, args.cmap_pr, kwC)
    scD = scatter_panel(axD, d, d["dt"].values,  norm_dt, cmap_dt, kwD)

    axA.set_title(f"(a)  Return period — current climate\n"
                  f"median {np.nanmedian(d['rpf']):.1f} yr",
                  fontsize=9, fontweight="bold", loc="left")
    axB.set_title(f"(b)  Return period — pre-industrial climate\n"
                  f"median {np.nanmedian(np.clip(d['rpc'], None, CAP)):.1f} yr",
                  fontsize=9, fontweight="bold", loc="left")
    axC.set_title(f"(c)  Probability ratio\n"
                  f"median {np.nanmedian(pr):.1f}\u00d7",
                  fontsize=9, fontweight="bold", loc="left")
    axD.set_title(f"(d)  Intensity shift \u0394T\n"
                  f"median {np.nanmedian(d['dt']):+.2f} \u00b0C",
                  fontsize=9, fontweight="bold", loc="left")

    # ---- colourbars: ONE shared bar for (a)+(b) ----------------------------
    caxAB = fig.add_subplot(gs[0, 3])
    cbAB = fig.colorbar(scB, cax=caxAB, extend="max")
    cbAB.set_label("Return period (years)", fontsize=7.5)
    cbAB.ax.tick_params(labelsize=6.5)

    # Panel (c)'s colourbar is NOT placed in the gutter column: there it
    # collides with panel (d)'s latitude labels. It is created after the first
    # draw as a horizontal bar above panel (c) (see below). Leaving gs[1,1]
    # empty also makes the bottom row's column spacing match the top row's.
    caxD = fig.add_subplot(gs[1, 3])
    cbD = fig.colorbar(scD, cax=caxD)
    cbD.set_label("Intensity shift \u0394T (\u00b0C)", fontsize=7.5)
    cbD.ax.tick_params(labelsize=6.5)

    fig.suptitle(f"Station-level attribution of the 2025 Turkey heatwave "
                 f"(non-stationary GEV, {n} CERRA stations)",
                 fontsize=11, fontweight="bold", y=0.985)

    # cartopy fixes the aspect, so pin each colourbar to its panel's real box
    fig.canvas.draw()
    for cax, ax in [(caxAB, axB), (caxD, axD)]:
        p = ax.get_position()
        cax.set_position([p.x1 + 0.008, p.y0, 0.013, p.height])

    # Panel (c): horizontal colourbar in the free space above the map, to the
    # right of the (left-aligned) panel title, with ticks and label on top so
    # nothing intrudes on the map or on panel (d)'s latitude labels.
    pc = axC.get_position()
    caxC = fig.add_axes([pc.x0 + 0.42 * pc.width, pc.y1 + 0.010,
                         0.58 * pc.width, 0.013])
    cbC = fig.colorbar(scC, cax=caxC, orientation="horizontal", extend="max")
    cbC.ax.xaxis.set_ticks_position("top")
    cbC.ax.xaxis.set_label_position("top")
    cbC.set_label("Probability ratio (\u00d7)", fontsize=7.5, labelpad=3)
    cbC.ax.tick_params(labelsize=6.5, pad=1, length=2)

    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.out}")
    print(f"  stations: {n}")
    print(f"  shared RP scale: {rp_vmin:.2f} – {rp_vmax:,.0f} yr (log)")
    print(f"  factual RP        median {np.nanmedian(d['rpf']):.2f}  "
          f"range {np.nanmin(d['rpf']):.2f}–{np.nanmax(d['rpf']):.2f}")
    print(f"  counterfactual RP median {np.nanmedian(np.clip(d['rpc'],None,CAP)):.2f}  "
          f"at cap: {(d['rpc'] >= CAP).sum()}")
    print(f"  intensity shift   {dt_min:.2f}–{dt_max:.2f} °C "
          f"({dt_note})")


if __name__ == "__main__":
    main()
