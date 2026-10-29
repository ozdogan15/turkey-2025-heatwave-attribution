"""
Multi-Level Synoptic Figures for Turkey 2025 Heatwave
========================================================
Builds the full synoptic diagnostic figure requested by co-author,
combining Z500, Z250, T850, T2m, and v'T' meridional heat flux
from MERRA-2 GeoTIFFs.

Inputs (downloaded from Google Drive):
  MERRA2_Synoptic_Pulse1/  — all Pulse 1 GeoTIFFs + daily CSV
  MERRA2_Synoptic_Pulse2/  — all Pulse 2 GeoTIFFs

Outputs:
  outputs_synoptic/fig_01_pulse1_multilevel.png
  outputs_synoptic/fig_02_pulse2_multilevel.png
  outputs_synoptic/fig_03_vertical_structure_2025_vs_2000.png
  outputs_synoptic/fig_04_heat_flux_comparison.png
  outputs_synoptic/fig_05_daily_synoptic_timeseries.png

Dependencies: rasterio, cartopy, matplotlib, numpy, pandas, cmocean
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from pathlib import Path

import rasterio
import cartopy.crs as ccrs
import cartopy.feature as cfeature

try:
    import cmocean
    CMAP_TEMP = cmocean.cm.balance
    CMAP_VT   = cmocean.cm.curl
    HAS_CMOCEAN = True
except ImportError:
    CMAP_TEMP = "RdBu_r"
    CMAP_VT   = "PuOr"
    HAS_CMOCEAN = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
PULSE1_DIR = "data/merra2_composites/MERRA2_Synoptic_Pulse1"
PULSE2_DIR = "data/merra2_composites/MERRA2_Synoptic_Pulse2"
DAILY_CSV  = "MERRA2_Synoptic_Pulse1/merra2_daily_ts.csv"
OUTPUT_DIR = Path("outputs_synoptic")
OUTPUT_DIR.mkdir(exist_ok=True)

EXTENT_TURKEY = [25.0, 46.0, 34.0, 43.5]
EXTENT_WIDE   = [10.0, 60.0, 25.0, 60.0]
PROJ = ccrs.PlateCarree()
DPI  = 300

# ─────────────────────────────────────────────────────────────────────────────
# GEOTIFF UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def read_tif(filepath):
    with rasterio.open(filepath) as src:
        data = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        data[np.abs(data) > 1e10] = np.nan
        b = src.bounds
        extent = [b.left, b.right, b.bottom, b.top]
    return data, extent


def find_tif(folder, pattern):
    folder = Path(folder)
    if not folder.exists():
        return None
    cand = list(folder.glob("*.tif")) + list(folder.glob("*.TIF"))
    matches = [f for f in cand if f.name.startswith(pattern)]  # exact prefix: t850 != vt850
    return matches[0] if matches else None


def load_var(folder, varname, year_str):
    path = find_tif(folder, f"{varname}_anom_{year_str}")
    if path is None:
        print(f"  WARNING: {varname}_anom_{year_str} not found in {folder}")
        return None, None
    arr, ext = read_tif(path)
    print(f"  {varname}: {path.name}  range=[{np.nanmin(arr):.2f}, {np.nanmax(arr):.2f}]")
    return arr, ext


def load_pulse_full(folder, year_str):
    """Load all five variables for one pulse/year."""
    data = {}
    for var in ["z500", "z250", "t850", "t2m", "vt850"]:
        arr, ext = load_var(folder, var, year_str)
        data[var] = (arr, ext)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# MAP UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def make_ax(fig, pos, extent=EXTENT_WIDE):
    ax = fig.add_subplot(pos, projection=PROJ)
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cce5f0", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#444444", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#777777",
                   linestyle="--", zorder=3)
    gl = ax.gridlines(crs=PROJ, draw_labels=True, linewidth=0.35,
                      color="grey", alpha=0.5, linestyle=":")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}
    return ax


def plot_field(ax, data, extent, cmap, norm, alpha=0.85, zorder=2):
    if data is None:
        return None
    return ax.imshow(data, origin="upper", extent=extent, transform=PROJ,
                     cmap=cmap, norm=norm, alpha=alpha, zorder=zorder,
                     interpolation="bilinear")


def add_contours(ax, data, extent, levels, color="black", lw=0.8, ls="solid",
                 fontsize=6, zorder=4, fmt="%d"):
    if data is None:
        return
    lons = np.linspace(extent[0], extent[1], data.shape[1])
    lats = np.linspace(extent[3], extent[2], data.shape[0])
    cs = ax.contour(lons, lats, data, levels=levels, colors=color,
                    linewidths=lw, linestyles=ls, transform=PROJ, zorder=zorder)
    ax.clabel(cs, inline=True, fontsize=fontsize, fmt=fmt)


def add_cbar(fig, ax, im, label, shrink=0.8, pad=0.03):
    if im is None:
        return None
    cbar = fig.colorbar(im, ax=ax, shrink=shrink, pad=pad)
    cbar.set_label(label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    return cbar


def annotate_panel(ax, spec, fontsize=9):
    """
    Add annotations to a cartopy panel in PowerPoint style: white text with
    a subtle dark stroke for legibility, no background box.

    Positions are given in GEOGRAPHIC coordinates (longitude, latitude) and
    placed via the PlateCarree transform, so they sit on the correct map point.

    spec is a dict with optional keys:
      "markers": list of (lon, lat) — white '+' symbols placed ON peaks
      "labels":  list of (text, lon, lat) — white text labels
    """
    import matplotlib.patheffects as pe
    stroke = [pe.withStroke(linewidth=2.0, foreground="#2a2a2a")]

    if isinstance(spec, dict):
        markers = spec.get("markers", [])
        labels  = spec.get("labels", [])
    else:
        markers, labels = [], (spec or [])

    # '+' peak markers — larger, placed exactly on the feature (lon, lat)
    for (lon, lat) in markers:
        ax.text(lon, lat, "+", transform=PROJ,
                fontsize=fontsize + 11, fontweight="bold", color="white",
                ha="center", va="center", zorder=11, path_effects=stroke)

    # text labels — white, no box (text, lon, lat)
    for (text, lon, lat) in labels:
        ax.text(lon, lat, text, transform=PROJ,
                fontsize=fontsize, fontweight="bold", color="white",
                ha="center", va="center", zorder=10, path_effects=stroke)


def mark_turkey(ax, lw=1.3):
    try:
        import cartopy.io.shapereader as shpreader
        countries = shpreader.natural_earth(resolution="10m",
                                            category="cultural",
                                            name="admin_0_countries")
        reader = shpreader.Reader(countries)
        turkey = [c.geometry for c in reader.records()
                  if c.attributes["NAME"] == "Turkey"]
        if turkey:
            ax.add_geometries(turkey, PROJ, facecolor="none",
                              edgecolor="black", linewidth=lw, zorder=5)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1/2 — MULTI-LEVEL COMPOSITE (per pulse)
# ─────────────────────────────────────────────────────────────────────────────

def plot_multilevel_composite(data, title, out_path, annotations=None):
    """
    Five-panel figure: Z500, Z250, T850, T2m, v'T'850
    arranged 2x3 grid (one cell unused or used for annotation).
    """
    fig = plt.figure(figsize=(17, 10))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.18, wspace=0.08)

    # Z500 anomaly with absolute height contours if available
    ax1 = make_ax(fig, gs[0, 0])
    z5, z5_ext = data["z500"]
    if z5 is not None:
        lim = min(max(abs(np.nanpercentile(z5, 2)), abs(np.nanpercentile(z5, 98))), 150)
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im1 = plot_field(ax1, z5, z5_ext, CMAP_TEMP, norm)
        add_contours(ax1, z5, z5_ext, levels=np.arange(-150, 151, 50))
        add_cbar(fig, ax1, im1, "Z500 anom (m)")
    mark_turkey(ax1)
    ax1.set_title("500 hPa Geopotential Height Anomaly", fontsize=9, fontweight="bold")
    if annotations:
        annotate_panel(ax1, annotations.get("z500", []))

    # Z250 anomaly
    ax2 = make_ax(fig, gs[0, 1])
    z25, z25_ext = data["z250"]
    if z25 is not None:
        lim = min(max(abs(np.nanpercentile(z25, 2)), abs(np.nanpercentile(z25, 98))), 200)
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im2 = plot_field(ax2, z25, z25_ext, CMAP_TEMP, norm)
        add_contours(ax2, z25, z25_ext, levels=np.arange(-200, 201, 50))
        add_cbar(fig, ax2, im2, "Z250 anom (m)")
    mark_turkey(ax2)
    ax2.set_title("250 hPa Geopotential Height Anomaly", fontsize=9, fontweight="bold")
    if annotations:
        annotate_panel(ax2, annotations.get("z250", []))

    # T850 anomaly
    ax3 = make_ax(fig, gs[0, 2])
    t8, t8_ext = data["t850"]
    if t8 is not None:
        lim = min(max(abs(np.nanpercentile(t8, 2)), abs(np.nanpercentile(t8, 98))), 10)
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im3 = plot_field(ax3, t8, t8_ext, CMAP_TEMP, norm)
        add_contours(ax3, t8, t8_ext, levels=[0], lw=0.6)
        add_cbar(fig, ax3, im3, "T850 anom (\u00b0C)")
    mark_turkey(ax3)
    ax3.set_title("850 hPa Temperature Anomaly\n(relative to 1991–2020 JJA climatology)",
                 fontsize=9, fontweight="bold")
    if annotations:
        annotate_panel(ax3, annotations.get("t850", []))

    # T2m anomaly
    ax4 = make_ax(fig, gs[1, 0])
    t2, t2_ext = data["t2m"]
    if t2 is not None:
        lim = min(max(abs(np.nanpercentile(t2, 2)), abs(np.nanpercentile(t2, 98))), 12)
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im4 = plot_field(ax4, t2, t2_ext, CMAP_TEMP, norm)
        add_contours(ax4, t2, t2_ext, levels=[0], lw=0.6)
        add_cbar(fig, ax4, im4, "T2m anom (\u00b0C)")
    mark_turkey(ax4)
    ax4.set_title("2 m Surface Temperature Anomaly", fontsize=9, fontweight="bold")
    if annotations:
        annotate_panel(ax4, annotations.get("t2m", []))

    # v'T'850 anomaly
    ax5 = make_ax(fig, gs[1, 1])
    vt, vt_ext = data["vt850"]
    if vt is not None:
        lim = min(max(abs(np.nanpercentile(vt, 2)), abs(np.nanpercentile(vt, 98))), 15)
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im5 = plot_field(ax5, vt, vt_ext, CMAP_VT, norm)
        add_cbar(fig, ax5, im5, "v'T' 850 (K\u00b7m/s)")
    mark_turkey(ax5)
    ax5.set_title("850 hPa Meridional Heat Flux\n(+ = poleward transport)",
                 fontsize=9, fontweight="bold")
    if annotations:
        annotate_panel(ax5, annotations.get("vt850", []))

    # Summary stats panel — Turkey-mask aware mean
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    def turkey_mean_masked(arr, ext):
        if arr is None:
            return np.nan
        h, w = arr.shape
        lons = np.linspace(ext[0], ext[1], w)
        lats = np.linspace(ext[3], ext[2], h)
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        mask = ((lat_grid >= 34.0) & (lat_grid <= 43.0) &
                (lon_grid >= 25.0) & (lon_grid <= 46.0))
        vals = arr[mask & ~np.isnan(arr)]
        return float(np.mean(vals)) if len(vals) else np.nan

    summary_text = (
        "Turkey-mean anomalies\n" + "─"*28 + "\n"
        f"Z500:    {turkey_mean_masked(z5,  z5_ext):+.1f} m\n"
        f"Z250:    {turkey_mean_masked(z25, z25_ext):+.1f} m\n"
        f"T850:    {turkey_mean_masked(t8,  t8_ext):+.2f} °C\n"
        f"T2m:     {turkey_mean_masked(t2,  t2_ext):+.2f} °C\n"
        f"v'T'850: {turkey_mean_masked(vt,  vt_ext):+.2f} K·m/s"
    )
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
            fontsize=10, va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f5f5f5", ec="grey"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — VERTICAL STRUCTURE: 2025 vs 2000
# ─────────────────────────────────────────────────────────────────────────────

def plot_vertical_structure(pulse1, data_2000):
    """
    Compare Z500 and Z250 between 2025 (Pulse 1) and 2000 to show
    whether the ridge is equivalent barotropic (consistent across levels).
    """
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(
        "Vertical Structure of the Blocking Ridge: 2025 vs 2000\n"
        "Comparable Z250/Z500 patterns indicate an equivalent barotropic ridge",
        fontsize=11, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.15, wspace=0.06)

    def shared_norm(a, b, cap=200):
        vals = [np.nanpercentile(np.abs(x), 98) for x in [a, b] if x is not None]
        lim = min(max(vals) if vals else 100, cap)
        return mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    z500_25, z500_25_ext = pulse1["z500"]
    z250_25, z250_25_ext = pulse1["z250"]
    z500_00, z500_00_ext = data_2000["z500"]
    z250_00, z250_00_ext = data_2000["z250"]

    norm500 = shared_norm(z500_25, z500_00, cap=150)
    norm250 = shared_norm(z250_25, z250_00, cap=200)

    panels = [
        (gs[0,0], z500_00, z500_00_ext, norm500, "Year 2000 \u2014 Z500 anomaly (m)"),
        (gs[0,1], z500_25, z500_25_ext, norm500, "Year 2025 Pulse 1 \u2014 Z500 anomaly (m)"),
        (gs[1,0], z250_00, z250_00_ext, norm250, "Year 2000 \u2014 Z250 anomaly (m)"),
        (gs[1,1], z250_25, z250_25_ext, norm250, "Year 2025 Pulse 1 \u2014 Z250 anomaly (m)"),
    ]

    ims = []
    for spec, arr, ext, norm, title in panels:
        ax = make_ax(fig, spec)
        im = plot_field(ax, arr, ext, CMAP_TEMP, norm) if arr is not None else None
        if arr is not None:
            add_contours(ax, arr, ext, levels=np.arange(-200, 201, 50))
        mark_turkey(ax)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ims.append(im)

    if ims[1] is not None:
        fig.colorbar(ims[1], ax=fig.axes[:2], shrink=0.8, pad=0.02,
                     orientation="vertical", label="Z500 anomaly (m)")
    if ims[3] is not None:
        fig.colorbar(ims[3], ax=fig.axes[2:4], shrink=0.8, pad=0.02,
                     orientation="vertical", label="Z250 anomaly (m)")

    out = OUTPUT_DIR / "fig_03_vertical_structure_2025_vs_2000.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — MERIDIONAL HEAT FLUX COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def plot_heat_flux_comparison(pulse1, pulse2, data_2000):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5),
                             subplot_kw={"projection": PROJ})
    fig.suptitle(
        "850 hPa Meridional Heat Flux (v'T') Anomaly\n"
        "Positive = poleward (warm air advected toward Turkey)",
        fontsize=11, fontweight="bold"
    )

    datasets = [
        (data_2000, "Year 2000"),
        (pulse1,    "2025 Pulse 1 (21\u201326 Jul)"),
        (pulse2,    "2025 Pulse 2 (28 Jul\u201313 Aug)"),
    ]

    vt_arrays = [d["vt850"][0] for d, _ in datasets if d["vt850"][0] is not None]
    lim = min(max([np.nanpercentile(np.abs(a), 98) for a in vt_arrays] or [10]), 20)
    norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    for ax, (data, label) in zip(axes, datasets):
        ax.set_extent(EXTENT_WIDE, crs=PROJ)
        ax.add_feature(cfeature.LAND, facecolor="#f0ede6", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#cce5f0", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle="--", zorder=3)
        vt, vt_ext = data["vt850"]
        im = plot_field(ax, vt, vt_ext, CMAP_VT, norm) if vt is not None else None
        mark_turkey(ax, lw=1.0)
        ax.set_title(label, fontsize=9, fontweight="bold")
        gl = ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4, linestyle=":")

    fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02, orientation="horizontal",
                location="bottom", label="v'T' 850 anomaly (K\u00b7m/s)")

    out = OUTPUT_DIR / "fig_04_heat_flux_comparison.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — DAILY SYNOPTIC TIME SERIES (if CSV available)
# ─────────────────────────────────────────────────────────────────────────────

def plot_daily_synoptic(csv_path):
    if not Path(csv_path).exists():
        print(f"  Daily CSV not found: {csv_path} \u2014 skipping Figure 5")
        return

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    available_cols = [c for c in ["z500_anom","z250_anom","t850_anom","t2m_anom","vt850_anom"]
                      if c in df.columns]
    if not available_cols:
        print("  No recognised columns in daily CSV \u2014 skipping Figure 5")
        print(f"  Available columns: {list(df.columns)}")
        return

    n = len(available_cols)
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.8*n), sharex=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("JJA 2025 Daily Multi-Level Synoptic Anomalies over Turkey",
                fontsize=11, fontweight="bold")

    labels = {
        "z500_anom": "Z500 anom (m)", "z250_anom": "Z250 anom (m)",
        "t850_anom": "T850 anom (\u00b0C)", "t2m_anom": "T2m anom (\u00b0C)",
        "vt850_anom": "v'T'850 (K\u00b7m/s)"
    }

    for ax, col in zip(axes, available_cols):
        ax.plot(df["date"], df[col], color="#2271b3", linewidth=1.8)
        ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
        ax.fill_between(df["date"], df[col], 0, where=(df[col]>0),
                        color="#d62728", alpha=0.15)
        ax.fill_between(df["date"], df[col], 0, where=(df[col]<0),
                        color="#2271b3", alpha=0.15)
        ax.axvspan(pd.Timestamp("2025-07-21"), pd.Timestamp("2025-07-27"),
                   alpha=0.10, color="orange")
        ax.axvspan(pd.Timestamp("2025-07-28"), pd.Timestamp("2025-08-14"),
                   alpha=0.10, color="red")
        ax.set_ylabel(labels.get(col, col), fontsize=9)
        ax.grid(alpha=0.25)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    out = OUTPUT_DIR / "fig_05_daily_synoptic_timeseries.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Multi-Level Synoptic Figures")
    print("=" * 55)

    print("\nLoading Pulse 1 data...")
    pulse1 = load_pulse_full(PULSE1_DIR, "2025_20250721")

    print("\nLoading Pulse 2 data...")
    pulse2 = load_pulse_full(PULSE2_DIR, "2025_20250727")

    print("\nLoading Year 2000 data...")
    data_2000 = {}
    for var in ["z500", "z250", "t850", "t2m", "vt850"]:
        path = find_tif(PULSE1_DIR, f"{var}_anom_2000") or find_tif(PULSE2_DIR, f"{var}_anom_2000")
        if path:
            arr, ext = read_tif(path)
            data_2000[var] = (arr, ext)
            print(f"  {var}: {path.name}")
        else:
            data_2000[var] = (None, None)
            print(f"  WARNING: {var}_anom_2000 not found")

    print("\nGenerating figures...")
    # Annotations from co-author PowerPoint
    # Positions: (text, x_frac, y_frac) in axes fraction 0=left/bottom 1=right/top
    # Annotations from co-author PowerPoint, positioned in geographic
    # coordinates (longitude, latitude). White text, no box. The "+" marks
    # the ridge PEAK; the parenthetical text is a separate label below it.
    # Omega symbol Ω used for omega-block anticyclone in Pulse 2.

    annotations_pulse1 = {
        "z500":  {
            "markers": [(25, 40)],                                # + on ridge peak
            "labels":  [("(anticyclonic\nanomaly)", 25, 35.5)],
        },
        "z250":  {
            "markers": [(25, 40)],
            "labels":  [("(anticyclonic\nanomaly)", 25, 35.5)],
        },
        "t850":  {
            "labels": [
                ("Warmer\nanomaly", 25, 45),    # left red area
                ("Warmer\nanomaly", 52, 50),    # right red area
            ],
        },
        "t2m":   {
            "labels": [
                ("Warm\nanomaly",   22, 43),    # left
                ("Warmer\nanomaly", 40, 37),    # right
            ],
        },
        "vt850": {
            "labels": [
                ("Warm\nadvection", 25, 45),    # red area (matches T850 left)
            ],
        },
    }

    annotations_pulse2 = {
        "z500":  {
            "markers": [(40, 46)],
            "labels":  [("(Ω-type anticyclonic\nanomaly)", 40, 41.5)],
        },
        "z250":  {
            "markers": [(39, 45)],
            "labels":  [("(Ω-type anticyclonic\nanomaly)", 39, 40.5)],
        },
        "t850":  {
            "labels": [
                ("Warmer\nanomaly", 29, 40),    # left
                ("Warmer\nanomaly", 50, 50),    # right
            ],
        },
        "t2m":   {
            "labels": [
                ("Warmer\nanomaly", 32, 40),    # left
                ("Warm\nanomaly",   42, 32),    # right
            ],
        },
        "vt850": {
            "labels": [
                ("Warm\nadvection", 30, 37),    # left
                ("Warm\nadvection", 42, 48),    # right
            ],
        },
    }

    plot_multilevel_composite(
        pulse1,
        "Turkey 2025 Heatwave — Pulse 1 Multi-Level Synoptic Composite (21–26 July)",
        OUTPUT_DIR / "fig_01_pulse1_multilevel.png",
        annotations=annotations_pulse1
    )
    plot_multilevel_composite(
        pulse2,
        "Turkey 2025 Heatwave — Pulse 2 Multi-Level Synoptic Composite (28 July–13 August)",
        OUTPUT_DIR / "fig_02_pulse2_multilevel.png",
        annotations=annotations_pulse2
    )
    plot_vertical_structure(pulse1, data_2000)
    plot_heat_flux_comparison(pulse1, pulse2, data_2000)
    plot_daily_synoptic(DAILY_CSV)

    print(f"\nAll figures saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
