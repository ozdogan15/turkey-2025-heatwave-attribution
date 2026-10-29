#!/usr/bin/env python3
"""
Figure 7 (consolidated): 5 variables x 3 periods synoptic composite, annotated.
Rows: Z500, Z250, T850, T2m, v'T'850.  Cols: July 2000, 2025 Pulse 1, 2025 Pulse 2.
Shared diverging colour scale per row (one colourbar per row), Turkey outline,
a panel letter on every panel, a small per-panel Turkey-domain-mean annotation,
an automatic ridge-centre "+" marker on the Z500/Z250 rows, and a few selective
text labels (Z500 ridge type; v'T' transport regime).  Reuses the GeoTIFF/map
helpers in synoptic_helpers.py.  Writes figure7_synoptic_5x3_annotated.png.
"""
import importlib.util, string
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature

spec = importlib.util.spec_from_file_location("S", "synoptic_helpers.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
PROJ = S.PROJ; EXTENT = S.EXTENT_WIDE

# Turkey analysis domain for ridge-max / domain-mean (deg)
DLAT = (34.0, 43.0); DLON = (25.0, 46.0)
CENTROID = (0.5*(DLON[0]+DLON[1]), 0.5*(DLAT[0]+DLAT[1]))   # (35.5, 38.5)

COLS = [("July 2000",              S.PULSE1_DIR, "2000_peak"),
        ("2025 Pulse 1 (21–26 Jul)",   S.PULSE1_DIR, "2025_20250721"),
        ("2025 Pulse 2 (28 Jul–13 Aug)", S.PULSE2_DIR, "2025_20250727")]
# (var, colourbar label, cmap, cap, contour levels, row title, mean-unit, mean-fmt)
ROWS = [("z500", "Z500 anomaly (m)",  S.CMAP_TEMP, 150, np.arange(-150,151,50), "500 hPa height",     " m",      "{:+.0f}"),
        ("z250", "Z250 anomaly (m)",  S.CMAP_TEMP, 200, np.arange(-200,201,50), "250 hPa height",     " m",      "{:+.0f}"),
        ("t850", "T850 anomaly (°C)", S.CMAP_TEMP, 10,  [0],                    "850 hPa temperature", " °C",     "{:+.1f}"),
        ("t2m",  "T2m anomaly (°C)",  S.CMAP_TEMP, 12,  [0],                    "2 m temperature",     " °C",     "{:+.1f}"),
        ("vt850","v′T′ 850 (K·m s⁻¹)", S.CMAP_VT, 15, None,  "850 hPa meridional heat flux", " K·m s⁻¹", "{:+.1f}")]

# selective text labels (row index -> {col index -> label})
Z500_LABELS = {0: "transient ridge", 1: "transient ridge", 2: "Ω-type block"}
VT_LABELS   = {1: "equatorward dipole", 2: "poleward advection"}   # col 0 (2000) left blank

TXT_KW = dict(fontsize=7.5, fontweight="bold", color="white", ha="center", va="center",
              zorder=8, path_effects=[pe.withStroke(linewidth=1.8, foreground="#222222")])


def make_ax(fig, pos, show_x, show_y):
    ax = fig.add_subplot(pos, projection=PROJ)
    ax.set_extent(EXTENT, crs=PROJ)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cce5f0", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#444444", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="#777777", linestyle="--", zorder=3)
    gl = ax.gridlines(crs=PROJ, draw_labels=True, linewidth=0.3, color="grey", alpha=0.45, linestyle=":")
    gl.top_labels = False; gl.right_labels = False
    gl.bottom_labels = show_x; gl.left_labels = show_y
    gl.xlabel_style = {"size": 6}; gl.ylabel_style = {"size": 6}
    return ax


def grid_lonlat(arr, ext):
    H, W = arr.shape
    lons = np.linspace(ext[0], ext[1], W)
    lats = np.linspace(ext[3], ext[2], H)   # origin upper
    return np.meshgrid(lons, lats), (abs(lons[1]-lons[0]), abs(lats[1]-lats[0]))


def domain_mean(arr, ext):
    (LON, LAT), _ = grid_lonlat(arr, ext)
    m = (LAT >= DLAT[0]) & (LAT <= DLAT[1]) & (LON >= DLON[0]) & (LON <= DLON[1]) & np.isfinite(arr)
    return float(np.mean(arr[m])) if m.any() else np.nan


def ridge_center(arr, ext):
    """Lon/lat of the max anomaly inside the Turkey domain; fall back to the
    domain centroid if that max sits within one grid cell of the domain edge."""
    (LON, LAT), (dx, dy) = grid_lonlat(arr, ext)
    inside = (LAT >= DLAT[0]) & (LAT <= DLAT[1]) & (LON >= DLON[0]) & (LON <= DLON[1]) & np.isfinite(arr)
    a = np.where(inside, arr, -np.inf)
    i, j = np.unravel_index(np.argmax(a), a.shape)
    mlon, mlat = float(LON[i, j]), float(LAT[i, j])
    edge = (mlon <= DLON[0] + dx) or (mlon >= DLON[1] - dx) or \
           (mlat <= DLAT[0] + dy) or (mlat >= DLAT[1] - dy)
    if edge:
        return CENTROID[0], CENTROID[1], True
    return mlon, mlat, False


def main():
    from pathlib import Path
    def strict_find(folder, var, ystr):
        # anchored glob (NO leading wildcard) so 't850_anom_*' does not also
        # match 'vt850_anom_*' (the find_tif substring bug).
        ms = sorted(Path(folder).glob(f"{var}_anom_{ystr}*.tif"))
        return ms[0] if ms else None

    grid = {}
    for var, *_ in ROWS:
        for _, folder, ystr in COLS:
            p = strict_find(folder, var, ystr)
            grid[(var, ystr)] = S.read_tif(p) if p else (None, None)
    letters = iter(string.ascii_lowercase)
    report = []   # (panel, kind, detail)

    fig = plt.figure(figsize=(13.2, 18.5))
    gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.07, wspace=0.05,
                           left=0.07, right=0.90, top=0.955, bottom=0.03)
    for ri, (var, cbl, cmap, cap, levels, rtitle, munit, mfmt) in enumerate(ROWS):
        vals = [grid[(var, c[2])][0] for c in COLS if grid[(var, c[2])][0] is not None]
        lim = cap
        if vals:
            lim = min(cap, max(max(abs(np.nanpercentile(a, 2)), abs(np.nanpercentile(a, 98))) for a in vals))
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        im = None
        for ci, (cname, folder, ystr) in enumerate(COLS):
            ax = make_ax(fig, gs[ri, ci], show_x=(ri == 4), show_y=(ci == 0))
            arr, ext = grid[(var, ystr)]
            letter = next(letters)
            if arr is not None:
                im = S.plot_field(ax, arr, ext, cmap, norm)
                if levels is not None:
                    S.add_contours(ax, arr, ext, levels=levels, lw=0.5, fontsize=5)
            S.mark_turkey(ax, lw=1.1)

            # ridge-centre "+" marker on Z500 / Z250 rows
            plon = plat = None
            if var in ("z500", "z250") and arr is not None:
                plon, plat, fb = ridge_center(arr, ext)
                ax.scatter([plon], [plat], marker="P", s=95, c="white",
                           edgecolors="#111111", linewidths=0.7, transform=PROJ, zorder=7)
                report.append((f"({letter}) {rtitle} / {cname}",
                               f"+ at lon {plon:.2f}, lat {plat:.2f}" + ("  [centroid fallback]" if fb else "")))

            # selective text labels
            lbl = None
            if var == "z500":
                lbl = Z500_LABELS.get(ci)
            elif var == "vt850":
                lbl = VT_LABELS.get(ci)
            if lbl and arr is not None:
                if plon is not None:                 # Z500: offset from the "+" so it is not covered
                    ly = plat - 2.3 if plat > 40.0 else plat + 2.3
                    lx = min(max(plon, DLON[0] + 3), DLON[1] - 3)
                    va = "top" if plat > 40.0 else "bottom"
                    ax.text(lx, ly, lbl, transform=PROJ, **{**TXT_KW, "va": va})
                    report.append((f"({letter}) {rtitle} / {cname}", f"label '{lbl}' at lon {lx:.2f}, lat {ly:.2f}"))
                else:                                # v'T' row: fixed interior spot (upper-central Turkey)
                    lx, ly = 32.0, 41.3
                    ax.text(lx, ly, lbl, transform=PROJ, **TXT_KW)
                    report.append((f"({letter}) {rtitle} / {cname}", f"label '{lbl}' at lon {lx:.2f}, lat {ly:.2f}"))

            # panel letter
            ax.text(0.015, 0.97, f"({letter})", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.75), zorder=6)
            # per-panel Turkey-domain-mean annotation (bottom-left corner)
            if arr is not None:
                mv = domain_mean(arr, ext)
                ax.text(0.015, 0.03, "mean " + mfmt.format(mv) + munit, transform=ax.transAxes,
                        fontsize=6.3, va="bottom", ha="left",
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.78), zorder=6)
            if ri == 0:
                ax.set_title(cname, fontsize=11, fontweight="bold", pad=6)
            if ci == 0:
                ax.text(-0.17, 0.5, rtitle, transform=ax.transAxes, rotation=90,
                        fontsize=10, fontweight="bold", va="center", ha="center")
        if im is not None:
            p0 = fig.axes[-3].get_position(); p2 = fig.axes[-1].get_position()
            cax = fig.add_axes([0.915, p2.y0, 0.013, p0.y1 - p2.y0])
            cb = fig.colorbar(im, cax=cax); cb.set_label(cbl, fontsize=8.5); cb.ax.tick_params(labelsize=7)

    fig.suptitle("Multi-level synoptic composite: July 2000 vs the two 2025 heat pulses "
                 "(anomalies relative to 1991–2020 JJA)", fontsize=12.5, fontweight="bold", y=0.985)
    out = "figure7_synoptic_5x3_annotated.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("Saved", out)
    print("\n--- annotation placements ---")
    for panel, detail in report:
        print(f"  {panel:38s} {detail}")

if __name__ == "__main__":
    main()
