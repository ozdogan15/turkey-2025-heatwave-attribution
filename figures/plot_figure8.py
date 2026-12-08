#!/usr/bin/env python3
"""
plot_figure8.py
===============
Figure 8: eddy geopotential height anomaly (zonal-mean removed) as a 2x3 figure:
Z500 (top row) and Z250 (bottom row) for the July 2000 comparison period,
2025 Pulse 1, and 2025 Pulse 2. Answers Reviewer 1, minor comment 3.

Companion to the GEE export eddy_height_zonal_anomaly.js, which writes six
GeoTIFFs named:
    eddy_z500_anom_2000.tif    eddy_z250_anom_2000.tif
    eddy_z500_anom_pulse1.tif  eddy_z250_anom_pulse1.tif
    eddy_z500_anom_pulse2.tif  eddy_z250_anom_pulse2.tif

Unlike the raw-height Figure 7 script, there is no Table-3 verification (eddy
means are not tabulated) and the color scale is diverging about zero (the eddy
anomaly is signed: positive = ridge/anticyclonic wave crest).

USAGE
    python figures/plot_figure8.py --root .
    python figures/plot_figure8.py --root /path/to/tifs --out figure8_eddy_height.png

Dependencies: numpy, matplotlib + one of {rasterio, rioxarray, gdal};
cartopy optional (coastlines).
"""

import argparse
import os
import sys
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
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

LABEL = {"2000": "July 2000 comparison period",
         "pulse1": "2025 Pulse 1 (21\u201326 Jul)",
         "pulse2": "2025 Pulse 2 (28 Jul\u201313 Aug)"}
# Turkey box to annotate each panel's eddy mean (34-43N, 25-46E)
TBOX = dict(lon_min=25.0, lon_max=46.0, lat_min=34.0, lat_max=43.0)


def read_geotiff(path):
    try:
        import rasterio
        with rasterio.open(path) as ds:
            a = ds.read(1).astype(float)
            if ds.nodata is not None:
                a[a == ds.nodata] = np.nan
            b = ds.bounds
            return a, [b.left, b.right, b.bottom, b.top]
    except ImportError:
        pass
    try:
        import rioxarray  # noqa
        import xarray as xr
        da = xr.open_dataarray(path)
        a = da.squeeze().values.astype(float)
        x, y = da.x.values, da.y.values
        return a, [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
    except ImportError:
        pass
    try:
        from osgeo import gdal
        ds = gdal.Open(path)
        a = ds.GetRasterBand(1).ReadAsArray().astype(float)
        gt = ds.GetGeoTransform()
        x0, x1 = gt[0], gt[0] + gt[1] * ds.RasterXSize
        y1, y0 = gt[3], gt[3] + gt[5] * ds.RasterYSize
        return a, [x0, x1, min(y0, y1), max(y0, y1)]
    except ImportError:
        sys.exit("Need one of: rasterio, rioxarray, or gdal (pip install rasterio)")


def box_mean(a, extent):
    ny, nx = a.shape
    lons = np.linspace(extent[0], extent[1], nx)
    lats = np.linspace(extent[3], extent[2], ny)
    ix = (lons >= TBOX["lon_min"]) & (lons <= TBOX["lon_max"])
    iy = (lats >= TBOX["lat_min"]) & (lats <= TBOX["lat_max"])
    sub = a[np.ix_(iy, ix)]
    w = np.cos(np.radians(lats[iy]))[:, None] * np.ones((1, ix.sum()))
    m = np.isfinite(sub)
    return float(np.sum(sub[m] * w[m]) / np.sum(w[m])) if m.any() else np.nan


def find(root, lev, per, override):
    if override:
        return override
    # exact expected name first, then a loose glob
    exact = os.path.join(root, f"eddy_{lev}_anom_{per}.tif")
    if os.path.exists(exact):
        return exact
    hits = glob.glob(os.path.join(root, "**", f"*eddy*{lev}*{per}*.tif"), recursive=True)
    hits += glob.glob(os.path.join(root, "**", f"*{per}*{lev}*eddy*.tif"), recursive=True)
    return hits[0] if hits else None


def make_ax(fig, spec, extent):
    if HAS_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, lw=0.5, edgecolor="#333", zorder=5)
        ax.add_feature(cfeature.BORDERS, lw=0.35, edgecolor="#666", ls="--", zorder=5)
        # Turkey box
        ax.add_patch(plt.Rectangle((TBOX["lon_min"], TBOX["lat_min"]),
                     TBOX["lon_max"] - TBOX["lon_min"], TBOX["lat_max"] - TBOX["lat_min"],
                     fill=False, edgecolor="#111", lw=1.0, zorder=6,
                     transform=ccrs.PlateCarree()))
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="grey", alpha=0.4, ls="--")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 6, "color": "#444"}
        return ax, dict(transform=ccrs.PlateCarree())
    ax = fig.add_subplot(spec)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.tick_params(labelsize=6)
    ax.add_patch(plt.Rectangle((TBOX["lon_min"], TBOX["lat_min"]),
                 TBOX["lon_max"] - TBOX["lon_min"], TBOX["lat_max"] - TBOX["lat_min"],
                 fill=False, edgecolor="#111", lw=1.0, zorder=6))
    return ax, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/merra2_composites/EDDY_HEIGHT")
    for lev in ("z500", "z250"):
        for per in ("2000", "pulse1", "pulse2"):
            ap.add_argument(f"--{lev}-{per}", default=None)
    ap.add_argument("--out", default="figure8_eddy_height.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--cmap", default="RdBu_r")
    ap.add_argument("--contour-interval", type=float, default=25.0)
    ap.add_argument("--extent", type=float, nargs=4, default=None)
    args = ap.parse_args()
    A = vars(args)

    data, extents = {}, {}
    print("Eddy geopotential height anomaly, Turkey-box mean (m):")
    for lev in ("z500", "z250"):
        for per in ("2000", "pulse1", "pulse2"):
            p = find(args.root, lev, per, A[f"{lev}_{per}"])
            if p is None:
                sys.exit(f"Missing the {lev.upper()} file for '{per}'. "
                         f"Pass --{lev}-{per} <path>. Looked under {args.root}.")
            a, e = read_geotiff(p)
            data[(lev, per)] = a; extents[(lev, per)] = e
            print(f"  {lev.upper()} {per:7s} {box_mean(a, e):+7.1f}   {os.path.basename(p)}")

    ext = args.extent if args.extent else extents[("z500", "2000")]

    norms = {}
    for lev in ("z500", "z250"):
        vals = np.concatenate([data[(lev, p)][np.isfinite(data[(lev, p)])].ravel()
                               for p in ("2000", "pulse1", "pulse2")])
        lim = np.ceil(np.nanpercentile(np.abs(vals), 99) / 10.0) * 10.0
        norms[lev] = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    fig = plt.figure(figsize=(12.0, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.04],
                          wspace=0.10, hspace=0.12,
                          left=0.045, right=0.93, top=0.90, bottom=0.06)

    for r, lev in enumerate(("z500", "z250")):
        ims = None
        for c, per in enumerate(("2000", "pulse1", "pulse2")):
            ax, kw = make_ax(fig, gs[r, c], ext)
            a = data[(lev, per)]; e = extents[(lev, per)]
            ims = ax.imshow(a, extent=e, origin="upper", cmap=args.cmap,
                            norm=norms[lev], zorder=1, **kw)
            ny, nx = a.shape
            lons = np.linspace(e[0], e[1], nx); lats = np.linspace(e[3], e[2], ny)
            lv = np.arange(-1000, 1001, args.contour_interval)
            lv = lv[lv != 0]
            ax.contour(lons, lats, a, levels=lv, colors="#333",
                       linewidths=0.4, zorder=3, **kw)
            if r == 0:
                ax.set_title(LABEL[per], fontsize=9, fontweight="bold")
            ax.text(0.985, 0.03, f"{lev.upper()} eddy mean {box_mean(a, e):+.1f} m",
                    transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom",
                    zorder=8, bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                        alpha=0.85, ec="#999"))
            if c == 0:
                ax.text(-0.10, 0.5, lev.upper() + " eddy anomaly",
                        transform=ax.transAxes, rotation=90, va="center",
                        ha="center", fontsize=9, fontweight="bold")
        cax = fig.add_subplot(gs[r, 3])
        cb = fig.colorbar(ims, cax=cax)
        cb.set_label(f"{lev.upper()} eddy anomaly (m)", fontsize=7.5)
        cb.ax.tick_params(labelsize=6.5)

    fig.suptitle("Eddy geopotential height anomaly (zonal mean removed) "
                 "relative to the 1991\u20132020 JJA climatology",
                 fontsize=11, fontweight="bold", y=0.965)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
