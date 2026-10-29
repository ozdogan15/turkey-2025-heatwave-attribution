"""
Extract Turkey-Mean Anomaly Statistics from GeoTIFFs
======================================================
Reads the downloaded GEE GeoTIFFs and computes the regional
mean anomalies over Turkey — recovering what the GEE Console
would have printed.

Run after downloading GeoTIFFs from Google Drive.

Dependencies: rasterio, numpy
"""

import numpy as np
import rasterio
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — set to your local download folders
# ─────────────────────────────────────────────────────────────────────────────
PULSE1_DIR = "MERRA2_Synoptic_Pulse1"
PULSE2_DIR = "MERRA2_Synoptic_Pulse2"

# Turkey bounding box for masking (updated per co-author revision)
LAT_MIN, LAT_MAX = 34.0, 43.0
LON_MIN, LON_MAX = 25.0, 46.0

# ─────────────────────────────────────────────────────────────────────────────

def turkey_mean(tif_path):
    """
    Read a GeoTIFF and return the mean value over Turkey's bounding box.
    Also returns min, max, and the fraction of Turkey with positive anomaly.
    """
    with rasterio.open(tif_path) as src:
        data  = src.read(1).astype(np.float32)
        nd    = src.nodata
        if nd is not None:
            data[data == nd] = np.nan
        data[np.abs(data) > 1e10] = np.nan

        # Build pixel coordinate arrays
        rows, cols = np.meshgrid(
            np.arange(src.height), np.arange(src.width), indexing="ij")
        xs, ys = rasterio.transform.xy(src.transform, rows, cols)
        xs = np.array(xs).reshape(data.shape)
        ys = np.array(ys).reshape(data.shape)

        # Mask to Turkey bounding box
        turkey_mask = (
            (ys >= LAT_MIN) & (ys <= LAT_MAX) &
            (xs >= LON_MIN) & (xs <= LON_MAX)
        )
        turkey_data = data[turkey_mask & ~np.isnan(data)]

    if len(turkey_data) == 0:
        return None

    return {
        "mean":     float(np.mean(turkey_data)),
        "median":   float(np.median(turkey_data)),
        "max":      float(np.max(turkey_data)),
        "min":      float(np.min(turkey_data)),
        "p95":      float(np.percentile(turkey_data, 95)),
        "pct_pos":  float(100 * np.mean(turkey_data > 0)),
        "n_pixels": len(turkey_data),
    }


def find_tif(folder, pattern):
    """
    Find a GeoTIFF whose filename STARTS WITH pattern (not just contains it).
    This avoids ambiguous matches like 't850_anom_2025' also matching
    'vt850_anom_2025_....tif' (which contains 't850_anom_2025' as a substring).
    """
    folder = Path(folder)
    if not folder.exists():
        return None
    candidates = list(folder.glob("*.tif")) + list(folder.glob("*.TIF"))
    # Exact prefix match — filename must START with the pattern
    matches = [f for f in candidates if f.name.startswith(pattern)]
    if not matches:
        return None
    if len(matches) > 1:
        print(f"  WARNING: multiple files match '{pattern}': "
              f"{[m.name for m in matches]} — using first")
    return matches[0]


def report(label, folder, year_str):
    print(f"\n{'─'*55}")
    print(f"{label}")
    print(f"{'─'*55}")

    for var, pattern, unit in [
        ("Z500 anomaly",  f"z500_anom_{year_str}", "m"),
        ("Z250 anomaly",  f"z250_anom_{year_str}", "m"),
        ("T850 anomaly",  f"t850_anom_{year_str}", "°C"),
        ("T2m anomaly",   f"t2m_anom_{year_str}",  "°C"),
        ("v'T'850 anom",  f"vt850_anom_{year_str}", "K·m/s"),
    ]:
        path = find_tif(folder, pattern)
        if path is None:
            print(f"  {var:<15}: file not found ({pattern})")
            continue

        stats = turkey_mean(path)
        if stats is None:
            print(f"  {var:<15}: no data in Turkey bbox")
            continue

        print(f"  {var:<15}: "
              f"mean={stats['mean']:+.3f}{unit}  "
              f"median={stats['median']:+.3f}  "
              f"max={stats['max']:+.3f}  "
              f"p95={stats['p95']:+.3f}  "
              f"pct_positive={stats['pct_pos']:.0f}%")


def main():
    print("Turkey-Mean Anomaly Statistics from GeoTIFFs")
    print("=" * 55)

    # Pulse 1
    report("2025 Pulse 1 (21–26 Jul)", PULSE1_DIR, "2025")

    # Pulse 2
    report("2025 Pulse 2 (28 Jul–13 Aug)", PULSE2_DIR, "2025")

    # Year 2000 — check both folders
    year2000_dir = PULSE1_DIR
    if find_tif(PULSE1_DIR, "z500_anom_2000") is None:
        year2000_dir = PULSE2_DIR
    report("Year 2000 peak (11–13 Jul)", year2000_dir, "2000")

    # Direct comparison
    print(f"\n{'='*55}")
    print("2025 vs 2000 COMPARISON (key attribution numbers)")
    print(f"{'='*55}")

    z500_2025  = find_tif(PULSE1_DIR, "z500_anom_2025")
    z250_2025  = find_tif(PULSE1_DIR, "z250_anom_2025")
    t850_2025  = find_tif(PULSE1_DIR, "t850_anom_2025")
    t2m_2025   = find_tif(PULSE1_DIR, "t2m_anom_2025")
    z500_2000  = find_tif(year2000_dir, "z500_anom_2000")
    z250_2000  = find_tif(year2000_dir, "z250_anom_2000")
    t850_2000  = find_tif(year2000_dir, "t850_anom_2000")
    t2m_2000   = find_tif(year2000_dir, "t2m_anom_2000")

    required = [z500_2025, t2m_2025, z500_2000, t2m_2000]
    if all(p is not None for p in required):
        sz500_25 = turkey_mean(z500_2025)
        st2m_25  = turkey_mean(t2m_2025)
        sz500_00 = turkey_mean(z500_2000)
        st2m_00  = turkey_mean(t2m_2000)

        d_z500 = sz500_25["mean"] - sz500_00["mean"]
        d_t2m  = st2m_25["mean"] - st2m_00["mean"]

        print(f"\n  Z500 anomaly:  2025={sz500_25['mean']:+.1f}m   "
              f"2000={sz500_00['mean']:+.1f}m   "
              f"difference={d_z500:+.1f}m")
        print(f"  T2m  anomaly:  2025={st2m_25['mean']:+.2f}°C  "
              f"2000={st2m_00['mean']:+.2f}°C  "
              f"difference={d_t2m:+.2f}°C")

        if z250_2025 and z250_2000:
            sz250_25 = turkey_mean(z250_2025)
            sz250_00 = turkey_mean(z250_2000)
            d_z250 = sz250_25["mean"] - sz250_00["mean"]
            print(f"  Z250 anomaly:  2025={sz250_25['mean']:+.1f}m   "
                  f"2000={sz250_00['mean']:+.1f}m   "
                  f"difference={d_z250:+.1f}m")
            print(f"  Equivalent barotropic check: "
                  f"Z250/Z500 ratio 2025={sz250_25['mean']/sz500_25['mean']:.2f}  "
                  f"2000={sz250_00['mean']/sz500_00['mean']:.2f}")

        if t850_2025 and t850_2000:
            st850_25 = turkey_mean(t850_2025)
            st850_00 = turkey_mean(t850_2000)
            d_t850 = st850_25["mean"] - st850_00["mean"]
            print(f"  T850 anomaly:  2025={st850_25['mean']:+.2f}°C  "
                  f"2000={st850_00['mean']:+.2f}°C  "
                  f"difference={d_t850:+.2f}°C")

        print()
        # NOTE: Z500 (metres) and T2m (°C) are different units — comparing their
        # raw magnitudes is not meaningful. Use Z500 only as a circulation-strength
        # indicator (is it stronger or weaker in 2025 vs 2000), and T2m as the
        # actual surface-impact comparison.
        circulation_stronger_in_2000 = abs(sz500_00['mean']) > abs(sz500_25['mean'])

        if circulation_stronger_in_2000 and d_t2m > 0:
            print("  ✓ RESULT: WEAKER upper-level circulation in 2025 than 2000")
            print(f"    (|Z500| 2025={abs(sz500_25['mean']):.0f}m vs "
                  f"2000={abs(sz500_00['mean']):.0f}m)")
            print(f"    yet 2025 surface temperatures were {d_t2m:+.2f}°C higher.")
            print("    → Strong evidence of THERMODYNAMIC ENHANCEMENT: similar or")
            print("      weaker dynamical forcing produced a hotter surface response,")
            print("      consistent with a warmer background climate state.")
        elif not circulation_stronger_in_2000 and d_t2m > 0:
            print("  ~ RESULT: BOTH stronger circulation AND higher temperatures in 2025")
            print("    → Compound dynamical + thermodynamic forcing")
        else:
            print("  ? RESULT: Check data — pattern does not match expected direction")
    else:
        print("  Cannot compare — some files missing")
        for label, p in [("z500_2025", z500_2025), ("t2m_2025", t2m_2025),
                         ("z500_2000", z500_2000), ("t2m_2000", t2m_2000)]:
            print(f"    {label}: {'found' if p else 'NOT FOUND'}")


if __name__ == "__main__":
    main()
