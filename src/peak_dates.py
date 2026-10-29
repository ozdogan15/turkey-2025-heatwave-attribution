"""
Turkey 2025 Heatwave — Peak Date Analysis
==========================================
Uses CERRA daily Tmax across 190 stations to identify:
  1. The date of peak TX3d at each station
  2. How the peak propagated spatially across Turkey
  3. The regional peak window (for 500hPa analysis)
  4. Daily spatial coverage maps showing the heatwave progression

Inputs:
  CERRA_DIR/  — same folder of per-station CSVs used in the main pipeline
  (optional) station coordinates CSV with stn, lat, lon

Outputs:
  outputs_cerra/peak_dates.csv          — peak date + TX3d per station
  outputs_cerra/cerra_10_peak_date_map.png
  outputs_cerra/cerra_11_heatwave_progression.png
  outputs_cerra/cerra_12_daily_regional_2025.png
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CERRA_DIR   = "cerra_stations"
OUTPUT_DIR  = Path("outputs_cerra")
OUTPUT_DIR.mkdir(exist_ok=True)

FOCUS_YEAR  = 2025
JJA_MONTHS  = [6, 7, 8]
ROLLING_DAYS = 3

# Date window to examine for the peak
# (broad enough to capture the full event)
SEARCH_START = "2025-06-01"
SEARCH_END   = "2025-08-31"

# For the progression plot: show daily maps for this window
# Narrow this once you know the peak window
PROGRESSION_START = "2025-07-10"
PROGRESSION_END   = "2025-08-05"

# Percentile threshold for "heatwave day" at each station
# (above station's own 95th percentile of JJA 1985-2010)
HW_PERCENTILE = 95

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DAILY TMAX FOR 2025 FROM STATION FILES
# ─────────────────────────────────────────────────────────────────────────────

def load_station_data(cerra_dir):
    """
    Load all station CSVs, compute daily Tmax from sub-daily,
    return two DataFrames:
      daily_2025 : JJA 2025 daily Tmax per station
      daily_all  : all years daily Tmax (for baseline computation)
    """
    cerra_path = Path(cerra_dir)
    csv_files  = sorted(cerra_path.glob("*.csv"))
    print(f"Loading {len(csv_files)} station files...")

    records_2025 = []
    records_all  = []

    for csv_file in csv_files:
        stn = csv_file.stem

        try:
            df = pd.read_csv(csv_file)

            # Auto-detect datetime and temp columns
            cols = {c.lower(): c for c in df.columns}
            dt_col   = next((cols[c] for c in
                             ["datetime","time","date","timestamp"]
                             if c in cols), None)
            temp_col = next((cols[c] for c in
                             ["temp","temperature","t2m","value","tmax"]
                             if c in cols), None)

            if dt_col is None or temp_col is None:
                continue

            df[dt_col] = pd.to_datetime(df[dt_col])
            df["date"]  = df[dt_col].dt.date
            df["month"] = df[dt_col].dt.month
            df["year"]  = df[dt_col].dt.year

            # JJA only
            jja = df[df["month"].isin(JJA_MONTHS)].copy()

            # Daily max
            daily = (jja.groupby(["year","date"])[temp_col]
                     .max().reset_index()
                     .rename(columns={temp_col: "tmax"}))
            daily["date"]  = pd.to_datetime(daily["date"])
            daily["month"] = daily["date"].dt.month
            daily["stn"]   = stn

            records_all.append(daily)

            d25 = daily[daily["year"] == FOCUS_YEAR].copy()
            if len(d25):
                records_2025.append(d25)

        except Exception as e:
            print(f"  {stn}: ERROR — {e}")

    daily_all  = pd.concat(records_all,  ignore_index=True)
    daily_2025 = pd.concat(records_2025, ignore_index=True)

    print(f"  Loaded: {daily_all['stn'].nunique()} stations  "
          f"({daily_2025['stn'].nunique()} with 2025 data)")
    return daily_2025, daily_all


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMPUTE TX3d AND FIND PEAK DATE PER STATION
# ─────────────────────────────────────────────────────────────────────────────

def find_peak_dates(daily_2025, daily_all):
    """
    For each station:
      - Compute 3-day rolling mean of Tmax within JJA 2025
      - Find the date of the maximum 3-day mean (TX3d peak)
      - Compute the 95th percentile baseline (1985-2010)
      - Count heatwave days (above p95)
    """
    results = []

    for stn, grp_2025 in daily_2025.groupby("stn"):
        grp_2025 = grp_2025.sort_values("date").set_index("date")

        # Filter to search window
        mask = ((grp_2025.index >= pd.Timestamp(SEARCH_START)) &
                (grp_2025.index <= pd.Timestamp(SEARCH_END)))
        grp_w = grp_2025[mask]

        if len(grp_w) < 10:
            continue

        # 3-day rolling mean
        tx3d_roll = grp_w["tmax"].rolling(
            ROLLING_DAYS, min_periods=ROLLING_DAYS, center=True).mean()

        if tx3d_roll.dropna().empty:
            continue

        peak_date  = tx3d_roll.idxmax()
        peak_tx3d  = float(tx3d_roll.max())
        # Get tmax on the peak date directly
        if peak_date in grp_w.index:
            peak_tmax = float(grp_w.loc[peak_date, "tmax"])
        else:
            nearest = np.argmin(np.abs((grp_w.index - peak_date).total_seconds()))
            peak_tmax = float(grp_w["tmax"].iloc[nearest])

        # Baseline p95 from all years
        all_stn = daily_all[daily_all["stn"] == stn]
        baseline = all_stn[
            (all_stn["year"] >= 1985) &
            (all_stn["year"] <= 2010)]["tmax"]
        p95 = baseline.quantile(HW_PERCENTILE/100) if len(baseline) >= 20 \
              else np.nan

        # Heatwave days in 2025 JJA
        hw_days = int((grp_2025["tmax"] > p95).sum()) if not np.isnan(p95) \
                  else np.nan

        # TX3d anomaly above p95
        tx3d_anom = peak_tx3d - p95 if not np.isnan(p95) else np.nan

        results.append({
            "stn":        stn,
            "peak_date":  peak_date,
            "peak_doy":   peak_date.dayofyear,
            "peak_tx3d":  round(peak_tx3d, 2),
            "peak_tmax":  round(peak_tmax, 2),
            "p95":        round(p95, 2) if not np.isnan(p95) else np.nan,
            "tx3d_anom":  round(tx3d_anom, 2) if not np.isnan(tx3d_anom) \
                          else np.nan,
            "hw_days":    hw_days,
        })

    df = pd.DataFrame(results)

    # Summary
    print(f"\nPeak date analysis ({FOCUS_YEAR}):")
    print(f"  Stations analysed: {len(df)}")
    print(f"  Peak date range:   "
          f"{df['peak_date'].min().strftime('%d %b')} – "
          f"{df['peak_date'].max().strftime('%d %b')}")
    print(f"  Most common peak date: "
          f"{df['peak_date'].mode()[0].strftime('%d %b %Y')} "
          f"({(df['peak_date']==df['peak_date'].mode()[0]).sum()} stations)")
    print(f"\n  Peak date distribution:")
    date_counts = df["peak_date"].value_counts().sort_index()
    for date, count in date_counts.items():
        bar = "█" * count
        print(f"    {date.strftime('%d %b')}: {bar} ({count})")

    # Suggested 500hPa window
    peak_mode  = df["peak_date"].mode()[0]
    window_start = (peak_mode - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    window_end   = (peak_mode + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    print(f"\n  → Suggested 500hPa composite window: "
          f"{window_start} to {window_end}")
    print(f"    (centred on modal peak date ±2 days)")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. LOAD STATION COORDINATES
# ─────────────────────────────────────────────────────────────────────────────

def load_coords(peak_df, cerra_dir):
    """
    Try to extract lat/lon from the first row of each station CSV.
    Returns peak_df merged with lat/lon if available.
    """
    coords = []
    cerra_path = Path(cerra_dir)

    for stn in peak_df["stn"].unique():
        csv_file = cerra_path / f"{stn}.csv"
        if not csv_file.exists():
            continue
        try:
            row = pd.read_csv(csv_file, nrows=1)
            cols = {c.lower(): c for c in row.columns}
            lat_col = next((cols[c] for c in ["lat","latitude"] if c in cols), None)
            lon_col = next((cols[c] for c in ["lon","longitude","lng"] if c in cols), None)
            if lat_col and lon_col:
                coords.append({
                    "stn": stn,
                    "lat": float(row[lat_col].values[0]),
                    "lon": float(row[lon_col].values[0]),
                })
        except Exception:
            pass

    if coords:
        coords_df = pd.DataFrame(coords)
        peak_df   = peak_df.merge(coords_df, on="stn", how="left")
        n_with    = peak_df["lat"].notna().sum()
        print(f"  Coordinates found for {n_with}/{len(peak_df)} stations")
    else:
        print("  No lat/lon columns found in station CSVs — "
              "spatial maps will be skipped")
        peak_df["lat"] = np.nan
        peak_df["lon"] = np.nan

    return peak_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. DAILY REGIONAL TIME SERIES PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_daily_regional(daily_2025, peak_df):
    """
    Plot daily regional mean Tmax for JJA 2025
    with individual station lines and the peak window highlighted.
    """
    # Regional daily mean and percentiles
    regional = (daily_2025.groupby("date")["tmax"]
                .agg(mean="mean", p10=lambda x: x.quantile(0.1),
                     p90=lambda x: x.quantile(0.9))
                .reset_index())

    peak_mode  = peak_df["peak_date"].mode()[0]
    win_start  = peak_mode - pd.Timedelta(days=2)
    win_end    = peak_mode + pd.Timedelta(days=2)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"Turkey 2025 JJA Heatwave — Daily Temperature Profile\n"
                 f"CERRA Reanalysis, {daily_2025['stn'].nunique()} stations",
                 fontsize=12, fontweight="bold")

    # Top: individual stations (grey) + regional mean
    ax = axes[0]
    for _, grp in daily_2025.groupby("stn"):
        grp = grp.sort_values("date")
        ax.plot(grp["date"], grp["tmax"],
                color="lightgrey", linewidth=0.4, alpha=0.4)

    ax.plot(regional["date"], regional["mean"],
            color="#d62728", linewidth=2.5, label="Regional mean", zorder=4)
    ax.fill_between(regional["date"], regional["p10"], regional["p90"],
                    color="#d62728", alpha=0.12, label="10th–90th pctile")

    # Highlight peak window
    ax.axvspan(win_start, win_end, color="orange", alpha=0.25,
               label=f"Peak window ({win_start.strftime('%d')}-"
                     f"{win_end.strftime('%d %b')})")
    ax.axvline(peak_mode, color="orange", linewidth=2,
               linestyle="--", zorder=5)

    ax.set_ylabel("Daily Tmax (°C)")
    ax.set_title("Daily Tmax — All Stations + Regional Mean")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # Bottom: TX3d rolling mean of regional average
    tx3d_regional = (regional.set_index("date")["mean"]
                     .rolling(ROLLING_DAYS, center=True, min_periods=ROLLING_DAYS)
                     .mean())

    ax2 = axes[1]
    ax2.plot(tx3d_regional.index, tx3d_regional.values,
             color="#2271b3", linewidth=2.5, label="Regional TX3d")
    ax2.axvspan(win_start, win_end, color="orange", alpha=0.25)
    ax2.axvline(peak_mode, color="orange", linewidth=2, linestyle="--")

    # Mark the peak
    peak_val = float(tx3d_regional.max())
    peak_dt  = tx3d_regional.idxmax()
    ax2.scatter([peak_dt], [peak_val], color="red", s=100, zorder=5,
                label=f"Regional TX3d peak: {peak_val:.1f}°C "
                      f"({peak_dt.strftime('%d %b')})")

    ax2.set_ylabel("3-day rolling mean Tmax (°C)")
    ax2.set_title("Regional TX3d (3-day running mean)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_12_daily_regional_2025.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. SPATIAL MAP OF PEAK DATES
# ─────────────────────────────────────────────────────────────────────────────

def plot_peak_date_map(peak_df):
    """
    Scatter map coloured by peak TX3d date at each station.
    Shows whether the heatwave arrived earlier in the south/east
    and later in the north/west (or vice versa).
    """
    if peak_df["lat"].isna().all():
        print("  Skipping peak date map — no coordinates")
        return

    df = peak_df.dropna(subset=["lat","lon","peak_date"]).copy()

    # Convert peak_date to numeric (day of year) for colour mapping
    df["peak_doy"] = df["peak_date"].dt.dayofyear
    doy_min = df["peak_doy"].min()
    doy_max = df["peak_doy"].max()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Turkey 2025 Heatwave — Spatial Analysis of Peak Dates\n"
                 f"CERRA {df['stn'].nunique()} stations",
                 fontsize=11, fontweight="bold")

    # Left: peak date map
    ax = axes[0]
    cmap = plt.cm.RdYlBu_r
    norm = mcolors.Normalize(vmin=doy_min, vmax=doy_max)
    sc   = ax.scatter(df["lon"], df["lat"],
                      c=df["peak_doy"], cmap=cmap, norm=norm,
                      s=50, alpha=0.85,
                      edgecolors="white", linewidths=0.4)

    # Custom colorbar with date labels
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label("Peak TX3d date")
    tick_doys = range(doy_min, doy_max+1,
                      max(1, (doy_max-doy_min)//6))
    cbar.set_ticks(list(tick_doys))
    cbar.set_ticklabels([
        (pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(d)-1)).strftime("%d %b")
        for d in tick_doys
    ])

    ax.set_xlim(25.5, 45.0); ax.set_ylim(35.5, 43.0)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Peak TX3d Date by Station")
    ax.grid(alpha=0.3)

    # Right: peak TX3d intensity map
    ax2 = axes[1]
    vmin = df["peak_tx3d"].quantile(0.05)
    vmax = df["peak_tx3d"].quantile(0.95)
    sc2  = ax2.scatter(df["lon"], df["lat"],
                       c=df["peak_tx3d"],
                       cmap="YlOrRd", vmin=vmin, vmax=vmax,
                       s=50, alpha=0.85,
                       edgecolors="white", linewidths=0.4)
    plt.colorbar(sc2, ax=ax2, label="Peak TX3d (°C)", shrink=0.8)
    ax2.set_xlim(25.5, 45.0); ax2.set_ylim(35.5, 43.0)
    ax2.set_xlabel("Longitude"); ax2.set_ylabel("Latitude")
    ax2.set_title("Peak TX3d Intensity")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_10_peak_date_map.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. HEATWAVE PROGRESSION PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_progression(daily_2025, peak_df):
    """
    For each day in PROGRESSION_START–PROGRESSION_END, show how many
    stations are in heatwave conditions (above their p95).
    Also show the fraction of Turkey affected each day.
    """
    df = daily_2025.copy()
    df = df[(df["date"] >= pd.Timestamp(PROGRESSION_START)) &
            (df["date"] <= pd.Timestamp(PROGRESSION_END))].copy()

    # Merge p95 per station
    p95_map = peak_df.set_index("stn")["p95"].to_dict()
    df["p95"]    = df["stn"].map(p95_map)
    df["in_hw"]  = df["tmax"] > df["p95"]

    daily_hw = (df.groupby("date")
                .agg(n_hw=("in_hw","sum"),
                     n_total=("stn","count"),
                     mean_tmax=("tmax","mean"))
                .reset_index())
    daily_hw["pct_hw"] = 100 * daily_hw["n_hw"] / daily_hw["n_total"]

    peak_mode = peak_df["peak_date"].mode()[0]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Turkey 2025 Heatwave Progression\n"
                 "Fraction of CERRA stations in heatwave conditions (above local p95)",
                 fontsize=11, fontweight="bold")

    ax = axes[0]
    ax.fill_between(daily_hw["date"], daily_hw["pct_hw"],
                    color="#d62728", alpha=0.7)
    ax.plot(daily_hw["date"], daily_hw["pct_hw"],
            color="#d62728", linewidth=1.5)
    ax.axvline(peak_mode, color="black", linewidth=1.5,
               linestyle="--", label=f"Modal peak {peak_mode.strftime('%d %b')}")
    ax.axhline(50, color="grey", linewidth=0.8, linestyle=":",
               label="50% of stations")
    ax.set_ylabel("Stations in heatwave (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Fraction of Turkey in Heatwave Conditions")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(daily_hw["date"], daily_hw["mean_tmax"],
             color="#2271b3", linewidth=2)
    ax2.axvline(peak_mode, color="black", linewidth=1.5, linestyle="--")
    ax2.set_ylabel("Regional mean Tmax (°C)")
    ax2.set_title("Regional Mean Daily Tmax")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = OUTPUT_DIR / "cerra_11_heatwave_progression.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Turkey 2025 Heatwave — Peak Date Analysis")
    print("=" * 60)

    # Load data
    daily_2025, daily_all = load_station_data(CERRA_DIR)

    # Find peak dates
    peak_df = find_peak_dates(daily_2025, daily_all)

    # Load coordinates
    peak_df = load_coords(peak_df, CERRA_DIR)

    # Plots
    print("\n── Generating plots ────────────────────────────────────────")
    plot_daily_regional(daily_2025, peak_df)
    plot_peak_date_map(peak_df)
    plot_progression(daily_2025, peak_df)

    # Save
    out = OUTPUT_DIR / "peak_dates.csv"
    peak_df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

    # Final recommendation for 500hPa script
    peak_mode  = peak_df["peak_date"].mode()[0]
    win_start  = (peak_mode - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    win_end    = (peak_mode + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    print(f"\n{'='*60}")
    print(f"UPDATE YOUR 500hPa GEE SCRIPT WITH:")
    print(f"  var PEAK_START = '{win_start}';")
    print(f"  var PEAK_END   = '{win_end}';")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
