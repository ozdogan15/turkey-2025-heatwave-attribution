# data/ — derived intermediate products and their sources

This repository ships **derived intermediate data**, not the raw source
archives. Each subfolder below lists what is included, how it was derived, and
where to obtain the underlying raw data. Derived products are released under
CC-BY-4.0 (see ../LICENSE); raw data remain subject to their providers' terms.

## regional_indices/

Regional TX3d index per dataset, one row per year:

| column | meaning |
|---|---|
| `year` | calendar year |
| `value` (or `tx3d`) | network-mean annual JJA maximum of the 3-day running mean of daily Tmax (degC) |
| `gmst` | Berkeley Earth annual GMST **rebased to 1850–1900** (degC; see gmst/) |

Files:
- `gsod_fixed90.csv` — **primary GSOD index**: the 41 homogeneity-corrected
  stations with a valid TX3d in >=90% of 1980–2025 (built by
  `src/build_sensitivity_inputs.py`, then merged with rebased GMST). Fitting this
  reproduces Table 1's GSOD alpha = 1.91.
- `cerra.csv`, `cpc.csv` — CERRA (1985–2025) and CPC (1979–2025) regional indices.
- `gsod_full.csv` — the full, growing GSOD network (37→74 stations; Table 1 footnote).
- `gsod_uncorrected_fixed90.csv` — uncorrected GSOD fixed network (Table 2).

**Raw sources:** GSOD daily station data — NOAA/NCEI
(https://www.ncei.noaa.gov/products/global-summary-of-the-day). CERRA regional
reanalysis — Copernicus Climate Data Store
(https://cds.climate.copernicus.eu, dataset `reanalysis-cerra-single-levels`).
CPC Global Daily Temperature — NOAA Physical Sciences Laboratory
(https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html). The TX3d index is
computed per station/grid-cell, then network-averaged, by the `src/*_pipeline.py`
scripts.

## gmst/

- `Land_and_Ocean_summary.txt` — Berkeley Earth Land+Ocean annual anomaly series
  (Jan-2025 release), relative to a **1951–1980** baseline. Source:
  https://berkeleyearth.org/data/ ("Global Monthly/Annual, Land+Ocean").
- `gmst_rebased_1850-1900_annual.csv` — the same series **rebased to 1850–1900**.

**Delta = +0.306 degC derivation:** the mean Berkeley annual anomaly over
1850–1900 is -0.306 degC (relative to 1951–1980); adding Delta = +0.306 to every
year rebases the series to a 1850–1900 pre-industrial baseline. On this baseline
the 2024 anomaly is +1.62 degC, consistent with the WMO assessment
(1.55 ± 0.13 degC). The Berkeley series ends in 2024; the 2024 value is carried
forward as the 2025 covariate (see the paper, Section 2.4). The rebasing is done
by `src/gmst_covariate.py`.

## cmip6/

- `cmip6_tx3d_<MODEL>_ssp245.csv` — 16 NEX-GDDP-CMIP6 models, annual Turkey-mean
  TX3d and model GMST (1950–2100, historical + SSP2-4.5). Columns:
  `model, scenario, year, tx3d, gmst`.
- `cmip6_alpha_1980_2025_fits.csv`, `cmip6_alpha_fits.csv`,
  `cmip6_alpha_histonly_fits.csv` — per-model fitted GEV alpha over, respectively,
  the observation-matched 1980–2025 window, the full 1950–2100 transient, and the
  CMIP6 historical period; produced by `src/cmip6_alpha_validation.py` and read by
  `figures/plot_figure8.py`.

**Ensemble members** (as distributed in NEX-GDDP-CMIP6): r1i1p1f1 for 13 models;
r1i1p1f2 for CNRM-CM6-1 and UKESM1-0-LL; r3i1p1f1 for FGOALS-g3.

**Raw source:** NEX-GDDP-CMIP6, extracted via Google Earth Engine
(`NASA/GDDP-CMIP6`) with `gee/nexgddp_cmip6_export.js`. See gee/README.md.

## merra2_composites/

MERRA-2 anomaly GeoTIFFs relative to the 1991–2020 JJA climatology, for the
July-2000 comparison period and the two 2025 pulses. Used by
`figures/plot_figure7.py` (5×3 synoptic composite) and `figures/plot_figure9.py`
(eddy height).

- `MERRA2_Synoptic_Pulse1/`, `MERRA2_Synoptic_Pulse2/` — `z500`, `z250`, `t850`,
  `t2m`, `vt850` anomalies for 2000_peak and the 2025 pulse dates.
- `EDDY_HEIGHT/` — zonal-mean-removed `eddy_z500`, `eddy_z250` anomalies.

**Raw source:** NASA MERRA-2 (`NASA/MERRA-2/...` in Earth Engine), extracted with
`gee/merra2_synoptic_export.js` / `gee/eddy_height_export.js`. See gee/README.md.

## Not included

Per the repository scope, the following are intentionally excluded (externally
sourced, large, or superseded): raw GSOD/CERRA/CPC/ERA5-Land archives, the
`*_v1_ORIGINAL` pre-revision outputs, the manuscript `.docx`, and working
scratch files. The access links above let a user rebuild the derived products
from scratch with the `src/` pipeline.
