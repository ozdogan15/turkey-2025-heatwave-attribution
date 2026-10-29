# gee/ — Google Earth Engine extraction scripts

These are JavaScript files for the **Google Earth Engine (GEE) Code Editor**
(https://code.earthengine.google.com). They do **not** run in the local Python
environment: a user pastes each into the Code Editor under their own (free) GEE
account, runs it, and exports the result to Google Drive. The repository already
ships the **outputs** of these steps under `../data/`, so the rest of the
analysis reproduces without Earth Engine — these scripts are provided for full
transparency and so the extractions can be re-run or extended.

## Scripts

### `nexgddp_cmip6_export.js`
Extracts, for each of 16 NEX-GDDP-CMIP6 models, the annual Turkey-mean TX3d
(JJA max of the 3-day running mean of daily `tasmax`) and the model global-mean
GMST, 1950–2100 (historical + SSP2-4.5). Outputs one CSV per model
(`model, scenario, year, tx3d, gmst`) → shipped as `../data/cmip6/cmip6_tx3d_*.csv`.
Collection: `NASA/GDDP-CMIP6`. One realization per model (see data/README.md).

### `eddy_height_export.js`
Extracts the zonal-mean-removed (eddy) 500 hPa and 250 hPa geopotential height
anomalies for the July-2000 period and the two 2025 pulses, relative to the
1991–2020 JJA climatology → `../data/merra2_composites/EDDY_HEIGHT/`.

### `merra2_synoptic_export.js` — PARTIAL EXAMPLE
This script is included as a **worked example** of the MERRA-2 synoptic
extraction, but as provided it exports only the **500 hPa height (H500) and 2 m
temperature (T2M)** fields. The full synoptic composite (Figure 7) additionally
uses **250 hPa height (H250), 850 hPa temperature (T850), and 850 hPa meridional
wind (V850)** — from which the v'T' meridional eddy heat flux is formed.

The full set of fields is drawn from the MERRA-2 single-level and 3-D
assimilated products in Earth Engine:

- `H500`, `H250`  — geopotential height at 500/250 hPa
- `T850`          — temperature at 850 hPa
- `T2M`           — 2 m air temperature (single-level `slv` / `MERRA-2/slv`)
- `V850`          — meridional wind at 850 hPa (used with T850 for v'T')

To regenerate the complete composite set, extend `merra2_synoptic_export.js` to
export H250/T850/V850 over the same region, dates, and 1991–2020 JJA climatology,
following the H500/T2M pattern already in the script. The pre-computed GeoTIFFs
for all five fields are shipped under `../data/merra2_composites/` so this
extension is **not required** to reproduce Figures 7 and 9.

## Authentication

Running any of these requires signing in to Earth Engine in the Code Editor;
no API key is stored in this repository. Exports land in the user's Google
Drive; download them into the matching `../data/` subfolder to feed the local
figure scripts.
