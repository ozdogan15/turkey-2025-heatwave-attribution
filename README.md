# Attribution of the 2025 Turkey Summer Heatwave to Anthropogenic Climate Change

Analysis code and derived data for:

> Özdoğan, M., Türkeş, M., and Alexander, G. A. (2026). Unprecedented Heat in Turkey:
> Attribution of the 2025 Summer Heatwave to Anthropogenic Climate Change.
> *Environmental Research: Climate* (accepted, in press). DOI: forthcoming

This repository provides the code and derived datasets needed to reproduce the
attribution analysis, figures, and tables in the paper.

---

## What this repository contains

- **`src/`** — the Python analysis pipeline: non-stationary GEV attribution,
  bootstrap uncertainty, the ERA5-Land-assisted homogeneity correction, the
  station-level analysis, the CMIP6 comparison, and the table builders.
- **`figures/`** — the plotting scripts that generate Figures 3–9.
- **`gee/`** — Google Earth Engine (JavaScript) scripts for the satellite /
  reanalysis extractions (NEX-GDDP-CMIP6 and MERRA-2).
- **`data/`** — the *derived* intermediate datasets used by the analysis
  (regional TX3d indices, the GMST covariate, the CMIP6 model series, and the
  MERRA-2 synoptic composites). See `data/README.md` for the source of each.
- **`results/`** — the final table values and summary CSVs.

---

## Reproducibility: what runs where

This analysis draws on large external datasets and on cloud-based extraction, so
it is **not** a single one-button rebuild. The repository is organized so that
each stage can be reproduced, with the boundaries stated honestly:

**1. Runs locally, from the data included here (the attribution core).**
The GEV attribution, the bootstrap, the station-level analysis, and all figures
and tables run directly from the derived CSVs and GeoTIFFs in `data/`, using the
Python environment in `environment.yml`. This is the part a reader is most likely
to want to reproduce, and it is fully self-contained — see **Quick reproduction**
below.

**2. Requires Google Earth Engine (the extractions).**
The CMIP6 (NEX-GDDP) and MERRA-2 fields were extracted in Google Earth Engine.
The scripts in `gee/` are run in the user's own Earth Engine account (not
locally); they regenerate the derived CSVs and GeoTIFFs that `data/` already
provides. A free Earth Engine account is required to re-run these.

**3. Requires downloading the raw source archives (optional, for full rebuild).**
The raw station and reanalysis data (GSOD, CERRA, CPC, Berkeley Earth GMST,
ERA5-Land) are large and externally hosted. We ship the *derived* products
(regional indices, homogeneity-corrected series, composites) rather than the raw
archives; `data/README.md` gives the download location and access terms for each
raw dataset for anyone wishing to rebuild from scratch.

---

## Quick reproduction (reproduces Table 1)

```bash
# 1. Create the environment
conda env create -f environment.yml
conda activate turkey2025

# 2. Reproduce the Table 1 attribution from the included regional-index CSVs
python src/stage2_attribution.py
```

`src/stage2_attribution.py` fits the non-stationary GEV (2,000-sample bootstrap)
to the bundled `data/regional_indices/*.csv` and prints, for each dataset, the
GEV sensitivity α, the intensity shift, and the factual/counterfactual return
periods. **The primary GSOD index is the fixed network** — the 41 stations with
≥90% completeness over 1980–2025 — shipped as
`data/regional_indices/gsod_fixed90.csv`; fitting it gives **α = 1.91**. To run a
single dataset: `python src/stage2_attribution.py --index
data/regional_indices/cerra.csv --label CERRA`.

This reproduces the Table 1 attribution results:

| Dataset | GEV α (°C per °C GMST) | Intensity shift ΔT (°C) | Counterfactual return period |
|---|---|---|---|
| GSOD (fixed network, 41 stn) | 1.91 [1.11, 2.79] | +3.1 [+2.2, +4.0] | > 9,999 yr |
| CERRA | 1.89 [1.01, 2.87] | +3.1 [+1.6, +4.6] | > 9,999 yr |
| CPC | 2.89 [2.19, 3.78] | +4.7 [+3.5, +6.1] | > 9,999 yr |

Brackets are 95% bootstrap confidence intervals. **Every value in Table 1 — α,
the factual and counterfactual return periods, the probability ratio, the
intensity shift, and all of their CIs — reproduces the published paper exactly
from the bundled CSVs** (verified with the full 2,000-sample bootstrap).

The intensity-shift CI is evaluated with each dataset's published convention: a
fixed event probability for GSOD and a per-bootstrap event probability for CERRA
and CPC (the conventions their respective pipeline scripts use). `stage2_attribution.py`
applies the correct convention per dataset automatically; the flag
`--dt-ci-mode {fixed,per-resample}` overrides it. (All point estimates are
identical under either convention; only the ΔT CI bounds differ.)

The full, growing GSOD network (37 → 74 stations) gives α = 2.60 and ΔT = +4.2 °C;
the fixed-network index is the primary analysis (paper, Section 4.2.1), because it
removes a network-growth warm bias.

GMST is rebased to an 1850–1900 pre-industrial baseline (offset Δ = +0.306 °C
from the Berkeley Earth 1951–1980 reference). Bootstrap fits constrain the GEV
shape parameter to −1 ≤ ξ ≤ 0.5, with a Gumbel restart where the default
initialization is infeasible; all 2,000 refits converge.

### Full rebuild from the raw archives (optional)

To rebuild the regional indices from the raw station/reanalysis data (not
shipped — see `data/README.md`) rather than from the bundled CSVs, use the
pipeline scripts in `src/`: `gmst_covariate.py` (rebased GMST),
`build_sensitivity_inputs.py` (the fixed-network GSOD index that yields α = 1.91),
`cerra_pipeline.py` and `cpc_pipeline.py` (CERRA/CPC indices), then
`build_tables.py`. These require the raw archives in place and a free Earth
Engine account for the CMIP6/MERRA-2 extractions.

---

## Method summary

- **Event metric:** annual JJA maximum of the 3-day running mean of daily maximum
  temperature (TX3d).
- **Attribution:** non-stationary GEV with the location parameter linear in GMST;
  factual (2025) vs. pre-industrial (GMST = 0, 1850–1900) counterfactual.
- **Datasets:** GSOD stations (homogeneity-corrected, fixed network), CERRA
  reanalysis, CPC gridded observations.
- **Uncertainty:** 2,000-sample non-parametric bootstrap.
- **Model comparison:** 16 CMIP6 models from NEX-GDDP-CMIP6.
- **Dynamics:** MERRA-2 synoptic composites and eddy geopotential-height analysis.

Full methods are in the paper (Sections 2–3).

---

## Data sources

| Dataset | Source | Role |
|---|---|---|
| GSOD | NOAA/NCEI | Station observations |
| CERRA | Copernicus Climate Data Store | Regional reanalysis |
| CPC Global Temperature | NOAA/PSL | Gridded observations |
| Berkeley Earth Land+Ocean | Berkeley Earth | GMST covariate |
| MERRA-2 | NASA GMAO (via Google Earth Engine) | Synoptic diagnostics |
| NEX-GDDP-CMIP6 | NASA (via Google Earth Engine) | Climate-model comparison |
| ERA5-Land | Copernicus Climate Data Store | Homogeneity reference |

See `data/README.md` for access URLs and licensing of each raw dataset.

---

## Environment

Python 3.11; dependencies pinned in `environment.yml`
(numpy, scipy, pandas, matplotlib, rasterio, openpyxl; cartopy and cmocean for
the maps). The attribution core (`src/stage2_attribution.py`) needs only numpy,
scipy, and pandas.

## Citation

If you use this code or data, please cite the paper above. The archived release
of this repository will be deposited at Zenodo on publication (DOI forthcoming).

## License

Code: MIT (see `LICENSE`). Derived data: CC-BY 4.0. Raw source datasets retain
their original licenses — see `data/README.md`.

## Contact

Mutlu Özdoğan — ozdogan@wisc.edu
