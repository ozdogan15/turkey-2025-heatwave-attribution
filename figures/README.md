# figures/ — final plotting scripts

Each script regenerates one manuscript figure. Run them from the **repository
root** (paths are relative to it), e.g. `python figures/plot_figure3.py`.

| Manuscript figure | Script | Inputs |
|---|---|---|
| Fig 3 — interannual trends | `plot_figure3.py` | `../data/regional_indices/*.csv` (GSOD = `gsod_fixed90.csv`) |
| Fig 4 — spatial TX3d of the 2025 event | `plot_figure4.py` | GSOD station TX3d |
| Fig 5 — non-stationary GEV return-level curves | `plot_figure5.py` | saved GEV params + bootstrap |
| Fig 6 — station-level attribution (4 panels) | `plot_figure6.py` | `cerra_station_attribution` output + station coords |
| Fig 7 — multi-level synoptic composite (5×3) | `plot_figure7.py` | `../data/merra2_composites/` + `synoptic_helpers.py` |
| Fig 8 — eddy geopotential height | `plot_figure8.py` | `../data/merra2_composites/EDDY_HEIGHT/` |
| Fig 9 — CMIP6 alpha vs observations | `plot_figure9.py` | `../data/cmip6/cmip6_alpha_*_fits.csv` |

`synoptic_helpers.py` is a helper module imported by `plot_figure7.py` (GeoTIFF
reading, map styling, Turkey outline). Its `find_tif` uses exact-prefix matching
so that a `t850` lookup does not also match `vt850`.

## Example commands

```bash
# Fig 3 (interannual trends; the GSOD panel uses the fixed 41-station network,
# so it matches Table 1 / Section 4.1: +0.45 °C/dec, p<0.001, 2025 = 38.6 °C):
python figures/plot_figure3.py \
    --gsod  data/regional_indices/gsod_fixed90.csv \
    --cerra data/regional_indices/cerra.csv \
    --cpc   data/regional_indices/cpc.csv \
    --show-p --out figure3_tx3d_panels.png

# Fig 7 (5x3 synoptic composite, annotated):
python figures/plot_figure7.py          # -> figure7_synoptic_5x3_annotated.png

# Fig 8 (eddy height; default --root points at the shipped composites):
python figures/plot_figure8.py --out figure8_eddy_height.png

# Fig 9 (CMIP6 alpha comparison):
python figures/plot_figure9.py \
    --primary   data/cmip6/cmip6_alpha_1980_2025_fits.csv \
    --secondary data/cmip6/cmip6_alpha_fits.csv \
    --obs "CERRA=1.89" "GSOD=1.91" "CPC=2.89" \
    --out figure9_alpha_comparison.png
```

## Figures 1 and 2 — not included (by design)

Generators for **Figure 1** (GSOD station locations) and **Figure 2** (daily
multi-level synoptic anomalies) are intentionally omitted: the working-folder
scripts that resembled them (`turkey_make_station_maps.py`,
`turkey_circulation_figures.py`) produce *other* figures (station-attribution
maps; superseded per-pulse composites with stale numbering) and were **not
verified to reproduce the current manuscript Figures 1–2**. Rather than ship a
script that misrepresents the published figure, they are left out. The
underlying data to build them are present (station coordinates; the MERRA-2
daily series), so a verified generator can be added later.
