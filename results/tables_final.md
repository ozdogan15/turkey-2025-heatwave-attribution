# Final Tables 1–4 — 2025 Turkey heatwave attribution

Regenerated from the bounded (xi >= -1) runs; summary data in `results/summary_xibound.csv`. Reproduce Tables 1–2 with `python src/stage2_attribution.py`.

# FINAL Tables 1–2 (oct2026: rebased GMST, bootstrap fixes, ξ ≥ −1 bound, fixed-network GSOD)
Source: results/summary_xibound.csv. All 2,000 bootstrap refits converged in every run.
All GEV fits use the ξ ≥ −1 bound (the GEV likelihood is unbounded for ξ < −1, so no MLE exists there). Point estimates are byte-identical to the unbounded runs; only the bootstrap CIs differ.
GSOD columns now use the fixed network (41 stations with a valid TX3d in ≥90% of 1980–2025).

## Table 1. Attribution of the 2025 TX3d event: non-stationary GEV with GMST (rel. 1850–1900) as location covariate

| Metric | GSOD ᵉ | CERRA | CPC |
|---|---|---|---|
| Record period | 1980–2025 | 1985–2025 | 1979–2025 |
| Stations | 41 | 190 | 173 |
| 2025 TX3d (°C) | 38.6 | 37.8 | 38.9 |
| GMST 2025, factual (°C rel. 1850–1900) ᵃ | 1.62 | 1.62 | 1.62 |
| GEV α (°C per °C GMST) | 1.91 [1.11, 2.79] | 1.89 [1.01, 2.87] | 2.89 [2.19, 3.78] |
| ΔAIC | 13.4 | 10.9 | 27.7 |
| RP factual (yr) | 10 [4–77] | 7 [2–28] | 8 [3–34] |
| RP counterfactual (yr) ᵇ | >9,999 [72–>9,999] | >9,999 [60–>9,999] | >9,999 [218–>9,999] |
| Probability ratio ᶜ | >964 [5–>9,999] | >1,470 [5–>9,999] | >1,250 [22–>3,330] |
| Intensity shift (°C) | +3.1 [+2.2, +4.0] | +3.1 [+1.6, +4.6] | +4.7 [+3.5, +6.1] |
| *Robustness: 4-yr smoothed GMST (2025 = 1.50 °C)* ᵈ | | | |
| GEV α | 2.01 [1.02, 3.17] | 2.02 [0.93, 3.43] | 3.11 [2.16, 4.18] |
| ΔAIC | 11.8 | 10.0 | 26.0 |
| RP factual (yr) | 12 [4–196] | 7 [2–31] | 9 [3–75] |
| RP counterfactual (yr) | >9,999 [67–>9,999] | >9,999 [26–>9,999] | >9,999 [147–>9,999] |
| Probability ratio | >840 [4–>9,999] | >1,330 [3–>9,999] | >1,110 [8–>3,230] |
| Intensity shift (°C) | +3.0 [+2.0, +4.2] | +3.0 [+1.4, +5.2] | +4.7 [+3.3, +6.3] |

Brackets: 95% bootstrap CIs (2,000 resamples; all refits converged; GEV ξ bounded at −1).

ᵃ Berkeley Earth Land+Ocean annual GMST rebased from 1951–1980 to 1850–1900 by Δ = +0.306 °C (mean 1850–1900 anomaly in the same file). The series ends in 2024; the 2024 value is carried forward to 2025. Counterfactual GMST = 0 (1850–1900).
ᵇ Return periods ≥10,000 yr are reported as >9,999; they lie far beyond the 41–47-yr records and are not quantified.
ᶜ When the counterfactual RP reaches the 10,000-yr cap, PR is reported as a lower bound, 10,000 / RP factual, rounded down to 3 significant figures. The CPC upper CI bound is limited by the same cap.
ᵈ Trailing 4-yr running mean of the rebased GMST covariate (years t−3…t); TX3d block maxima unchanged. A 5-yr mean gives the same conclusions (Supplementary).
ᵉ Fixed network: the 41 homogeneity-corrected stations with a valid TX3d in ≥90% of 1980–2025 (34–41 stations per year). The full, growing network (37 → 74 stations) gives α = 2.60 [1.87, 3.49], ΔT = +4.2 [+3.4, +5.1] °C, RP factual 7 [3–35] yr; the difference reflects a network-composition drift of +0.15 °C/decade (later-added stations are warmer). A strictly complete 27-station subset gives α = 1.87, ΔT = +3.0 °C.

## Table 2. Sensitivity of the GSOD attribution to homogeneity correction (fixed network, rebased GMST)

| Metric | GSOD (uncorrected) | GSOD (corrected) |
|---|---|---|
| Stations | 41 | 41 |
| Record length (years) | 46 | 46 |
| 2025 event value (°C) | 38.6 | 38.6 |
| GEV α (°C per °C GMST) | 2.30 [1.55, 3.16] | 1.91 [1.11, 2.79] |
| GEV σ | 0.85 | 0.84 |
| GEV ξ | −0.11 | −0.12 |
| ΔAIC | 18.7 | 13.4 |
| RP factual (yr) | 8 [3–40] | 10 [4–77] |
| RP counterfactual (yr) | >9,999 [80–>9,999] | >9,999 [72–>9,999] |
| Probability ratio | >1,180 [8–>9,999] | >964 [5–>9,999] |
| Intensity shift (°C) | +3.7 [+2.9, +4.6] | +3.1 [+2.2, +4.0] |
| *4-yr smoothed GMST:* α / ΔT (°C) | 2.46 [1.52, 3.59] / +3.7 [+2.7, +4.8] | 2.01 [1.02, 3.17] / +3.0 [+2.0, +4.2] |

All 2,000 bootstrap refits converged. Same 41 stations and station-years in both columns; the homogeneity correction shifts only pre-breakpoint years, so the 2025 value is identical. Footnotes ᵃ–ᵈ of Table 1 apply.

## Composition sensitivity (GSOD, rebased annual GMST)

| Network | Stations | α | ΔAIC | RP factual | PR | ΔT (°C) |
|---|---|---|---|---|---|---|
| **Fixed ≥90% (primary)** | 41 | 1.91 [1.11, 2.79] | 13.4 | 10 [4–77] | >964 [5–>9,999] | +3.1 [+2.2, +4.0] |
| Fixed 100% | 27 | 1.87 [1.04, 2.72] | 13.4 | 10 [4–56] | >1,000 [5–>9,999] | +3.0 [+2.2, +3.9] |
| Full (growing) network | 37 → 74 | 2.60 [1.87, 3.49] | 22.7 | 7 [3–35] | >1,460 [16–>9,999] | +4.2 [+3.4, +5.1] |
| Full network, uncorrected | 37 → 74 | 2.99 [2.28, 3.87] | 27.4 | 6 [2–23] | >1,770 [21–>9,999] | +4.8 [+4.0, +5.7] |


## Table 4. CMIP6 (NEX-GDDP) vs observed warming sensitivity alpha (degC per degC GMST)

| Source | alpha | Notes |
|---|---|---|
| CMIP6, full transient (16 models) | 1.53 [1.32–1.69]; range 1.31–1.76 | ensemble median [5th–95th] |
| CMIP6, historical / 1980–2025 (16 models) | 1.66 [0.90–2.34]; range 0.73–2.79 | observation-matched window |
| CERRA (reanalysis) | 1.89 | regional |
| GSOD (stations, fixed network) | 1.91 | regional |
| CPC (gridded observations) | 2.89 | regional |

Reproduce with `src/cmip6_alpha_validation.py` (fits) and `figures/plot_figure8.py`.

## Table 3 (synoptic) — note

Table 3 (domain-mean MERRA-2 anomalies for the 2025 pulses and the 2000
comparison) is produced by `src/geotiff_stats.py` from
`data/merra2_composites/`; see the paper for the tabulated values.
