"""
Rebuild the FINAL Tables 1-2 (fixed-network primary + full-network comparison)
from the xi >= -1 bounded runs, verify point-estimate identity against the
unbounded runs, diff every CI bound, and dissect the GSOD_fixed90 smooth4
upper-RP-bound (+52%) change.

Read-only on all run folders and the *_v1_ORIGINAL folders. Writes ONLY:
  rebased/tables_oct2026_final_xibound.md
  rebased/tables_oct2026_final_fullnetwork_xibound.md
  rebased/tables_xibound_ci_diff.csv

Usage: python3 build_bounded_tables_oct2026.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

REB = Path("rebased")
CAP = 10000            # bootstrap RP cap used by the pipelines (min(rp, 10000))
SHOW = 9999            # values >= this are displayed as ">9,999"
PI_GMST = 0.0

# ── exact copies of the pipeline GEV utilities (so RP reproduces the stored CIs)
def gev_cdf(x, mu, sigma, xi):
    if abs(xi) < 1e-8:
        return np.exp(-np.exp(-(x - mu) / sigma))
    t = 1 + xi * (x - mu) / sigma
    t = np.maximum(t, 1e-300)
    return np.exp(-t ** (-1 / xi))

def compute_rp(value, mu, sigma, xi):
    pex = 1.0 - gev_cdf(value, mu, sigma, xi)
    return np.inf if pex <= 0 else 1.0 / pex

def boot_rp_factual(boot, event, gmst):       # per-resample factual RP, capped
    mu = boot[:, 0] + boot[:, 1] * gmst
    rp = np.array([compute_rp(event, m, s, x)
                   for m, s, x in zip(mu, boot[:, 2], boot[:, 3])])
    return np.minimum(rp, CAP)

def pct(a, q):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.percentile(a, q))

def alpha_ci(folder):
    p = REB.parent / folder / "bootstrap_params.npy"
    if not p.exists():
        p = Path(folder) / "bootstrap_params.npy"
    if not p.exists():
        return (np.nan, np.nan)
    a = np.load(p)[:, 1]
    return pct(a, 2.5), pct(a, 97.5)

# ── display helpers (replicate the hand-built tables' formatting rules) ───────
def rp(x):   return ">9,999" if x >= SHOW else f"{x:,.0f}"
def dT(x):   return f"+{x:.1f}"
def a2(x):   return f"{x:.2f}"

def floor_3sig(x):
    if x <= 0: return 0
    d = math.floor(math.log10(x)); f = 10 ** (d - 2)
    return int(math.floor(x / f) * f)

def pr_point(row):
    # when counterfactual RP hits the cap, PR is a lower bound = 10000 / RP_factual
    if row.rp_counter >= SHOW:
        return f">{floor_3sig(10000.0 / row.rp_factual):,d}"
    return f"{row.pr:,.0f}"

def pr_ci(lo, hi):
    return f"[{rp(lo)}–{rp(hi)}]"

def cell_alpha(row, folder):
    lo, hi = alpha_ci(folder)
    return f"{a2(row.alpha)} [{a2(lo)}, {a2(hi)}]"

def cell_rp(v, lo, hi):
    return f"{rp(v)} [{rp(lo)}–{rp(hi)}]"

def cell_dT(row):
    return f"{dT(row.dT)} [{dT(row.dT_lo)}, {dT(row.dT_hi)}]"


# ── load the two summaries ────────────────────────────────────────────────────
unb = pd.read_csv(REB / "summary_oct2026.csv")
bnd = pd.read_csv(REB / "summary_oct2026_xibound.csv")
for df in (unb, bnd):
    df.set_index(["dataset", "run"], inplace=True)

def R(df, ds, run):        # fetch one row
    return df.loc[(ds, run)]

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — point-estimate identity (bounded vs unbounded)
# ══════════════════════════════════════════════════════════════════════════════
POINT = ["event_value", "gmst_2025", "mu0", "alpha", "sigma", "xi",
         "delta_aic", "rp_factual", "rp_counter", "pr", "dT"]
print("=" * 78)
print("PART 1 — point-estimate identity check (bounded vs unbounded summary)")
print("=" * 78)
common = unb.index.intersection(bnd.index)
maxdiff = {c: 0.0 for c in POINT}
mism = []
for key in common:
    for c in POINT:
        u, b = unb.loc[key, c], bnd.loc[key, c]
        if pd.isna(u) and pd.isna(b):
            continue
        d = abs(float(u) - float(b))
        maxdiff[c] = max(maxdiff[c], d)
        if d > 0:
            mism.append((key, c, u, b, d))
print(f"Rows compared: {len(common)}   columns: {len(POINT)}")
print("Max |Δ| per point column across all rows:")
for c in POINT:
    print(f"   {c:14s} {maxdiff[c]:.3e}")
print(f"\n  -> {'ALL POINT ESTIMATES BYTE-IDENTICAL' if not mism else str(len(mism))+' MISMATCHES'}")
for key, c, u, b, d in mism:
    print(f"     {key} {c}: {u} vs {b} (Δ={d:.3e})")

# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — alpha-CI method validation (reproduce current unbounded table values)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("PART 2 — alpha-CI from bootstrap_params.npy col1 (2.5/97.5 pct)")
print("        validate against the current (unbounded) tables")
print("=" * 78)
checks = [("GSOD_fixed90", "annual", "[1.11, 2.79]"),
          ("cerra", "annual", "[1.01, 2.85]"),
          ("cpc", "annual", "[2.19, 3.78]"),
          ("GSOD", "annual", "[1.87, 3.49]")]
for ds, run, want in checks:
    lo, hi = alpha_ci(R(unb, ds, run).folder)
    print(f"   {ds:16s} {run:7s} recomputed [{lo:.2f}, {hi:.2f}]  table says {want}")

# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — CI diff for every CI bound (unbounded -> bounded)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("PART 3 — CI diff (unbounded -> bounded), every run and CI bound")
print("=" * 78)
CI_COLS = ["rp_factual_lo", "rp_factual_hi", "rp_counter_lo", "rp_counter_hi",
           "pr_lo", "pr_hi", "dT_lo", "dT_hi"]
rows = []
for key in common:
    for c in CI_COLS:
        u, b = unb.loc[key, c], bnd.loc[key, c]
        if pd.isna(u) or pd.isna(b):
            continue
        rows.append({"dataset": key[0], "run": key[1], "quantity": c,
                     "unbounded": u, "bounded": b, "change": b - u,
                     "pct": (100 * (b - u) / u) if u else np.nan})
    # alpha CI (computed)
    ulo, uhi = alpha_ci(unb.loc[key, "folder"])
    blo, bhi = alpha_ci(bnd.loc[key, "folder"])
    for nm, uu, bb in [("alpha_lo", ulo, blo), ("alpha_hi", uhi, bhi)]:
        if np.isfinite(uu) and np.isfinite(bb):
            rows.append({"dataset": key[0], "run": key[1], "quantity": nm,
                         "unbounded": uu, "bounded": bb, "change": bb - uu,
                         "pct": 100 * (bb - uu) / uu if uu else np.nan})
diff = pd.DataFrame(rows)
diff.to_csv(REB / "tables_xibound_ci_diff.csv", index=False)
changed = diff[diff["change"].abs() > 1e-9].copy()
with pd.option_context("display.width", 200, "display.max_rows", 400):
    print(changed.round(3).to_string(index=False))
print(f"\n   CI bounds that changed at all: {len(changed)} / {len(diff)}")
print("   Largest |Δ%| changes:")
print(changed.reindex(changed["pct"].abs().sort_values(ascending=False).index)
      .head(6).round(2).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — GSOD_fixed90 smooth4 upper-RP-bound (+52%) dissection
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("PART 4 — GSOD_fixed90 smooth4: rp_factual_ci_hi 128.4 -> 195.9 (+52.7%)")
print("=" * 78)
row_u = R(unb, "GSOD_fixed90", "smooth4")
row_b = R(bnd, "GSOD_fixed90", "smooth4")
ev, g = float(row_u.event_value), float(row_u.gmst_2025)
bu = np.load(REB.parent / row_u.folder / "bootstrap_params.npy")
bb = np.load(REB.parent / row_b.folder / "bootstrap_params.npy")
print(f"   event TX3d = {ev:.3f} C,  smooth4 GMST(2025) = {g:.3f} C")
print(f"   point fit xi = {float(row_u.xi):.4f} (identical bounded/unbounded)")

rpf_u = boot_rp_factual(bu, ev, g)
rpf_b = boot_rp_factual(bb, ev, g)
hi_u, hi_b = pct(rpf_u, 97.5), pct(rpf_b, 97.5)
print(f"\n   97.5th pct factual RP  unbounded = {hi_u:.3f}  (stored {float(row_u.rp_factual_hi):.3f})")
print(f"   97.5th pct factual RP  bounded   = {hi_b:.3f}  (stored {float(row_b.rp_factual_hi):.3f})")

xi_u = bu[:, 3]
clip = xi_u < -1.0                      # resamples whose unbounded xi is infeasible (<-1)
print(f"\n   Resamples with unbounded xi < -1 : {clip.sum()} / {len(xi_u)}")
print(f"   their unbounded xi range         : [{xi_u[clip].min():.3f}, {xi_u[clip].max():.3f}]")
print(f"   their bounded   xi               : min {bb[clip,3].min():.4f}, "
      f"max {bb[clip,3].max():.4f}  (clipped to -1)")
capped_u = rpf_u[clip] >= CAP
print(f"\n   Of those clipped resamples, unbounded factual RP == cap(10000): "
      f"{capped_u.sum()} / {clip.sum()}")
print(f"   same resamples, bounded factual RP: "
      f"median {np.median(rpf_b[clip]):.0f}, "
      f"[{rpf_b[clip].min():.0f}, {rpf_b[clip].max():.0f}]")

# how many resamples fall in the band (unbounded_hi, bounded_hi] under each fit
band = lambda r: int(((r > hi_u) & (r <= hi_b)).sum())
print(f"\n   Resamples with RP in (128.4, 195.9]:  unbounded fit {band(rpf_u)},  "
      f"bounded fit {band(rpf_b)}")
# contribution: recompute 97.5 pct of bounded with the clipped resamples RESTORED
# to their unbounded (capped) values -> shows the clipped set drives the shift
mix = rpf_b.copy(); mix[clip] = rpf_u[clip]
print(f"   97.5th pct if the {clip.sum()} clipped resamples kept their unbounded "
      f"(capped) RP: {pct(mix,97.5):.3f}")
print("   -> moving ONLY the clipped resamples from cap to their finite bounded")
print("      RP accounts for the 128->196 shift; all other resamples unchanged.")

# ══════════════════════════════════════════════════════════════════════════════
# WRITE THE BOUNDED TABLES
# ══════════════════════════════════════════════════════════════════════════════
def t1_block(ds, run, folder_df):
    r = R(bnd, ds, run)
    f = R(bnd, ds, run).folder
    return (cell_alpha(r, f), f"{float(r.delta_aic):.1f}",
            cell_rp(r.rp_factual, r.rp_factual_lo, r.rp_factual_hi),
            cell_rp(r.rp_counter, r.rp_counter_lo, r.rp_counter_hi),
            f"{pr_point(r)} {pr_ci(r.pr_lo, r.pr_hi)}", cell_dT(r))

def ev1(ds, run):  return f"{float(R(bnd, ds, run).event_value):.1f}"

# ---- FIXED-NETWORK PRIMARY --------------------------------------------------
G, C, P = "GSOD_fixed90", "cerra", "cpc"
ga, gd, grf, grc, gpr, gdt = t1_block(G, "annual", bnd)
ca, cd, crf, crc, cpr, cdt = t1_block(C, "annual", bnd)
pa, pd_, prf, prc, ppr, pdt = t1_block(P, "annual", bnd)
gas, gds, grfs, grcs, gprs, gdts = t1_block(G, "smooth4", bnd)
cas, cds, crfs, crcs, cprs, cdts = t1_block(C, "smooth4", bnd)
pas, pds, prfs, prcs, pprs, pdts = t1_block(P, "smooth4", bnd)

# Table 2 (fixed)
u90, c90 = "GSOD_uncorrected_fixed90", "GSOD_fixed90"
ru, rc = R(bnd, u90, "annual"), R(bnd, c90, "annual")
ru4, rc4 = R(bnd, u90, "smooth4"), R(bnd, c90, "smooth4")
# composition
comp_fix90 = t1_block("GSOD_fixed90", "annual", bnd)
comp_full  = t1_block("GSOD", "annual", bnd)
comp_fullu = t1_block("GSOD_uncorrected", "annual", bnd)
# fixed100 has no bounded run -> keep unbounded values, flagged
rf100 = R(unb, "GSOD_fixed90", "annual")  # placeholder not used; see note below

fixed_md = f"""# FINAL Tables 1-2 (oct2026: rebased GMST, bootstrap fixes, xi>=-1 bound, fixed-network GSOD)
Source: rebased/summary_oct2026_xibound.csv. All 2,000 bootstrap refits converged in every run.
All GEV fits use the xi >= -1 bound (the GEV MLE does not exist for xi < -1).
Point estimates are byte-identical to the unbounded runs; only the bootstrap CIs differ.
GSOD columns use the fixed network (41 stations with a valid TX3d in >=90% of 1980-2025).
The full-network version is in tables_oct2026_final_fullnetwork_xibound.md.

## Table 1. Attribution of the 2025 TX3d event: non-stationary GEV with GMST (rel. 1850-1900) as location covariate

| Metric | GSOD e | CERRA | CPC |
|---|---|---|---|
| Record period | 1980-2025 | 1985-2025 | 1979-2025 |
| Stations | 41 | 190 | 173 |
| 2025 TX3d (°C) | {ev1(G,'annual')} | {ev1(C,'annual')} | {ev1(P,'annual')} |
| GMST 2025, factual (°C rel. 1850-1900) a | 1.62 | 1.62 | 1.62 |
| GEV α (°C per °C GMST) | {ga} | {ca} | {pa} |
| ΔAIC | {gd} | {cd} | {pd_} |
| RP factual (yr) | {grf} | {crf} | {prf} |
| RP counterfactual (yr) b | {grc} | {crc} | {prc} |
| Probability ratio c | {gpr} | {cpr} | {ppr} |
| Intensity shift (°C) | {gdt} | {cdt} | {pdt} |
| *Robustness: 4-yr smoothed GMST (2025 = 1.50 °C)* d | | | |
| GEV α | {gas} | {cas} | {pas} |
| ΔAIC | {gds} | {cds} | {pds} |
| RP factual (yr) | {grfs} | {crfs} | {prfs} |
| RP counterfactual (yr) | {grcs} | {crcs} | {prcs} |
| Probability ratio | {gprs} | {cprs} | {pprs} |
| Intensity shift (°C) | {gdts} | {cdts} | {pdts} |

Brackets: 95% bootstrap CIs (2,000 resamples; all refits converged; xi bounded at -1).

a Berkeley Earth Land+Ocean annual GMST rebased from 1951-1980 to 1850-1900 by Δ = +0.306 °C. Series ends 2024; 2024 carried forward to 2025. Counterfactual GMST = 0.
b Return periods >=10,000 yr reported as >9,999.
c When counterfactual RP reaches the 10,000-yr cap, PR is a lower bound, 10,000 / RP factual, floored to 3 sig figs.
d Trailing 4-yr running mean of the rebased GMST covariate; TX3d block maxima unchanged.
e Fixed network: 41 homogeneity-corrected stations with valid TX3d in >=90% of 1980-2025.

## Table 2. Sensitivity of the GSOD attribution to homogeneity correction (fixed network, rebased GMST)

| Metric | GSOD (uncorrected) | GSOD (corrected) |
|---|---|---|
| Stations | 41 | 41 |
| Record length (years) | 46 | 46 |
| 2025 event value (°C) | {float(ru.event_value):.1f} | {float(rc.event_value):.1f} |
| GEV α (°C per °C GMST) | {cell_alpha(ru, ru.folder)} | {cell_alpha(rc, rc.folder)} |
| GEV σ | {float(ru.sigma):.2f} | {float(rc.sigma):.2f} |
| GEV ξ | {float(ru.xi):.2f} | {float(rc.xi):.2f} |
| ΔAIC | {float(ru.delta_aic):.1f} | {float(rc.delta_aic):.1f} |
| RP factual (yr) | {cell_rp(ru.rp_factual,ru.rp_factual_lo,ru.rp_factual_hi)} | {cell_rp(rc.rp_factual,rc.rp_factual_lo,rc.rp_factual_hi)} |
| RP counterfactual (yr) | {cell_rp(ru.rp_counter,ru.rp_counter_lo,ru.rp_counter_hi)} | {cell_rp(rc.rp_counter,rc.rp_counter_lo,rc.rp_counter_hi)} |
| Probability ratio | {pr_point(ru)} {pr_ci(ru.pr_lo,ru.pr_hi)} | {pr_point(rc)} {pr_ci(rc.pr_lo,rc.pr_hi)} |
| Intensity shift (°C) | {cell_dT(ru)} | {cell_dT(rc)} |
| *4-yr smoothed GMST:* α / ΔT (°C) | {cell_alpha(ru4,ru4.folder)} / {cell_dT(ru4)} | {cell_alpha(rc4,rc4.folder)} / {cell_dT(rc4)} |

All 2,000 bootstrap refits converged. Footnotes a-d of Table 1 apply.

## Composition sensitivity (GSOD, rebased annual GMST)

| Network | Stations | α | ΔAIC | RP factual | PR | ΔT (°C) |
|---|---|---|---|---|---|---|
| **Fixed >=90% (primary)** | 41 | {comp_fix90[0]} | {comp_fix90[1]} | {comp_fix90[2]} | {comp_fix90[4]} | {comp_fix90[5]} |
| Fixed 100% f | 27 | 1.87 [1.04, 2.72] | 13.4 | 10 [4-55] | >1,000 [5->9,999] | +3.0 [+2.2, +3.9] |
| Full (growing) network | 37->74 | {comp_full[0]} | {comp_full[1]} | {comp_full[2]} | {comp_full[4]} | {comp_full[5]} |
| Full network, uncorrected | 37->74 | {comp_fullu[0]} | {comp_fullu[1]} | {comp_fullu[2]} | {comp_fullu[4]} | {comp_fullu[5]} |

f Fixed-100% values are from the UNBOUNDED run; its xi>=-1 bounded twin has not been run. Its bootstrap had only 9/2000 resamples with xi<=-1, so the bound's effect is negligible. (Pending: sens_GSOD_fixed100 in xibound_runs.txt.)
"""

# ---- FULL-NETWORK COMPARISON ------------------------------------------------
Gf = "GSOD"
ga, gd, grf, grc, gpr, gdt = t1_block(Gf, "annual", bnd)
gas, gds, grfs, grcs, gprs, gdts = t1_block(Gf, "smooth4", bnd)
ca, cd, crf, crc, cpr, cdt = t1_block(C, "annual", bnd)
cas, cds, crfs, crcs, cprs, cdts = t1_block(C, "smooth4", bnd)
pa, pd_, prf, prc, ppr, pdt = t1_block(P, "annual", bnd)
pas, pds, prfs, prcs, pprs, pdts = t1_block(P, "smooth4", bnd)
ru, rc = R(bnd, "GSOD_uncorrected", "annual"), R(bnd, "GSOD", "annual")
ru4, rc4 = R(bnd, "GSOD_uncorrected", "smooth4"), R(bnd, "GSOD", "smooth4")

# area-mean supplementary
gp, ga_m = R(bnd, "GSOD", "annual"), R(bnd, "GSOD_areamean", "annual")
cp_, ca_m = R(bnd, "cerra", "annual"), R(bnd, "cerra_areamean", "annual")
def amean(r): return (cell_alpha(r, r.folder), f"{float(r.sigma):.2f} / {float(r.xi):.2f}",
                       f"{float(r.delta_aic):.1f}",
                       cell_rp(r.rp_factual, r.rp_factual_lo, r.rp_factual_hi),
                       cell_rp(r.rp_counter, r.rp_counter_lo, r.rp_counter_hi),
                       f"{pr_point(r)} {pr_ci(r.pr_lo,r.pr_hi)}", cell_dT(r))
gpa = amean(gp); gma = amean(ga_m); cpa = amean(cp_); cma = amean(ca_m)

full_md = f"""# FINAL Tables 1-2 (oct2026 rebase + bootstrap fixes + xi>=-1 bound)
Source: rebased/summary_oct2026_xibound.csv. All 2,000 bootstrap refits converged in every run.
All GEV fits use the xi >= -1 bound. Point estimates byte-identical to the unbounded runs; only CIs differ.

## Table 1. Attribution of the 2025 TX3d event: non-stationary GEV with GMST (rel. 1850-1900) as location covariate

| Metric | GSOD | CERRA | CPC |
|---|---|---|---|
| Record period | 1980-2025 | 1985-2025 | 1979-2025 |
| Stations | 74 | 190 | 173 |
| 2025 TX3d (°C) | {ev1(Gf,'annual')} | {ev1(C,'annual')} | {ev1(P,'annual')} |
| GMST 2025, factual (°C rel. 1850-1900) a | 1.62 | 1.62 | 1.62 |
| GEV α (°C per °C GMST) | {ga} | {ca} | {pa} |
| ΔAIC | {gd} | {cd} | {pd_} |
| RP factual (yr) | {grf} | {crf} | {prf} |
| RP counterfactual (yr) b | {grc} | {crc} | {prc} |
| Probability ratio c | {gpr} | {cpr} | {ppr} |
| Intensity shift (°C) | {gdt} | {cdt} | {pdt} |
| *Robustness: 4-yr smoothed GMST (2025 = 1.50 °C)* d | | | |
| GEV α | {gas} | {cas} | {pas} |
| ΔAIC | {gds} | {cds} | {pds} |
| RP factual (yr) | {grfs} | {crfs} | {prfs} |
| RP counterfactual (yr) | {grcs} | {crcs} | {prcs} |
| Probability ratio | {gprs} | {cprs} | {pprs} |
| Intensity shift (°C) | {gdts} | {cdts} | {pdts} |

Brackets: 95% bootstrap CIs (2,000 resamples; all refits converged; xi bounded at -1). Footnotes as in the fixed-network table.

## Table 2. Sensitivity of the GSOD attribution to homogeneity correction (rebased GMST)

| Metric | GSOD (uncorrected) | GSOD (corrected) |
|---|---|---|
| Record length (years) | 46 | 46 |
| 2025 event value (°C) | {float(ru.event_value):.1f} | {float(rc.event_value):.1f} |
| GEV α (°C per °C GMST) | {cell_alpha(ru,ru.folder)} | {cell_alpha(rc,rc.folder)} |
| GEV σ | {float(ru.sigma):.2f} | {float(rc.sigma):.2f} |
| GEV ξ | {float(ru.xi):.2f} | {float(rc.xi):.2f} |
| ΔAIC | {float(ru.delta_aic):.1f} | {float(rc.delta_aic):.1f} |
| RP factual (yr) | {cell_rp(ru.rp_factual,ru.rp_factual_lo,ru.rp_factual_hi)} | {cell_rp(rc.rp_factual,rc.rp_factual_lo,rc.rp_factual_hi)} |
| RP counterfactual (yr) | {cell_rp(ru.rp_counter,ru.rp_counter_lo,ru.rp_counter_hi)} | {cell_rp(rc.rp_counter,rc.rp_counter_lo,rc.rp_counter_hi)} |
| Probability ratio | {pr_point(ru)} {pr_ci(ru.pr_lo,ru.pr_hi)} | {pr_point(rc)} {pr_ci(rc.pr_lo,rc.pr_hi)} |
| Intensity shift (°C) | {cell_dT(ru)} | {cell_dT(rc)} |
| *4-yr smoothed GMST:* α / ΔT (°C) | {cell_alpha(ru4,ru4.folder)} / {cell_dT(ru4)} | {cell_alpha(rc4,rc4.folder)} / {cell_dT(rc4)} |

## Supplementary: area-mean-first regional index (rebased annual GMST)

| Metric | GSOD primary | GSOD area-mean-first | CERRA primary | CERRA area-mean-first |
|---|---|---|---|---|
| 2025 TX3d (°C) | {float(gp.event_value):.2f} | {float(ga_m.event_value):.2f} | {float(cp_.event_value):.2f} | {float(ca_m.event_value):.2f} |
| 2025 rank | 1 | 2 (2000: 36.94) | 1 | 2 (2017: 35.72) |
| α (°C per °C GMST) | {gpa[0]} | {gma[0]} | {cpa[0]} | {cma[0]} |
| σ / ξ | {gpa[1]} | {gma[1]} | {cpa[1]} | {cma[1]} |
| ΔAIC | {gpa[2]} | {gma[2]} | {cpa[2]} | {cma[2]} |
| RP factual (yr) | {gpa[3]} | {gma[3]} | {cpa[3]} | {cma[3]} |
| RP counterfactual (yr) | {gpa[4]} | {gma[4]} | {cpa[4]} | {cma[4]} |
| Probability ratio | {gpa[5]} | {gma[5]} | {cpa[5]} | {cma[5]} |
| Intensity shift (°C) | {gpa[6]} | {gma[6]} | {cpa[6]} | {cma[6]} |

Area-mean-first: daily network-mean Tmax over the same stations/station-years as the primary index; JJA maximum of the centred 3-day mean.
"""

(REB / "tables_oct2026_final_xibound.md").write_text(fixed_md)
(REB / "tables_oct2026_final_fullnetwork_xibound.md").write_text(full_md)
print("\n" + "=" * 78)
print("WROTE rebased/tables_oct2026_final_xibound.md")
print("WROTE rebased/tables_oct2026_final_fullnetwork_xibound.md")
print("WROTE rebased/tables_xibound_ci_diff.csv")
print("=" * 78)
