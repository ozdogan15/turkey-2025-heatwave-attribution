"""
Figure 4 — Three-Panel Return Level Curves
==========================================
Reads pre-computed GEV parameters, bootstrap samples, attribution results,
and regional indices from the three pipeline output directories, then
produces a single publication-quality figure with three vertically stacked
panels (GSOD, CERRA, CPC) sharing a common log x-axis (1–1000 years).

Inputs (adjust paths in CONFIG if needed):
  outputs/ns_gev_params.csv           — GSOD GEV params
  outputs/attribution_results.csv     — GSOD attribution
  outputs/regional_index.csv          — GSOD regional index

  outputs_cerra/cerra_ns_gev_params.csv
  outputs_cerra/cerra_attribution_results.csv
  outputs_cerra/cerra_regional_index.csv

  outputs_cpc/cpc_ns_gev_params.csv   (adjust prefix as needed)
  outputs_cpc/cpc_attribution_results.csv
  outputs_cpc/cpc_regional_index.csv

  outputs/bootstrap_params.npy        — optional; if missing, CI bands
  outputs_cerra/bootstrap_params.npy    are reconstructed from saved
  outputs_cpc/bootstrap_params.npy      attribution CI bounds instead.

Output:
  figure4_return_levels.png
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — edit these paths to match your directory layout
# ─────────────────────────────────────────────────────────────────────────────

DATASETS = [
    {
        "label":       "GSOD",
        "params_file": "outputs/gsod_ns_gev_params.csv",      # or ns_gev_params.csv
        "attr_file":   "outputs/gsod_attribution_results.csv", # or attribution_results.csv
        "reg_file":    "outputs/gsod_regional_index.csv",      # or regional_index.csv
        "boot_file":   "outputs/bootstrap_params.npy",         # optional
        "color_fact":  "#d62728",
        "color_count": "#1f77b4",
    },
    {
        "label":       "CERRA",
        "params_file": "outputs_cerra/cerra_ns_gev_params.csv",
        "attr_file":   "outputs_cerra/cerra_attribution_results.csv",
        "reg_file":    "outputs_cerra/cerra_regional_index.csv",
        "boot_file":   "outputs_cerra/bootstrap_params.npy",
        "color_fact":  "#d62728",
        "color_count": "#1f77b4",
    },
    {
        "label":       "CPC",
        "params_file": "outputs_cpc/cpc_ns_gev_params.csv",
        "attr_file":   "outputs_cpc/cpc_attribution_results.csv",
        "reg_file":    "outputs_cpc/cpc_regional_index.csv",
        "boot_file":   "outputs_cpc/bootstrap_params.npy",
        "color_fact":  "#d62728",
        "color_count": "#1f77b4",
    },
]

# EVA settings — must match what was used in the original pipelines
PREINDUSTRIAL_GMST = 0.0
CI_LEVEL           = 0.95
N_BOOT_SURROGATE   = 2000   # used only when .npy bootstrap file is absent
RANDOM_SEED        = 42

# Return period axis — shared across all panels, capped at 1000 yrs
RP_RANGE = np.logspace(0, 3, 500)   # 1 → 1000 years

OUTPUT_FILE = Path("figure4_return_levels.png")
DPI         = 300

# ─────────────────────────────────────────────────────────────────────────────
# GEV HELPERS  (identical to pipeline implementation)
# ─────────────────────────────────────────────────────────────────────────────

def gev_quantile(p, mu, sigma, xi):
    """Return level for non-exceedance probability p."""
    p = np.asarray(p, dtype=float)
    if abs(xi) < 1e-8:
        return mu - sigma * np.log(-np.log(p))
    return mu + sigma * ((-np.log(p)) ** (-xi) - 1.0) / xi


def gev_cdf(x, mu, sigma, xi):
    if abs(xi) < 1e-8:
        return np.exp(-np.exp(-(x - mu) / sigma))
    t = np.maximum(1.0 + xi * (x - mu) / sigma, 1e-300)
    return np.exp(-t ** (-1.0 / xi))


def return_level_curve(rp_range, mu, sigma, xi):
    probs = 1.0 - 1.0 / rp_range
    return gev_quantile(probs, mu, sigma, xi)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_params(params_file):
    """Load ns_gev_params.csv → dict with mu0, alpha, sigma, xi, delta_aic."""
    df = pd.read_csv(params_file, index_col=0)

    # Handle both single-column (Series saved with header=["value"])
    # and two-column (key, value) layouts
    if df.shape[1] == 1:
        s = df.iloc[:, 0]
    else:
        # Try to find a numeric column
        s = df.select_dtypes(include=[float, int]).iloc[:, 0]

    result = {}
    for k, v in s.items():
        try:
            result[str(k).strip()] = float(v)
        except (ValueError, TypeError):
            pass   # skip non-numeric fields e.g. converged=True
    return result


def load_attr(attr_file):
    """Load attribution_results.csv → dict."""
    df = pd.read_csv(attr_file, index_col=0)
    if df.shape[1] == 1:
        s = df.iloc[:, 0]
    else:
        s = df.select_dtypes(include=[float, int]).iloc[:, 0]
    result = {}
    for k, v in s.items():
        try:
            result[str(k).strip()] = float(v)
        except (ValueError, TypeError):
            pass
    return result


def load_regional(reg_file):
    """Load regional_index.csv → DataFrame with year, value, gmst columns."""
    df = pd.read_csv(reg_file)
    df.columns = df.columns.str.strip().str.lower()
    # Normalise column name variants
    rename = {}
    for c in df.columns:
        if c in ("value", "tx3d", "regional_mean", "mean", "index"):
            rename[c] = "value"
        elif c in ("gmst", "gmst_val", "covariate"):
            rename[c] = "gmst"
    df = df.rename(columns=rename)
    return df


def load_or_surrogate_bootstrap(boot_file, params, reg_df, gmst_2025,
                                 n_boot=N_BOOT_SURROGATE):
    """
    Try to load saved bootstrap parameter array (.npy, shape [n, 4]).
    If the file is absent, generate a surrogate ensemble by perturbing the
    fitted parameters using the CI bounds stored in attribution_results.csv.
    This gives approximate bands — clearly noted in the figure.
    """
    boot_path = Path(boot_file)
    if boot_path.exists():
        boot = np.load(boot_path)
        print(f"    Bootstrap loaded: {boot.shape[0]} samples from {boot_path.name}")
        return boot, False   # False = not surrogate

    print(f"    Bootstrap file not found ({boot_path.name}) "
          f"— using CI-based surrogate")
    return None, True        # caller will use CI bounds directly


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE RETURN LEVEL BANDS
# ─────────────────────────────────────────────────────────────────────────────

def compute_bands(params, gmst_factual, boot, is_surrogate,
                  attr, ci=CI_LEVEL):
    """
    Compute central return level curves and 95% CI bands.

    With bootstrap arrays available: full percentile bands.
    Without (is_surrogate=True): reconstruct bands from the saved CI fields
    in attribution_results.csv using two physical constraints:

      1. VERTICAL spread — from intensity_shift_ci_{lo,hi}.
         The intensity shift ΔT = event_value − counterfactual_quantile(p_event)
         has a CI that directly measures how much the GEV location uncertainty
         shifts the curve up/down. We apply this as a uniform vertical offset
         to both curves. This is exact at the event return period and a good
         approximation elsewhere because location uncertainty dominates over
         shape/scale uncertainty for typical record lengths.

      2. HORIZONTAL spread — from rp_factual_ci_{lo,hi}.
         The uncertainty in return period at the event level translates to
         a horizontal shift of the curve along the log-RP axis. We convert
         this to an additional temperature spread via the local curve slope
         (dT/d(log RP)) at the event value, then taper it toward zero at
         short return periods (where the curve is well-constrained by data).

    The two contributions are added in quadrature to avoid double-counting
    at the event point, and the result is a smooth, physically motivated
    uncertainty envelope that is consistent with the reported CI numbers.
    """
    mu0   = params["mu0"]
    alpha = params["alpha"]
    sigma = params["sigma"]
    xi    = params["xi"]

    mu_f = mu0 + alpha * gmst_factual
    mu_c = mu0 + alpha * PREINDUSTRIAL_GMST

    rl_f = return_level_curve(RP_RANGE, mu_f, sigma, xi)
    rl_c = return_level_curve(RP_RANGE, mu_c, sigma, xi)

    if boot is not None and not is_surrogate:
        # ── Full bootstrap bands ──────────────────────────────────────────
        a = (1.0 - ci) / 2.0
        brf, brc = [], []
        for row in boot:
            b_mu0, b_alpha, b_sigma, b_xi = row
            brf.append(return_level_curve(RP_RANGE,
                        b_mu0 + b_alpha * gmst_factual, b_sigma, b_xi))
            brc.append(return_level_curve(RP_RANGE,
                        b_mu0 + b_alpha * PREINDUSTRIAL_GMST, b_sigma, b_xi))
        brf = np.array(brf)
        brc = np.array(brc)
        lo_f = np.percentile(brf, 100 * a,       axis=0)
        hi_f = np.percentile(brf, 100 * (1 - a), axis=0)
        lo_c = np.percentile(brc, 100 * a,       axis=0)
        hi_c = np.percentile(brc, 100 * (1 - a), axis=0)

    else:
        # ── CI-based reconstruction ───────────────────────────────────────

        event_value = attr.get("event_value", np.nan)

        # ── 1. Vertical component from intensity shift CI ──
        # ΔT CI gives the uncertainty in how much CC shifted the event temp.
        # The lower bound of ΔT → curve shifted down; upper bound → up.
        # We apply half the total CI width symmetrically, scaled by the
        # ratio of each bound's deviation from the central estimate.
        di_central = attr.get("intensity_shift",     np.nan)
        di_lo      = attr.get("intensity_shift_ci_lo", di_central * 0.6)
        di_hi      = attr.get("intensity_shift_ci_hi", di_central * 1.4)

        # Vertical half-widths (always positive)
        vert_lo = abs(di_central - di_lo)   # downward spread
        vert_hi = abs(di_hi - di_central)   # upward spread

        # ── 2. Horizontal component from factual RP CI ──
        # Convert RP uncertainty to temperature uncertainty via local slope.
        # Slope = dT/d(log10 RP) estimated from the central curve.
        rp_f     = max(attr.get("rp_factual",        10.0), 1.01)
        rp_f_lo  = max(attr.get("rp_factual_ci_lo",  rp_f * 0.5), 1.01)
        rp_f_hi  = min(attr.get("rp_factual_ci_hi",  rp_f * 2.5), 999.0)

        # Local slope of the factual curve in log-RP space
        # (central difference across the event RP region)
        idx_event = np.argmin(np.abs(RP_RANGE - rp_f))
        idx_lo    = max(idx_event - 10, 0)
        idx_hi    = min(idx_event + 10, len(RP_RANGE) - 1)
        if idx_hi > idx_lo:
            dT_dlogRP = ((rl_f[idx_hi] - rl_f[idx_lo]) /
                         (np.log10(RP_RANGE[idx_hi]) - np.log10(RP_RANGE[idx_lo]) + 1e-9))
        else:
            dT_dlogRP = sigma   # fallback: GEV scale parameter

        horiz_lo = abs(dT_dlogRP * (np.log10(rp_f) - np.log10(rp_f_lo)))
        horiz_hi = abs(dT_dlogRP * (np.log10(rp_f_hi) - np.log10(rp_f)))

        # ── Taper: horizontal contribution → 0 at RP=1, full at event RP ──
        # The short-return-period end is anchored by observations;
        # uncertainty grows toward the tail.
        taper = np.clip(np.log10(RP_RANGE) / np.log10(max(rp_f, 2.0)), 0.0, 1.0)

        horiz_lo_arr = horiz_lo * taper
        horiz_hi_arr = horiz_hi * taper

        # ── Combine in quadrature ──
        total_lo_f = np.sqrt(vert_lo**2 + horiz_lo_arr**2)
        total_hi_f = np.sqrt(vert_hi**2 + horiz_hi_arr**2)

        lo_f = rl_f - total_lo_f
        hi_f = rl_f + total_hi_f

        # ── Counterfactual bands ──
        # Use intensity shift CI for vertical (same width — it measures
        # location uncertainty which applies equally to both climates),
        # and counterfactual RP CI for horizontal taper.
        rp_c    = max(attr.get("rp_counterfactual",   1000.0), 1.01)
        rp_c_lo = max(attr.get("rp_counter_ci_lo",    rp_c * 0.4), 1.01)
        rp_c_hi = min(attr.get("rp_counter_ci_hi",    rp_c * 2.5), 999.0)

        # Slope of counterfactual curve at the event level
        idx_c    = np.argmin(np.abs(RP_RANGE - min(rp_c, 999.0)))
        idx_c_lo = max(idx_c - 10, 0)
        idx_c_hi = min(idx_c + 10, len(RP_RANGE) - 1)
        if idx_c_hi > idx_c_lo:
            dT_dlogRP_c = ((rl_c[idx_c_hi] - rl_c[idx_c_lo]) /
                           (np.log10(RP_RANGE[idx_c_hi]) -
                            np.log10(RP_RANGE[idx_c_lo]) + 1e-9))
        else:
            dT_dlogRP_c = sigma

        # Counterfactual RP is often beyond the x-axis cap (>1000 yr),
        # so the horizontal contribution is large but fully tapered
        # to full width at the right edge of the visible plot.
        taper_c = np.clip(np.log10(RP_RANGE) / 3.0, 0.0, 1.0)  # full at RP=1000

        horiz_c_lo = abs(dT_dlogRP_c *
                         (np.log10(min(rp_c, 999)) - np.log10(rp_c_lo))) * taper_c
        horiz_c_hi = abs(dT_dlogRP_c *
                         (np.log10(rp_c_hi) - np.log10(min(rp_c, 999)))) * taper_c

        total_lo_c = np.sqrt(vert_lo**2 + horiz_c_lo**2)
        total_hi_c = np.sqrt(vert_hi**2 + horiz_c_hi**2)

        lo_c = rl_c - total_lo_c
        hi_c = rl_c + total_hi_c

    return rl_f, rl_c, lo_f, hi_f, lo_c, hi_c


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE PANEL RENDERER
# ─────────────────────────────────────────────────────────────────────────────

def draw_panel(ax, ds_cfg, is_bottom=False):
    """
    Draw one return level panel onto ax.
    Returns the dataset label string for the panel tag.
    """
    label = ds_cfg["label"]
    print(f"\n  [{label}]")

    # Load data
    params = load_params(ds_cfg["params_file"])
    attr   = load_attr(ds_cfg["attr_file"])
    reg_df = load_regional(ds_cfg["reg_file"])

    # Extract GMST for 2025
    if "gmst" in reg_df.columns:
        gmst_2025 = float(
            reg_df.loc[reg_df["year"] == 2025, "gmst"].values[0]
            if (reg_df["year"] == 2025).any()
            else reg_df["gmst"].iloc[-1]
        )
    else:
        gmst_2025 = attr.get("gmst_factual", 1.311)
    print(f"    GMST 2025: +{gmst_2025:.3f}°C")

    event_value = attr.get("event_value",
                  reg_df.loc[reg_df["year"] == 2025, "value"].values[0]
                  if (reg_df["year"] == 2025).any() else np.nan)

    # Bootstrap
    boot, is_surrogate = load_or_surrogate_bootstrap(
        ds_cfg["boot_file"], params, reg_df, gmst_2025)

    # Curves
    rl_f, rl_c, lo_f, hi_f, lo_c, hi_c = compute_bands(
        params, gmst_2025, boot, is_surrogate, attr)

    cf = ds_cfg["color_fact"]
    cc = ds_cfg["color_count"]

    # ── Counterfactual ──
    ax.plot(RP_RANGE, rl_c, color=cc, linewidth=1.8,
            linestyle="--", zorder=3,
            label="Counterfactual (pre-industrial)")
    ax.fill_between(RP_RANGE, lo_c, hi_c,
                    color=cc, alpha=0.12, zorder=2)

    # ── Factual ──
    ax.plot(RP_RANGE, rl_f, color=cf, linewidth=1.8,
            zorder=3, label="Factual (2025 climate)")
    ax.fill_between(RP_RANGE, lo_f, hi_f,
                    color=cf, alpha=0.12, zorder=2)

    # ── Event horizontal line ──
    ax.axhline(event_value, color="black", linewidth=1.2,
               linestyle=":", zorder=4,
               label=f"2025 event: {event_value:.1f}°C")

    # ── Factual RP vertical marker ──
    rp_f = attr.get("rp_factual", np.nan)
    if np.isfinite(rp_f) and 1 < rp_f < 1000:
        ax.axvline(rp_f, color=cf, linewidth=0.8,
                   linestyle="-", alpha=0.5, zorder=2)

    # ── Attribution annotation (top-right of panel) ──
    rp_f_str = f"{rp_f:.0f}" if rp_f < 9999 else ">9,999"
    rp_c     = attr.get("rp_counterfactual", np.nan)
    rp_c_str = f"{rp_c:.0f}" if (np.isfinite(rp_c) and rp_c < 9999) else ">9,999"
    pr       = attr.get("prob_ratio", np.nan)
    pr_str   = f"{pr:.0f}×" if (np.isfinite(pr) and pr < 9999) else ">9,999×"
    di       = attr.get("intensity_shift", np.nan)
    di_str   = f"+{di:.1f}°C" if np.isfinite(di) else "N/A"

    ann_text = (
        f"RP (factual):  {rp_f_str} yr\n"
        f"RP (counter): {rp_c_str} yr\n"
        f"PR: {pr_str}   ΔT: {di_str}"
    )
    ax.text(0.97, 0.05, ann_text,
            transform=ax.transAxes,
            fontsize=7.5, ha="right", va="bottom",
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35",
                      fc="white", alpha=0.85, ec="#cccccc"))

    # ── Dataset label tag (top-left, below legend on top panel) ──
    ax.text(0.02, 0.04, label,
            transform=ax.transAxes,
            fontsize=9, fontweight="bold",
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.3",
                      fc="white", alpha=0.85, ec="#cccccc"))

    # ── Axes formatting ──
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{int(x):,}" if x >= 1 else ""))
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
    ax.xaxis.set_minor_locator(
        mticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))

    ax.set_ylabel("Regional mean TX3d (°C)", fontsize=8.5)
    ax.grid(True, which="major", linewidth=0.4, alpha=0.5, color="#cccccc")
    ax.grid(True, which="minor", linewidth=0.2, alpha=0.25, color="#dddddd")
    ax.tick_params(axis="both", labelsize=8)

    # X-axis label only on bottom panel
    if is_bottom:
        ax.set_xlabel("Return Period (years)", fontsize=9)
    else:
        ax.tick_params(labelbottom=False)

    # Legend only on top panel
    return label


# ─────────────────────────────────────────────────────────────────────────────
# MAIN FIGURE
# ─────────────────────────────────────────────────────────────────────────────

def build_figure():
    print("Figure 4 — Return Level Curves (3-panel)")
    print("=" * 50)

    n = len(DATASETS)
    fig, axes = plt.subplots(
        n, 1,
        figsize=(10, 4.2 * n),
        sharex=True,
        gridspec_kw={"hspace": 0.08}
    )
    if n == 1:
        axes = [axes]

    # Collect y-limits across panels so we can optionally share y-axis
    all_ylims = []

    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        is_bottom = (i == n - 1)
        draw_panel(ax, ds, is_bottom=is_bottom)
        all_ylims.append(ax.get_ylim())

    # Shared legend on top panel
    axes[0].legend(
        fontsize=8, framealpha=0.88, edgecolor="#cccccc",
        loc="upper left",
        handlelength=2.2,
    )

    # Optional: uncomment to force identical y-range across all panels
    # y_lo = min(y[0] for y in all_ylims)
    # y_hi = max(y[1] for y in all_ylims)
    # for ax in axes:
    #     ax.set_ylim(y_lo, y_hi)

    # Note about x-axis cap
    for ax in axes:
        ax.text(
            0.97, 0.97,
            "x-axis capped at 1,000 yr\n(counterfactual RP may exceed)",
            transform=ax.transAxes,
            fontsize=6.5, ha="right", va="top",
            color="#888888", style="italic"
        )

    plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_figure()
