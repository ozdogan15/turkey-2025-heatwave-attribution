"""
Compare the xi >= -1 bounded runs (*_xibound) with the earlier unbounded oct2026 runs.

For every regional run folder that has a *_xibound counterpart:
  - point estimates: ns_gev_params.csv and the non-CI rows of attribution_results.csv
    are compared as written to disk (text), i.e. byte-identical or not
  - CIs: every *_ci_lo / *_ci_hi row, unbounded vs bounded
  - bootstrap: refits converged, and refits ending on the bound (xi <= -1 + 1e-6)

Reads (read-only):  rebased/**/outputs_*_rebased_*[_xibound]/
Writes:             rebased/xibound_comparison/{point_check,ci_comparison,bootstrap_bound}.csv
Usage:              python compare_xibound_oct2026.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOTS = [Path("rebased"), Path("rebased/sensitivity_tests")]
OUT   = Path("rebased/xibound_comparison")
TAG   = "_xibound"


def read_values(path):
    """index -> value exactly as written in the CSV (string), so the comparison is textual."""
    df = pd.read_csv(path, index_col=0, dtype=str)
    return df["value"]


def find_file(folder, suffix):
    hits = sorted(folder.glob(f"*{suffix}"))
    return hits[0] if hits else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    point_rows, ci_rows, boot_rows = [], [], []
    for root in ROOTS:
        for new in sorted(root.glob(f"outputs_*{TAG}")):
            old = new.with_name(new.name[: -len(TAG)])
            run = str(new.relative_to("rebased"))[: -len(TAG)]
            b = np.load(new / "bootstrap_params.npy")
            boot_rows.append({"run": run, "n_converged": len(b),
                              "n_xi_on_bound": int((b[:, 3] <= -1 + 1e-6).sum()),
                              "xi_min": round(float(b[:, 3].min()), 4)})
            if not old.exists():
                point_rows.append({"run": run, "unbounded_run": "none (new run)"})
                continue
            if (old / "bootstrap_params.npy").exists():
                bo = np.load(old / "bootstrap_params.npy")
                boot_rows[-1].update({"unbounded_n_xi_le_m1": int((bo[:, 3] <= -1).sum()),
                                      "unbounded_xi_min": round(float(bo[:, 3].min()), 4)})
            pars_o, pars_n = find_file(old, "ns_gev_params.csv"), find_file(new, "ns_gev_params.csv")
            attr_o, attr_n = find_file(old, "attribution_results.csv"), find_file(new, "attribution_results.csv")
            po, pn = read_values(pars_o), read_values(pars_n)
            ao, an = read_values(attr_o), read_values(attr_n)
            pt = [k for k in ao.index if "_ci_" not in k]
            diff_p = [k for k in po.index if po.get(k) != pn.get(k)]
            diff_a = [k for k in pt if ao.get(k) != an.get(k)]
            point_rows.append({"run": run, "params_identical": not diff_p,
                               "point_attribution_identical": not diff_a,
                               "differences": ", ".join(diff_p + diff_a)})
            for k in ao.index:
                if "_ci_" in k:
                    vo, vn = float(ao[k]), float(an[k])
                    ci_rows.append({"run": run, "quantity": k, "unbounded": vo, "bounded": vn,
                                    "change": vn - vo,
                                    "rel_change_pct": 100 * (vn - vo) / vo if vo else np.nan})
    pts, cis, boots = pd.DataFrame(point_rows), pd.DataFrame(ci_rows), pd.DataFrame(boot_rows)
    pts.to_csv(OUT / "point_check.csv", index=False)
    cis.to_csv(OUT / "ci_comparison.csv", index=False)
    boots.to_csv(OUT / "bootstrap_bound.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(pts.to_string(index=False))
        print()
        print(boots.to_string(index=False))
        print()
        print(cis[cis["change"].abs() > 0].round(3).to_string(index=False))
    print(f"\nWritten: {OUT}/")


if __name__ == "__main__":
    main()
