"""Post-review additional analysis (exploratory): equivalence margins and minimum detectable effects for Part II.

For every Part II comparison used in an equivalence statement (Sections 7.2-7.4) we report the mean paired MRR
difference, the 90% cluster-bootstrap CI (users resampled, 20,000 resamples, percentile), whether TOST equivalence holds
at margins 0.02, 0.03 and 0.05 (90% CI inside +-margin), and the smallest margin at which it holds
(= max(|lower|, |upper|) of the 90% CI; equivalence holds for any margin strictly larger). The minimum detectable
effect at 80% power with a two-sided alpha = 0.05 test is MDE = (z_0.975 + z_0.80) * SE = 2.802 * SE, where SE is the
standard deviation of the cluster-bootstrap distribution of the mean difference (normal approximation).
Output: results/postreview_equivalence_margins.json
Run from the repository root: PYTHONPATH=src python scripts/62_equivalence_margins.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "src")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hov", HERE / "61_preaction_hover.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

MARGINS = [0.02, 0.03, 0.05]
NBOOT = 20000


def cluster_boot(d, users, n=NBOOT, seed=0):
    df = pd.DataFrame({"u": users, "d": d})
    g = df.groupby("u").d.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n, len(g)))
    return s[idx].sum(1) / c[idx].sum(1)


def main():
    P = H.part2_diffs()
    k = norm.ppf(0.975) + norm.ppf(0.80)
    res = {"label": "post-review additional analysis (exploratory)", "n_boot": NBOOT, "mde_multiplier": float(k), "comparisons": {}}
    for name, df in P.items():
        if name.startswith("DiD"):
            continue
        b = cluster_boot(df.d.to_numpy(), df.user_id.to_numpy())
        lo90, hi90 = np.quantile(b, [0.05, 0.95])
        lo95, hi95 = np.quantile(b, [0.025, 0.975])
        se = float(b.std(ddof=1))
        r = {"n": int(len(df)), "users": int(df.user_id.nunique()), "mean": float(df.d.mean()), "CI95": [float(lo95), float(hi95)],
             "CI90": [float(lo90), float(hi90)], "boot_SE": se, "MDE_80power_alpha05": float(k * se),
             "smallest_equivalence_margin": float(max(abs(lo90), abs(hi90)))}
        for m in MARGINS:
            r[f"equivalent_within_{m}"] = bool(lo90 > -m and hi90 < m)
        res["comparisons"][name] = r
    H.dump(res, "postreview_equivalence_margins.json")
    print(f"{'comparison':55s} {'n':>4s} {'mean':>7s} {'90% CI':>18s} eq.02 eq.03 eq.05 {'min_m':>6s} {'SE':>6s} {'MDE':>6s}")
    for name, r in res["comparisons"].items():
        print(f"{name:55s} {r['n']:4d} {r['mean']:+.3f} [{r['CI90'][0]:+.3f}, {r['CI90'][1]:+.3f}] {str(r['equivalent_within_0.02']):5s} "
              f"{str(r['equivalent_within_0.03']):5s} {str(r['equivalent_within_0.05']):5s} {r['smallest_equivalence_margin']:.3f} {r['boot_SE']:.3f} {r['MDE_80power_alpha05']:.3f}")


if __name__ == "__main__":
    main()
