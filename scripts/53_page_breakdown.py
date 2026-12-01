"""Page-wide task, Qwen3-VL-8B: MRR and effect of screen information by the clicked card's DOM rank and by whether it
was on the pre-action screen (paper Table 9; diagnostic, because both variables are defined from the label).

Reads results/page_metrics_q8b_per_sample.csv (22_eval_page.py). The clicked card's DOM rank is its rank under the
page-order baseline (condition P0_dom_rank). Conditions: P1 = Page text, P1_vis = Visibility,
P3_raw = Visibility + screenshot. CIs: user-level cluster bootstrap, 2,000 replicates (sightrec.task.user_bootstrap),
reported for cells with at least 10 decisions.
Output: results/page_breakdown_q8b.json
"""
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import user_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--per_sample", default="page_metrics_q8b_per_sample.csv")
ap.add_argument("--out", default="page_breakdown_q8b.json")
args = ap.parse_args()

d = pd.read_csv(RESULTS / args.per_sample)
p = d.pivot_table(index=["sample_id", "user_id", "target_visible"], columns="condition", values="rr").reset_index()
p["dom_rank"] = p.sample_id.map(d[d.condition == "P0_dom_rank"].set_index("sample_id").rank_exp)
p["band"] = pd.cut(p.dom_rank, [0, 3, 10, float("inf")], labels=["1 to 3", "4 to 10", "11+"])
rows = []
for (band, vis), g in p.groupby(["band", "target_visible"], observed=True, sort=False):
    g = g.assign(d_vis=g.P1_vis - g.P1, d_shot=g.P3_raw - g.P1_vis)
    ci = user_bootstrap(g, ["d_vis", "d_shot"]) if len(g) >= 10 else None
    rows.append({"dom_rank": band, "on_screen": bool(vis), "n": int(len(g)),
                 "MRR": {"P1": float(g.P1.mean()), "P1_vis": float(g.P1_vis.mean()), "P3_raw": float(g.P3_raw.mean())},
                 "P1_vis-P1": float(g.d_vis.mean()), "P1_vis-P1_CI95": ci["d_vis"] if ci else None,
                 "P3_raw-P1_vis": float(g.d_shot.mean()), "P3_raw-P1_vis_CI95": ci["d_shot"] if ci else None})
order = {"1 to 3": 0, "4 to 10": 1, "11+": 2}
rows.sort(key=lambda r: (order[r["dom_rank"]], not r["on_screen"]))
res = {"n": int(len(p)), "dom_rank_median": {"on_screen": float(p[p.target_visible].dom_rank.median()),
                                             "not_on_screen": float(p[~p.target_visible].dom_rank.median())}, "cells": rows}
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
print(f"{'DOM rank':8s} {'screen':6s} {'n':>3s}  {'P1':>5s} {'P1_vis':>6s} {'P3_raw':>6s}  P1_vis-P1 [95% CI]        P3_raw-P1_vis")
for r in rows:
    ci = "n too small" if r["P1_vis-P1_CI95"] is None else f"[{r['P1_vis-P1_CI95'][0]:+.3f}, {r['P1_vis-P1_CI95'][1]:+.3f}]"
    print(f"{r['dom_rank']:8s} {'yes' if r['on_screen'] else 'no':6s} {r['n']:3d}  {r['MRR']['P1']:.3f} {r['MRR']['P1_vis']:6.3f} {r['MRR']['P3_raw']:6.3f}"
          f"  {r['P1_vis-P1']:+.3f} {ci:18s} {r['P3_raw-P1_vis']:+.3f}")
