"""Exposure history (paper Table 10): the two pre-registered co-primary comparisons on the held-out users (167
decisions, 19 users) with Bonferroni-adjusted 97.5% intervals (Qwen3-VL-8B, page-wide task). The 95% intervals over
all 316 decisions in the same table are in results/traj_metrics_q8b.json ("all" -> "paired_differences").

  (a) T1_ocr - P1_vis   Visibility + history  minus  Visibility
  (b) T3_traj - T1_ocr  Visibility + history + screenshots  minus  Visibility + history
Reads results/traj_metrics_q8b_per_sample.csv (22_eval_page.py on the trajectory score files). Intervals: user-level
cluster bootstrap, 2,000 replicates, seed 0 (sightrec.task.user_bootstrap), percentile intervals at the given level.
Output: results/traj_coprimary_q8b.json
"""
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import user_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--per_sample", default="traj_metrics_q8b_per_sample.csv")
ap.add_argument("--out", default="traj_coprimary_q8b.json")
args = ap.parse_args()

d = pd.read_csv(RESULTS / args.per_sample)
p = d.pivot_table(index=["sample_id", "user_id", "split"], columns="condition", values="rr").reset_index()
res = {}
for a, b in [("T1_ocr", "P1_vis"), ("T3_traj", "T1_ocr")]:
    out = {}
    for scope, level in [("holdout_users", 0.975)]:
        q = p[p.split == scope]
        x = q[["user_id"]].assign(d=q[a] - q[b]).reset_index(drop=True)
        out[scope] = {"n": int(len(x)), "users": int(x.user_id.nunique()), "d_MRR": float(x.d.mean()), "level": level,
                      "CI": user_bootstrap(x, ["d"], level=level)["d"]}
    res[f"{a}-{b}"] = out
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
for k, v in res.items():
    h = v["holdout_users"]
    print(f"{k:18s} held-out (n={h['n']}, users={h['users']}) {h['d_MRR']:+.3f} [{h['CI'][0]:+.3f}, {h['CI'][1]:+.3f}] (97.5%)")
