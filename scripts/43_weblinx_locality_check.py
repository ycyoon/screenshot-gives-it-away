"""Locality check for the WebLINX next-click test (exploratory): is the action-time gain present when the two screens
are nearly identical outside the target box (i.e. the change is local to the target, as with hover styling)?

Per pair: mean absolute pixel difference (grayscale, both screens resized to 480 px width) outside the target box and
inside it. Pairs are split at the median outside-difference; the next-click hit difference is reported per subset:
  all, outside_diff<=median, outside_diff>median,
  target_same_position               target box within 3 px on both screens (measured after resizing to 480 px width),
  same_position_and_outside<=median  both conditions (all 500 demonstrations: 1,254 pairs, +0.074; Section 6.2).
Cluster bootstrap over demonstrations (2,000 replicates).

  initial sample (default):  --demos selections/weblinx_demos_initial120.txt --scores e2_full_qwen3vl8b.jsonl --out e2_diagnostic.json
  all 500 demonstrations:    --demos selections/weblinx_demos_all500.txt --scores e2_500_qwen3vl8b.jsonl --out e2_diagnostic_500.json
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import user_bootstrap
from sightrec.weblinx import build

ap = argparse.ArgumentParser()
ap.add_argument("--demos", default="selections/weblinx_demos_initial120.txt")
ap.add_argument("--scores", default="e2_full_qwen3vl8b.jsonl", help="next-click predictions (results/) of 41_weblinx_next_click.py")
ap.add_argument("--out", default="e2_diagnostic.json")
args = ap.parse_args()
act, ctl, _ = build("data/raw/weblinx/demonstrations", False, demos=args.demos)
by = {a["screen_id"]: a for a in act}
e2 = pd.DataFrame([json.loads(l) for l in open(RESULTS / args.scores)])
p = e2.pivot_table(index=["screen_id", "group"], columns="screen", values="hit", aggfunc="first").reset_index()
rows = []
for c in ctl:
    a = by[c["screen_id"]]
    A, C = Image.open(a["img"]).convert("L"), Image.open(c["img"]).convert("L")
    w = 480
    A2, C2 = np.asarray(A.resize((w, round(A.size[1] * w / A.size[0]))), float), np.asarray(C.resize((w, round(C.size[1] * w / C.size[0]))), float)
    h = min(A2.shape[0], C2.shape[0])
    A2, C2 = A2[:h], C2[:h]
    sa = w / A.size[0]
    x0, y0, x1, y1 = [int(v * sa) for v in a["boxes"][0]]
    mask = np.zeros_like(A2, bool)
    mask[max(0, y0):y1, max(0, x0):x1] = True
    same_pos = all(abs(u - v) * sa < 3 for u, v in zip(a["boxes"][0], c["boxes"][0]))  # target at the same place on both screens
    diff = np.abs(A2 - C2)
    rows.append({"screen_id": c["screen_id"], "outside": float(diff[~mask].mean()), "inside": float(diff[mask].mean()) if mask.any() else np.nan,
                 "same_pos": same_pos})
d = p.merge(pd.DataFrame(rows), on="screen_id").rename(columns={"group": "user_id"})
d["d"] = d.action.astype(float) - d.control.astype(float)
med = d.outside.median()
res = {"median_outside_diff": float(med)}
for name, s in [("all", d), ("outside_diff<=median", d[d.outside <= med]), ("outside_diff>median", d[d.outside > med]),
                ("target_same_position", d[d.same_pos]), ("same_position_and_outside<=median", d[d.same_pos & (d.outside <= med)])]:
    ci = user_bootstrap(s, ["d"])
    res[name] = {"n": int(len(s)), "hit_action": float(s.action.mean()), "hit_control": float(s.control.mean()), "d": float(s.d.mean()), "d_CI95": ci["d"]}
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
print(json.dumps(res, indent=1))
