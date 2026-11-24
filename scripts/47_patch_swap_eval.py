"""Evaluate the WebLINX target-patch swap (Qwen3-VL-8B).

All four screens are scored against the earlier screen's target box (identical to the action-time box on these pairs).
  total     = hit(A)  - hit(C)      action-time vs earlier screen
  leak part = hit(C') - hit(C)      earlier screen with the action-time target patch
  remainder = hit(A)  - hit(A')     action-time screen minus the effect of restoring the earlier target patch
Pre-stated rule: leak part CI lower bound > 0 -> "at least part of the inflation comes from the target region";
leak part >= half of the total -> "mainly from the target region".
"""
import glob
import importlib.util
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS

from sightrec.stats import summarize

sw = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(str(RESULTS / "e2_patchswap_qwen3vl8b_s*.jsonl")))])
orig = pd.DataFrame([json.loads(l) for l in open(RESULTS / "e2_500_qwen3vl8b.jsonl")])


def hit(px, py, b):
    return float(px is not None and px == px and b[0] <= px <= b[2] and b[1] <= py <= b[3])


box = sw.drop_duplicates("screen_id").set_index("screen_id").box_earlier
rows = {}
for r in orig.itertuples():
    if r.screen_id in box.index:
        rows.setdefault(r.screen_id, {"group": r.group})[{"action": "A", "control": "C"}[r.screen]] = hit(r.px, r.py, box[r.screen_id])
for r in sw.itertuples():
    rows[r.screen_id][{"action_with_earlier_patch": "Ap", "earlier_with_action_patch": "Cp"}[r.screen]] = hit(r.px, r.py, r.box_earlier)
d = pd.DataFrame.from_dict(rows, orient="index").dropna()
res = {"n_pairs": int(len(d)), "hit": {k: float(d[k].mean()) for k in ["A", "C", "Ap", "Cp"]},
       "total": summarize(d.A - d.C, d.group, equiv=False), "leak_part": summarize(d.Cp - d.C, d.group, equiv=False),
       "remainder": summarize(d.A - d.Ap, d.group, equiv=False)}
res["leak_share_of_total"] = res["leak_part"]["mean"] / res["total"]["mean"] if res["total"]["mean"] else None
res["remainder_share_of_total"] = res["remainder"]["mean"] / res["total"]["mean"] if res["total"]["mean"] else None
res["decision"] = ("mainly from the target region" if res["leak_part"]["CI95"][0] > 0 and res["leak_share_of_total"] >= 0.5
                   else "at least part from the target region" if res["leak_part"]["CI95"][0] > 0 else "not attributable to the target region")
json.dump(res, open(RESULTS / "patch_swap.json", "w"), indent=1)
print(json.dumps(res, indent=1))
