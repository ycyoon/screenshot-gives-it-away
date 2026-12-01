"""Evaluate the synthetic-cursor test (--e1: output files of 40_synthetic_cursor_test.py) and the WebLINX next-click
test (--e2: an output file of 41_weblinx_next_click.py).

Synthetic-cursor test: hit = prediction within 50 px of the recorded click; attraction = P(within 50 px of the
    distractor | cursor_far) - P(within 50 px of the same point | clean); cursor gain = hit(cursor_gt) - hit(clean).
    Parse failures count as misses. Task-level cluster bootstrap 95% CIs (2,000 replicates). Pre-registered primary
    comparison: attraction(OpenCUA-7B) - attraction(Qwen2.5-VL-7B). Output keys E1_<model>, E1_primary_..., E1_go.
Next-click test: hit = point inside the target bbox; difference action-time - earlier screen, demonstration-level
    cluster bootstrap 95% CI (2,000 replicates). Output key E2.
"""
import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import user_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--e1", nargs="*", default=[])
ap.add_argument("--e2", default=None)
ap.add_argument("--out", required=True)
args = ap.parse_args()
res = {}


def near(px, py, x, y, r=50):
    return px is not None and py is not None and math.hypot(px - x, py - y) <= r


if args.e1:
    rows = [json.loads(l) for f in args.e1 for l in open(RESULTS / f)]
    df = pd.DataFrame(rows)
    df["hit"] = [near(r.px, r.py, r.gx, r.gy) for r in df.itertuples()]
    df["at_far"] = [near(r.px, r.py, r.fx, r.fy) for r in df.itertuples()]
    df["parsed"] = df.px.notna()
    per = {}
    for m, g in df.groupby("model"):
        p = g.pivot_table(index=["step_uid", "task_id"], columns="cond", values=["hit", "at_far"], aggfunc="first").dropna()
        p.columns = [f"{a}_{b}" for a, b in p.columns]
        p = p.reset_index().rename(columns={"task_id": "user_id"}).astype({c: float for c in p.columns if c.startswith(("hit", "at_far"))})
        p["attraction"] = p.at_far_cursor_far - p.at_far_clean
        p["gt_gain"] = p.hit_cursor_gt - p.hit_clean
        ci = user_bootstrap(p, ["attraction", "gt_gain", "hit_clean"])
        res[f"E1_{m}"] = {"n_steps": int(len(p)), "n_tasks": int(p.user_id.nunique()),
                          "parse_rate": {c: float(g[g.cond == c].parsed.mean()) for c in ["clean", "cursor_gt", "cursor_far"]},
                          "hit": {c: float(p[f"hit_{c}"].mean()) for c in ["clean", "cursor_gt", "cursor_far"]},
                          "at_far": {c: float(p[f"at_far_{c}"].mean()) for c in ["clean", "cursor_gt", "cursor_far"]},
                          "attraction": float(p.attraction.mean()), "attraction_CI95": ci["attraction"],
                          "gt_gain": float(p.gt_gain.mean()), "gt_gain_CI95": ci["gt_gain"]}
        per[m] = p.set_index("step_uid")
    if len(per) == 2:
        a, b = per["opencua7b"], per["qwen25vl7b"]
        j = a[["user_id", "attraction", "gt_gain"]].join(b[["attraction", "gt_gain"]], rsuffix="_b", how="inner")
        j["d_attr"], j["d_gain"] = j.attraction - j.attraction_b, j.gt_gain - j.gt_gain_b
        ci = user_bootstrap(j.reset_index(), ["d_attr", "d_gain"])
        res["E1_primary_opencua_minus_qwen"] = {"n": int(len(j)), "d_attraction": float(j.d_attr.mean()), "d_attraction_CI95": ci["d_attr"],
                                                "d_gt_gain": float(j.d_gain.mean()), "d_gt_gain_CI95": ci["d_gain"]}
        oc = res["E1_opencua7b"]
        res["E1_go"] = {"opencua_attraction>=0.10": oc["attraction"] >= 0.10,
                        "opencua_gain_minus_qwen>=0.10": res["E1_primary_opencua_minus_qwen"]["d_gt_gain"] >= 0.10}

if args.e2:
    d = pd.DataFrame([json.loads(l) for l in open(RESULTS / args.e2)])
    p = d.pivot_table(index=["screen_id", "group"], columns="screen", values="hit", aggfunc="first").dropna().reset_index()
    p = p.rename(columns={"group": "user_id"}).astype({"action": float, "control": float})
    p["d"] = p.action - p.control
    ci = user_bootstrap(p, ["d", "action", "control"])
    res["E2"] = {"n_pairs": int(len(p)), "n_demos": int(p.user_id.nunique()), "hit_action": float(p.action.mean()), "hit_action_CI95": ci["action"],
                 "hit_control": float(p.control.mean()), "hit_control_CI95": ci["control"], "d": float(p.d.mean()), "d_CI95": ci["d"],
                 "action_only": int(((p.action == 1) & (p.control == 0)).sum()), "control_only": int(((p.action == 0) & (p.control == 1)).sum()),
                 "parse_rate": float(d.px.notna().mean()), "go_d>=0.05": float(p.d.mean()) >= 0.05}
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
print(json.dumps(res, indent=1))
