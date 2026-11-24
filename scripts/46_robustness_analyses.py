"""Robustness analyses without new model runs: equivalence tests (TOST, margin 0.05 MRR), user-level sign-flip permutation tests, the OPeRA difference-in-differences, and WebLINX re-scoring with a common target box.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS

from sightrec.stats import summarize  # noqa: E402


def pivot(path, conds):
    d = pd.read_csv(RESULTS / path)
    p = d.pivot_table(index=["sample_id", "user_id"], columns="condition", values="rr").reset_index()
    return p.dropna(subset=conds)


res = {"part2_equivalence": {}, "permutation": {}}
# ---- equivalence and permutation tests for the OPeRA click-prediction comparisons ----
p = pivot("vlm_per_sample_holdout_users_prehover.csv", ["B3_raw", "B1"])
res["part2_equivalence"]["OPeRA primary 2B held-out B3_raw-B1"] = summarize(p.B3_raw - p.B1, p.user_id)
for m, suf in [("2B", ""), ("4B", "_q4b"), ("8B", "_q8b"), ("32B", "_q32b")]:
    q = pd.concat([pivot(f"vlm_per_sample_{sp}_prehover{suf}.csv", ["B3_raw", "B1", "B1_ocr"]) for sp in ["dev_pilot", "holdout_users"]])
    res["part2_equivalence"][f"OPeRA 137 {m} B3_raw-B1"] = summarize(q.B3_raw - q.B1, q.user_id)
    res["part2_equivalence"][f"OPeRA 137 {m} B3_raw-B1_ocr"] = summarize(q.B3_raw - q.B1_ocr, q.user_id)
for m in ["q2b", "q4b", "q8b", "q32b"]:
    q = pivot(f"page_metrics_{m}_per_sample.csv", ["P3_raw", "P1_vis"])
    res["part2_equivalence"][f"page-wide {m} P3_raw-P1_vis"] = summarize(q.P3_raw - q.P1_vis, q.user_id)
q = pivot("traj_metrics_q8b_per_sample.csv", ["T1_ocr", "P1_vis", "T3_traj"])
res["part2_equivalence"]["trajectory 8B T1_ocr-P1_vis (316)"] = summarize(q.T1_ocr - q.P1_vis, q.user_id)
res["part2_equivalence"]["trajectory 8B T3_traj-T1_ocr (316)"] = summarize(q.T3_traj - q.T1_ocr, q.user_id)

# ---- OPeRA difference-in-differences: click-time gain minus pre-action gain (held-out, 76) ----
ct = pivot("vlm_per_sample_holdout_users.csv", ["B3_raw", "B1"]).set_index("sample_id")
ph = pivot("vlm_per_sample_holdout_users_prehover.csv", ["B3_raw", "B1"]).set_index("sample_id")
j = ph[["user_id"]].join((ct.B3_raw - ct.B1).rename("click")).join((ph.B3_raw - ph.B1).rename("pre")).dropna()
res["opera_reversal_did"] = {"click_gain": summarize(j.click, j.user_id, equiv=False), "pre_gain": summarize(j.pre, j.user_id, equiv=False),
                 "difference_in_differences": summarize(j.click - j.pre, j.user_id, equiv=False)}

# ---- permutation tests for the leak audit and the WebLINX next-click test ----
op = pd.read_csv(RESULTS / "leak_probe_opera_per_screen.csv")
for fam in ["appearance", "app+ring", "geometry"]:
    a = op[(op.set == "clicktime_paired") & (op.family == fam)].set_index("screen_id")
    c = op[(op.set == "prehover_paired") & (op.family == fam)].set_index("screen_id")
    jj = a[["user_id", "rr", "hit1"]].join(c[["rr", "hit1"]], rsuffix="_c")
    res["permutation"][f"OPeRA probe {fam} dMRR"] = summarize(jj.rr - jj.rr_c, jj.user_id, equiv=False)
    res["permutation"][f"OPeRA probe {fam} dHit1"] = summarize(jj.hit1 - jj.hit1_c, jj.user_id, equiv=False)
for name, f in [("WebLINX next-click Qwen3-VL-8B initial", "e2_full_qwen3vl8b.jsonl"), ("WebLINX next-click Qwen3-VL-8B replication", "e2_ext_qwen3vl8b.jsonl"),
                ("WebLINX next-click Qwen2.5-VL-7B initial", "e2b_full_qwen25vl7b.jsonl"), ("WebLINX next-click Qwen2.5-VL-7B replication", "e2_ext_qwen25vl7b.jsonl")]:
    e = pd.DataFrame([json.loads(l) for l in open(RESULTS / f)])
    pp = e.pivot_table(index=["screen_id", "group"], columns="screen", values="hit", aggfunc="first").dropna().reset_index()
    res["permutation"][name] = summarize(pp.action.astype(float) - pp.control.astype(float), pp.group, equiv=False)

# ---- WebLINX re-scoring with a common target box (Qwen3-VL-8B, 500 demos) ----
e = pd.DataFrame([json.loads(l) for l in open(RESULTS / "e2_500_qwen3vl8b.jsonl")])
A = e[e.screen == "action"].set_index("screen_id")
C = e[e.screen == "control"].set_index("screen_id")
J = A[["group", "px", "py", "box", "hit"]].join(C[["px", "py", "box", "hit"]], rsuffix="_c").dropna(subset=["box", "box_c"])
J["same"] = [max(abs(u - v) for u, v in zip(a, c)) < 3 for a, c in zip(J.box, J.box_c)]
S = J[J.same].copy()


def inside(px, py, b):
    return px is not None and not (isinstance(px, float) and np.isnan(px)) and b[0] <= px <= b[2] and b[1] <= py <= b[3]


inter = [[max(a[0], c[0]), max(a[1], c[1]), min(a[2], c[2]), min(a[3], c[3])] for a, c in zip(S.box, S.box_c)]
area = lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1])
S["hit_a_E"] = [inside(x, y, b) for x, y, b in zip(S.px, S.py, S.box_c)]
S["hit_c_E"] = [inside(x, y, b) for x, y, b in zip(S.px_c, S.py_c, S.box_c)]
S["hit_a_I"] = [inside(x, y, b) for x, y, b in zip(S.px, S.py, inter)]
S["hit_c_I"] = [inside(x, y, b) for x, y, b in zip(S.px_c, S.py_c, inter)]
S["area_ratio"] = [area(a) / max(1, area(c)) for a, c in zip(S.box, S.box_c)]
res["weblinx_common_box"] = {"pairs_same_position": int(len(S)), "pairs_total": int(len(J)),
             "own_boxes": summarize(S.hit.astype(float) - S.hit_c.astype(float), S.group, equiv=False),
             "earlier_box_both": summarize(S.hit_a_E.astype(float) - S.hit_c_E.astype(float), S.group, equiv=False),
             "intersection_box_both": summarize(S.hit_a_I.astype(float) - S.hit_c_I.astype(float), S.group, equiv=False),
             "box_area_ratio_action_over_earlier": {"median": float(S.area_ratio.median()), "p05": float(S.area_ratio.quantile(0.05)),
                                                    "p95": float(S.area_ratio.quantile(0.95))}}
S[["group"]].assign(hit_a_E=S.hit_a_E, hit_c_E=S.hit_c_E).to_csv(RESULTS / "r4_same_position_pairs.csv")
json.dump(res, open(RESULTS / "robustness_analyses.json", "w"), indent=1)


def fmt(v):
    s = f"{v['mean']:+.3f} [{v['CI95'][0]:+.3f}, {v['CI95'][1]:+.3f}] perm p={v['perm_p']:.4f} (n={v['n']}, clusters={v['clusters']})"
    if "CI90" in v:
        s += f" | 90% [{v['CI90'][0]:+.3f}, {v['CI90'][1]:+.3f}] equiv±0.05={v['equivalent_within_0_05']}"
    return s


for sec in ["part2_equivalence", "permutation"]:
    print("==", sec)
    for k, v in res[sec].items():
        print(f"  {k:45s} {fmt(v)}")
print("== OPeRA difference-in-differences")
for k, v in res["opera_reversal_did"].items():
    print(f"  {k:45s} {fmt(v)}")
print("== WebLINX common box", res["weblinx_common_box"]["pairs_same_position"], "/", res["weblinx_common_box"]["pairs_total"], res["weblinx_common_box"]["box_area_ratio_action_over_earlier"])
for k in ["own_boxes", "earlier_box_both", "intersection_box_both"]:
    print(f"  {k:45s} {fmt(res['weblinx_common_box'][k])}")
