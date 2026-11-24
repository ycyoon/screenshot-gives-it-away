"""Evaluate the Gemma-3-12B replication of the OPeRA click-prediction analyses (exploratory).
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import sample_metrics

from sightrec.stats import summarize

rows = []
for l in open(RESULTS / "vlm_scores_prehover_gemma12b.jsonl"):
    r = json.loads(l)
    rows.append({"sample_id": r["sample_id"], "user_id": r["user_id"], "cond": r["condition"],
                 "rr": sample_metrics(r["scores"], r["slugs"].index(r["target"]))["rr"]})
v = pd.DataFrame(rows).pivot_table(index=["sample_id", "user_id"], columns="cond", values="rr").reset_index()
b0 = pd.concat([pd.read_csv(RESULTS / f"baseline_ranks_{sp}_prehover.csv")[["sample_id", "B0_dom_rank:rr"]] for sp in ["dev_pilot", "holdout_users"]])
v = v.merge(b0, on="sample_id")
res = {"visible_137": {"MRR": {c: float(v[c].mean()) for c in ["B0_dom_rank:rr", "B1", "B1_ocr", "B3_raw"]},
                       "B3_raw-B1": summarize(v.B3_raw - v.B1, v.user_id), "B3_raw-B1_ocr": summarize(v.B3_raw - v.B1_ocr, v.user_id),
                       "B1_ocr-B1": summarize(v.B1_ocr - v.B1, v.user_id), "B3_raw-B0": summarize(v.B3_raw - v["B0_dom_rank:rr"], v.user_id, equiv=False)}}
p = pd.read_csv(RESULTS / "page_metrics_gemma12b_per_sample.csv").pivot_table(index=["sample_id", "user_id", "target_visible"], columns="condition", values="rr").reset_index()
res["page_316"] = {"MRR": {c: float(p[c].mean()) for c in ["P0_dom_rank", "P1", "P1_vis", "P3_raw"]},
                   "P3_raw-P1_vis": summarize(p.P3_raw - p.P1_vis, p.user_id), "P1_vis-P1": summarize(p.P1_vis - p.P1, p.user_id),
                   "P1_vis-P1 | target visible": summarize((p.P1_vis - p.P1)[p.target_visible], p.user_id[p.target_visible], equiv=False),
                   "P1_vis-P1 | target not visible": summarize((p.P1_vis - p.P1)[~p.target_visible], p.user_id[~p.target_visible], equiv=False),
                   "P3_raw-P1_vis | target visible": summarize((p.P3_raw - p.P1_vis)[p.target_visible], p.user_id[p.target_visible], equiv=False),
                   "P3_raw-P1_vis | target not visible": summarize((p.P3_raw - p.P1_vis)[~p.target_visible], p.user_id[~p.target_visible], equiv=False)}
json.dump(res, open(RESULTS / "gemma_part2.json", "w"), indent=1)
for t, r in res.items():
    print("==", t, {k: round(x, 3) for k, x in r["MRR"].items()})
    for k, x in r.items():
        if k != "MRR":
            s = f"  {k:36s} {x['mean']:+.3f} [{x['CI95'][0]:+.3f}, {x['CI95'][1]:+.3f}] p={x['perm_p']:.4f}"
            if "CI90" in x:
                s += f" | 90% [{x['CI90'][0]:+.3f}, {x['CI90'][1]:+.3f}] equiv={x['equivalent_within_0_05']}"
            print(s)
