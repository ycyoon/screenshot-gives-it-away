"""Model-scale summary on pre-action decisions: pooled dev_pilot + holdout_users and per split.

Reads results/vlm_per_sample_{split}_prehover[_{model}].csv written by 08_eval_vlm.py. Exploratory.
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import user_bootstrap

MODELS = {"q2b": "", "q4b": "_q4b", "q8b": "_q8b", "q32b": "_q32b"}
PAIRS = [("B3_raw", "B1"), ("B3_raw", "B1_ocr"), ("B1_ocr", "B1"), ("B3_neutral", "B1"), ("B1", "B0_dom_rank"), ("B3_raw", "B0_dom_rank")]
out = {}
for m, suf in MODELS.items():
    parts = []
    for sp in ["dev_pilot", "holdout_users"]:
        d = pd.read_csv(RESULTS / f"vlm_per_sample_{sp}_prehover{suf}.csv").assign(split=sp)
        b = pd.read_csv(RESULTS / f"baseline_ranks_{sp}_prehover.csv")
        dom = b[["sample_id", "B0_dom_rank:rr"]].rename(columns={"B0_dom_rank:rr": "rr"})
        dom = dom.merge(d[d.condition == "B1"][["sample_id", "user_id"]], on="sample_id").assign(condition="B0_dom_rank", split=sp)
        parts += [d[["sample_id", "user_id", "condition", "rr", "split"]], dom]
    df = pd.concat(parts, ignore_index=True)
    out[m] = {}
    for scope, d0 in [("pooled", df), ("dev_pilot", df[df.split == "dev_pilot"]), ("holdout_users", df[df.split == "holdout_users"])]:
        piv = d0.pivot_table(index=["sample_id", "user_id"], columns="condition", values="rr").reset_index()
        res = {"n": int(len(piv)), "MRR": {c: float(piv[c].mean()) for c in ["B0_dom_rank", "B1", "B1_ocr", "B3_neutral", "B3_raw"]}, "diffs": {}}
        res["MRR_CI95"] = {c: user_bootstrap(piv, [c])[c] for c in ["B1", "B3_raw"]}
        for a, b in PAIRS:
            x = piv[["user_id"]].assign(d=piv[a] - piv[b])
            res["diffs"][f"{a}-{b}"] = {"d_MRR": float(x.d.mean()), "CI95": user_bootstrap(x, ["d"])["d"]}
        out[m][scope] = res
json.dump(out, open(RESULTS / "scale_summary_prehover.json", "w"), indent=1)
for scope in ["pooled", "dev_pilot", "holdout_users"]:
    print(f"== {scope} (n={out['q2b'][scope]['n']})")
    print("model   " + "  ".join(f"{c:>10s}" for c in ["B0_dom", "B1", "B1_ocr", "B3_neut", "B3_raw"]) + "   B3_raw-B1 [95% CI]        B3_raw-B1_ocr       B3_raw-B0_dom")
    for m in MODELS:
        r = out[m][scope]
        mr = "  ".join(f"{r['MRR'][c]:10.3f}" for c in ["B0_dom_rank", "B1", "B1_ocr", "B3_neutral", "B3_raw"])
        f = lambda k: f"{r['diffs'][k]['d_MRR']:+.3f} [{r['diffs'][k]['CI95'][0]:+.3f},{r['diffs'][k]['CI95'][1]:+.3f}]"
        print(f"{m:6s}  {mr}   {f('B3_raw-B1')}  {f('B3_raw-B1_ocr')}  {f('B3_raw-B0_dom_rank')}")
