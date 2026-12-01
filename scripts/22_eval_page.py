"""Evaluate the page-wide candidate task (scripts/20_page_rank.py): metrics, user-bootstrap CIs, paired differences.

P0_dom_rank (page order) is computed from the same records. Subsets by whether the clicked card is visible on the
pre-action screen (defined from the target, so diagnostic only).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import sample_metrics, user_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--scores", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pairs", default="P3_raw-P1_vis,P1_vis-P1,P3_raw-P1,P1-P0_dom_rank,P1_vis-P0_dom_rank,P3_raw-P0_dom_rank")
args = ap.parse_args()

rows = []
for fn in args.scores:
    for l in open(RESULTS / fn):
        r = json.loads(l)
        t = r["slugs"].index(r["target"])
        base = {"sample_id": r["sample_id"], "user_id": r["user_id"], "split": r["split"], "n_cands": len(r["slugs"]),
                "target_visible": bool(r["visible"][t]), "n_visible": int(sum(r["visible"]))}
        rows.append({**base, "condition": r["condition"], "n_input_tokens": r["n_input_tokens"], "latency_s": r["latency_s"],
                     "first_digit_mass": r["first_digit_mass"], **sample_metrics(r["scores"], t)})
        if r["condition"] == "P1":
            rows.append({**base, "condition": "P0_dom_rank", **sample_metrics([-d for d in r["dom_rank"]], t)})
df = pd.DataFrame(rows).drop_duplicates(["sample_id", "condition"])
conds = sorted(df.condition.unique())
complete = df.groupby("sample_id").condition.nunique() == len(conds)
df = df[df.sample_id.isin(complete[complete].index)]


def block(d0):
    out = {}
    for c in conds:
        d = d0[d0.condition == c].reset_index(drop=True)
        ci = user_bootstrap(d, ["rr", "hit1"])
        out[c] = {"n": int(len(d)), "users": int(d.user_id.nunique()), "MRR": float(d.rr.mean()), "MRR_CI95": ci["rr"],
                  "Hit@1": float(d.hit1.mean()), "Hit@5": float(d.hit5.mean()),
                  "random_MRR": float(np.mean([np.mean(1.0 / np.arange(1, n + 1)) for n in d.n_cands]))}
        if "first_digit_mass" in d and d.first_digit_mass.notna().any():
            out[c]["mean_first_digit_mass"] = float(d.first_digit_mass.mean())
            out[c]["mean_input_tokens"] = float(d.n_input_tokens.mean())
            out[c]["median_latency_s"] = float(d.latency_s.median())
    diffs = {}
    for pair in args.pairs.split(","):
        a, b = pair.split("-", 1)
        if a not in conds or b not in conds:
            continue
        j = d0[d0.condition == a].set_index("sample_id")[["user_id", "rr", "hit1"]].join(
            d0[d0.condition == b].set_index("sample_id")[["rr", "hit1"]], rsuffix="_b")
        j["d_rr"], j["d_hit1"] = j.rr - j.rr_b, j.hit1 - j.hit1_b
        ci = user_bootstrap(j.reset_index(), ["d_rr", "d_hit1"])
        diffs[pair] = {"d_MRR": float(j.d_rr.mean()), "d_MRR_CI95": ci["d_rr"], "d_Hit@1": float(j.d_hit1.mean()),
                       "d_Hit@1_CI95": ci["d_hit1"], "n_better": int((j.d_rr > 1e-9).sum()), "n_worse": int((j.d_rr < -1e-9).sum())}
    return {"conditions": out, "paired_differences": diffs}


res = {"all": block(df)}
for split in sorted(df.split.unique()):
    res[f"split={split}"] = block(df[df.split == split])
for flag in [True, False]:
    res[f"target_visible={flag}"] = block(df[df.target_visible == flag])
info = df[df.condition == conds[0]]
res["candidates"] = {"n_cands_median": float(info.n_cands.median()), "n_cands_range": [int(info.n_cands.min()), int(info.n_cands.max())],
                     "n_visible_median": float(info.n_visible.median()), "target_visible_frac": float(info.target_visible.mean())}
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
df.to_csv(RESULTS / args.out.replace(".json", "_per_sample.csv"), index=False)
for k in ["all"] + [k for k in res if k.startswith(("split=", "target_visible="))]:
    print("==", k)
    print(pd.DataFrame(res[k]["conditions"]).T[["n", "MRR", "MRR_CI95", "Hit@1", "Hit@5", "random_MRR"]].to_string())
    for p, v in res[k]["paired_differences"].items():
        print(f"  {p}: {v['d_MRR']:+.3f} [{v['d_MRR_CI95'][0]:+.3f}, {v['d_MRR_CI95'][1]:+.3f}]  better/worse {v['n_better']}/{v['n_worse']}")
print(res["candidates"])
