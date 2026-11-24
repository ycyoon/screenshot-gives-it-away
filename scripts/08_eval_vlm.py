"""Evaluate VLM condition scores: metrics, user-bootstrap CIs, paired differences, cost stats.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import sample_metrics, summarize, user_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="vlm_scores_dev_pilot.jsonl")
ap.add_argument("--split", default="dev_pilot")
ap.add_argument("--tag", default="")
ap.add_argument("--base_tag", default=None, help="tag of the baseline files (default: --tag)")
ap.add_argument("--pairs", default="B3_neutral-B1,B3_raw-B3_neutral,B3_raw-B1")
args = ap.parse_args()
base_tag = args.tag if args.base_tag is None else args.base_tag

recs = [json.loads(l) for l in open(RESULTS / args.scores)]
rows = []
for r in recs:
    t = r["slugs"].index(r["target"])
    m = sample_metrics(r["scores"], t)
    top = int(np.argmax(r["scores"]))
    rows.append({"sample_id": r["sample_id"], "user_id": r["user_id"], "condition": r["condition"], "n_cands": len(r["slugs"]),
                 "pred_screen_pos": top, "n_input_tokens": r["n_input_tokens"], "n_image_tokens": r["n_image_tokens"],
                 "latency_s": r["latency_s"], "letter_mass": r["letter_mass"], **m})
df = pd.DataFrame(rows)
# keep samples scored under every condition
conds = sorted(df.condition.unique())
complete = df.groupby("sample_id").condition.nunique() == len(conds)
df = df[df.sample_id.isin(complete[complete].index)]

out = {}
for c in conds:
    d = df[df.condition == c].reset_index(drop=True)
    m = summarize(d, "", d.n_cands)
    ci = user_bootstrap(d, ["rr", "hit1"])
    m["MRR_CI95"], m["Hit@1_CI95"] = ci["rr"], ci["hit1"]
    m["mean_input_tokens"] = float(d.n_input_tokens.mean())
    m["mean_image_tokens"] = float(d.n_image_tokens.mean())
    m["median_latency_s"] = float(d.latency_s.median())
    m["mean_letter_mass"] = float(d.letter_mass.mean())
    m["pred_top_is_first_on_screen"] = float((d.pred_screen_pos == 0).mean())
    out[c] = m

base = pd.read_csv(RESULTS / f"baseline_ranks_{args.split}{base_tag}.csv")
diffs = {}
for pair in args.pairs.split(","):
    a, b = pair.split("-")
    if a not in conds or b not in conds:
        continue
    pa = df[df.condition == a].set_index("sample_id")
    pb = df[df.condition == b].set_index("sample_id")
    j = pa[["user_id", "rr", "hit1"]].join(pb[["rr", "hit1"]], rsuffix="_b")
    j["d_rr"] = j.rr - j.rr_b
    j["d_hit1"] = j.hit1 - j.hit1_b
    ci = user_bootstrap(j.reset_index(), ["d_rr", "d_hit1"])
    diffs[pair] = {"d_MRR": float(j.d_rr.mean()), "d_MRR_CI95": ci["d_rr"], "d_Hit@1": float(j.d_hit1.mean()), "d_Hit@1_CI95": ci["d_hit1"],
                   "n_better": int((j.d_rr > 1e-9).sum()), "n_worse": int((j.d_rr < -1e-9).sum()), "n_same": int((j.d_rr.abs() <= 1e-9).sum())}
# compare each VLM condition to the strongest cheap baseline on the same samples
for c in conds:
    d = df[df.condition == c].set_index("sample_id")[["user_id", "rr"]].join(base.set_index("sample_id")[["B0_dom_rank:rr"]])
    d["d"] = d.rr - d["B0_dom_rank:rr"]
    ci = user_bootstrap(d.reset_index(), ["d"])
    diffs[f"{c}-B0_dom_rank"] = {"d_MRR": float(d.d.mean()), "d_MRR_CI95": ci["d"]}

# Diagnostic subsets by whether the clicked title shows hover color in the raw screenshot.
# (Defined from the target's appearance, so these are diagnostics, not an unbiased evaluation.)
feat = pd.read_csv(RESULTS / f"baseline_features_{args.split}{base_tag}.csv")
hov = feat[feat.is_target == 1].set_index("sample_id").hover_raw > 0.02
df["target_hovered"] = df.sample_id.map(hov)
subsets = {}
for flag, name in [(True, "target_hovered"), (False, "target_not_hovered")]:
    d0 = df[df.target_hovered == flag]
    subsets[name] = {c: {"n": int((d0.condition == c).sum()), "MRR": float(d0[d0.condition == c].rr.mean()),
                         "Hit@1": float(d0[d0.condition == c].hit1.mean())} for c in conds}
    for pair in args.pairs.split(","):
        a, b = pair.split("-")
        if a in conds and b in conds:
            pa = d0[d0.condition == a].set_index("sample_id")
            pb = d0[d0.condition == b].set_index("sample_id")
            j = pa[["user_id", "rr"]].join(pb[["rr"]], rsuffix="_b")
            j["d"] = j.rr - j.rr_b
            subsets[name][pair] = {"d_MRR": float(j.d.mean()), "d_MRR_CI95": user_bootstrap(j.reset_index(), ["d"])["d"]}
print(json.dumps(subsets, indent=1))

json.dump({"conditions": out, "paired_differences": diffs, "hover_subsets": subsets}, open(RESULTS / f"vlm_metrics_{args.split}{args.tag}.json", "w"), indent=1)
df.to_csv(RESULTS / f"vlm_per_sample_{args.split}{args.tag}.csv", index=False)
cols = ["n", "MRR", "MRR_CI95", "Hit@1", "Hit@5", "random_MRR", "mean_input_tokens", "mean_image_tokens", "median_latency_s", "mean_letter_mass", "pred_top_is_first_on_screen"]
print(pd.DataFrame(out).T[cols].to_string())
print(json.dumps(diffs, indent=1))
