"""Combination model: candidate-level logistic regression on B0 features + VLM scores.

Pooled dev_pilot + holdout_users pre-hover decisions, user-grouped 5-fold CV, repeated over CV seeds (exploratory).
VLM scores are log-softmax-normalized within each screen. Rows of baseline_features_* follow visible_candidates()
order, the same order as the VLM records' slugs, so they are joined by (sample_id, position).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.task import sample_metrics, user_bootstrap

B0 = ["screen_order", "dom_rank", "log_rating_count", "rating", "has_rating", "query_rel", "history_sim", "sponsored", "rel_price", "box_y", "box_x"]
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="q2b,q8b,q32b", help="score-file tags; q2b = original 2B files (no suffix)")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--out", default="combo_lr_prehover.json")
args = ap.parse_args()

feat = pd.concat([pd.read_csv(RESULTS / f"baseline_features_{sp}_prehover.csv") for sp in ["dev_pilot", "holdout_users"]], ignore_index=True)
feat["pos"] = feat.groupby("sample_id").cumcount()
models = args.models.split(",")
for m in models:
    for sp in ["dev_pilot", "holdout_users"]:
        fn = f"vlm_scores_{sp}_prehover.jsonl" if m == "q2b" else f"vlm_scores_{sp}_prehover_{m}.jsonl"
        for l in open(RESULTS / fn):
            r = json.loads(l)
            if r["condition"] not in ("B1", "B3_raw"):
                continue
            idx = feat.index[feat.sample_id == r["sample_id"]]
            assert len(idx) == len(r["slugs"]), (r["sample_id"], len(idx), len(r["slugs"]))
            feat.loc[idx, f"{m}_{r['condition']}"] = log_softmax(np.array(r["scores"]))
assert feat[[c for c in feat.columns if c.startswith("q")]].notna().all().all(), "missing VLM scores"

SETS = {"LR_B0": B0}
for m in models:
    SETS[f"LR_B0+{m}_B1"] = B0 + [f"{m}_B1"]
    SETS[f"LR_B0+{m}_B1+B3"] = B0 + [f"{m}_B1", f"{m}_B3_raw"]
    SETS[f"{m}_B3_raw_only"] = None  # raw VLM score, no learning (reference)
users = np.array(sorted(feat.user_id.unique()))
per_seed = []
for seed in range(args.seeds):
    rng = np.random.default_rng(seed)
    u = users.copy()
    rng.shuffle(u)
    fold = feat.user_id.map({x: i % 5 for i, x in enumerate(u)})
    for name, cols in SETS.items():
        if cols is None:
            feat[name] = feat[name.removesuffix("_only")]
            continue
        feat[name] = 0.0
        for k in range(5):
            tr, te = fold != k, fold == k
            X = feat.loc[tr, cols].to_numpy()
            mu, sd = X.mean(0), X.std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=3000).fit((X - mu) / sd, feat.loc[tr, "is_target"])
            feat.loc[te, name] = clf.decision_function((feat.loc[te, cols].to_numpy() - mu) / sd)
    for sid, g in feat.groupby("sample_id", sort=False):
        t = int(np.argmax(g.is_target.to_numpy()))
        rec = {"seed": seed, "sample_id": sid, "user_id": g.user_id.iloc[0]}
        rec["B0_dom_rank"] = sample_metrics(-g.dom_rank.to_numpy(), t)["rr"]
        for name in SETS:
            rec[name] = sample_metrics(g[name].to_numpy(), t)["rr"]
        per_seed.append(rec)
P = pd.DataFrame(per_seed)
names = ["B0_dom_rank"] + list(SETS)
res = {"n": int(P.sample_id.nunique()), "users": int(P.user_id.nunique()), "seeds": args.seeds, "MRR": {}, "diffs": {}}
avg = P.groupby(["sample_id", "user_id"])[names].mean().reset_index()  # per-sample RR averaged over CV seeds
for n in names:
    res["MRR"][n] = {"mean_over_seeds": float(P.groupby("seed")[n].mean().mean()),
                     "seed_range": [float(P.groupby("seed")[n].mean().min()), float(P.groupby("seed")[n].mean().max())],
                     "CI95_seedavg": user_bootstrap(avg, [n])[n]}
pairs = [("LR_B0", "B0_dom_rank")]
for m in models:
    pairs += [(f"LR_B0+{m}_B1+B3", "LR_B0"), (f"LR_B0+{m}_B1", "LR_B0"), (f"LR_B0+{m}_B1+B3", f"LR_B0+{m}_B1"), (f"LR_B0+{m}_B1+B3", "B0_dom_rank")]
for a, b in pairs:
    d = avg[["user_id"]].assign(d=avg[a] - avg[b])
    res["diffs"][f"{a} - {b}"] = {"d_MRR": float(d.d.mean()), "CI95": user_bootstrap(d, ["d"])["d"],
                                   "seed_range": [float((P.groupby("seed")[a].mean() - P.groupby("seed")[b].mean()).min()),
                                                  float((P.groupby("seed")[a].mean() - P.groupby("seed")[b].mean()).max())]}
json.dump(res, open(RESULTS / args.out, "w"), indent=1)
for n, v in res["MRR"].items():
    print(f"{n:28s} {v['mean_over_seeds']:.3f} [{v['CI95_seedavg'][0]:.3f}, {v['CI95_seedavg'][1]:.3f}] seeds {v['seed_range'][0]:.3f}-{v['seed_range'][1]:.3f}")
for k, v in res["diffs"].items():
    print(f"{k:45s} {v['d_MRR']:+.3f} [{v['CI95'][0]:+.3f}, {v['CI95'][1]:+.3f}] seeds {v['seed_range'][0]:+.3f}..{v['seed_range'][1]:+.3f}")
