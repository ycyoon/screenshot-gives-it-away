"""B0 low-cost baselines on the visible-candidate task, plus leakage probes.

B0_screen_order  top-left first (reading order of OCR title boxes)
B0_dom_rank      original result rank in the page DOM
B0_popularity    number of ratings
B0_rating        star rating
B0_query_rel     BM25 between current search query and title
B0_history_sim   TF-IDF cosine between title and pre-decision history text (in-session + prior sessions)
B0_logreg        logistic regression on the features above, leave-users-out CV within the split
LEAK_hover_raw   hover-orange fraction in the raw screenshot title box (leakage probe, not a model)
LEAK_raw_chroma  mean text chroma in raw title box (independent statistic)
LEAK_neut_*      chroma / darkness of text after neutralization (should be ~chance)
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED, RESULTS, ROOT
from sightrec.screen import neutralize_hover
from sightrec.task import sample_metrics, summarize, tokenize, uniform_regions, user_bootstrap, visible_candidates

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev_pilot")
ap.add_argument("--samples", default="opera_choice_valid.jsonl")
ap.add_argument("--tag", default="", help="suffix for output files, e.g. _prehover")
ap.add_argument("--skip_empty_folds", action="store_true", help="skip CV folds with no test user (needed when the split has <5 users)")
args = ap.parse_args()

samples = [json.loads(l) for l in open(PROCESSED / args.samples)]
samples = [s for s in samples if s["split"] == args.split]


def price_val(p):
    try:
        return float(p.replace("$", "").replace(",", "").split()[0])
    except Exception:
        return np.nan


def residual_cues_after_neutralization(s, cands):
    """Probe computed with a different statistic than the one used to neutralize."""
    from sightrec.screen import box_appearance_features, box_text_stats

    img = Image.open(ROOT / s["screenshot_path"]).convert("RGB")
    boxes = uniform_regions(s)  # identical region size for every candidate (see task.uniform_regions)
    neut = np.asarray(neutralize_hover(img, list(boxes.values())))
    raw = np.asarray(img)
    stats = [box_text_stats(neut, boxes[c["slug"]]) + box_text_stats(raw, boxes[c["slug"]]) for c in cands]
    app = [(box_appearance_features(raw, boxes[c["slug"]]), box_appearance_features(neut, boxes[c["slug"]])) for c in cands]
    return stats, app


rows = []  # one row per (sample, candidate)
for s in samples:
    cands = visible_candidates(s)
    titles = [c["title"] for c in cands]
    q = tokenize(s["search_query"])
    bm = BM25Okapi([tokenize(t) or ["_"] for t in titles])
    rel = bm.get_scores(q) if q else np.zeros(len(cands))
    h = s["history_before_decision"]
    hist = " ".join(e["text"] for e in h["in_session"] + h["prior_sessions"])
    if hist.strip():
        vec = TfidfVectorizer().fit(titles + [hist])
        hs = cosine_similarity(vec.transform(titles), vec.transform([hist]))[:, 0]
    else:
        hs = np.zeros(len(cands))
    cues, app = residual_cues_after_neutralization(s, cands)
    prices = np.array([price_val(c["price"]) for c in cands])
    med = np.nanmedian(prices) if np.isfinite(prices).any() else np.nan
    for i, c in enumerate(cands):
        rows.append(
            {
                "sample_id": s["sample_id"],
                "user_id": s["user_id"],
                "n_cands": len(cands),
                "is_target": int(c["slug"] == s["observed_choice"]),
                "screen_order": c["screen_order"],
                "dom_rank": c["dom_rank"],
                "log_rating_count": np.log1p(c["rating_count"] or 0),
                "rating": c["rating"] if c["rating"] is not None else 0.0,
                "has_rating": int(c["rating"] is not None),
                "query_rel": float(rel[i]),
                "history_sim": float(hs[i]),
                "sponsored": int(c["sponsored_link"]),
                "rel_price": float(prices[i] / med) if np.isfinite(prices[i]) and med and np.isfinite(med) else 1.0,
                "box_y": c["box_norm"][1],
                "box_x": c["box_norm"][0],
                "hover_raw": c["hover_frac"],
                "neut_chroma": cues[i][0],
                "neut_darkness": cues[i][1],
                "raw_chroma": cues[i][2],
                "raw_darkness": cues[i][3],
                **{f"app_raw_{k}": float(v) for k, v in enumerate(app[i][0])},
                **{f"app_neut_{k}": float(v) for k, v in enumerate(app[i][1])},
            }
        )
df = pd.DataFrame(rows)

FEATS = ["screen_order", "dom_rank", "log_rating_count", "rating", "has_rating", "query_rel", "history_sim", "sponsored", "rel_price", "box_y", "box_x"]
# Leave-users-out CV (5 folds by user) for the small learned baseline.
users = np.array(sorted(df.user_id.unique()))
rng = np.random.default_rng(0)
rng.shuffle(users)
fold_of = {u: i % 5 for i, u in enumerate(users)}
df["fold"] = df.user_id.map(fold_of)
df["logreg"] = 0.0
for k in range(5):
    tr, te = df.fold != k, df.fold == k
    if args.skip_empty_folds and not te.any():
        continue
    X = df.loc[tr, FEATS].to_numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, df.loc[tr, "is_target"])
    df.loc[te, "logreg"] = clf.decision_function((df.loc[te, FEATS].to_numpy() - mu) / sd)

# Learned leakage probe: can box appearance alone find the clicked item? (leave-users-out CV)
for kind in ["raw", "neut"]:
    cols = [c for c in df.columns if c.startswith(f"app_{kind}_")]
    # within-screen standardization so the probe uses relative appearance among candidates
    Z = df.groupby("sample_id")[cols].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6)).fillna(0.0)
    df[f"probe_{kind}"] = 0.0
    for k in range(5):
        tr, te = df.fold != k, df.fold == k
        if args.skip_empty_folds and not te.any():
            continue
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(Z[tr], df.loc[tr, "is_target"])
        df.loc[te, f"probe_{kind}"] = clf.decision_function(Z[te])

SCORERS = {
    "B0_screen_order": lambda g: -g.screen_order,
    "B0_dom_rank": lambda g: -g.dom_rank,
    "B0_popularity": lambda g: g.log_rating_count,
    "B0_rating": lambda g: g.rating,
    "B0_query_rel": lambda g: g.query_rel,
    "B0_history_sim": lambda g: g.history_sim,
    "B0_logreg_cv": lambda g: g.logreg,
    "LEAK_hover_raw": lambda g: g.hover_raw,
    "LEAK_raw_chroma": lambda g: g.raw_chroma,
    "LEAK_neut_chroma": lambda g: g.neut_chroma,
    "LEAK_neut_darkness_low": lambda g: -g.neut_darkness,
    "LEAK_neut_darkness_high": lambda g: g.neut_darkness,
    "LEAK_learned_probe_raw": lambda g: g.probe_raw,
    "LEAK_learned_probe_neut": lambda g: g.probe_neut,
}
per = []
for sid, g in df.groupby("sample_id", sort=False):
    t = int(np.argmax(g.is_target.to_numpy()))
    rec = {"sample_id": sid, "user_id": g.user_id.iloc[0], "n_cands": len(g)}
    for name, f in SCORERS.items():
        for k, v in sample_metrics(f(g).to_numpy(), t).items():
            rec[f"{name}:{k}"] = v
    per.append(rec)
per = pd.DataFrame(per)
RESULTS.mkdir(exist_ok=True)
per.to_csv(RESULTS / f"baseline_ranks_{args.split}{args.tag}.csv", index=False)
df.to_csv(RESULTS / f"baseline_features_{args.split}{args.tag}.csv", index=False)

out = {}
for name in SCORERS:
    m = summarize(per, f"{name}:", per.n_cands)
    ci = user_bootstrap(per, [f"{name}:rr", f"{name}:hit1"])
    m["MRR_CI95"], m["Hit@1_CI95"] = ci[f"{name}:rr"], ci[f"{name}:hit1"]
    out[name] = m
json.dump(out, open(RESULTS / f"baseline_metrics_{args.split}{args.tag}.json", "w"), indent=1)
print(pd.DataFrame(out).T[["n", "MRR", "MRR_CI95", "Hit@1", "Hit@5", "random_MRR", "random_Hit@1"]].to_string())

print("candidates per sample:", per.n_cands.describe().round(2).to_dict())
