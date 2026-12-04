"""CUA-Suite, registered addition G : rater 1 on all six rules of the same 100 clicks.

Joins the blind2 labels (R1b, R2, R4, R5; blind2/labels_rater1.csv + key_hidden2/key.csv) with the earlier blind labels
(R1, R3; blind/labels_rater1.csv + key_hidden/_KEY_HIDDEN.csv). Per rule: rate of cursor within 25 px of the click and
of cursor visible anywhere. Each rule vs R1 (click-time frame): exact McNemar; Holm over the four registered
comparisons (R1b, R2, R4, R5) per outcome. R3 vs R1 (already reported in cuasuite_rater1.json) is listed unadjusted.
Usage: python scripts/91b_cuasuite_rater1_all_rules_eval.py --data <project data dir>"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results/additional_cuasuite_rater1_all_rules.json")
a = ap.parse_args()
D = Path(a.data) / "interim" / "cuasuite_crops"
HOLM_FAMILY = ["R1b", "R2", "R4", "R5"]
RULES = ["R1", "R1b", "R2", "R3", "R4", "R5"]


def joined(key_path, lab_path, n_expected):
    k = pd.read_csv(key_path, dtype=str)
    lab = pd.read_csv(lab_path, dtype=str)
    lab.columns = ["crop_id", "near", "anywhere"]
    for c in ["near", "anywhere"]:
        lab[c] = lab[c].str.strip().str.lower()
    d = k.merge(lab, on="crop_id", validate="1:1")
    assert len(d) == len(k) == n_expected, (key_path, len(d), len(k))
    assert d.near.isin(["yes", "no", "unsure"]).all(), "near must be yes/no/unsure"
    assert d.anywhere.isin(["yes", "no"]).all(), "anywhere must be yes/no"
    return d


d1 = joined(D / "key_hidden" / "_KEY_HIDDEN.csv", D / "blind" / "labels_rater1.csv", 200)
d2 = joined(D / "key_hidden2" / "key.csv", D / "blind2" / "labels_rater1.csv", 400)
assert set(d1.uid) == set(d2.uid) and d1.uid.nunique() == 100
d = pd.concat([d1, d2], ignore_index=True)
assert sorted(d.rule.unique()) == sorted(RULES) and d.groupby("rule").size().eq(100).all()


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


res = {"n_clicks": int(d.uid.nunique()), "n_crops": int(len(d)),
       "note": "R1/R3 labelled in the earlier blinded session (blind/), R1b/R2/R4/R5 in blind2/; same rater 1, same 100 clicks. "
               "Holm over R1b, R2, R4, R5 vs R1 per outcome; R3 vs R1 unadjusted (reported before).",
       "outcomes": {}}
for name, col, f in [("near_25px_unsure_as_no", "near", lambda s: s == "yes"),
                     ("near_25px_unsure_as_yes", "near", lambda s: s.isin(["yes", "unsure"])),
                     ("visible_anywhere", "anywhere", lambda s: s == "yes")]:
    p = d.assign(y=f(d[col]).astype(int)).pivot(index="uid", columns="rule", values="y")
    out = {"rates": {r: {"k": int(p[r].sum()), "n": int(len(p)), "rate": float(p[r].mean())} for r in RULES}, "vs_R1": {}}
    for r in RULES[1:]:
        b, c = int(((p.R1 == 1) & (p[r] == 0)).sum()), int(((p.R1 == 0) & (p[r] == 1)).sum())
        out["vs_R1"][r] = {"only_R1": b, f"only_{r}": c, "diff_rate": float(p[r].mean() - p.R1.mean()),
                           "mcnemar_exact_p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
    for r, q in zip(HOLM_FAMILY, holm([out["vs_R1"][r]["mcnemar_exact_p"] for r in HOLM_FAMILY])):
        out["vs_R1"][r]["holm_p"] = q
    res["outcomes"][name] = out
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
