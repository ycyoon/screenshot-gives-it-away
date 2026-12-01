"""CUA-Suite rendering check with the blinded rater 1: cursor within 25 px of the click and cursor visible anywhere,
click-time frame (R1) versus the midpoint frame (R3) of the same 100 clicks. Exact McNemar tests.
Usage: python scripts/91_cuasuite_rater1_eval.py --data <project data dir>"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results/cuasuite_rater1.json")
a = ap.parse_args()
D = Path(a.data) / "interim" / "cuasuite_crops"
k = pd.read_csv(D / "key_hidden" / "_KEY_HIDDEN.csv")
lab = pd.read_csv(D / "blind" / "labels_rater1.csv")
lab.columns = ["crop_id", "near", "anywhere"]
d = k.merge(lab, on="crop_id", validate="1:1")
assert len(d) == len(k) == 200
res = {"n_clicks": int(d.uid.nunique())}
for name, f in [("near_25px_unsure_as_no", lambda s: s == "yes"), ("near_25px_unsure_as_yes", lambda s: s.isin(["yes", "unsure"])),
                ("visible_anywhere", lambda s: s == "yes")]:
    col = "near" if name.startswith("near") else "anywhere"
    p = d.assign(y=f(d[col]).astype(int)).pivot(index="uid", columns="rule", values="y")
    b, c = int(((p.R1 == 1) & (p.R3 == 0)).sum()), int(((p.R1 == 0) & (p.R3 == 1)).sum())
    res[name] = {"R1": int(p.R1.sum()), "R3": int(p.R3.sum()), "n": int(len(p)), "only_R1": b, "only_R3": c,
                 "mcnemar_p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
