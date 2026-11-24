"""Evaluate the WebLINX placebo comparison.

placebo = hit(C1) - hit(C2) (two earlier screens, no action between the leak-free captures and the target click)
action  = hit(A)  - hit(C1) (the original the next-click test contrast on the same pairs)
DiD     = action - placebo
Rule: placebo CI includes 0 and DiD CI lower bound > 0 -> the action-time gain is not explained by the screen being
more recent; if placebo > 0, report its size as a recency component.
"""
import glob
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS

from sightrec.stats import summarize

pl = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(str(RESULTS / "e2_placebo_qwen3vl8b_s*.jsonl")))])
e = pd.DataFrame([json.loads(l) for l in open(RESULTS / "e2_500_qwen3vl8b.jsonl")])
A = e[e.screen == "action"].set_index("screen_id").hit.astype(float)
C1 = e[e.screen == "control"].set_index("screen_id").hit.astype(float)
d = pl.set_index("screen_id")[["group"]].assign(C2=pl.set_index("screen_id").hit.astype(float)).join(A.rename("A")).join(C1.rename("C1")).dropna()
res = {"n_pairs": int(len(d)), "hit": {k: float(d[k].mean()) for k in ["A", "C1", "C2"]},
       "placebo_C1_minus_C2": summarize(d.C1 - d.C2, d.group, equiv=False),
       "action_A_minus_C1": summarize(d.A - d.C1, d.group, equiv=False),
       "difference_in_differences": summarize((d.A - d.C1) - (d.C1 - d.C2), d.group, equiv=False)}
p, did = res["placebo_C1_minus_C2"], res["difference_in_differences"]
res["decision"] = ("action-time gain not explained by recency" if p["CI95"][0] <= 0 <= p["CI95"][1] and did["CI95"][0] > 0
                   else "recency component present" if p["CI95"][0] > 0 else "inconclusive")
json.dump(res, open(RESULTS / "placebo_weblinx.json", "w"), indent=1)
print(json.dumps(res, indent=1))
