"""Post-review additional analysis (exploratory): is the "action-time" screenshot captured before or after the click?

WebLINX does not release a capture timestamp per screenshot. What it releases: each browser turn's event_id (index of the raw logged
event), its timestamp, and the screenshot file name screenshot-<k>-<j>.png. We read <k> as the raw event index at which the
extension captured the image (it equals the turn's own event_id for 44% of clicks, and scroll/load turns name their
`screenshot_effect` with their own event_id); after re-alignment to the Zoom screen-share video (WebLINX App. A.5) a turn can be
assigned an image captured at another raw event. The meaning of <j> (0/1) is not documented; we only stratify by it.
Strata for the action screenshot of each pair (k = capture event, e = click event_id, e_prev = event_id of the previous browser turn):
  before_prev   k <= e_prev           captured at or before the previous logged browser event (clearly before the click, possibly stale)
  before        e_prev < k < e        captured at an unlogged raw event between the previous browser event and the click (before the click)
  at_click      k == e                captured in response to the click event itself (order relative to the click's effect unknown)
  after         k > e                 captured at a later raw event (after the click)
Inflation A - C1 per stratum, both models; cluster bootstrap and sign-flip by demonstration. Raw event indices are an ordering,
not a clock; this cannot resolve sub-event timing.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

m = rc.pair_meta()
k = m.shot_A.map(lambda s: int(s.split("-")[1]))
j = m.shot_A.map(lambda s: s.split("-")[2].split(".")[0])
e, ep = m.ev_A.astype(float), m.ev_prev_A.astype(float)
m["stratum"] = np.select([k > e, k == e, k <= ep, k < e], ["after", "at_click", "before_prev", "before"], "unknown")
m["suffix"] = j
m["same_capture_event_as_C1"] = k == m.shot_C1.map(lambda s: int(s.split("-")[1]))
res = {"label": rc.LABEL, "counts": m.stratum.value_counts().to_dict(), "shares": m.stratum.value_counts(normalize=True).to_dict(),
       "suffix_counts": m.suffix.value_counts().to_dict(), "pairs_A_and_C1_from_same_capture_event": int(m.same_capture_event_as_C1.sum())}
for model in ["qwen3vl8b", "qwen25vl7b"]:
    d = rc.load_e2(model).join(m[["stratum", "suffix", "same_capture_event_as_C1"]])
    r = {"all": rc.S(d.A - d.C1, d.group)}
    for s, g in d.groupby("stratum"):
        r[s] = {"n": int(len(g)), "hit_A": float(g.A.mean()), "hit_C1": float(g.C1.mean()), "diff": rc.S(g.A - g.C1, g.group)}
    g = d[d.stratum.isin(["before", "before_prev"])]
    r["clearly_before_click(k<e)"] = {"n": int(len(g)), "hit_A": float(g.A.mean()), "hit_C1": float(g.C1.mean()), "diff": rc.S(g.A - g.C1, g.group)}
    g = d[d.stratum != "after"]
    r["excluding_after"] = {"n": int(len(g)), "diff": rc.S(g.A - g.C1, g.group)}
    for s, g in d.groupby("suffix"):
        r["suffix_" + s] = {"n": int(len(g)), "diff": rc.S(g.A - g.C1, g.group)}
    g = d[~d.same_capture_event_as_C1]
    r["excluding_same_capture_event_as_C1"] = {"n": int(len(g)), "diff": rc.S(g.A - g.C1, g.group)}
    res[model] = r
json.dump(res, open(rc.RESULTS / "74_postclick_frame_check.json", "w"), indent=1)
print(res["counts"], res["shares"], res["suffix_counts"], res["pairs_A_and_C1_from_same_capture_event"])
for model in ["qwen3vl8b", "qwen25vl7b"]:
    print("==", model)
    for kk, v in res[model].items():
        print(f"  {kk:38s}", rc.fmt(v["diff"] if "diff" in v else v), "" if "diff" not in v else f"A={v.get('hit_A', float('nan')):.3f} C1={v.get('hit_C1', float('nan')):.3f}")
