"""AdSERP descriptives (exploratory): selection funnel, calibration offsets, gaps, candidates, target types, overlay colours.
Output: results/adserp_descriptives.json
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from sightrec.paths import RESULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

st = [json.loads(l) for l in open(C.PROC / "frames_status.jsonl")]
ok = [s for s in st if s["status"] == "ok"]
recs = [json.loads((C.PROC / "records" / f"{s['trial']}.json").read_text()) for s in ok]
allst = [s for s in st if "delta" in s]


def q(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "q10": float(np.quantile(v, .1)), "q90": float(np.quantile(v, .9)), "min": float(v.min()), "max": float(v.max())}


def ttype(x):
    if x.endswith("/h3"):
        return "organic_title_h3"
    if "tads" in x:
        return "text_ad"
    if "vplaurlt" in x:
        return "shopping_card_title"
    return "other"


out = {
    "n_trials_logs": 2776, "n_dev_excluded": 33, "n_processed": len(st),
    "funnel": dict(collections.Counter(s["status"] for s in st)),
    "n_eligible": len(ok), "n_participants": len({r["participant"] for r in recs}),
    "n_maskable": int(sum(r["maskable"] for r in recs)),
    "n_maskable_participants": len({r["participant"] for r in recs if r["maskable"]}),
    "calibration_delta_ms_counts": dict(collections.Counter(int(s["delta"]) for s in allst)),
    "calibration_frac_eligible": q([r["cal_frac"] for r in recs]),
    "gap_action_minus_control_s": q([r["gap_s"] for r in recs]),
    "control_cursor_min_dist_px": q([r["ctl_cursor_min_dist"] for r in recs]),
    "same_scroll_share": float(np.mean([r["dy"]["act"] == r["dy"]["ctl"] for r in recs])),
    "n_candidates_act": q([sum(b["visible"] for b in r["boxes"]["act"]) for r in recs]),
    "n_candidates_ctl": q([sum(b["visible"] for b in r["boxes"]["ctl"]) for r in recs]),
    "target_types": dict(collections.Counter(ttype(r["xpath"]) for r in recs)),
    "overlay_colour_found": int(sum(r["overlay_colour"] is not None for r in recs)),
    "recordings_in_zip": 2766,
}
json.dump(out, open(RESULTS / "adserp_descriptives.json", "w"), indent=1)
print(json.dumps(out, indent=1))
