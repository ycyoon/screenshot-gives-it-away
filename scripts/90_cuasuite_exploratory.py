#!/usr/bin/env python
"""CUA-Suite, EXPLORATORY (not pre-registered; run after seeing the primary results).

Question: does rater 2 respect the 25-px criterion, or does it fire for any pointer visible in the 240x240 crop?
Uses the log only: the previous action's logged pointer position (if the previous action is a pointer action) is
where the cursor rests at the movement start. Near rates are tabulated by that distance.
Output: release/results/cuasuite_exploratory.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(".")
rows = json.load(open(ROOT / "data/interim/cuasuite_crops/rule_frames.json"))["rows"]
sc = json.load(open(ROOT / "release/results/cuasuite_rater2_scores.json"))["scores"]
RULES = ["R2", "R3", "R4", "R5", "R4s", "R5s"]
bins = defaultdict(lambda: defaultdict(int))
prev_type = defaultdict(lambda: defaultdict(int))
for r in rows:
    L = json.load(open(ROOT / f"data/raw/cuasuite/logs/{r['app']}/{r['task_id']}/action_log.json"))["action_log"]
    j = r["action_index"] - 1
    if L[j]["action_type"] == "MOVE_TO":
        j -= 1
    p = L[j]["action_params"]
    if "x" in p and "y" in p:
        d = float(np.hypot(p["x"] - r["x"], p["y"] - r["y"]))
        b = "<=25" if d <= 25 else "25-60" if d <= 60 else "60-130" if d <= 130 else ">130"
        g = "previous action = pointer"
    else:
        b, g = "previous action without coordinates", "previous action = " + L[j]["action_type"]
    for D, key in [(bins, b), (prev_type, g)]:
        D[key]["n"] += 1
        for rule in RULES:
            D[key][rule + "_near"] += int(sc[f"{r['uid']}#{rule}"] > 0.5)
order = ["<=25", "25-60", "60-130", ">130", "previous action without coordinates"]
res = dict(note="EXPLORATORY, not pre-registered. Distance = previous logged pointer action (the R3 anchor entry) to the click point, px. "
                "At the true movement start the cursor rests there, so for '>60' an ideal 25-px detector should give ~0 near at R4.",
           by_previous_pointer_distance={k: dict(bins[k]) for k in order if k in bins},
           by_previous_action_type={k: dict(v) for k, v in sorted(prev_type.items())})
json.dump(res, open(ROOT / "release/results/cuasuite_exploratory.json", "w"), indent=1)
print(json.dumps(res, indent=1))
