"""Synthetic-cursor test, supplementary counts (Section 6.3): how often does a model's predicted click stay where it was
when the distractor cursor is drawn (within 5 px of its prediction on the clean frame), and how many distractor
points come from another step of the same task.

Reads the outputs of 40_synthetic_cursor_test.py (results/e1_pilot_*.jsonl: step-level instructions, pre-registered
pilot; results/e1b_*.jsonl: task-level instructions) and selections/agentnet_ubuntu_steps.json.
A step counts as unchanged when both predictions were parsed and lie within 5 px of each other.
Output: results/synthetic_cursor_shift.json
"""
import json
import math
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import RESULTS

steps = json.load(open("selections/agentnet_ubuntu_steps.json"))
res = {}
for name in ["e1_pilot_opencua7b", "e1_pilot_qwen25vl7b", "e1b_opencua7b", "e1b_qwen25vl7b"]:
    d = pd.DataFrame([json.loads(l) for l in open(RESULTS / f"{name}.jsonl")])
    p = d.set_index(["step_uid", "cond"])
    out = {"steps": int(d.step_uid.nunique())}
    for cond in ["cursor_far", "cursor_gt"]:
        same = 0
        for sid in d.step_uid.unique():
            a, b = p.loc[(sid, "clean")], p.loc[(sid, cond)]
            if pd.notna(a.px) and pd.notna(b.px) and math.hypot(a.px - b.px, a.py - b.py) <= 5:
                same += 1
        out[f"unchanged_within_5px_{cond}_vs_clean"] = same
    clean = d[d.cond == "clean"]
    out["distractor_from_same_task"] = int(sum(
        any(s["task_id"] == r.task_id and abs(s["x"] * r.W - r.fx) < 1e-6 and abs(s["y"] * r.H - r.fy) < 1e-6 for s in steps)
        for r in clean.itertuples()))
    res[name] = out
json.dump(res, open(RESULTS / "synthetic_cursor_shift.json", "w"), indent=1)
print(json.dumps(res, indent=1))
