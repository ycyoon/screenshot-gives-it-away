"""Attach pre-action OCR features and apply the same validity rules as 05_make_split.py.

The user-level split is inherited from opera_choice_valid.jsonl (no re-splitting).
Output: data/processed/opera_choice_prehover_valid.jsonl, opera_exclusions_prehover.csv, and
opera_preaction_screens.csv = opera_prehover_selection.csv plus the column visible_candidate_task (True for the 137
decisions of the visible-candidate task, which are also the 137 pairs of the OPeRA leak audit). The released
selections/opera_preaction_screens.csv is this file.
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED

samples = [json.loads(l) for l in open(PROCESSED / "opera_prehover_input.jsonl")]
feats = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_prehover_screen_features.jsonl")}
sel = pd.read_csv(PROCESSED / "opera_prehover_selection.csv")
excl = [{"sample_id": r.sample_id, "split": r.split, "reason": r.status} for r in sel.itertuples() if r.status != "ok"]
rows = []
for s in samples:
    f = feats[s["sample_id"]]
    vis = {c["slug"] for c in f["candidates"] if c["visible"]}
    s["screen"] = {"image_size": f["image_size"], "ocr_text": f["ocr_text"], "candidates": f["candidates"]}
    if s["observed_choice"] not in vis:
        excl.append({"sample_id": s["sample_id"], "split": s["split"], "reason": "target_not_visible_on_prehover_screen"})
        continue
    if len(vis) < 2:
        excl.append({"sample_id": s["sample_id"], "split": s["split"], "reason": "fewer_than_2_visible_candidates"})
        continue
    rows.append(s)
with open(PROCESSED / "opera_choice_prehover_valid.jsonl", "w") as fo:
    for s in rows:
        fo.write(json.dumps(s) + "\n")
ex = pd.DataFrame(excl)
ex.to_csv(PROCESSED / "opera_exclusions_prehover.csv", index=False)
sel.assign(visible_candidate_task=sel.sample_id.isin({s["sample_id"] for s in rows})).to_csv(PROCESSED / "opera_preaction_screens.csv", index=False)
d = pd.DataFrame([{"split": s["split"], "session_id": s["session_id"], "user_id": s["user_id"], "gap": s["prehover_gap_s"]} for s in rows])
print("valid", len(rows))
print(ex.groupby(["split", "reason"]).size().unstack(fill_value=0))
print(d.groupby("split").agg(samples=("gap", "size"), sessions=("session_id", "nunique"), users=("user_id", "nunique"), gap_median=("gap", "median")))
