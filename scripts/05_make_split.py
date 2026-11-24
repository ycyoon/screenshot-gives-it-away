"""Attach screen features, apply validity filters, and create a user-grouped dev/holdout split.

- dev_pilot: whole users added in seeded random order whenever they still fit under
  MAX_DEV_SESSIONS valid sessions (users are never split across dev/holdout).
- holdout_users: all remaining users. Untouched during the pilot (new-user generalization).
Within every sample, history is restricted to events before decision_time (known-user setting).
"""
import json
import random
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED

MAX_DEV_SESSIONS = 100
SEED = 20261102

samples = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_choice_samples.jsonl")}
feats = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_screen_features.jsonl")}

rows, excl = [], []
for sid, s in samples.items():
    f = feats[sid]
    vis = {c["slug"]: c for c in f["candidates"] if c["visible"]}
    s["screen"] = {"image_size": f["image_size"], "ocr_text": f["ocr_text"], "candidates": f["candidates"]}
    if s["observed_choice"] not in vis:
        excl.append({"sample_id": sid, "reason": "target_not_detected_visible"})
        continue
    if len(vis) < 2:
        excl.append({"sample_id": sid, "reason": "fewer_than_2_visible_candidates"})
        continue
    rows.append(s)

users = sorted({s["user_id"] for s in rows})
random.Random(SEED).shuffle(users)
sess_by_user = {u: sorted({s["session_id"] for s in rows if s["user_id"] == u}) for u in users}
dev_users, n = [], 0
for u in users:  # add whole users in shuffled order while the session cap is not exceeded
    if n + len(sess_by_user[u]) <= MAX_DEV_SESSIONS:
        dev_users.append(u)
        n += len(sess_by_user[u])
for s in rows:
    s["split"] = "dev_pilot" if s["user_id"] in dev_users else "holdout_users"

with open(PROCESSED / "opera_choice_valid.jsonl", "w") as fo:
    for s in rows:
        fo.write(json.dumps(s) + "\n")
pd.DataFrame(excl).to_csv(PROCESSED / "opera_exclusions_screen.csv", index=False)
split = pd.DataFrame([{"sample_id": s["sample_id"], "user_id": s["user_id"], "session_id": s["session_id"], "split": s["split"]} for s in rows])
split.to_csv(PROCESSED / "opera_split.csv", index=False)
print("valid", len(rows), "excluded", pd.Series([e["reason"] for e in excl]).value_counts().to_dict())
print(split.groupby("split").agg(samples=("sample_id", "count"), sessions=("session_id", "nunique"), users=("user_id", "nunique")))
