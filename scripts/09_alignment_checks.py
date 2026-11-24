"""Automated time-alignment and leakage checks over valid samples.
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import INTERIM, PROCESSED, RESULTS

meta = pd.read_parquet(INTERIM / "opera_filtered_actions_meta_sorted.parquet")
pos = {a: i for i, a in enumerate(meta.action_id)}
S = [json.loads(l) for l in open(PROCESSED / "opera_choice_valid.jsonl")]
rows = []
for s in S:
    i = pos[s["source_record_ids"]["action_id"]]
    r = meta.iloc[i]
    asin = json.loads(json.loads(r.element_meta)["data"]).get("asin", "")
    nxt = meta.iloc[i + 1] if i + 1 < len(meta) and meta.iloc[i + 1].session_id == r.session_id else None
    prev = meta.iloc[i - 1] if i > 0 and meta.iloc[i - 1].session_id == r.session_id else None
    titles = {c["slug"]: c["title"] for c in s["candidate_items"]}
    rows.append({
        "sample_id": s["sample_id"], "split": s["split"],
        "decision_url_is_search": "/s?" in r.url,
        "next_exists": nxt is not None,
        "next_url_has_target_asin": bool(nxt is not None and asin and asin in (nxt.url or "")),
        "next_url_is_detail": bool(nxt is not None and ("/dp/" in nxt.url or "/gp/product" in nxt.url)),
        "screenshot_unique_to_action": int((meta.image == r.image).sum()) == 1,
        "prev_same_image": bool(prev is not None and prev.image == r.image),
        "target_title_in_history": any(titles[s["observed_choice"]][:40] in e["text"] for e in s["history_before_decision"]["in_session"] + s["history_before_decision"]["prior_sessions"]),
        "ts_order_ok": prev is None or prev.timestamp <= r.timestamp,
        "n_candidates_page": len(s["candidate_items"]),
        "n_visible": sum(c["visible"] for c in s["screen"]["candidates"]),
    })
d = pd.DataFrame(rows)
d.to_csv(RESULTS / "alignment_checks.csv", index=False)
print(d.drop(columns=["sample_id", "split"]).mean(numeric_only=True).round(3).to_string())
print("next exists & detail:", ((d.next_exists) & (d.next_url_is_detail)).mean().round(3))
print("among next detail, asin match:", d[d.next_url_is_detail].next_url_has_target_asin.mean().round(3))
