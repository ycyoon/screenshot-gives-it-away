"""Build screen-conditioned choice samples from OPeRA filtered search-result product clicks.

Outputs data/processed/opera_choice_samples.jsonl (all attempted decisions with status)
and data/processed/opera_exclusions.csv. No label-bearing field of the decision action
(semantic_id, element_meta, mouse_position, rationale, products) is copied into inputs.
"""
import json
import sys
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from sightrec.opera_parse import parse_search_cards, target_slug
from sightrec.paths import INTERIM, OPERA, PROCESSED

meta = pd.read_parquet(INTERIM / "opera_filtered_actions_meta_sorted.parquet")
meta["user_id"] = meta.session_id.str[:36]
meta["ts"] = pd.to_datetime(meta.timestamp, utc=True)


def search_query(url):
    q = parse_qs(urlparse(url or "").query).get("k")
    return q[0] if q else ""


def elem_title(em):
    try:
        d = json.loads(json.loads(em)["data"])
        return d.get("title", "")
    except Exception:
        return ""


def history_events(rows):
    """Turn earlier action rows into compact history events (allowed: they precede the decision)."""
    ev = []
    for r in rows.itertuples():
        if r.action_type == "input" and isinstance(r.input_text, str) and r.input_text.strip():
            ev.append({"t": r.timestamp, "type": "typed", "text": r.input_text.strip()[:120]})
        elif r.click_type == "product_link":
            t = elem_title(r.element_meta)
            if t:
                ev.append({"t": r.timestamp, "type": "clicked_product", "text": t[:160]})
        elif r.click_type == "purchase":
            prods = json.loads(r.products) if isinstance(r.products, str) and r.products.strip() else []
            for p in prods:
                ev.append({"t": r.timestamp, "type": "purchase_intent", "text": p.get("title", "")[:160]})
    return ev


def parse_survey(v):
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return None


# Load HTML only for candidate decision rows.
dec = meta[(meta.click_type == "product_link")].copy()
dec["region"] = dec.semantic_id.str.split(".").str[0]
html = {}
for f, g in dec.groupby("src_file"):
    t = pq.read_table(OPERA / "OPeRA_filtered/action" / f, columns=["simplified_html"]).column(0)
    for idx, row in zip(g.index, g.row_in_file):
        html[idx] = t[int(row)].as_py()

users = pd.concat(pq.read_table(p).to_pandas() for p in (OPERA / "OPeRA_filtered/user").glob("*/*.parquet"))
users = users.drop_duplicates("user_id").set_index("user_id")

samples, excl = [], []
for idx, r in dec.iterrows():
    base = {"action_index": int(idx), "action_id": r.action_id, "session_id": r.session_id, "split_orig": r.split, "region": r.region}
    if r.region != "search_results":
        excl.append({**base, "reason": f"non_search_region:{r.region}"})
        continue
    if not r.image:
        excl.append({**base, "reason": "no_screenshot"})
        continue
    cards = parse_search_cards(html[idx])
    if not cards:
        excl.append({**base, "reason": "no_cards_parsed"})
        continue
    tgt = target_slug(r.semantic_id)
    if tgt not in {c["slug"] for c in cards}:
        excl.append({**base, "reason": "target_not_product_card:" + r.semantic_id.split(".")[-1]})
        continue
    sess = meta[(meta.session_id == r.session_id) & (meta.ts < r.ts)]
    prior = meta[(meta.user_id == r.user_id) & (meta.session_id != r.session_id) & (meta.ts < r.ts)]
    pm = json.loads(r.page_meta) if isinstance(r.page_meta, str) and r.page_meta else {}
    samples.append(
        {
            **base,
            "sample_id": f"opera_{r.action_id}",
            "user_id": r.user_id,
            "decision_time": r.timestamp,
            "user_context_available_before_decision": {"survey": parse_survey(users.loc[r.user_id, "survey"]) if r.user_id in users.index else None},
            "history_before_decision": {
                "in_session": history_events(sess),
                "prior_sessions": history_events(prior)[-30:],
                "cart_items_on_page": [c.get("title", "")[:160] for c in pm.get("cart_items", [])],
            },
            "search_query": search_query(r.url),
            "screenshot_path": f"data/interim/opera_images/{r.image}",
            "viewport": json.loads(r.window_size) if r.window_size else None,
            "candidate_items": cards,
            "observed_choice": tgt,
            "label_source": "human_observed",
            "source_record_ids": {"action_id": r.action_id, "image": r.image},
            "split_group_id": r.user_id,
        }
    )

PROCESSED.mkdir(parents=True, exist_ok=True)
with open(PROCESSED / "opera_choice_samples.jsonl", "w") as f:
    for s in samples:
        f.write(json.dumps(s) + "\n")
ex = pd.DataFrame(excl)
ex.to_csv(PROCESSED / "opera_exclusions.csv", index=False)
print("product_link clicks:", len(dec), "| usable:", len(samples))
print(ex.reason.str.split(":").str[0].value_counts().to_string())
s = pd.DataFrame(samples)
print("sessions", s.session_id.nunique(), "users", s.user_id.nunique())
print("n_candidates", s.candidate_items.map(len).describe().round(1).to_dict())
