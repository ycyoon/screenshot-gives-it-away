"""Build the pre-action screen condition from OPeRA full.

For every valid decision (opera_choice_valid.jsonl) find, in the OPeRA full log of the same
session, the most recent earlier action on the same URL that has a screenshot (mostly scroll
events). That screenshot shows the page before the final mouse approach, so it should carry far
less hover state than the click-time screenshot. The candidate catalog (cards in the pre-action
HTML of the decision) and label are unchanged; visibility is recomputed later from this screen.

Steps: --select  -> data/processed/opera_prehover_selection.csv + opera_prehover_input.jsonl
       --extract -> data/interim/opera_full_images/<needed images>
"""
import argparse
import glob
import json
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from sightrec.paths import INTERIM, OPERA, PROCESSED

ap = argparse.ArgumentParser()
ap.add_argument("--select", action="store_true")
ap.add_argument("--extract", action="store_true")
args = ap.parse_args()

IMG_DIR = INTERIM / "opera_full_images"

if args.select:
    a = pd.read_parquet(INTERIM / "opera_full_actions_meta_sorted.parquet")
    a["ts"] = pd.to_datetime(a.timestamp, utc=True)
    pos = {x: i for i, x in enumerate(a.action_id)}
    S = [json.loads(l) for l in open(PROCESSED / "opera_choice_valid.jsonl")]
    sel, out = [], []
    for s in S:
        aid = s["source_record_ids"]["action_id"]
        rec = {"sample_id": s["sample_id"], "split": s["split"], "user_id": s["user_id"]}
        if aid not in pos:
            sel.append({**rec, "status": "decision_not_in_full"})
            continue
        i = pos[aid]
        r = a.iloc[i]
        j, found = i - 1, None
        while j >= 0 and a.iloc[j].session_id == r.session_id:
            p = a.iloc[j]
            if p.url != r.url and p.action_type != "scroll":
                break  # the user was on another page before this point
            if p.url == r.url and isinstance(p.image, str) and p.image:
                found = p
                break
            j -= 1
        if found is None:
            sel.append({**rec, "status": "no_prior_same_url_screen"})
            continue
        gap = (r.ts - found.ts).total_seconds()
        sel.append({**rec, "status": "ok", "prehover_action_id": found.action_id, "prehover_type": found.action_type,
                    "prehover_image": found.image, "gap_s": gap})
        s2 = dict(s)
        s2["screenshot_path"] = f"data/interim/opera_full_images/{found.image}"
        s2["source_record_ids"] = {**s["source_record_ids"], "prehover_action_id": found.action_id, "prehover_image": found.image}
        s2["prehover_gap_s"] = gap
        s2.pop("screen", None)
        out.append(s2)
    pd.DataFrame(sel).to_csv(PROCESSED / "opera_prehover_selection.csv", index=False)
    with open(PROCESSED / "opera_prehover_input.jsonl", "w") as f:
        for s in out:
            f.write(json.dumps(s) + "\n")
    d = pd.DataFrame(sel)
    print(d.status.value_counts().to_dict())
    print(d.groupby("split").status.value_counts().unstack())

if args.extract:
    need = set(pd.read_csv(PROCESSED / "opera_prehover_selection.csv").prehover_image.dropna())
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    got = 0
    for f in sorted(glob.glob(str(OPERA / "OPeRA_full/images/*.parquet"))):
        pf = pq.ParquetFile(f)
        names = pq.read_table(f, columns=["image_name"]).column(0).to_pylist()
        if not need & set(names):
            continue
        for batch in pf.iter_batches(batch_size=16, columns=["image", "image_name"]):
            for img, name in zip(batch.column("image").to_pylist(), batch.column("image_name").to_pylist()):
                if name in need:
                    (IMG_DIR / name).write_bytes(img["bytes"])
                    got += 1
    print("extracted", got, "of", len(need))
