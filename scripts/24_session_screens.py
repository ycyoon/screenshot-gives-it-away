"""Scroll-trajectory screens: every earlier screenshot of the same results page before the click.

For each pre-action decision (opera_prehover_input.jsonl) walk back through the OPeRA full log of the same session
with the same rule as 11_preaction_samples.py (stop at the first action on another page that is not a scroll) and
keep ALL actions on the same URL that have a screenshot, oldest first. The last one is the pre-action screen.
Per-screen OCR reuses 04_screen_features.py on pseudo-samples "<sample_id>__t<k>".

Steps: --select  -> data/processed/opera_traj_selection.csv, opera_traj_screens_input.jsonl (one row per screen)
       --extract -> data/interim/opera_full_images/<missing images>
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
    S = [json.loads(l) for l in open(PROCESSED / "opera_prehover_input.jsonl")]
    sel, out = [], []
    for s in S:
        i = pos[s["source_record_ids"]["action_id"]]
        r = a.iloc[i]
        screens, seen_img = [], set()
        j = i - 1
        while j >= 0 and a.iloc[j].session_id == r.session_id:
            p = a.iloc[j]
            if p.url != r.url and p.action_type != "scroll":
                break
            if p.url == r.url and isinstance(p.image, str) and p.image and p.image not in seen_img:
                seen_img.add(p.image)
                screens.append(p)
            j -= 1
        screens = screens[::-1]  # oldest first
        assert screens and screens[-1].image == s["source_record_ids"]["prehover_image"], s["sample_id"]
        for k, p in enumerate(screens):
            gap = (r.ts - p.ts).total_seconds()
            sel.append({"sample_id": s["sample_id"], "split": s["split"], "user_id": s["user_id"], "k": k, "n_screens": len(screens),
                        "action_id": p.action_id, "action_type": p.action_type, "image": p.image, "gap_s": gap})
            ps = {key: s[key] for key in ["sample_id", "search_query", "candidate_items"]}
            ps.update(sample_id=f"{s['sample_id']}__t{k}", parent=s["sample_id"], k=k, gap_s=gap,
                      screenshot_path=f"data/interim/opera_full_images/{p.image}")
            out.append(ps)
    d = pd.DataFrame(sel)
    d.to_csv(PROCESSED / "opera_traj_selection.csv", index=False)
    with open(PROCESSED / "opera_traj_screens_input.jsonl", "w") as f:
        for ps in out:
            f.write(json.dumps(ps) + "\n")
    per = d.groupby("sample_id").agg(n=("k", "size"), first_gap=("gap_s", "max"), split=("split", "first"))
    print("decisions", len(per), "screens", len(d))
    print("screens per decision quantiles", per.n.quantile([0, .25, .5, .75, .9, 1]).to_dict())
    print("first-screen gap (s) quantiles", per.first_gap.quantile([.25, .5, .75, .9]).round(1).to_dict())
    print(per.groupby("split").n.describe())
    print(d.action_type.value_counts().to_dict())

if args.extract:
    need = set(pd.read_csv(PROCESSED / "opera_traj_selection.csv").image) - {p.split("/")[-1] for p in glob.glob(str(IMG_DIR / "*"))}
    got = 0
    for f in sorted(glob.glob(str(OPERA / "OPeRA_full/images/*.parquet"))):
        names = pq.read_table(f, columns=["image_name"]).column(0).to_pylist()
        if not need & set(names):
            continue
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["image", "image_name"]):
            for img, name in zip(batch.column("image").to_pylist(), batch.column("image_name").to_pylist()):
                if name in need:
                    (IMG_DIR / name).write_bytes(img["bytes"])
                    got += 1
    print("extracted", got, "of", len(need))
