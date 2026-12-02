"""STA setting (the registered plan) step 1: action units, user-disjoint split, observation outlines, screenshots.

Units: OPeRA full sessions sorted by timestamp; click, input and merged scroll runs (a run is broken by any other logged
event). This reproduces STA Table 1 on the official split (checked below). Screens per unit: I_act = screenshot logged with
the unit's (first) event; I_pre = most recent earlier same-URL screenshot in the session (walk stops at an event on another
URL that is not a scroll; scripts/11 rule). Scope = click/scroll units with both screens. Train = official train sessions of
users without test sessions; test = official test sessions.

  python release/scripts/96_sta_build.py            (run from the project root)
Output: data/interim/sta/units_{train,test}.jsonl, data/interim/sta/images/*, release/results/sta_data_summary.json
"""
import glob
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_spec = importlib.util.spec_from_file_location("sc", Path(__file__).resolve().parent / "96_sta_common.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

OPERA = Path("data/raw/opera/OPeRA_full")
IMG = sc.DATA / "images"
COLS = ["session_id", "action_id", "timestamp", "action_type", "url", "click_type", "semantic_id", "input_text", "image"]


def main():
    sc.DATA.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(exist_ok=True)
    frames = []
    for f in sorted(glob.glob(str(OPERA / "action/*.parquet"))):
        t = pq.read_table(f, columns=COLS).to_pandas()
        t["split"] = Path(f).name.split("-")[0]
        frames.append(t)
    a = pd.concat(frames, ignore_index=True)
    a["user"] = a.session_id.str.split("_").str[0]
    a["has"] = a.image.notna() & (a.image != "")
    a["ts"] = pd.to_datetime(a.timestamp, utc=True)
    a = a.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)

    units = []
    for sid, s in a.groupby("session_id", sort=True):
        s = s.reset_index(drop=True)
        i = 0
        while i < len(s):
            r = s.iloc[i]
            if r.action_type not in ("click", "input", "scroll"):
                i += 1
                continue
            j = i
            if r.action_type == "scroll":
                while j + 1 < len(s) and s.iloc[j + 1].action_type == "scroll":
                    j += 1
            k, pre = i - 1, None
            while k >= 0:
                p = s.iloc[k]
                if p.url != r.url and p.action_type != "scroll":
                    break
                if p.url == r.url and p.has:
                    pre = p
                    break
                k -= 1
            units.append({"unit_id": r.action_id, "session_id": sid, "user": r.user, "split": r.split, "type": r.action_type,
                          "click_type": r.click_type if r.action_type == "click" else None,
                          "name": r.semantic_id if r.action_type == "click" else None,
                          "input_text": r.input_text if r.action_type == "input" else None, "url": r.url,
                          "n_events": j - i + 1, "img_act": r.image if r.has else None,
                          "img_pre": pre.image if pre is not None else None,
                          "pre_action_id": pre.action_id if pre is not None else None,
                          "pre_event_type": pre.action_type if pre is not None else None,
                          "gap_s": float((r.ts - pre.ts).total_seconds()) if pre is not None else None})
            i = j + 1
    U = pd.DataFrame(units)
    tab1 = U.groupby(["split", "type"]).size().unstack().to_dict(orient="index")
    print("STA Table 1 check", tab1)
    assert tab1["train"] == {"click": 4379, "input": 499, "scroll": 3334} and tab1["test"] == {"click": 856, "input": 107, "scroll": 545}

    test_users = set(U[U.split == "test"].user)
    U["set"] = np.where(U.split == "test", "test", np.where(U.user.isin(test_users), "dropped_test_user", "train"))
    U["in_scope"] = U.type.isin(["click", "scroll"]) & U.img_act.notna() & U.img_pre.notna()

    # titles (for history) and outlines (for in-scope units) from simplified_html, streamed per file
    need_outline = set(U[U.in_scope & (U.set != "dropped_test_user")].unit_id)
    need_title = set(U.unit_id)
    title, outline, n_lines = {}, {}, {}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sc.MODEL_ID, revision=sc.MODEL_REV)
    target_in, target_pos = {}, {}
    name_of = dict(zip(U.unit_id, U.name))
    for f in sorted(glob.glob(str(OPERA / "action/*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["action_id", "simplified_html"]):
            for aid, h in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                if aid in need_title:
                    title[aid] = sc.page_title(h)
                if aid in need_outline:
                    lines = sc.outline_lines(h or "<html></html>")
                    out, ntok = [], 0
                    for full, line in lines:
                        t = len(tok(line + "\n").input_ids)
                        if ntok + t > sc.OBS_BUDGET:
                            break
                        out.append((full, line))
                        ntok += t
                    outline[aid] = "\n".join(l for _, l in out)
                    n_lines[aid] = (len(out), len(lines), ntok)
                    if name_of[aid] is not None:
                        target_in[aid] = any(full == name_of[aid] for full, _ in out)
                        target_pos[aid] = any(full == name_of[aid] for full, _ in lines)
        print("read", f, len(outline), flush=True)

    # write units with history (previous N_HIST units of the session, any type)
    rng = random.Random(0)
    summary = {"sta_table1_reproduced": tab1, "n_users_total": int(U.user.nunique()),
               "test_users": len(test_users), "train_users": int(U[U.set == "train"].user.nunique())}
    by_sess = {sid: g.to_dict("records") for sid, g in U.groupby("session_id", sort=False)}
    for st in ["train", "test"]:
        rows = []
        for sid, us in by_sess.items():
            for idx, u in enumerate(us):
                if u["set"] != st or not u["in_scope"]:
                    continue
                hist = [{"type": h["type"], "click_type": h["click_type"], "name": h["name"], "input_text": h["input_text"],
                         "title": title.get(h["unit_id"], "")} for h in us[max(0, idx - sc.N_HIST):idx]]
                rows.append({"unit_id": u["unit_id"], "session_id": sid, "user": u["user"], "type": u["type"],
                             "click_type": u["click_type"], "name": u["name"], "url": u["url"], "title": title[u["unit_id"]],
                             "history": hist, "outline": outline[u["unit_id"]],
                             "outline_lines_kept": n_lines[u["unit_id"]][0], "outline_lines_total": n_lines[u["unit_id"]][1],
                             "outline_tokens": n_lines[u["unit_id"]][2],
                             "target_in_outline": target_in.get(u["unit_id"]), "target_in_page": target_pos.get(u["unit_id"]),
                             "img_act": str(IMG / u["img_act"]), "img_pre": str(IMG / u["img_pre"]),
                             "pre_event_type": u["pre_event_type"], "gap_s": u["gap_s"]})
        if st == "train":
            rng.shuffle(rows)  # file order is arbitrary; training order is a per-seed shuffle in 96_sta_train.py
        with open(sc.DATA / f"units_{st}.jsonl", "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        d = pd.DataFrame(rows)
        all_st = U[U.set == st]
        summary[st] = {
            "units_all_types": all_st.type.value_counts().to_dict(),
            "with_img_act": all_st[all_st.img_act.notna()].type.value_counts().to_dict(),
            "with_img_pre": all_st[all_st.img_pre.notna()].type.value_counts().to_dict(),
            "in_scope": d.type.value_counts().to_dict(), "in_scope_total": len(d),
            "users": int(d.user.nunique()), "sessions": int(d.session_id.nunique()),
            "units_per_user": d.user.value_counts().sort_values().tolist(),
            "click_target_in_outline": float(d[d.type == "click"].target_in_outline.mean()),
            "click_target_in_page_outline_untruncated": float(d[d.type == "click"].target_in_page.mean()),
            "outline_tokens_quantiles": d.outline_tokens.quantile([.1, .5, .9]).to_dict(),
            "outline_truncated_frac": float((d.outline_lines_kept < d.outline_lines_total).mean()),
            "gap_s_quantiles": d.gap_s.quantile([.1, .25, .5, .75, .9]).to_dict(),
            "pre_event_type": d.groupby("type").pre_event_type.value_counts().unstack(fill_value=0).to_dict(orient="index"),
            "click_type_dist": d[d.type == "click"].click_type.value_counts().to_dict()}
        print(st, json.dumps(summary[st], indent=0)[:1500], flush=True)
    summary["dropped_test_user_train_units"] = U[U.set == "dropped_test_user"].type.value_counts().to_dict()

    need = set()
    for st in ["train", "test"]:
        for r in map(json.loads, open(sc.DATA / f"units_{st}.jsonl")):
            need |= {Path(r["img_act"]).name, Path(r["img_pre"]).name}
    have = {p.name for p in IMG.iterdir()}
    todo = need - have
    for f in sorted(glob.glob(str(OPERA / "images/*.parquet"))):
        names = pq.read_table(f, columns=["image_name"]).column(0).to_pylist()
        if not todo & set(names):
            continue
        for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["image", "image_name"]):
            for img, name in zip(b.column("image").to_pylist(), b.column("image_name").to_pylist()):
                if name in todo:
                    (IMG / name).write_bytes(img["bytes"])
                    todo.discard(name)
    summary["images_needed"] = len(need)
    summary["images_missing"] = sorted(todo)
    print("images needed", len(need), "missing", len(todo))
    json.dump(summary, open(sc.REL / "results/sta_data_summary.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
