"""Shared helpers for the post-review additional analyses (scripts 70-77; exploratory, added after review).

Run from the project root that holds data/raw/weblinx and the per-pair prediction files, e.g.
  PYTHONPATH=release/src SIGHTREC_PRED_DIR=results python release/scripts/71_same_subset_decomposition.py
Predictions are read from $SIGHTREC_PRED_DIR (default: sightrec.paths.RESULTS); outputs go to sightrec.paths.RESULTS.

pair_meta() rebuilds the 2,628 WebLINX next-click pairs (scripts/41) with the placebo screen C2 (scripts/48) and adds, per pair,
the replay turn of the action (A), of the control screen (C1) and of C2, their replay timestamps (seconds from recording start,
i.e. the time of the logged browser event that the screenshot is attached to), event ids, screenshot names and status, and the
replay events logged between C1 and A and between C2 and C1.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.stats import boot_ci, signflip_p, summarize  # noqa: E402
from sightrec.weblinx import build  # noqa: E402

PRED = Path(os.environ.get("SIGHTREC_PRED_DIR", RESULTS))
WROOT = Path(os.environ.get("SIGHTREC_WEBLINX", "data/raw/weblinx/demonstrations"))
DEMOS = Path(os.environ.get("SIGHTREC_WEBLINX_IDS", "data/raw/weblinx/demo_ids_500.txt"))
INITIAL = Path(os.environ.get("SIGHTREC_WEBLINX_IDS_INITIAL", "data/raw/weblinx/demo_ids.txt"))
CACHE = Path(os.environ.get("SIGHTREC_CACHE", "/tmp")) / "sightrec_review_pair_meta.pkl"

TEXT = {"textInput", "paste", "change", "submit"}
TAB = {"tabswitch", "tabcreate", "tabremove"}


def _turn_info(t):
    st, act = t.get("state") or {}, t.get("action") or {}
    args = act.get("arguments") or {}
    md = args.get("metadata") or {}
    pr = args.get("properties") or {}
    return {"intent": act.get("intent"), "event_id": act.get("event_id"), "shot": st.get("screenshot"),
            "status": st.get("screenshot_status"), "url": md.get("url"), "ts": t.get("timestamp"),
            "clientX": pr.get("clientX"), "clientY": pr.get("clientY"), "vw": md.get("viewportWidth")}


def _find_turn(rp, shot, url, before):
    """Latest browser turn before index `before` carrying screenshot `shot` on `url` (the turn scripts/41 took the screen from)."""
    for i in range(before - 1, -1, -1):
        t = rp[i]
        if t.get("type") == "browser":
            ti = _turn_info(t)
            if ti["shot"] == shot and ti["url"] == url and ti["status"] == "good":
                return i
    return None


def _between(rp, lo, hi):
    """Replay entries strictly between turn indices lo and hi."""
    ev = []
    for t in rp[lo + 1:hi]:
        if t.get("type") == "chat":
            ev.append("chat_" + str(t.get("speaker")))
        elif t.get("type") == "browser":
            ev.append(str((t.get("action") or {}).get("intent")))
        else:
            ev.append(str(t.get("type")))
    return ev


def category(ev):
    """Hierarchical class of what was logged strictly between two turns (navigator browser events take precedence over chat)."""
    br = [e for e in ev if not e.startswith("chat_")]
    if not br:
        return "chat_only" if ev else "none"
    if "click" in br:
        return "other_click"
    if TEXT & set(br):
        return "text_input"
    if TAB & set(br) or "load" in br:
        return "tab_or_load"
    if "scroll" in br:
        return "scroll"
    return "other(" + ",".join(sorted(set(br))) + ")"


def pair_meta(use_cache=True):
    if use_cache and CACHE.exists():
        return pd.read_pickle(CACHE)
    act, ctl, _ = build(WROOT, False, demos=str(DEMOS), second_control=True)
    by = {a["screen_id"]: a for a in act}
    initial = set(open(INITIAL).read().split())
    rows, cache = [], {}
    for c in ctl:
        a = by[c["screen_id"]]
        demo = c["group"]
        if demo not in cache:
            cache[demo] = json.load(open(WROOT / demo / "replay.json"))["data"]
        rp = cache[demo]
        ia = a["turn_index"]
        A = _turn_info(rp[ia])
        ic = _find_turn(rp, c["ctl_shot"], A["url"], ia)
        C = _turn_info(rp[ic])
        r = {"screen_id": c["screen_id"], "group": demo, "sample": "initial" if demo in initial else "replication",
             "ti_A": ia, "ti_C1": ic, "ts_A": A["ts"], "ts_C1": C["ts"], "ev_A": A["event_id"], "ev_C1": C["event_id"],
             "shot_A": A["shot"], "shot_C1": C["shot"], "status_A": A["status"], "status_C1": C["status"], "intent_C1": C["intent"],
             "clientX": A["clientX"], "clientY": A["clientY"], "vw": A["vw"], "img_A": str(a["img"]), "img_C1": str(c["img"]),
             "box_A": a["boxes"][0], "box_C1": c["boxes"][0], "between_C1_A": _between(rp, ic, ia)}
        # previous browser turn (any intent) before A, for the post-click frame check
        prev = [i for i in range(ia - 1, -1, -1) if rp[i].get("type") == "browser"]
        r["ev_prev_A"] = _turn_info(rp[prev[0]])["event_id"] if prev else None
        if "ctl2" in c:
            c2 = c["ctl2"]
            i2 = _find_turn(rp, c2["ctl_shot"], A["url"], ic)
            C2 = _turn_info(rp[i2]) if i2 is not None else {}
            r.update({"ti_C2": i2, "ts_C2": C2.get("ts"), "shot_C2": c2["ctl_shot"], "status_C2": C2.get("status"), "intent_C2": C2.get("intent"),
                      "box_C2": c2["boxes"][0], "between_C2_C1": _between(rp, i2, ic) if i2 is not None else None})
        rows.append(r)
    df = pd.DataFrame(rows).set_index("screen_id")
    try:
        df.to_pickle(CACHE)
    except OSError:
        pass
    return df


def hit(px, py, b):
    return float(px is not None and px == px and b[0] <= px <= b[2] and b[1] <= py <= b[3])


def load_e2(model):
    """Per-pair next-click predictions on A and C1 (500 demos). model in {'qwen3vl8b', 'qwen25vl7b'}."""
    e = pd.DataFrame([json.loads(l) for l in open(PRED / f"e2_500_{model}.jsonl")])
    A = e[e.screen == "action"].set_index("screen_id")
    C = e[e.screen == "control"].set_index("screen_id")
    d = A[["group", "px", "py", "box", "hit"]].join(C[["px", "py", "box", "hit"]], rsuffix="_c", how="inner")
    d["A"], d["C1"] = d.hit.astype(float), d.hit_c.astype(float)
    return d


def load_placebo():
    pl = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(str(PRED / "e2_placebo_qwen3vl8b_s*.jsonl")))])
    pl = pl.drop_duplicates("screen_id").set_index("screen_id")
    return pl.assign(C2=pl.hit.astype(float))


def load_patchswap():
    sw = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(str(PRED / "e2_patchswap_qwen3vl8b_s*.jsonl")))])
    sw = sw.drop_duplicates(["screen_id", "screen"])
    out = {}
    for r in sw.itertuples():
        k = {"action_with_earlier_patch": "Ap", "earlier_with_action_patch": "Cp"}[r.screen]
        out.setdefault(r.screen_id, {"box_earlier": r.box_earlier})[k] = hit(r.px, r.py, r.box_earlier)
    return pd.DataFrame.from_dict(out, orient="index").dropna()


def S(d, g):
    """summarize() without equivalence; returns None when empty."""
    d, g = np.asarray(d, float), np.asarray(g)
    if len(d) == 0:
        return None
    return summarize(d, g, equiv=False)


def fmt(v):
    return "n/a" if v is None else f"{v['mean']:+.3f} [{v['CI95'][0]:+.3f}, {v['CI95'][1]:+.3f}] p={v['perm_p']:.4f} (n={v['n']}, demos={v['clusters']})"


LABEL = "post-review additional analysis (exploratory; not pre-registered)"
