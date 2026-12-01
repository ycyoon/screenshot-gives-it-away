"""Per-card exposure features up to the pre-action horizon.

OCR exposure   : from session screenshots (24_session_screens.py + 04 OCR): screens where the card's title was read.
Scroll exposure: page y of each card = scroll top at a trajectory screenshot + OCR title y / device-pixel ratio
                 (median over screens); cards never read are placed by monotone linear interpolation of page y on
                 DOM rank (linear extrapolation at the ends). In-view time = time the card's title y lay inside
                 [top, top + 0.95 * window height] over the scroll-top step function of all actions on the same URL
                 up to the horizon (navigation to the URL resets top to 0).
Times ("last seen") are relative to the horizon (the prediction time), not the click.
Validation     : leave-one-screen-out — at each screenshot of a decision with >=2 screens, predict the visible set
                 from positions estimated on the other screens and compare with that screen's OCR visible set.
No label information is used. Output: data/processed/opera_traj_exposure.jsonl, results/traj_exposure_validation.json
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import INTERIM, PROCESSED, RESULTS

VIEW_FRAC = 0.95

a = pd.read_parquet(INTERIM / "opera_full_actions_meta_sorted.parquet",
                    columns=["session_id", "action_id", "timestamp", "action_type", "url", "window_size", "scroll_detail", "image"])
a["ts"] = pd.to_datetime(a.timestamp, utc=True)
pos = {x: i for i, x in enumerate(a.action_id)}
S = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_prehover_input.jsonl")}
sel = pd.read_csv(PROCESSED / "opera_traj_selection.csv")
F = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_traj_screen_features.jsonl")}


def scroll_top(r):
    try:
        return float(json.loads(r.scroll_detail)["scroll_current_top"])
    except (TypeError, ValueError, KeyError):
        return None


def timeline(s):
    """Scroll-top steps [(t, top)] on the decision URL, from the first same-URL action up to the horizon."""
    i = pos[s["source_record_ids"]["action_id"]]
    r = a.iloc[i]
    horizon = a.iloc[pos[s["source_record_ids"]["prehover_action_id"]]].ts
    rows, j = [], i - 1
    while j >= 0 and a.iloc[j].session_id == r.session_id:
        p = a.iloc[j]
        if p.url != r.url and p.action_type != "scroll":
            break
        if p.url == r.url:
            rows.append(p)
        j -= 1
    rows = [p for p in rows[::-1] if p.ts <= horizon]
    steps, top = [], 0.0
    for p in rows:
        if p.action_type == "navigation":
            top = 0.0
        t2 = scroll_top(p) if p.action_type == "scroll" else None
        if t2 is not None:
            top = t2
        steps.append((p.ts, top, p.action_id))
    wh = json.loads(r.window_size) if isinstance(r.window_size, str) and r.window_size.strip() else {}
    k = i
    while "width" not in wh:  # 46 actions have an empty window_size: take the nearest earlier one in the session
        k -= 1
        wh = json.loads(a.iloc[k].window_size) if a.iloc[k].session_id == r.session_id and a.iloc[k].window_size else {}
    return steps, horizon, r.ts, float(wh["width"]), float(wh["height"])


def interp_positions(dom, known):
    """Monotone page-y estimate for every card from cards with observed y (dict dom_rank -> y)."""
    if not known:
        return None
    ks = sorted(known)
    ys = np.maximum.accumulate([known[k] for k in ks])  # enforce monotone in DOM order
    if len(ks) == 1:
        slope = 0.0
    else:
        slope = max(0.0, np.polyfit(ks, ys, 1)[0])
    out = {}
    for d in dom:
        if d < ks[0]:
            out[d] = ys[0] - slope * (ks[0] - d)
        elif d > ks[-1]:
            out[d] = ys[-1] + slope * (d - ks[-1])
        else:
            out[d] = float(np.interp(d, ks, ys))
    return out


val, out = [], []
for sid, s in S.items():
    steps, horizon, click_ts, W, H = timeline(s)
    top_at = {aid: top for _, top, aid in steps}
    scr = sel[sel.sample_id == sid].sort_values("k")
    cands = s["candidate_items"]
    dom_of = {c["slug"]: c["dom_rank"] for c in cands}
    obs = []  # (k, slug, page_y) and per-screen visible sets
    vis_sets, tops = {}, {}
    for r in scr.itertuples():
        f = F[f"{sid}__t{r.k}"]
        scale = f["image_size"][0] / W
        top = top_at.get(r.action_id, 0.0)
        tops[r.k] = top
        vis_sets[r.k] = {c["slug"] for c in f["candidates"] if c["visible"]}
        for c in f["candidates"]:
            if c["visible"]:
                obs.append((r.k, c["slug"], top + c["title_box"][1] / scale))
    # leave-one-screen-out validation of the geometric visibility estimate
    if len(scr) >= 2:
        for k in vis_sets:
            known = pd.DataFrame([o for o in obs if o[0] != k], columns=["k", "slug", "y"]) if obs else pd.DataFrame(columns=["k", "slug", "y"])
            kn = {dom_of[sl]: y for sl, y in known.groupby("slug").y.median().items()}
            est = interp_positions(sorted(dom_of.values()), kn)
            if est is None:
                continue
            pred = {sl for sl, d in dom_of.items() if tops[k] <= est[d] <= tops[k] + VIEW_FRAC * H}
            truth = vis_sets[k]
            tp = len(pred & truth)
            val.append({"sample_id": sid, "k": k, "tp": tp, "n_pred": len(pred), "n_true": len(truth)})
    known = pd.DataFrame(obs, columns=["k", "slug", "y"])
    kn = {dom_of[sl]: y for sl, y in known.groupby("slug").y.median().items()} if len(known) else {}
    est = interp_positions(sorted(dom_of.values()), kn)
    # in-view time over the scroll step function up to the horizon
    feats = {}
    ends = [t for t, _, _ in steps[1:]] + [horizon]
    for c in cands:
        sl = c["slug"]
        ocr_k = sorted({o[0] for o in obs if o[1] == sl})
        rec = {"ocr_seen": len(ocr_k), "n_screens": len(scr),
               "ocr_last_seen_s": None,
               "pos_observed": dom_of[sl] in kn, "inview_s": None, "last_inview_s": None}
        if ocr_k:  # time of the last screenshot showing the card, relative to the decision time
            aid = scr[scr.k == ocr_k[-1]].iloc[0].action_id
            rec["ocr_last_seen_s"] = float((horizon - a.iloc[pos[aid]].ts).total_seconds())
        if est is not None:
            y = est[dom_of[sl]]
            tin, last = 0.0, None
            for (t0, top, _), t1 in zip(steps, ends):
                if top <= y <= top + VIEW_FRAC * H:
                    tin += max(0.0, (t1 - t0).total_seconds())
                    last = t1
            rec["inview_s"] = round(tin, 1)
            rec["last_inview_s"] = None if last is None else round((horizon - last).total_seconds(), 1)
        feats[sl] = rec
    out.append({"sample_id": sid, "split": s["split"], "n_steps": len(steps), "n_screens": len(scr), "positions_estimated": est is not None,
                "horizon_to_click_s": float((click_ts - horizon).total_seconds()), "cards": feats})

with open(PROCESSED / "opera_traj_exposure.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
v = pd.DataFrame(val)
res = {"decisions": len(out), "positions_estimated": int(sum(o["positions_estimated"] for o in out)),
       "steps_per_decision_median": float(np.median([o["n_steps"] for o in out])),
       "loo_screens": int(len(v)), "loo_precision": float(v.tp.sum() / max(1, v.n_pred.sum())) if len(v) else None,
       "loo_recall": float(v.tp.sum() / max(1, v.n_true.sum())) if len(v) else None}
inview = [c["inview_s"] for o in out for c in o["cards"].values() if c["inview_s"] is not None]
res["frac_cards_inview_gt0"] = float(np.mean([x > 0 for x in inview]))
res["frac_cards_ocr_seen"] = float(np.mean([c["ocr_seen"] > 0 for o in out for c in o["cards"].values()]))
json.dump(res, open(RESULTS / "traj_exposure_validation.json", "w"), indent=1)
print(json.dumps(res, indent=1))
