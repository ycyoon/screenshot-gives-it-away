"""Post-review additional analysis (exploratory): OPeRA geometry control of the paired appearance probe.

Questions
  1. Which boxes does the OPeRA probe use? Each screen's own OCR: RapidOCR lines of that screenshot, vertically
     stacked lines with a shared left edge merged into blocks (<= 4 lines), each candidate title fuzzy-matched
     one-to-one to a block (04_screen_features.py). Click-time screens use data/processed/ocr_cache, pre-action screens
     ocr_cache_prehover; boxes are NOT shared between the two screens, and the visible candidate sets can differ.
  2. Box-height statistics for target and other candidates on both screens (normalized by screenshot height), split by
     whether the title shows hover colour (title-line warmth detector of 61_preaction_hover.py, threshold 25).
  3. Probe variants, each fit separately on click-time and pre-action screens with the same user folds as script 30:
       geometry      x, y, w, h, log-area of the OCR box (as in the paper)
       geo_xy        position only (top-left x, y)
       geo_wh        size only (w, h, log-area)
       app_fixed     appearance features in a fixed-size region anchored at the OCR box's top-left corner
                     (width/height = medians of all title boxes of both screen sets, in units of screenshot width)
       app_uniform   appearance in per-screen uniform regions (task.uniform_regions, as used for neutralization)
       *_common      the same probes restricted to candidates visible on both screens of the pair
     Paired differences (click-time minus pre-action) with 95% cluster bootstrap CIs by user and sign-flip p.
Output: results/postreview_geometry_control.json
Run from the repository root: PYTHONPATH=src python scripts/60_geometry_control.py
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "src")
from sightrec.leakprobe import box_appearance_features, ring_features, run_probe  # noqa: E402
from sightrec.paths import PROCESSED, RESULTS, ROOT  # noqa: E402
from sightrec.task import user_bootstrap, visible_candidates  # noqa: E402

try:
    from sightrec import stats as ST
except ImportError:  # src without stats.py: load it from the release tree next to this script
    _spec = importlib.util.spec_from_file_location("st", Path(__file__).resolve().parents[1] / "src" / "sightrec" / "stats.py")
    ST = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(ST)
OUTS = {RESULTS, Path(__file__).resolve().parents[1] / "results"}
WARM_T = 25.0


def dump(obj, name):
    for o in OUTS:
        o.mkdir(exist_ok=True)
        json.dump(obj, open(o / name, "w"), indent=1)


def title_lines(box, lines):
    x0, y0, x1, y1 = box
    sel = []
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["box"]
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        if x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2:
            t = ln["text"]
            nl = len(re.findall(r"[A-Za-z]", t))
            if nl >= 4 and nl >= 0.5 * len(t.replace(" ", "")) and "prime" not in t.lower():
                sel.append(ln["box"])
    return sel or [box]


def line_warmth(arr, lb):
    """Median red-minus-blue of the darker half of text pixels in one OCR line (hover orange ~ +60..+90, black ~ 0)."""
    a, b, c, d = [int(v) for v in lb]
    p = arr[max(0, b):d, max(0, a):c].astype(np.float32).reshape(-1, 3)
    if len(p) < 50:
        return np.nan
    lum = p @ np.array([0.299, 0.587, 0.114], np.float32)
    text = lum < np.percentile(lum, 90) - 60
    if text.sum() < 15:
        return np.nan
    q = p[text]
    dark = q[np.argsort(q @ np.array([0.299, 0.587, 0.114], np.float32))[: max(5, len(q) // 2)]]
    return float(np.median(dark[:, 0] - dark[:, 2]))


def title_warmth(arr, box, lines):
    w = [line_warmth(arr, lb) for lb in title_lines(box, lines)]
    w = [x for x in w if x == x]
    return max(w) if w else 0.0


def load_pairs():
    pre = [json.loads(l) for l in open(PROCESSED / "opera_choice_prehover_valid.jsonl")]
    ck = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_choice_valid.jsonl")}
    return [(ck[p["sample_id"]], p) for p in pre]


def screen_rec(s, cache, fixed_wh, common=None):
    """Per-candidate features with OCR, fixed and uniform regions for one screen."""
    from sightrec.task import uniform_regions

    c = visible_candidates(s)
    if common is not None:
        c = [x for x in c if x["slug"] in common]
    feats = {f["slug"]: f for f in s["screen"]["candidates"]}
    img = Image.open(ROOT / s["screenshot_path"]).convert("RGB")
    arr = np.asarray(img)
    W, H = img.size
    lines = json.loads((PROCESSED / cache / (s["sample_id"] + ".json")).read_text())
    uni = uniform_regions(s)
    fw, fh = fixed_wh[0] * W, fixed_wh[1] * W
    recs = []
    for x in c:
        b = feats[x["slug"]]["title_box"]
        x0, y0, x1, y1 = b
        fb = [x0, y0, min(W, x0 + fw), min(H, y0 + fh)]
        r = {"screen_id": s["sample_id"], "group": s["user_id"], "slug": x["slug"], "is_target": int(x["slug"] == s["observed_choice"]),
             "h_norm": (y1 - y0) / H, "w_norm": (x1 - x0) / W, "warm": title_warmth(arr, b, lines)}
        geo = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H, np.log1p(max(1, (x1 - x0) * (y1 - y0)))]
        r.update({f"app_{k}": float(v) for k, v in enumerate(box_appearance_features(arr, b))})
        r.update({f"ring_{k}": float(v) for k, v in enumerate(ring_features(arr, b))})
        r.update({f"geo_{k}": float(v) for k, v in enumerate(geo)})
        r.update({f"gxy_{k}": float(v) for k, v in enumerate(geo[:2])})
        r.update({f"gwh_{k}": float(v) for k, v in enumerate(geo[2:])})
        r.update({f"fix_{k}": float(v) for k, v in enumerate(box_appearance_features(arr, fb))})
        r.update({f"uni_{k}": float(v) for k, v in enumerate(box_appearance_features(arr, uni[x["slug"]]))})
        recs.append(r)
    return recs


FAMS = {"appearance": ["app_"], "app+ring": ["app_", "ring_"], "geometry": ["geo_"], "geo_xy": ["gxy_"], "geo_wh": ["gwh_"],
        "app_fixed": ["fix_"], "app_uniform": ["uni_"]}


def paired(per_a, per_c):
    j = per_a.merge(per_c, on=["screen_id", "user_id"], suffixes=("_a", "_c"))
    j["d"], j["dh"] = j.rr_a - j.rr_c, j.hit1_a - j.hit1_c
    ci = user_bootstrap(j, ["d", "dh"])
    return {"n": int(len(j)), "d_MRR": float(j.d.mean()), "d_MRR_CI95": ci["d"], "d_MRR_signflip_p": ST.signflip_p(j.d.to_numpy(), j.user_id.to_numpy()),
            "d_Hit@1": float(j.dh.mean()), "d_Hit@1_CI95": ci["dh"], "d_Hit@1_signflip_p": ST.signflip_p(j.dh.to_numpy(), j.user_id.to_numpy())}


def main():
    pairs = load_pairs()
    # fixed region size from all visible title boxes of both screen sets (label-free), in units of screenshot width
    ws, hs = [], []
    for a, c in pairs:
        for s in (a, c):
            W = s["screen"]["image_size"][0]
            for f in s["screen"]["candidates"]:
                if f["visible"]:
                    ws.append((f["title_box"][2] - f["title_box"][0]) / W)
                    hs.append((f["title_box"][3] - f["title_box"][1]) / W)
    fixed_wh = (float(np.median(ws)), float(np.median(hs)))
    res = {"label": "post-review additional analysis (exploratory)",
           "box_construction": "per-screen RapidOCR; wrapped lines with a shared left edge merged into blocks of <=4 lines; candidate titles matched "
                               "one-to-one to blocks by rapidfuzz partial_ratio >= 85 (04_screen_features.py). Click-time boxes from the click-time "
                               "screenshot, pre-action boxes from the pre-action screenshot; nothing is shared between the two screens.",
           "fixed_region_wh_in_screen_widths": fixed_wh}
    same_set = []
    frames = {"click": [], "pre": [], "click_common": [], "pre_common": []}
    for a, c in pairs:
        va, vc = {x["slug"] for x in visible_candidates(a)}, {x["slug"] for x in visible_candidates(c)}
        same_set.append((len(va), len(vc), len(va & vc), va == vc))
        common = va & vc
        frames["click"] += screen_rec(a, "ocr_cache", fixed_wh)
        frames["pre"] += screen_rec(c, "ocr_cache_prehover", fixed_wh)
        if len(common) >= 2:
            frames["click_common"] += screen_rec(a, "ocr_cache", fixed_wh, common)
            frames["pre_common"] += screen_rec(c, "ocr_cache_prehover", fixed_wh, common)
    ss = np.array([x[:3] for x in same_set], float)
    res["candidate_sets"] = {"pairs": len(pairs), "identical_visible_sets": int(sum(x[3] for x in same_set)),
                             "mean_n_click": float(ss[:, 0].mean()), "mean_n_pre": float(ss[:, 1].mean()), "mean_n_common": float(ss[:, 2].mean())}
    frames = {k: pd.DataFrame(v) for k, v in frames.items()}

    # ---- box-height statistics ----
    bh = {}
    for k in ["click", "pre"]:
        d = frames[k]
        d["hover"] = d.warm >= WARM_T
        g = {}
        for name, m in [("target", d.is_target == 1), ("non_target", d.is_target == 0), ("target_hover", (d.is_target == 1) & d.hover),
                        ("target_no_hover", (d.is_target == 1) & ~d.hover), ("non_target_hover", (d.is_target == 0) & d.hover),
                        ("non_target_no_hover", (d.is_target == 0) & ~d.hover)]:
            x = d.loc[m, "h_norm"]
            g[name] = {"n": int(m.sum()), "mean_h": float(x.mean()) if len(x) else None, "median_h": float(x.median()) if len(x) else None}
        # within-screen: target height relative to the screen's mean non-target height
        rel = d.groupby("screen_id").apply(lambda s: s.loc[s.is_target == 1, "h_norm"].iloc[0] / max(1e-6, s.loc[s.is_target == 0, "h_norm"].mean()))
        g["target_over_mean_other_ratio_median"] = float(rel.median())
        bh[k] = g
    ta = frames["click"][frames["click"].is_target == 1].set_index("screen_id")
    tc = frames["pre"][frames["pre"].is_target == 1].set_index("screen_id")
    j = ta[["group", "h_norm", "hover"]].join(tc[["h_norm"]], rsuffix="_pre")
    j["d"] = j.h_norm - j.h_norm_pre
    jj = j.rename(columns={"group": "user_id"})
    bh["target_height_click_minus_pre"] = {"mean": float(j.d.mean()), "CI95": user_bootstrap(jj, ["d"])["d"], "n": int(len(j))}
    for hv in [True, False]:
        x = jj[jj.hover == hv]
        bh[f"target_height_click_minus_pre | click-time target hover={hv}"] = {"mean": float(x.d.mean()), "CI95": user_bootstrap(x, ["d"])["d"], "n": int(len(x))}
    # reproduction attempt of the manuscript's 0.080 vs 0.041 (dev click-time screens, 169 decisions)
    dev = []
    for l in open(PROCESSED / "opera_choice_valid.jsonl"):
        s = json.loads(l)
        H = s["screen"]["image_size"][1]
        for f in s["screen"]["candidates"]:
            if f["visible"]:
                dev.append({"split": s["split"], "tgt": f["slug"] == s["observed_choice"], "orange": f["hover_frac"], "h": (f["title_box"][3] - f["title_box"][1]) / H})
    dev = pd.DataFrame(dev)
    rep = {}
    for sp in ["dev_pilot", "all"]:
        d = dev if sp == "all" else dev[dev.split == sp]
        rep[sp] = {"target_orange>=0.1": float(d[d.tgt & (d.orange >= 0.1)].h.mean()), "target_orange<0.1": float(d[d.tgt & (d.orange < 0.1)].h.mean()),
                   "non_target": float(d[~d.tgt].h.mean()), "n_target_orange": int((d.tgt & (d.orange >= 0.1)).sum())}
    bh["clicktime_353_by_hover_orange_frac"] = rep
    res["box_height"] = bh

    # ---- probes ----
    pr = {}
    for scope, (ka, kc) in {"all_candidates": ("click", "pre"), "common_candidates": ("click_common", "pre_common")}.items():
        oa, pa = run_probe(frames[ka].drop(columns=["slug", "h_norm", "w_norm", "warm", "hover"], errors="ignore"), FAMS)
        oc, pc = run_probe(frames[kc].drop(columns=["slug", "h_norm", "w_norm", "warm", "hover"], errors="ignore"), FAMS)
        pr[scope] = {f: {"clicktime": oa[f], "preaction": oc[f], "paired_diff": paired(pa[f], pc[f])} for f in FAMS}
        print("==", scope, len(pa["appearance"]))
        for f in FAMS:
            p = pr[scope][f]["paired_diff"]
            print(f"  {f:12s} Hit@1 {oa[f]['Hit@1']:.3f} vs {oc[f]['Hit@1']:.3f}  MRR {oa[f]['MRR']:.3f} vs {oc[f]['MRR']:.3f} | dMRR {p['d_MRR']:+.3f} "
                  f"[{p['d_MRR_CI95'][0]:+.3f}, {p['d_MRR_CI95'][1]:+.3f}]  dHit1 {p['d_Hit@1']:+.3f} [{p['d_Hit@1_CI95'][0]:+.3f}, {p['d_Hit@1_CI95'][1]:+.3f}]")
    res["probes"] = pr
    dump(res, "postreview_geometry_control.json")
    print(json.dumps(res["box_height"], indent=1))
    print(res["candidate_sets"], fixed_wh)


if __name__ == "__main__":
    main()
