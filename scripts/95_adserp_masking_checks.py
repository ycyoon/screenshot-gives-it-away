"""AdSERP masking checks (ADDITIONAL ANALYSES requested in review; not part of the registered plan, labelled exploratory).

1. Cursor/overlay masking variants of the paired action-vs-control probe (app+ring features; Hit@1 and MRR, paired
   difference with participant-cluster bootstrap 95% CI, within-pair label-swap refit permutation p, B = 1,000):
   (a) maskable pairs, per-frame overlay + cursor footprint masked (registered S2, recomputed)
   (b) maskable pairs, UNION masks: for every candidate, the excluded pixel set inside its feature region (box + 4 px
       ring) is the union, in box-relative coordinates, of the overlay mask and the cursor footprint of BOTH frames,
       applied to both frames (so the target never has a hole in one frame only)
       (b_frame) same, union taken in frame coordinates instead of box-relative coordinates
       (b_strict) (b) with the cursor footprint enlarged by 12 px on every side and all rows >= 1000 (status-bubble /
       scrollbar rows) excluded as well
   (c) all eligible pairs, no masks (registered S4, recomputed)
   (d) pairs where no overlay pixel touches the target box + ring in either frame, overlay mask (registered S3b, recomputed)
   (e) (b) restricted to the pairs of (d)
2. Feature ablation under (b): box-only appearance features (app_, pixels inside the title box) vs ring-only features
   (ring_, the 4 px band around the box).
3. Feature regions vs the browser status bubble: the bubble's position per frame is detected from pixels; the overlap of
   each analysed candidate's feature region (box + 4 px ring) with the detected bubble is counted.
Output: results/adserp_masking_checks.json (+ data/processed/adserp/features_union.pkl cache)
Run (project root): PYTHONPATH=release/src python release/scripts/95_adserp_masking_checks.py [--perm 1000] [--procs 40]
"""
import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from sightrec import stats  # noqa: E402,F401  (import release/src/sightrec before 95_adserp_probe adds "src" to sys.path)
from sightrec.paths import RESULTS  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # so Pool workers can unpickle module-level functions
    spec.loader.exec_module(m)
    return m


C = _load("adserp_common", "95_adserp_common.py")
P = _load("adserp_probe", "95_adserp_probe.py")

UNION_CACHE = C.PROC / "features_union.pkl"
PAD = 4                 # ring pad (leakprobe)
CUR_PAD_STRICT = 12     # extra cursor-footprint margin in b_strict
BUBBLE_TOP_MIN = 960
P.FAMS.update({"box_only": ["app_"], "ring_only": ["ring_"]})


def cursor_fp(xs, ys, extra=0, shape=(C.FRAME_H, C.FRAME_W)):
    m = np.zeros(shape, bool)
    for x, y in zip(xs, ys):
        if np.isnan(x) or np.isnan(y):
            continue
        x, y = int(round(x)), int(round(y))
        m[max(0, y - 3 - extra):max(0, y + 25 + extra), max(0, x - 3 - extra):max(0, x + 17 + extra)] = True
    return m


def region(box, pad=PAD):
    x0, y0, x1, y1 = [int(v) for v in box]
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def crop_pad(m, reg):
    """m[reg] with out-of-frame pixels set False; reg may extend past the frame."""
    X0, Y0, X1, Y1 = reg
    H, W = m.shape
    out = np.zeros((Y1 - Y0, X1 - X0), bool)
    a0, b0, a1, b1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
    if a1 > a0 and b1 > b0:
        out[b0 - Y0:b1 - Y0, a0 - X0:a1 - X0] = m[b0:b1, a0:a1]
    return out


def paste(dst, sub, reg):
    X0, Y0, X1, Y1 = reg
    H, W = dst.shape
    a0, b0, a1, b1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
    if a1 > a0 and b1 > b0:
        dst[b0:b1, a0:a1] = sub[b0 - Y0:b1 - Y0, a0 - X0:a1 - X0]


def detect_bubble(img):
    """Chrome status bubble (bottom-left URL box): top row = first row r >= 960 where the mean luminance of columns 0-5
    drops below 234 from >= 240 in row r-1 and stays below 234 down to row 1006; right edge = last column of row r+2
    from x = 0 with luminance in [200, 234] (contiguous). Returns (top, right) or (None, None)."""
    lum = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    col = lum[:, 0:6].mean(1)
    top = None
    for r in range(BUBBLE_TOP_MIN, 1007):
        if col[r] < 234 and col[r - 1] >= 240 and (col[r:1007] < 234).all():
            top = r
            break
    if top is None:
        return None, None
    row = lum[min(top + 2, lum.shape[0] - 1)]
    ok = (row >= 200) & (row < 234)
    right = int(np.argmin(ok)) - 1 if not ok.all() else lum.shape[1] - 1
    return top, right


def feats(img, box, excl):
    app, keep = C.masked_features(img, box, excl)
    ring = C.masked_ring_features(img, box, excl)
    return app, ring, keep


def trial_union(trial):
    r = json.loads((C.PROC / "records" / f"{trial}.json").read_text())
    tg = r["target"]
    imgs = {t: np.asarray(Image.open(C.PROC / "frames" / f"{trial}_{t}.png").convert("RGB")) for t in ("act", "ctl")}
    out = {"trial": trial, "participant": r["participant"], "rows": [], "bubble": {}, "regions": {}}
    # status bubble + feature-region geometry (all eligible trials)
    for t in ("act", "ctl"):
        top, right = detect_bubble(imgs[t])
        out["bubble"][t] = (top, right)
        regs = []
        for k, b in enumerate(r["boxes"][t]):
            if not b["visible"]:
                continue
            X0, Y0, X1, Y1 = region(b["box"])
            Y1c = min(C.FRAME_H, Y1)
            hit = top is not None and Y1c > top and X0 <= right
            regs.append({"cand": k, "is_target": int(k == tg), "max_row": int(Y1c - 1), "touch_bubble": bool(hit)})
        out["regions"][t] = regs
    if not r["maskable"]:
        return out
    c = r["overlay_colour"]
    ov, cur, curb = {}, {}, {}
    for t in ("act", "ctl"):
        ov[t] = C.overlay_full(C.overlay_raw(imgs[t], c))
        cu = r["cursor"][t]
        cur[t] = cursor_fp(cu["xs"], cu["ys"])
        curb[t] = cursor_fp(cu["xs"], cu["ys"], extra=CUR_PAD_STRICT)
    base = {t: ov[t] | cur[t] for t in ("act", "ctl")}
    strict = {t: ov[t] | curb[t] for t in ("act", "ctl")}
    for t in ("act", "ctl"):
        strict[t][C.VIS_Y1:, :] = True  # status bubble / scrollbar rows
    frame_union = base["act"] | base["ctl"]
    scratch = np.zeros((C.FRAME_H, C.FRAME_W), bool)
    for t in ("act", "ctl"):
        img = imgs[t]
        other = "ctl" if t == "act" else "act"
        for k, b in enumerate(r["boxes"][t]):
            if not b["visible"]:
                continue
            reg_t = region(b["box"])
            reg_o = region(r["boxes"][other][k]["box"])
            assert reg_t[2] - reg_t[0] == reg_o[2] - reg_o[0] and reg_t[3] - reg_t[1] == reg_o[3] - reg_o[1]
            variants = {}
            for vname, M in (("union_box", base), ("union_strict", strict)):
                U = crop_pad(M[t], reg_t) | crop_pad(M[other], reg_o)
                scratch[:] = False
                paste(scratch, U, reg_t)
                variants[vname] = feats(img, b["box"], scratch)
            variants["union_frame"] = feats(img, b["box"], frame_union)
            for vname, (app, ring, keep) in variants.items():
                row = {"tag": t, "variant": vname, "cand": k, "is_target": int(k == tg), "keep": keep}
                row.update({f"app_{i}": float(v) for i, v in enumerate(app)})
                row.update({f"ring_{i}": float(v) for i, v in enumerate(ring)})
                row.update({f"geo_{i}": float(v) for i, v in enumerate(C.geometry(b["box"]))})
                out["rows"].append(row)
    return out


def build_union(trials, procs):
    if UNION_CACHE.exists():
        return pd.read_pickle(UNION_CACHE)
    recs, bub = [], []
    with Pool(procs) as p:
        for o in p.imap_unordered(trial_union, trials, chunksize=4):
            for row in o["rows"]:
                row.update(trial=o["trial"], participant=o["participant"])
                recs.append(row)
            for t in ("act", "ctl"):
                top, right = o["bubble"][t]
                for g in o["regions"][t]:
                    bub.append({"trial": o["trial"], "tag": t, "bubble_top": top, "bubble_right": right, **g})
    res = (pd.DataFrame(recs), pd.DataFrame(bub))
    pd.to_pickle(res, UNION_CACHE)
    return res


def compact(res, fam="app+ring"):
    f = res["families"][fam]
    o = {"n_pairs": res["n_pairs"], "n_participants": res["n_participants"],
         "act_Hit@1": f["act"]["Hit@1"], "act_MRR": f["act"]["MRR"], "ctl_Hit@1": f["ctl"]["Hit@1"], "ctl_MRR": f["ctl"]["MRR"],
         "d_Hit@1": f["d_Hit@1"]["mean"], "d_Hit@1_CI95": f["d_Hit@1"]["CI95"],
         "d_MRR": f["d_MRR"]["mean"], "d_MRR_CI95": f["d_MRR"]["CI95"]}
    if "within_pair_permutation" in f:
        o["perm_p_d_Hit@1"] = f["within_pair_permutation"]["d_Hit@1"]["p_two_sided"]
        o["perm_p_d_MRR"] = f["within_pair_permutation"]["d_MRR"]["p_two_sided"]
        o["perm_B"] = f["within_pair_permutation"]["d_MRR"]["B"]
    return o


FEAT_NAMES = [f"lum_bin{i}({16 * i}-{16 * i + 15})" for i in range(16)] + ["chroma_mean", "chroma_max", "grad_x", "grad_y", "warm"]


def target_profile(du, var="union_box", top=12):
    """Descriptive (exploratory): mean within-screen z-score of the target's features, action vs control frame, under
    union masks (maskable pairs); sorted by |action - control|."""
    d = du[du.variant == var]
    cols = [f"app_{i}" for i in range(21)] + [f"ring_{i}" for i in range(21)]
    prof = {}
    for t in ("act", "ctl"):
        x = d[d.tag == t]
        z = x.groupby("trial")[cols].transform(lambda v: (v - v.mean()) / (v.std() + 1e-6))
        prof[t] = z[x.is_target.to_numpy() == 1].mean()
    r = pd.DataFrame(prof)
    r["diff"] = r.act - r.ctl
    r.index = [("box:" if c.startswith("app_") else "ring:") + FEAT_NAMES[int(c.split("_")[1])] for c in cols]
    r = r.reindex(r["diff"].abs().sort_values(ascending=False).index).head(top)
    return {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.iterrows()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=40)
    ap.add_argument("--profile-only", action="store_true", help="only add target_feature_profile to an existing output JSON")
    a = ap.parse_args()
    if a.profile_only:
        du, _ = pd.read_pickle(UNION_CACHE)
        o = json.load(open(RESULTS / "adserp_masking_checks.json"))
        o["target_feature_profile_union_box"] = target_profile(du)
        json.dump(o, open(RESULTS / "adserp_masking_checks.json", "w"), indent=1)
        print(json.dumps(o["target_feature_profile_union_box"], indent=1))
        return
    st = [json.loads(l) for l in open(C.PROC / "frames_status.jsonl")]
    trials = sorted(s["trial"] for s in st if s["status"] == "ok")
    df, meta = P.build_features(trials, a.procs)
    meta = meta.set_index("trial")
    mk = set(meta.index[meta.maskable])
    free_tgt = {t for t in mk if not meta.loc[t, "touch_act_target"] and not meta.loc[t, "touch_ctl_target"]}
    du, bub = build_union(trials, a.procs)
    allf = pd.concat([df, du], ignore_index=True)
    sel = lambda tag, var, ts: allf[(allf.tag == tag) & (allf.variant == var) & (allf.trial.isin(ts))]  # noqa: E731
    B = a.perm
    specs = [
        ("a_overlay+cursor_per_frame", "overlay+cursor", mk, {"app+ring": B, "box_only": 0, "ring_only": 0, "geometry": 0}),
        ("b_union_box", "union_box", mk, {"app+ring": B, "box_only": B, "ring_only": B, "geometry": 0}),
        ("b_frame_union_frame_coords", "union_frame", mk, {"app+ring": B, "box_only": 0, "ring_only": 0}),
        ("b_strict_union_bigcursor_rows_ge_1000", "union_strict", mk, {"app+ring": B, "box_only": 0, "ring_only": 0}),
        ("c_all_nomask", "none", set(trials), {"app+ring": B, "geometry": 0}),
        ("d_target_overlay_free_overlay_mask", "overlay", free_tgt, {"app+ring": B, "box_only": 0, "ring_only": 0, "geometry": 0}),
        ("e_union_box_target_overlay_free", "union_box", free_tgt, {"app+ring": B, "box_only": 0, "ring_only": 0, "geometry": 0}),
    ]
    out = {"label": "ADDITIONAL ANALYSES (requested in review; exploratory, not in the registered plan)",
           "probe": "as registered: within-screen standardization, L2 logistic regression C=1, 5-fold CV grouped by participant, "
                    "fold seed 0, action and control sets fit separately; CI = participant-cluster bootstrap (4,000); "
                    "perm = within-pair label-swap with both probes refit (two-sided, minimum attainable p = 1/(B+1))",
           "n_eligible": len(trials), "n_maskable": len(mk), "n_target_overlay_free": len(free_tgt), "analyses": {}, "table": {}}
    for name, var, ts, fams in specs:
        res, _ = P.analyse(name, sel("act", var, ts), sel("ctl", var, ts), fams, a.procs)
        res.update(mask=var)
        out["analyses"][name] = res
        out["table"][name] = compact(res)
    out["feature_ablation_union_box"] = {fam: compact(out["analyses"]["b_union_box"], fam) for fam in ("app+ring", "box_only", "ring_only")}
    out["feature_ablation_union_box_target_overlay_free"] = {fam: compact(out["analyses"]["e_union_box_target_overlay_free"], fam)
                                                             for fam in ("app+ring", "box_only", "ring_only")}
    # masked share of the target's feature region (descriptive)
    km = {}
    for var in ("overlay", "overlay+cursor", "union_box", "union_strict"):
        x = allf[(allf.variant == var) & allf.trial.isin(mk) & (allf.is_target == 1)]
        km[var] = {t: float(1 - x[x.tag == t].keep.mean()) for t in ("act", "ctl")}
    out["target_box_masked_fraction_mean"] = km
    out["target_feature_profile_union_box"] = target_profile(du)
    # 3. status bubble vs feature regions (all 1,889 eligible pairs; act and ctl frames)
    fr = bub.drop_duplicates(["trial", "tag"])
    has = fr.bubble_top.notna()
    out["status_bubble"] = {
        "feature_regions": "appearance (box-only): pixels inside the candidate's title box; ring: the band 4 px around the box; "
                           "geometry: box coordinates/size only. A candidate enters a screen only if its box lies inside "
                           f"x in [0, {C.VIS_X1}], y in [0, {C.VIS_Y1}] (box rows < {C.VIS_Y1}), so a feature region reaches at most row {C.VIS_Y1 + PAD - 1}.",
        "detection": "first row >= 960 where columns 0-5 turn grey (<234 luminance after >=240) and stay grey to row 1006",
        "frames_with_bubble": {t: int(has[fr.tag == t].sum()) for t in ("act", "ctl")},
        "frames": {t: int((fr.tag == t).sum()) for t in ("act", "ctl")},
        "bubble_top_row_counts": {str(int(k)): int(v) for k, v in fr.bubble_top.dropna().value_counts().items()},
        "bubble_right_col_quantiles": [float(q) for q in fr.bubble_right.dropna().quantile([0, 0.5, 0.9, 1.0])],
        "max_feature_region_row": int(bub.max_row.max()),
        "regions_total": int(len(bub)),
        "regions_reaching_row_ge_1000": int((bub.max_row >= C.VIS_Y1).sum()),
        "regions_touching_detected_bubble": {t: int(bub[(bub.tag == t)].touch_bubble.sum()) for t in ("act", "ctl")},
        "target_regions_touching_detected_bubble": {t: int(bub[(bub.tag == t) & (bub.is_target == 1)].touch_bubble.sum()) for t in ("act", "ctl")},
        "pairs_with_any_region_touching_bubble": int(bub[bub.touch_bubble].trial.nunique()),
    }
    json.dump(out, open(RESULTS / "adserp_masking_checks.json", "w"), indent=1)
    print(json.dumps(out["table"], indent=1))
    print(json.dumps(out["feature_ablation_union_box"], indent=1))
    print(json.dumps(out["status_bubble"], indent=1))
    print(json.dumps(km, indent=1))


if __name__ == "__main__":
    main()
