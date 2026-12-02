"""STA setting: POST HOC recency / viewport checks of the action-time vs earlier screenshot contrast (not preregistered).

Reviewer concern: the earlier screenshot (I_pre) is often a scroll earlier and seconds older, so the action-time advantage
may reflect recency / viewport (target on screen at the action, not earlier) rather than hover/cursor leakage.
CPU only; uses existing per-unit predictions (release/results/sta_preds_*.jsonl). No training, no GPU.

  1. Screenshot similarity per test unit: (a) fraction of differing pixels (grayscale, both resized to 480 px width,
     |diff| > 8, common height), (b) vertical shift by best row-shift alignment (normalized cross-correlation over vertical
     shifts, top 15% of rows (sticky header) excluded, overlap >= 25%; positive = action-time view is further down the page), (c) logged time gap.
     Also the logged page scroll offset (OPeRA scroll_detail.scroll_current_top) at each screenshot, where reconstructable.
  2. Primary contrast (I_act - I_pre), I_pre - T, I_act - T (exact; click-target for clicks) on subsets: same viewport
     (|shift| <= 10 px at 480 px), near-identical screenshots (diff fraction <= P25, <= median), clicks within same viewport.
     Seed-averaged, user-cluster bootstrap (4,000) and user-level sign-flip (10,000) from src/sightrec/stats.py.
  3. Clicks: OCR (RapidOCR) of both screenshots; the clicked element's text (from the action's simplified_html) is searched
     with rapidfuzz partial_ratio >= 85; recompute on clicks whose target text is found on both screenshots.
  4. Capture timing: OPeRA logs no separate screenshot capture time (the image is attached to the action event), so we
     report (a) timestamp order of I_pre vs I_act, (b) image-number order vs later events, (c) for clicks followed by a
     page load, whether I_act already shows the post-click page, (d) for scroll units, whether the I_act viewport matches
     the logged pre-scroll or post-scroll offset.

  python release/scripts/97_sta_recency_checks.py      (run from the project root)
Output: release/results/sta_recency_checks.json ; caches under data/interim/sta/recency_cache/
"""
import glob
import importlib.util
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from rapidfuzz import fuzz

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
from sightrec.stats import summarize  # noqa: E402

_spec = importlib.util.spec_from_file_location("sc", REL / "scripts/96_sta_common.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

OPERA = Path("data/raw/opera/OPeRA_full")
CACHE = sc.DATA / "recency_cache"
SEEDS = [20261202, 20261203]
RUNS = {"T": ("T", "none"), "Iact": ("I_act", "act"), "Ipre": ("I_pre", "pre")}
W = 480
DIFF_THR = 8
SAME_VIEW_PX = 10
MIN_OVERLAP = 0.25
TOP_CROP = 0.15      # top fraction of rows excluded from the shift alignment (sticky header)
FUZZ_THR = 85
TXT_PREFIX = 40      # normalized chars of the target text searched (long titles are truncated on screen)
N_PROC = int(os.environ.get("N_PROC", "16"))


# ---------------------------------------------------------------- 1. image similarity
def gray(path):
    im = Image.open(path).convert("L")
    w, h = im.size
    return np.asarray(im.resize((W, max(1, round(h * W / w))), Image.BILINEAR), dtype=np.float32)


def best_shift(pre, act):
    """Vertical shift s maximizing NCC of pre[s:] vs act[:H-s] (s > 0: act view is lower on the page)."""
    H = min(len(pre), len(act))
    top = int(TOP_CROP * H)  # drop the (often sticky) site header band so it does not anchor the alignment at s = 0
    pre, act = pre[top:H], act[top:H]
    H = H - top
    smax = int(H * (1 - MIN_OVERLAP))
    best, ncc0, scores = (-2.0, 0), None, {}
    for s in range(-smax, smax + 1):
        a, b = (pre[s:], act[:H - s]) if s >= 0 else (pre[:H + s], act[-s:])
        a = a.ravel() - a.mean()
        b = b.ravel() - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        r = float((a * b).sum() / den) if den > 0 else (1.0 if np.allclose(a, b) else 0.0)
        scores[s] = r
        if r > best[0]:
            best = (r, s)
    ncc0 = scores[0]
    return best[1], best[0], ncc0


def img_metrics(args):
    uid, p_act, p_pre = args
    a, b = gray(p_act), gray(p_pre)
    H = min(len(a), len(b))
    diff = float((np.abs(a[:H] - b[:H]) > DIFF_THR).mean())
    s, r, r0 = best_shift(b, a)
    return {"unit_id": uid, "diff_frac": diff, "shift_px480": s, "ncc_best": r, "ncc_at_0": r0, "h480": H,
            "size_act": list(Image.open(p_act).size), "size_pre": list(Image.open(p_pre).size)}


def diff_frac(p1, p2):
    a, b = gray(p1), gray(p2)
    H = min(len(a), len(b))
    return float((np.abs(a[:H] - b[:H]) > DIFF_THR).mean())


# ---------------------------------------------------------------- 3. OCR
def norm(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def merge_blocks(lines):
    """As scripts/04_screen_features.py: merge vertically stacked OCR lines sharing a left edge, keep single lines too."""
    blocks = []
    for ln in sorted(lines, key=lambda l: l["box"][1]):
        x0, y0, x1, y1 = ln["box"]
        h = y1 - y0
        for b in blocks:
            bx0, by0, bx1, by1 = b["box"]
            if abs(bx0 - x0) < max(12, 0.6 * h) and 0 <= y0 - by1 < 0.9 * h and b["n"] < 4:
                b["text"] += " " + ln["text"]
                b["box"] = [min(bx0, x0), by0, max(bx1, x1), y1]
                b["n"] += 1
                break
        else:
            blocks.append({"text": ln["text"], "box": list(ln["box"]), "n": 1})
    return blocks + [{"text": l["text"], "box": list(l["box"]), "n": 1} for l in lines if l["text"] not in {b["text"] for b in blocks}]


_ocr = None


def ocr_lines(path):
    global _ocr
    cache = CACHE / "ocr" / (Path(path).stem + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    res, _ = _ocr(np.asarray(Image.open(path).convert("RGB")))
    lines = []
    for quad, text, conf in res or []:
        xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
        lines.append({"text": text, "box": [min(xs), min(ys), max(xs), max(ys)], "conf": float(conf)})
    cache.write_text(json.dumps(lines))
    return lines


def find_text(target_norm, lines):
    """Best partial_ratio of the target text against merged OCR blocks covering >= half of it."""
    best = 0.0
    for b in merge_blocks(lines):
        bt = norm(b["text"])
        if len(bt) < 0.5 * len(target_norm):
            continue
        best = max(best, fuzz.partial_ratio(target_norm, bt))
    return best


def target_text(html, name, target_json):
    from lxml import html as LH
    txt = ""
    if html and isinstance(name, str):
        try:
            root = LH.fromstring(html)
            els = root.xpath("//*[@name=$n]", n=name)
            if els:
                e = els[0]
                txt = " ".join(e.text_content().split())
                if not norm(txt):
                    for x in [e] + list(e.iter()):
                        if not isinstance(x.tag, str):
                            continue
                        for att in ("aria-label", "value", "title", "alt", "placeholder"):
                            if x.get(att) and norm(x.get(att)):
                                txt = x.get(att)
                                break
                        if norm(txt):
                            break
        except Exception:
            pass
    if not norm(txt) and isinstance(target_json, str):
        try:
            txt = json.loads(target_json).get("innerText", "") or ""
        except Exception:
            pass
    return " ".join(str(txt).split())


def ocr_unit(args):
    uid, tn, p_act, p_pre = args
    return {"unit_id": uid, "score_act": find_text(tn, ocr_lines(p_act)), "score_pre": find_text(tn, ocr_lines(p_pre))}


# ---------------------------------------------------------------- predictions
def load(cond, seed, screen):
    fs = sorted(glob.glob(str(REL / f"results/sta_preds_{cond}_s{seed}_on_{screen}*.jsonl")))
    return pd.DataFrame([json.loads(l) for f in fs for l in open(f)]).drop_duplicates("unit_id").set_index("unit_id")


def qs(x, q=(0, .1, .25, .5, .75, .9, 1)):
    x = pd.Series(x).dropna().astype(float)
    return {"n": int(len(x)), "mean": float(x.mean()), **{f"q{int(k * 100)}": float(x.quantile(k)) for k in q}}


def main():
    (CACHE / "ocr").mkdir(parents=True, exist_ok=True)
    (CACHE / "newpage").mkdir(parents=True, exist_ok=True)
    units = pd.DataFrame(sc.load_units("test")).set_index("unit_id")
    ids = list(units.index)
    click = units.type == "click"
    res = {"note": "POST HOC (not preregistered) robustness checks requested in review; labels exploratory.",
           "n_units": len(ids), "n_clicks": int(click.sum()), "params": {
               "resize_width": W, "diff_threshold": DIFF_THR, "same_viewport_px480": SAME_VIEW_PX,
               "min_overlap_frac": MIN_OVERLAP, "top_crop_frac_for_shift": TOP_CROP, "fuzz_threshold": FUZZ_THR, "target_text_prefix_chars": TXT_PREFIX,
               "bootstrap": 4000, "signflip": 10000, "seeds": SEEDS}}

    # ---- raw OPeRA test actions (session order) for logged scroll offsets, target texts, capture-order checks
    cols = ["session_id", "action_id", "timestamp", "action_type", "url", "window_size", "scroll_detail", "semantic_id",
            "target", "image", "image_new_page", "navigation_type"]
    a = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in sorted(glob.glob(str(OPERA / "action/test*.parquet")))])
    a = a.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)
    a["ts"] = pd.to_datetime(a.timestamp, utc=True)
    pos = {aid: i for i, aid in enumerate(a.action_id)}
    pre_aid = {}
    for uid, r in units.iterrows():  # I_pre's action id: the image name identifies it within the session
        s = a[(a.session_id == r.session_id) & (a.image == Path(r.img_pre).name)]
        pre_aid[uid] = s.action_id.iloc[0] if len(s) else None
    assert all(v is not None for v in pre_aid.values())

    # logged scrollTop just before each event (and just after, for scroll events); 0 after a 'new' page load, unknown
    # after back/forward/reload or an unlogged URL change, until the next scroll event
    before, after = {}, {}
    for sid, s in a.groupby("session_id", sort=False):
        cur, url = 0.0, None
        for _, r in s.iterrows():
            if r.action_type == "navigation" or (url is not None and r.url != url and r.action_type != "tab_activate"):
                cur = 0.0 if (r.action_type == "navigation" and r.navigation_type == "new") else np.nan
            url = r.url if r.action_type != "tab_activate" else url
            if r.action_type == "scroll" and isinstance(r.scroll_detail, str):
                d = json.loads(r.scroll_detail)
                before[r.action_id] = d["scroll_current_top"] - d["scroll_distance_y"]
                cur = d["scroll_current_top"]
                after[r.action_id] = cur
            else:
                before[r.action_id] = after[r.action_id] = cur
    win_w = {aid: json.loads(w)["width"] if isinstance(w, str) else np.nan for aid, w in zip(a.action_id, a.window_size)}

    # ---- 1. image metrics
    cache1 = CACHE / "img_metrics.jsonl"
    if cache1.exists():
        im = pd.DataFrame([json.loads(l) for l in open(cache1)]).set_index("unit_id")
    else:
        with Pool(N_PROC) as pool:
            out = pool.map(img_metrics, [(u, units.img_act[u], units.img_pre[u]) for u in ids], chunksize=4)
        with open(cache1, "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        im = pd.DataFrame(out).set_index("unit_id")
    im = im.loc[ids]
    U = units.join(im)
    U["abs_shift"] = U.shift_px480.abs()
    # logged offset change pre -> act (CSS px) and its 480-px equivalent (CSS width = window width)
    U["log_top_pre"] = [after[pre_aid[u]] for u in ids]          # screenshot of the earlier event: state after it
    U["log_top_act_before"] = [before[u] for u in ids]
    U["log_top_act_after"] = [after[u] for u in ids]
    U["win_w"] = [win_w[u] for u in ids]
    U["log_delta_before_480"] = (U.log_top_act_before - U.log_top_pre) * W / U.win_w
    U["log_delta_after_480"] = (U.log_top_act_after - U.log_top_pre) * W / U.win_w
    U["same_view"] = U.abs_shift <= SAME_VIEW_PX
    p25, p50 = U.diff_frac.quantile(.25), U.diff_frac.median()
    res["item1_similarity"] = {
        "diff_frac": {"all": qs(U.diff_frac), "click": qs(U.diff_frac[click]), "scroll": qs(U.diff_frac[~click])},
        "shift_px480": {"all": qs(U.shift_px480), "click": qs(U.shift_px480[click]), "scroll": qs(U.shift_px480[~click])},
        "abs_shift_px480": qs(U.abs_shift),
        "ncc_best": qs(U.ncc_best),
        "share_abs_shift_le10": {"all": float(U.same_view.mean()), "click": float(U.same_view[click].mean()),
                                 "scroll": float(U.same_view[~click].mean())},
        "share_shift_exactly_0": float((U.shift_px480 == 0).mean()),
        "share_ncc_best_lt_0.5": float((U.ncc_best < .5).mean()),
        "share_diff_frac_eq_0": float((U.diff_frac == 0).mean()),
        "share_different_image_size": float((U.size_act.map(tuple) != U.size_pre.map(tuple)).mean()),
        "gap_s": {"all": qs(U.gap_s), "click": qs(U.gap_s[click]), "scroll": qs(U.gap_s[~click])},
        "pre_event_type": U.groupby("type").pre_event_type.value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "logged_scroll_offset_change_css_px": {
            "n_reconstructable": int(U.log_delta_before_480.notna().sum()),
            "act_before_event_minus_pre": qs(U.log_top_act_before - U.log_top_pre),
            "share_change_le10css_before_event": float(((U.log_top_act_before - U.log_top_pre).abs() <= 10)[U.log_delta_before_480.notna()].mean())},
        "thresholds": {"diff_frac_p25": float(p25), "diff_frac_median": float(p50)},
        "corr_shift_vs_gap_spearman": float(U[["abs_shift", "gap_s"]].corr("spearman").iloc[0, 1]),
        "corr_diff_vs_gap_spearman": float(U[["diff_frac", "gap_s"]].corr("spearman").iloc[0, 1]),
    }

    # ---- 3. target text on both screenshots (clicks)
    need_html = set(units.index[click])
    html = {}
    for f in sorted(glob.glob(str(OPERA / "action/test*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["action_id", "simplified_html"]):
            for aid, h in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                if aid in need_html:
                    html[aid] = h
    tgt = a.set_index("action_id").target
    U["target_text"] = [target_text(html.get(u), units.name[u], tgt.get(u)) if click[u] else None for u in ids]
    U["target_norm"] = U.target_text.map(lambda t: norm(t)[:TXT_PREFIX] if isinstance(t, str) else "")
    has_txt = click & (U.target_norm.str.len() >= 3)
    jobs = [(u, U.target_norm[u], units.img_act[u], units.img_pre[u]) for u in ids if has_txt[u]]
    with Pool(N_PROC) as pool:
        oc = pd.DataFrame(pool.map(ocr_unit, jobs, chunksize=2)).set_index("unit_id")
    U = U.join(oc)
    U["vis_act"] = U.score_act >= FUZZ_THR
    U["vis_pre"] = U.score_pre >= FUZZ_THR
    U["vis_both"] = U.vis_act & U.vis_pre
    long_txt = U.target_norm.str.len() >= 10
    ht = has_txt
    res["item3_target_visibility"] = {
        "n_clicks": int(click.sum()), "n_with_target_text_ge3chars": int(ht.sum()),
        "n_with_target_text_ge10chars": int((ht & long_txt).sum()),
        "share_found_act": float(U.vis_act[ht].mean()), "share_found_pre": float(U.vis_pre[ht].mean()),
        "share_found_both": float(U.vis_both[ht].mean()),
        "share_found_act_only": float((U.vis_act & ~U.vis_pre)[ht].mean()),
        "share_found_pre_only": float((~U.vis_act & U.vis_pre)[ht].mean()),
        "share_found_neither": float((~U.vis_act & ~U.vis_pre)[ht].mean()),
        "n_found_both": int(U.vis_both[ht].sum()), "n_found_both_and_same_view": int((U.vis_both & U.same_view)[ht].sum()),
        "examples": U[ht][["target_text", "score_act", "score_pre"]].head(12).reset_index().to_dict(orient="records")}

    # ---- 4. capture timing
    img_num = lambda n: int(Path(n).stem) if isinstance(n, str) and n else None  # noqa: E731
    later_lower, nav_post = [], []
    newpage_jobs = []
    for u in ids:
        i = pos[u]
        sid = a.session_id[i]
        n_act = img_num(Path(units.img_act[u]).name)
        later = a[(a.session_id == sid) & (a.index > i)]
        nums = [img_num(x) for x in list(later.image) + list(later.image_new_page) if img_num(x) is not None]
        later_lower.append(any(n < n_act for n in nums))
        if click[u]:  # next event a page load within 10 s: its new-page screenshot is the post-click page
            nxt = later.head(3)
            nav = nxt[(nxt.action_type == "navigation") & nxt.image_new_page.map(lambda x: isinstance(x, str) and x != "")]
            if len(nav) and (nav.ts.iloc[0] - a.ts[i]).total_seconds() <= 10 and nav.url.iloc[0] != a.url[i]:
                newpage_jobs.append((u, nav.image_new_page.iloc[0]))
    todo = {n for _, n in newpage_jobs if not (CACHE / "newpage" / n).exists()}
    for f in sorted(glob.glob(str(OPERA / "images/test*.parquet"))):
        if not todo:
            break
        for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["image", "image_name"]):
            for img, name in zip(b.column("image").to_pylist(), b.column("image_name").to_pylist()):
                if name in todo:
                    (CACHE / "newpage" / name).write_bytes(img["bytes"])
                    todo.discard(name)
    rows = []
    for u, n in newpage_jobs:
        p = CACHE / "newpage" / n
        if p.exists():
            rows.append({"unit_id": u, "diff_act_vs_post": diff_frac(units.img_act[u], p),
                         "diff_pre_vs_post": diff_frac(units.img_pre[u], p), "diff_act_vs_pre": U.diff_frac[u]})
    NP = pd.DataFrame(rows)
    sc_mask = ~click & U.log_delta_before_480.notna()
    S = U[sc_mask]
    err_b = (S.shift_px480 - S.log_delta_before_480).abs()
    err_a = (S.shift_px480 - S.log_delta_after_480).abs()
    informative = (S.log_delta_after_480 - S.log_delta_before_480).abs() > 2 * SAME_VIEW_PX
    res["item4_capture_timing"] = {
        "capture_timestamp_available": False,
        "note": ("OPeRA logs one timestamp per action event; the screenshot is attached to the event (field 'image'), with no "
                 "separate capture time. The share of action-time screenshots with a capture timestamp after the action "
                 "therefore cannot be computed directly; proxies below."),
        "share_pre_timestamp_before_act": float((U.gap_s > 0).mean()), "min_gap_s": float(U.gap_s.min()),
        "share_act_image_number_greater_than_a_later_events_image": float(np.mean(later_lower)),
        "clicks_followed_by_page_load_within_10s": {
            "n": int(len(NP)),
            "share_act_nearly_identical_to_post_click_page_(diff<=0.02)": float((NP.diff_act_vs_post <= .02).mean()) if len(NP) else None,
            "share_act_closer_to_post_click_page_than_pre_is": float((NP.diff_act_vs_post < NP.diff_pre_vs_post).mean()) if len(NP) else None,
            "diff_act_vs_post": qs(NP.diff_act_vs_post) if len(NP) else None,
            "diff_act_vs_pre_same_units": qs(NP.diff_act_vs_pre) if len(NP) else None},
        "scroll_units_pre_vs_post_scroll_viewport": {
            "n_reconstructable": int(len(S)), "n_informative_(pre_and_post_offset_differ_>20px480)": int(informative.sum()),
            "share_matches_pre_scroll_offset_(<=10px480)": float((err_b <= SAME_VIEW_PX)[informative].mean()) if informative.any() else None,
            "share_matches_post_scroll_offset_(<=10px480)": float((err_a <= SAME_VIEW_PX)[informative].mean()) if informative.any() else None,
            "share_closer_to_post_than_pre": float((err_a < err_b)[informative].mean()) if informative.any() else None},
        "click_units_logged_shift_check": {
            "n": int((click & U.log_delta_before_480.notna()).sum()),
            "share_|est_shift - logged_shift|<=10px480": float(((U.shift_px480 - U.log_delta_before_480).abs() <= SAME_VIEW_PX)[click & U.log_delta_before_480.notna()].mean())},
    }

    # ---- 2. subset contrasts (seed-averaged)
    M = {}
    for key, (cond, screen) in RUNS.items():
        per = []
        for s in SEEDS:
            df = load(cond, s, screen)
            assert set(df.index) == set(ids), (key, s, len(df))
            per.append(df.loc[ids])
        M[key] = pd.DataFrame({c: sum(p[c].astype(float) for p in per) / len(per) for c in ["exact", "target_ok"]})
    u = units.user

    def block(mask, with_click=True):
        mask = mask.fillna(False).astype(bool)
        out = {"n": int(mask.sum()), "n_users": int(u[mask].nunique()), "n_click": int((mask & click).sum()),
               "acc_exact": {k: float(M[k].exact[mask].mean()) for k in M}}
        if mask.sum() == 0:
            return out
        out["DiD_exact_(Iact-Ipre)"] = summarize((M["Iact"].exact - M["Ipre"].exact)[mask], u[mask], equiv=False)
        out["Ipre_minus_T_exact"] = summarize((M["Ipre"].exact - M["T"].exact)[mask], u[mask], equiv=False)
        out["Iact_minus_T_exact"] = summarize((M["Iact"].exact - M["T"].exact)[mask], u[mask], equiv=False)
        cm = mask & click
        if with_click and cm.sum() > 0:
            out["click_target_acc"] = {k: float(M[k].target_ok[cm].mean()) for k in M}
            out["click_target_DiD_(Iact-Ipre)"] = summarize((M["Iact"].target_ok - M["Ipre"].target_ok)[cm], u[cm], equiv=False)
            out["click_target_Ipre_minus_T"] = summarize((M["Ipre"].target_ok - M["T"].target_ok)[cm], u[cm], equiv=False)
            out["click_target_Iact_minus_T"] = summarize((M["Iact"].target_ok - M["T"].target_ok)[cm], u[cm], equiv=False)
        return out

    allm = pd.Series(True, index=ids)
    ncc_ok = U.ncc_best >= .5
    res["item2_subsets"] = {
        "all_units_(reproduces_96)": block(allm),
        "i_same_viewport_abs_shift_le10": block(U.same_view),
        "i_b_same_viewport_and_ncc_ge0.5": block(U.same_view & ncc_ok),
        "i_c_logged_scroll_offset_unchanged_le10css": block((U.log_top_act_before - U.log_top_pre).abs() <= 10),
        "complement_not_same_viewport": block(~U.same_view),
        "ii_diff_frac_le_p25": block(U.diff_frac <= p25),
        "ii_diff_frac_le_median": block(U.diff_frac <= p50),
        "ii_c_diff_frac_le_0.05_(stricter,_added)": block(U.diff_frac <= .05),
        "iii_clicks_same_viewport": block(U.same_view & click),
        "item3_clicks_target_text_found_both": block(U.vis_both.fillna(False) & click),
        "item3_clicks_target_text_found_both_and_same_viewport": block(U.vis_both.fillna(False) & click & U.same_view),
        "item3_clicks_target_text_ge10chars_found_both": block(U.vis_both.fillna(False) & click & long_txt),
        "item3_clicks_target_found_act_not_pre": block((U.vis_act & ~U.vis_pre).fillna(False) & click),
        "item3_clicks_with_text_all": block(ht),
    }
    res["item2_subsets"]["thresholds"] = {"diff_frac_p25": float(p25), "diff_frac_median": float(p50)}
    U[["user", "type", "gap_s", "diff_frac", "shift_px480", "ncc_best", "ncc_at_0", "log_top_pre", "log_top_act_before",
       "target_text", "score_act", "score_pre"]].reset_index().to_json(CACHE / "per_unit.jsonl", orient="records", lines=True)
    json.dump(res, open(REL / "results/sta_recency_checks.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
