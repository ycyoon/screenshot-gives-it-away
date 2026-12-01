"""Post-review additional analysis (exploratory): is a mouse cursor rendered near the click point on WebLINX action-time screenshots?

Sample: 100 of the 2,628 next-click pairs (seed 20261201). For each pair, a 160x160 crop centred on the click point (clientX/Y of the
click event scaled by screenshot width / viewport width) is cut from the action-time screenshot A and, at the same coordinates, from
the control screenshot C1.
Automatic check: masked normalized cross-correlation (OpenCV TM_CCOEFF_NORMED with the cursor mask) of each crop with the standard Windows arrow and a
link-select hand cursor (black outline, white fill; drawn below from the classic 32x32 bitmaps) at scales 1.0, 1.25, 1.5, 2.0
(WebLINX demos run at zoom up to 1.25 on 1366-1920 px wide screens). The detector is checked on the same control crops with a
synthetic cursor (off-grid scale 1.1/1.4/1.75, Gaussian blur 0.6 px) pasted at a random offset (recall) and without it (false positives); the threshold is the one giving >= 95% recall on
the synthetic set. This validates the detector only for cursors that look like the templates.
Visual check: all 200 crops are written in shuffled order with random names to contact sheets (key kept separately) and labelled
for "cursor visible" before unblinding (labels: --labels json {crop_name: 0/1}).
Usage:  python 75_cursor_presence.py --make   (crops, sheets, automatic check)   then   python 75_cursor_presence.py --labels L.json
"""
import argparse
import importlib.util
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
OUT = Path(os.environ.get("SIGHTREC_CURSOR_DIR", "/tmp/sightrec_cursor_check"))
HALF = 80
ARROW = ["X...........", "XX..........", "XWX.........", "XWWX........", "XWWWX.......", "XWWWWX......", "XWWWWWX.....", "XWWWWWWX....",
         "XWWWWWWWX...", "XWWWWWWWWX..", "XWWWWWWWWWX.", "XWWWWWWXXXXX", "XWWWXWWX....", "XWWXXWWX....", "XWX..XWWX...", "XX...XWWX...",
         "X.....XWWX..", "......XWWX..", ".......XX..."]
HAND = [".....XX..........", "....XWWX.........", "....XWWX.........", "....XWWX.........", "....XWWX.........", "....XWWXXX.......",
        "....XWWXWWXXX....", "....XWWXWWXWWXX..", ".XX.XWWXWWXWWXWX.", "XWWXXWWWWWWWWXWWX", "XWWWXWWWWWWWWWWWX", ".XWWWWWWWWWWWWWWX",
        "..XWWWWWWWWWWWWWX", "..XWWWWWWWWWWWWX.", "...XWWWWWWWWWWWX.", "...XWWWWWWWWWWX..", "....XWWWWWWWWWX..", "....XWWWWWWWWX...",
        ".....XWWWWWWWX...", ".....XXXXXXXXX..."]


def bitmap(rows, scale):
    h, w = len(rows), len(rows[0])
    rgba = np.zeros((h, w, 4), np.uint8)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch == "X":
                rgba[y, x] = (0, 0, 0, 255)
            elif ch == "W":
                rgba[y, x] = (255, 255, 255, 255)
    im = Image.fromarray(rgba, "RGBA")
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.NEAREST)


TEMPL = {(n, s): bitmap(r, s) for n, r in [("arrow", ARROW), ("hand", HAND)] for s in [1.0, 1.25, 1.5, 2.0]}


def score(crop):
    """Max masked NCC over templates on the grayscale crop."""
    g = np.asarray(crop.convert("L"), np.float32)
    best = -1.0
    for t in TEMPL.values():
        a = np.asarray(t, np.float32)
        tg, mask = a[..., 0], (a[..., 3] > 0).astype(np.float32)
        if tg.shape[0] >= g.shape[0] or tg.shape[1] >= g.shape[1]:
            continue
        r = cv2.matchTemplate(g, tg, cv2.TM_CCOEFF_NORMED, mask=mask)  # masked: only the cursor's own pixels count
        r[~np.isfinite(r)] = 0.0
        best = max(best, float(r.max()))
    return best


def crop(path, x, y):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    x0, y0 = int(min(max(0, x - HALF), W - 2 * HALF)), int(min(max(0, y - HALF), H - 2 * HALF))
    return im.crop((x0, y0, x0 + 2 * HALF, y0 + 2 * HALF))


def make():
    m = rc.pair_meta()
    ids = sorted(m.index)
    random.Random(20261201).shuffle(ids)
    ids = ids[:100]
    OUT.mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    rnd = random.Random(7)
    for sid in ids:
        r = m.loc[sid]
        sc = Image.open(r.img_A).size[0] / r.vw
        x, y = r.clientX * sc, r.clientY * sc
        for kind, p in [("action", r.img_A), ("control", r.img_C1)]:
            c = crop(p, x, y)
            name = "c%06d" % rnd.randrange(10 ** 6)
            while name in key:
                name = "c%06d" % rnd.randrange(10 ** 6)
            key[name] = {"screen_id": sid, "kind": kind}
            c.save(OUT / f"{name}.png")
            items.append((name, c))
    rnd.shuffle(items)
    for s in range(0, len(items), 20):
        sheet = Image.new("RGB", (5 * 170, 4 * 185), "white")
        d = ImageDraw.Draw(sheet)
        for i, (name, c) in enumerate(items[s:s + 20]):
            X, Y = (i % 5) * 170, (i // 5) * 185
            sheet.paste(c, (X + 5, Y + 20))
            d.text((X + 5, Y + 4), name, fill="black")
        sheet.save(OUT / f"sheet_{s // 20:02d}.png")
    json.dump(key, open(OUT / "key_DO_NOT_OPEN.json", "w"))
    # automatic check
    sc_a = {key[n]["screen_id"]: score(c) for n, c in items if key[n]["kind"] == "action"}
    sc_c = {key[n]["screen_id"]: score(c) for n, c in items if key[n]["kind"] == "control"}
    # synthetic validation on control crops
    syn, neg = [], list(sc_c.values())
    rs = random.Random(3)
    for n, c in items:
        if key[n]["kind"] != "control":
            continue
        # off-grid scale and slight blur so the pasted cursor does not match a template exactly
        t = bitmap(rs.choice([ARROW, HAND]), rs.choice([1.1, 1.4, 1.75]))
        cc = c.copy()
        cc.paste(t, (rs.randrange(20, 120), rs.randrange(20, 120)), t)
        cc = cc.filter(ImageFilter.GaussianBlur(0.6))
        syn.append(score(cc))
    thr = float(np.quantile(syn, 0.05))
    res = {"label": rc.LABEL, "n_pairs": len(ids), "crop_px": 2 * HALF, "threshold_95pct_recall_synthetic": thr,
           "synthetic_recall_at_thr": float(np.mean(np.array(syn) >= thr)),
           "control_crops_above_thr": int(np.sum(np.array(neg) >= thr)), "action_crops_above_thr": int(np.sum(np.array(list(sc_a.values())) >= thr)),
           "score_quantiles": {"action": np.quantile(list(sc_a.values()), [.5, .9, 1]).tolist(), "control": np.quantile(neg, [.5, .9, 1]).tolist(),
                               "synthetic": np.quantile(syn, [0, .05, .5]).tolist()},
           "action_above_thr_ids": sorted(k for k, v in sc_a.items() if v >= thr), "control_above_thr_ids": sorted(k for k, v in sc_c.items() if v >= thr),
           "screenshot_sizes": {f"{w}x{h}": 0 for w, h in []}}
    sizes = {}
    for sid in ids:
        w, h = Image.open(m.loc[sid].img_A).size
        sizes[f"{w}x{h}"] = sizes.get(f"{w}x{h}", 0) + 1
    res["screenshot_sizes"] = sizes
    json.dump(res, open(rc.RESULTS / "75_cursor_presence_auto.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def unblind(labels):
    key = json.load(open(OUT / "key_DO_NOT_OPEN.json"))
    lab = json.load(open(labels))
    a = [lab[n] for n, v in key.items() if v["kind"] == "action"]
    c = [lab[n] for n, v in key.items() if v["kind"] == "control"]
    pa = {v["screen_id"]: lab[n] for n, v in key.items() if v["kind"] == "action"}
    pc = {v["screen_id"]: lab[n] for n, v in key.items() if v["kind"] == "control"}
    b = sum(pa[s] and not pc[s] for s in pa)
    cc = sum(pc[s] and not pa[s] for s in pa)
    from scipy.stats import binomtest
    res = {"label": rc.LABEL, "rater": "Claude Opus 5.5 (visual inspection of shuffled contact sheets, labels saved before unblinding)",
           "action_cursor_visible": f"{sum(a)}/{len(a)}", "control_cursor_visible": f"{sum(c)}/{len(c)}", "mcnemar_b_action_only": int(b),
           "mcnemar_c_control_only": int(cc), "mcnemar_exact_p": float(binomtest(b, b + cc).pvalue) if b + cc else 1.0,
           "action_ids_with_cursor": sorted(s for s in pa if pa[s]), "control_ids_with_cursor": sorted(s for s in pc if pc[s])}
    json.dump(res, open(rc.RESULTS / "75_cursor_presence_visual.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--labels")
    a = ap.parse_args()
    if a.make:
        make()
    if a.labels:
        unblind(a.labels)
