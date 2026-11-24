"""OCR each decision screenshot, locate candidate titles, and measure hover-color leakage.

Visibility is derived only from the pre-action screenshot (viewport at decision time),
never from click coordinates. For each candidate we record the matched title box and the
fraction of title-box pixels close to Amazon's link-hover orange (#C7511F), which is a
cursor-state artifact of capturing the screenshot at click time.
Output: data/processed/opera_screen_features.jsonl
"""
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED, ROOT

MATCH_THRESHOLD = 85
MIN_COVER_CHARS = 22  # normalized (alphanumeric-only) characters
CACHE = PROCESSED / os.environ.get("OCR_CACHE", "ocr_cache")
CACHE.mkdir(parents=True, exist_ok=True)
_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    return _ocr


def hover_fraction(arr, box):
    """Fraction of non-background (text) pixels in the box with a hover-orange hue."""
    x0, y0, x1, y1 = [int(v) for v in box]
    patch = arr[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(int)
    text = patch[patch.sum(1) < 600]
    if len(text) < 20:
        return 0.0
    r, g, b = text[:, 0], text[:, 1], text[:, 2]
    orange = ((r - b) > 60) & ((r - g) > 40) & (r > 120)
    return float(orange.mean())


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def merge_blocks(lines):
    """Merge vertically stacked OCR lines that share a left edge (wrapped titles)."""
    lines = sorted(lines, key=lambda l: (l["box"][0], l["box"][1]))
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
    # keep single lines too so one-line titles still match on their own
    return blocks + [{"text": l["text"], "box": list(l["box"]), "n": 1} for l in lines if l["text"] not in {b["text"] for b in blocks}]


def process(sample):
    img = Image.open(ROOT / sample["screenshot_path"]).convert("RGB")
    arr = np.asarray(img)
    cache = CACHE / (sample["sample_id"] + ".json")
    if cache.exists():
        lines = json.loads(cache.read_text())
    else:
        res, _ = get_ocr()(arr)
        lines = []
        for quad, text, conf in res or []:
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            lines.append({"text": text, "box": [min(xs), min(ys), max(xs), max(ys)], "conf": float(conf)})
        cache.write_text(json.dumps(lines))
    blocks = merge_blocks(lines)
    # Global greedy assignment: highest (candidate, block) similarity first, one-to-one.
    pairs = []
    bnorm = [norm(b["text"]) for b in blocks]
    q = norm(sample.get("search_query", ""))
    if q:  # the search box echoes the query, which is often a substring of many titles
        bnorm = ["" if fuzz.ratio(bt, q) >= 90 or (len(bt) <= len(q) + 3 and q in bt) else bt for bt in bnorm]
    for i, c in enumerate(sample["candidate_items"]):
        title = norm(c["title"])
        for j, bt in enumerate(bnorm):
            # Compare without spaces/punctuation (OCR often drops spaces). The matched text must
            # cover a substantial part of the title, which rejects search-box queries and
            # filter/brand sidebar labels that happen to be substrings of titles.
            if len(bt) < min(MIN_COVER_CHARS, 0.5 * len(title)):
                continue
            sc = fuzz.partial_ratio(bt, title)
            if sc >= MATCH_THRESHOLD:
                # prefer blocks that cover more of the title (ties between near-duplicate products)
                pairs.append((sc + 10 * min(1.0, len(bt) / max(1, len(title))), sc, i, j))
    pairs.sort(reverse=True)
    assign, used_b = {}, set()
    for _, sc, i, j in pairs:
        if i in assign or j in used_b:
            continue
        assign[i] = (j, sc)
        used_b.add(j)
    cand_feats = []
    for i, c in enumerate(sample["candidate_items"]):
        if i in assign:
            j, sc = assign[i]
            box = blocks[j]["box"]
            cand_feats.append({"slug": c["slug"], "visible": True, "title_box": box, "match_score": sc,
                               "hover_frac": hover_fraction(arr, box)})
        else:
            cand_feats.append({"slug": c["slug"], "visible": False, "title_box": None, "match_score": 0, "hover_frac": 0.0})
    return {
        "sample_id": sample["sample_id"],
        "image_size": list(img.size),
        "n_ocr_lines": len(lines),
        "ocr_text": " | ".join(ln["text"] for ln in sorted(lines, key=lambda l: (round(l["box"][1] / 20), l["box"][0]))),
        "candidates": cand_feats,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="opera_choice_samples.jsonl")
    ap.add_argument("--out", default="opera_screen_features.jsonl")
    args = ap.parse_args()
    samples = [json.loads(l) for l in open(PROCESSED / args.samples)]
    n_proc = int(os.environ.get("OCR_PROCS", "4"))  # shared host: keep CPU use modest
    with Pool(n_proc) as pool:
        out = pool.map(process, samples, chunksize=2)
    with open(PROCESSED / args.out, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print("done", len(out))
