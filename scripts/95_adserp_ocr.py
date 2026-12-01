"""AdSERP step 1: RapidOCR text lines on the clean Selenium full-page screenshots (document coordinates).

The screenshots are tiled (1024-px tiles, 128-px overlap) because they are up to ~5000 px tall; duplicate lines from
overlaps are removed. Output: <PROC>/ocr/<trial>.json  (list of {text, box=[x0,y0,x1,y1], conf}).
Run: PYTHONPATH=src python scripts/95_adserp_ocr.py [--procs 16] [--trials t1,t2]
"""
import argparse
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ADS = Path("data/raw/adserp")
PROC = Path("data/processed/adserp")
_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    return _ocr


def ocr_image(arr, tile=1024, overlap=128):
    H = arr.shape[0]
    lines = []
    y = 0
    while True:
        y1 = min(H, y + tile)
        res, _ = get_ocr()(arr[y:y1])
        for quad, text, conf in res or []:
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) + y for p in quad]
            b = [min(xs), min(ys), max(xs), max(ys)]
            # keep a line from this tile only if it is not cut by the tile border (unless last/first tile)
            if (b[1] < y + 2 and y > 0) or (b[3] > y1 - 2 and y1 < H):
                continue
            dup = any(abs(l["box"][0] - b[0]) < 4 and abs(l["box"][1] - b[1]) < 4 and l["text"] == text for l in lines)
            if not dup:
                lines.append({"text": text, "box": b, "conf": float(conf)})
        if y1 >= H:
            break
        y = y1 - overlap
    return lines


def screenshot(trial):
    p = PROC / "screenshots" / f"{trial}.png"
    return np.asarray(Image.open(p).convert("RGB"))


def work(trial):
    out = PROC / "ocr" / f"{trial}.json"
    if out.exists():
        return trial, "cached"
    try:
        arr = screenshot(trial)
    except FileNotFoundError:
        return trial, "no screenshot"
    lines = ocr_image(arr)
    out.write_text(json.dumps({"size": [arr.shape[1], arr.shape[0]], "lines": lines}))
    return trial, len(lines)


def extract_screenshots():
    d = PROC / "screenshots"
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ADS / "full-page-screenshots.zip") as z:
        for n in z.namelist():
            if n.endswith(".png") and not n.startswith("__MACOSX"):
                t = d / Path(n).name
                if not t.exists():
                    t.write_bytes(z.read(n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--trials", default="")
    a = ap.parse_args()
    (PROC / "ocr").mkdir(parents=True, exist_ok=True)
    if not a.trials:
        extract_screenshots()
    trials = a.trials.split(",") if a.trials else sorted(p.stem for p in (PROC / "screenshots").glob("*.png"))
    with Pool(a.procs) as p:
        for i, (t, r) in enumerate(p.imap_unordered(work, trials, chunksize=4)):
            if i % 200 == 0:
                print(i, t, r, flush=True)
