#!/usr/bin/env python
"""CUA-Suite, registered addition G : blinded crops of the four remaining rules for rater 1.

The same 100 clicks as the R1/R3 blinded set (uids read from key_hidden/_KEY_HIDDEN.csv) x {R1b, R2, R4, R5}
-> 400 crops with new random 8-hex names (seed 20261204) in data/interim/cuasuite_crops/blind2/, contact sheets of
six at 2x (same style as blind/sheets; no two crops of one click on a sheet), README, labels template, and the key
ONLY in data/interim/cuasuite_crops/key_hidden2/key.csv.
Usage (from the project root): python release/scripts/90_cuasuite_blind2.py
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np

INT = Path("data/interim/cuasuite_crops")
SEED = 20261204
RULES = ["R1b", "R2", "R4", "R5"]


def safe(uid):  # as in 90_cuasuite_frames.py
    return uid.replace("|", "__").replace(" ", "_").replace(":", "-")


def main():
    bdir, kdir = INT / "blind2", INT / "key_hidden2"
    if bdir.exists() or kdir.exists():
        raise SystemExit("blind2/ or key_hidden2/ already exists; refusing to overwrite")
    with open(INT / "key_hidden" / "_KEY_HIDDEN.csv") as f:
        old = list(csv.DictReader(f))
    uids = list(dict.fromkeys(r["uid"] for r in old))
    assert len(uids) == 100
    used = {r["crop_id"] for r in old}  # never reuse a name from the first blinded set
    (bdir / "sheets").mkdir(parents=True)
    kdir.mkdir(parents=True)
    rng = random.Random(SEED)
    key = []
    for uid in uids:
        for rule in RULES:
            while True:
                cid = "%08x" % rng.getrandbits(32)
                if cid not in used:
                    used.add(cid)
                    break
            im = cv2.imread(str(INT / "rules" / f"{safe(uid)}_{rule}.png"))
            assert im is not None and im.shape[:2] == (240, 240), (uid, rule)
            cv2.imwrite(str(bdir / f"{cid}.png"), im)
            key.append(dict(crop_id=cid, uid=uid, rule=rule))
    # sheets of six, never two crops of one click on the same sheet (rejection sampling over shuffles)
    for _ in range(1_000_000):
        order = key[:]
        rng.shuffle(order)
        sheets = [order[i:i + 6] for i in range(0, len(order), 6)]
        if all(len({k["uid"] for k in sh}) == len(sh) for sh in sheets):
            break
    else:
        raise SystemExit("could not build sheets")
    SC, PAD, LAB, T = 2, 14, 22, 480
    for si, sh in enumerate(sheets):
        canvas = np.full((2 * (T + 2 * PAD + LAB), 3 * (T + 2 * PAD), 3), 255, np.uint8)
        for n, k in enumerate(sh):
            r_, c_ = divmod(n, 3)
            ox, oy = c_ * (T + 2 * PAD) + PAD, r_ * (T + 2 * PAD + LAB) + LAB + PAD
            im = cv2.resize(cv2.imread(str(bdir / f"{k['crop_id']}.png")), (T, T), interpolation=cv2.INTER_LANCZOS4)
            canvas[oy:oy + T, ox:ox + T] = im
            cv2.putText(canvas, k["crop_id"], (ox, oy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            cx, cy, rr = ox + T // 2, oy + T // 2, 25 * SC
            for d in (-rr, 0, rr):  # ticks outside the crop: centre (red), 25 px radius (blue)
                col = (0, 0, 255) if d == 0 else (255, 0, 0)
                cv2.line(canvas, (cx + d, oy - PAD), (cx + d, oy - 2), col, 2)
                cv2.line(canvas, (cx + d, oy + T + 2), (cx + d, oy + T + PAD), col, 2)
                cv2.line(canvas, (ox - PAD, cy + d), (ox - 2, cy + d), col, 2)
                cv2.line(canvas, (ox + T + 2, cy + d), (ox + T + PAD, cy + d), col, 2)
        cv2.imwrite(str(bdir / "sheets" / f"sheet_{si:02d}.png"), canvas)
    with open(kdir / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop_id", "uid", "rule"])
        w.writeheader()
        w.writerows(key)
    with open(bdir / "labels_blind_TEMPLATE.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "cursor_within_25px_of_centre(yes/no/unsure)", "cursor_visible_anywhere(yes/no)"])
        for k in sorted(key, key=lambda k: k["crop_id"]):
            w.writerow([k["crop_id"], "", ""])
    (bdir / "README.txt").write_text(
        "Blinded CUA-Suite crops (240x240, centred on a click point; sheets show them at 2x with red centre ticks and\n"
        "blue 25-px ticks outside the crop). For each crop: is a mouse pointer (arrow / hand / I-beam) visible with its\n"
        "tip within ~25 px of the centre? Fill labels_blind_TEMPLATE.csv. Do not open ../key_hidden/ or ../key_hidden2/.\n")
    print(len(key), "crops,", len(sheets), "sheets")


if __name__ == "__main__":
    main()
