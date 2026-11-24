"""Negative-control leak probe on Multimodal-Mind2Web (screenshots re-rendered offline from Playwright "before"
snapshots, so no live hover/cursor state is expected).

Per action with original_op CLICK and exactly one positive candidate: target = positive candidate, candidates =
negative candidates (bounding_box_rect "x,y,w,h", page pixels of the full-page screenshot) with the same filters as the
WebLINX probe (area >= 200 px^2 and <= 20% of a 1280x720 viewport, not intersecting the target, deduplicated). Full-page
screenshots are cropped to a 1280x1440 window around the target to keep the screen comparable. Group = annotation_id.
"""
import ast
import glob
import io
import json
import sys

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, "src")
from sightrec.leakprobe import build_frame, run_probe
from sightrec.paths import INTERIM, RESULTS

Image.MAX_IMAGE_PIXELS = None
VW, VH = 1280, 720
OUT = INTERIM / "mind2web_leak_crops"
OUT.mkdir(parents=True, exist_ok=True)


def box(c):
    a = json.loads(json.loads(c)["attributes"])
    x, y, w, h = [float(v) for v in a["bounding_box_rect"].split(",")]
    return [x, y, x + w, y + h]


def as_list(v):
    return ast.literal_eval(v) if isinstance(v, str) else list(v)


def inter(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


screens, stats = [], {"click_actions": 0, "used": 0}
for f in sorted(glob.glob("data/raw/mind2web_mm/data/*.parquet")):
    t = pq.read_table(f, columns=["action_uid", "annotation_id", "operation", "pos_candidates", "neg_candidates", "screenshot"])
    for r in t.to_pylist():
        if json.loads(r["operation"])["original_op"] != "CLICK":
            continue
        stats["click_actions"] += 1
        pos = as_list(r["pos_candidates"])  # list (or its python repr) of JSON strings
        if len(pos) != 1:
            continue
        try:
            tb = box(pos[0])
        except (KeyError, ValueError):
            continue
        ta = (tb[2] - tb[0]) * (tb[3] - tb[1])
        if not (200 <= ta <= 0.2 * VW * VH):
            continue
        y0 = max(0.0, (tb[1] + tb[3]) / 2 - VH)  # 1280 x 1440 window centred on the target
        win = [0, y0, VW, y0 + 2 * VH]
        cands, seen = [], {tuple(round(v) for v in tb)}
        for c in as_list(r["neg_candidates"]):
            try:
                b = box(c)
            except (KeyError, ValueError):
                continue
            a = (b[2] - b[0]) * (b[3] - b[1])
            if not (200 <= a <= 0.2 * VW * VH) or inter(b, tb) or not (b[0] >= 0 and b[2] <= VW and b[1] >= win[1] and b[3] <= win[3]):
                continue
            k = tuple(round(v) for v in b)
            if k not in seen:
                seen.add(k)
                cands.append(b)
        if len(cands) < 2:
            continue
        img = Image.open(io.BytesIO(r["screenshot"]["bytes"])).convert("RGB")
        if img.size[1] < tb[3]:
            continue
        crop = img.crop((0, int(y0), VW, int(y0 + 2 * VH)))
        p = OUT / f"{r['action_uid']}.png"
        crop.save(p)
        shift = lambda b: [b[0], b[1] - int(y0), b[2], b[3] - int(y0)]
        screens.append({"screen_id": r["action_uid"], "group": r["annotation_id"], "img": p, "boxes": [shift(tb)] + [shift(b) for b in cands], "target": 0})
        stats["used"] += 1
out, _ = run_probe(build_frame(screens))
print(stats)
for k, v in out.items():
    print(f"  {k:10s} Hit@1 {v['Hit@1']:.3f} [{v['Hit@1_CI95'][0]:.3f}, {v['Hit@1_CI95'][1]:.3f}] random {v['random_Hit@1']:.3f}  MRR {v['MRR']:.3f} (random {v['random_MRR']:.3f}) n={v['n_screens']}")
json.dump({"stats": stats, "probe": out}, open(RESULTS / "leak_probe_mind2web.json", "w"), indent=1)
