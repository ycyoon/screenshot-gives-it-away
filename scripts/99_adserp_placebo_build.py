"""AdSERP placebo and union masking (the registered plan, "추가 등록: 리뷰 대응 3차 (2026-12-04)", part F), step 1: inputs.

For every analysed trial of the AdSERP case study (data/processed/adserp/case/items.jsonl, 1,772 trials):
  * C2 = second earlier frame: same trial, last frame j2 <= j1 - 20 (>= 2.0 s before C1, the case study's earlier frame /
    the audit's control frame j1), j2 >= 10, with exactly the audit's control-frame rule (95_adserp_frames.py):
    no logged scroll within +-300 ms, registration ok, target box (refined on the frame) visible, and every logged cursor
    position in force during [t - 150, t + 150] ms >= 100 frame px from the target box. No C2 -> trial excluded from the
    placebo analysis.
  * images (frame px, 1280x1024), all masks taken in FRAME coordinates and painted identically into every frame of the set:
      raw   : A (action frame a, as released), C1 (as released), C2 (as released)
      u3    : maskable trials with C2: union over {A, C1, C2} of
                gaze-overlay mask (audit colour mask: overlay_full(overlay_raw(frame, colour)), i.e. colour tolerance 40,
                9x9 closing, 3 px dilation; as in 98_adserp_case_build / 95_adserp_masking_checks),
                drawn-cursor footprint of every logged cursor position within +-150 ms of the frame time, enlarged by 12 px
                on every side (the audit's b_strict footprint: x-15..x+29, y-15..y+37),
                status-bar rows y >= 1000 (the audit's strict row criterion, C.VIS_Y1; status bubble + horizontal scrollbar)
      u2    : maskable trials (with or without C2): same union over {A, C1} only     (A - C1 masked on all maskable trials)
      cb3   : trials with C2 (maskable or not): union of cursor footprints + rows >= 1000 over {A, C1, C2}, NO overlay mask
              (exploratory: the overlay cannot be colour-masked on non-maskable trials)
      cb2   : all 1,772 trials: same as cb3 over {A, C1}
    Fill: pure white (255, 255, 255), the Google SERP page background (same fill as the case study's overlay masking).
Output: data/processed/adserp/placebo/items.jsonl (case items + "images" extended + "c2" metadata), frames/ and imgs/,
        and data/processed/adserp/placebo/build_status.json.
Run (project root): PYTHONPATH=release/src python release/scripts/99_adserp_placebo_build.py [--procs 24]
"""
import argparse
import importlib.util
import json
import traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

N_GAP, MIN_J, X_FAR, WIN = 20, 10, 100.0, 150      # as 95_adserp_frames.py
REG_MIN, REG_DEV = 0.5, 40                          # as 95_adserp_frames.py
CUR_PAD = 12                                        # audit b_strict cursor margin
ROW_STRICT = C.VIS_Y1                               # 1000
OUT = C.PROC / "placebo"
FILL = 255


def frame_time(t0, delta, i):
    return t0 + delta + 100.0 * i


def register(frame, sg, sc, t):
    prior = C.SCALE * C.scroll_at(sc, t)
    dy, s = C.register_dy(frame, sg, prior)
    ok = dy is not None and s >= REG_MIN and abs(dy - prior) <= REG_DEV
    return dy, s, prior, ok


def cursor_fp(xs, ys, extra=CUR_PAD):
    m = np.zeros((C.FRAME_H, C.FRAME_W), bool)
    for x, y in zip(xs, ys):
        if np.isnan(x) or np.isnan(y):
            continue
        x, y = int(round(x)), int(round(y))
        m[max(0, y - 3 - extra):max(0, y + 25 + extra), max(0, x - 3 - extra):max(0, x + 17 + extra)] = True
    return m


def paint(img, m):
    out = img.copy()
    out[m] = FILL
    return out


def process(item):
    trial = item["trial"]
    st = {"trial": trial, "participant": item["participant"], "maskable": item["maskable"]}
    try:
        rec = json.loads((C.PROC / "records" / f"{trial}.json").read_text())
        log = C.load_log(trial)
        mt, sc = C.mouse_track(log)
        t0, delta, j1, k = rec["t0"], rec["delta"], rec["j"], rec["target"]
        shot = np.asarray(Image.open(C.PROC / "screenshots" / f"{trial}.png").convert("RGB"))
        sg = cv2.cvtColor(shot, cv2.COLOR_RGB2GRAY).astype(np.float32)
        frames = C.read_frames(trial)
        box_doc = rec["cands"][k]["box_doc"]
        c2 = None
        for j in range(j1 - N_GAP, MIN_J - 1, -1):
            tj = frame_time(t0, delta, j)
            if C.scroll_moving(sc, tj, 300):
                continue
            dy_j, s_j, prior_j, okj = register(frames[j], sg, sc, tj)
            if not okj:
                continue
            gj = cv2.cvtColor(frames[j], cv2.COLOR_RGB2GRAY)
            bj, _ = C.refine_box(gj, sg, box_doc, dy_j)
            if not C.visible(bj):
                continue
            xs, ys = C.cursor_path(mt, tj - WIN, tj + WIN)
            if len(xs) == 0 or np.isnan(xs).all():
                continue
            dmin = min(C.box_point_dist(bj, x, y) for x, y in zip(xs, ys))
            if dmin < X_FAR:
                continue
            c2 = {"j2": j, "dy": int(dy_j), "reg": s_j, "t": tj, "xs": [float(v) for v in xs], "ys": [float(v) for v in ys],
                  "cursor_min_dist": dmin, "gap_c1_c2_s": (j1 - j) / 10.0, "gap_a_c2_s": (rec["a"] - j) / 10.0,
                  "target_box": [int(v) for v in bj]}
            break
        st["has_c2"] = c2 is not None
        fdir, idir = OUT / "frames", OUT / "imgs"
        imgs = {"act": np.asarray(Image.open(C.PROC / "frames" / f"{trial}_act.png").convert("RGB")),
                "c1": np.asarray(Image.open(C.PROC / "frames" / f"{trial}_ctl.png").convert("RGB"))}
        paths = {"act_raw": item["images"]["act_raw"], "c1_raw": item["images"]["ctl_raw"]}
        cur = {"act": rec["cursor"]["act"], "c1": rec["cursor"]["ctl"]}
        if c2 is not None:
            imgs["c2"] = frames[c2["j2"]]
            p = fdir / f"{trial}_c2.png"
            Image.fromarray(imgs["c2"]).save(p)
            paths["c2_raw"] = str(p)
            cur["c2"] = {"xs": c2["xs"], "ys": c2["ys"]}
        del frames
        row = np.zeros((C.FRAME_H, C.FRAME_W), bool)
        row[ROW_STRICT:, :] = True
        cm = {t: cursor_fp(cur[t]["xs"], cur[t]["ys"]) for t in imgs}
        ov = {}
        if item["maskable"]:
            col = rec["overlay_colour"]
            ov = {t: C.overlay_full(C.overlay_raw(imgs[t], col)) for t in imgs}
        variants = {"cb2": (("act", "c1"), False)}
        if c2 is not None:
            variants["cb3"] = (("act", "c1", "c2"), False)
        if item["maskable"]:
            variants["u2"] = (("act", "c1"), True)
            if c2 is not None:
                variants["u3"] = (("act", "c1", "c2"), True)
        tb = {"act": rec["boxes"]["act"][k]["box"], "c1": rec["boxes"]["ctl"][k]["box"]}
        if c2 is not None:
            tb["c2"] = c2["target_box"]
        st["mask_frac"], st["target_masked_frac"] = {}, {}
        for v, (tags, use_ov) in variants.items():
            U = row.copy()
            for t in tags:
                U |= cm[t]
                if use_ov:
                    U |= ov[t]
            st["mask_frac"][v] = float(U.mean())
            st["target_masked_frac"][v] = {}
            for t in tags:
                x0, y0, x1, y1 = [int(v_) for v_ in tb[t]]
                sub = U[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
                st["target_masked_frac"][v][t] = float(sub.mean()) if sub.size else float("nan")
                p = idir / f"{trial}_{t}_{v}.png"
                Image.fromarray(paint(imgs[t], U)).save(p)
                paths[f"{t}_{v}"] = str(p)
        it = dict(item)
        it["images"] = paths
        it["c1_j"], it["a"] = j1, rec["a"]
        it["c2"] = None if c2 is None else {kk: vv for kk, vv in c2.items() if kk not in ("xs", "ys")}
        st["status"] = "ok"
        st["item"] = it
        return st
    except Exception as e:  # noqa: BLE001
        st["status"] = "error"
        st["error"] = repr(e) + " " + traceback.format_exc()[-500:]
        return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--items", default="data/processed/adserp/case/items.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    if a.limit:
        items = items[: a.limit]
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    (OUT / "imgs").mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    res = []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(process, items, chunksize=2)):
            res.append(r)
            if i % 100 == 0:
                print(i, r["trial"], r["status"], r.get("has_c2"), flush=True)
    out_items = [r.pop("item") for r in res if r["status"] == "ok"]
    with open(OUT / "items.jsonl", "w") as f:
        for it in out_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    ok = [r for r in res if r["status"] == "ok"]
    c2 = [it for it in out_items if it["c2"] is not None]
    summ = {"n_items": len(items), "status": dict(Counter(r["status"] for r in res)),
            "n_with_c2": len(c2), "n_participants_with_c2": len({it["participant"] for it in c2}),
            "n_maskable": sum(it["maskable"] for it in out_items),
            "n_maskable_with_c2": sum(it["maskable"] for it in c2),
            "gap_c1_c2_s": {"median": float(np.median([it["c2"]["gap_c1_c2_s"] for it in c2])) if c2 else None,
                            "mean": float(np.mean([it["c2"]["gap_c1_c2_s"] for it in c2])) if c2 else None},
            "gap_a_c1_s_median_c2_trials": float(np.median([it["gap_s"] for it in c2])) if c2 else None,
            "mask_frac_mean": {v: float(np.mean([r["mask_frac"][v] for r in ok if v in r["mask_frac"]]))
                               for v in ("u3", "u2", "cb3", "cb2")},
            "target_box_masked_frac_mean": {v: {t: float(np.nanmean([r["target_masked_frac"][v][t] for r in ok
                                                                     if v in r["target_masked_frac"] and t in r["target_masked_frac"][v]]))
                                                for t in ("act", "c1", "c2") if any(v in r["target_masked_frac"] and t in r["target_masked_frac"][v] for r in ok)}
                                            for v in ("u3", "u2", "cb3", "cb2")},
            "per_trial": res}
    (OUT / "build_status.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_trial"}, indent=1))
