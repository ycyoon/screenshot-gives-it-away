"""AdSERP step 2: log/video calibration, action-time and control frame selection, candidate boxes, overlay colour.

Implements the registered plan (paper, Section 5.8) Sections 2, 3, 5 (pre-registered 2026-12-01). Per eligible trial it writes
  <PROC>/frames/<trial>_{act,act1,ctl,clean}.png   (action frame a, a+1, control frame, clean screenshot crop at a)
  <PROC>/records/<trial>.json                       (calibration, boxes per frame, target, overlay colour, cursor data)
and for every trial (eligible or not) a status line in <PROC>/frames_status.jsonl.
Run: PYTHONPATH=src python scripts/95_adserp_frames.py [--procs 16] [--trials t1,t2] [--dev]
"""
import argparse
import importlib.util
import json
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

DEV = set("""p004-b1-t1 p004-b1-t3 p004-b3-t1 p005-b2-t6 p005-b3-t6 p006-b4-t7 p008-b1-t7 p010-b2-t9 p010-b5-t2 p012-b1-t9
p012-b6-t5 p015-b1-t3 p015-b3-t9 p017-b4-t6 p019-b4-t10 p021-b2-t4 p023-b4-t5 p023-b6-t10 p024-b2-t1 p024-b2-t7 p024-b3-t7
p029-b3-t9 p030-b2-t3 p030-b3-t6 p030-b6-t6 p034-b2-t9 p038-b6-t6 p040-b5-t6 p041-b6-t1 p046-b4-t8 p047-b3-t5 p047-b6-t8
p048-b3-t1""".split())
N_GAP = 20          # control frame at least 2.0 s (20 frames) before the action frame
MIN_J = 10          # control frame >= 1 s after pageshow
X_FAR = 100.0       # cursor >= 100 frame px from the target box around the control frame
WIN = 150           # ms: cursor positions in force during [t-150, t+150]
CAL_THR, CAL_MIN = 0.6, 0.5
REG_MIN, REG_DEV = 0.5, 40
MIN_CANDS = 3


def frame_time(t0, delta, i):
    return t0 + delta + 100.0 * i


def calibrate(grays, mt, t0, t_md, tpl):
    best = (-1.0, None)
    res = {}
    for delta in range(-1500, 1501, 50):
        hits = []
        for i, g in enumerate(grays):
            t = frame_time(t0, delta, i)
            if t >= t_md:
                break
            x, y = C.cursor_at(mt, t)
            s = C.arrow_score(g, tpl, x, y)
            if not np.isnan(s):
                hits.append(s > CAL_THR)
        f = float(np.mean(hits)) if len(hits) >= 5 else 0.0
        res[delta] = f
        if f > best[0] + 1e-12 or (abs(f - best[0]) <= 1e-12 and best[1] is not None and abs(delta) < abs(best[1])):
            best = (f, delta)
    return best[1], best[0], res


def register(frame, sg, sc, t):
    prior = C.SCALE * C.scroll_at(sc, t)
    dy, s = C.register_dy(frame, sg, prior)
    ok = dy is not None and s >= REG_MIN and abs(dy - prior) <= REG_DEV
    return dy, s, prior, ok


def boxes_on(frame, sg, cands, dy):
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    out = []
    for c in cands:
        b, ncc = C.refine_box(g, sg, c["box"], dy)
        out.append({"box": [int(v) for v in b], "ncc": ncc, "visible": bool(C.visible(b))})
    return out


def overlay_colour_est(frames, sg, shot, sc, t0, delta, a):
    cols = []
    for i in range(5, a + 1, 10):
        F = frames[i]
        dy, s, prior, ok = register(F, sg, sc, frame_time(t0, delta, i))
        if not ok:
            continue
        S = C.shot_crop(shot, dy)
        d = np.abs(F.astype(np.int16) - S.astype(np.int16)).max(-1) > 80
        px = F[d].astype(np.int16)
        ch = px.max(1) - px.min(1)
        cols.append(px[ch > 40])
    px = np.concatenate(cols) if cols else np.zeros((0, 3), np.int16)
    if len(px) < 50:
        return None, int(len(px))
    q = px // 32
    key = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    u, cnt = np.unique(key, return_counts=True)
    top = u[np.argmax(cnt)]
    return np.median(px[key == top], 0).tolist(), int(len(px))


def process(trial):
    st = {"trial": trial}
    try:
        log = C.load_log(trial)
        ps = log[log.event == "pageshow"]
        if len(ps) == 0:
            st["status"] = "log_no_pageshow"
            return st
        t0 = float(ps.timestamp.iloc[0])
        mt, sc = C.mouse_track(log)
        md = mt[mt.event == "mousedown"]
        if len(md) != 1:
            st["status"] = f"mousedowns_{len(md)}"
            return st
        t_md = float(md.timestamp.iloc[0])
        click_client = (C.SCALE * float(md.cx.iloc[0]), C.SCALE * float(md.cy.iloc[0]))
        click_doc = (C.SCALE * float(md.cx.iloc[0]) , C.SCALE * (float(md.cy.iloc[0]) + C.scroll_at(sc, t_md)))
        st["xpath"] = md.xpath.iloc[0]
        shot_p = C.PROC / "screenshots" / f"{trial}.png"
        ocr_p = C.PROC / "ocr" / f"{trial}.json"
        if not shot_p.exists() or not ocr_p.exists():
            st["status"] = "no_screenshot"
            return st
        shot = np.asarray(Image.open(shot_p).convert("RGB"))
        sg = cv2.cvtColor(shot, cv2.COLOR_RGB2GRAY).astype(np.float32)
        cands = C.dedupe_blocks(C.link_candidates(shot, json.loads(ocr_p.read_text())["lines"]))
        try:
            frames = C.read_frames(trial)
        except KeyError:
            st["status"] = "no_video"
            return st
        st["n_frames"] = len(frames)
        st["log_dur_s"] = (float(log.timestamp.iloc[-1]) - t0) / 1000
        if len(frames) < 30:
            st["status"] = "video_unreadable_or_short"
            return st
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        tpl = C.arrow_template()
        delta, calf, _ = calibrate(grays, mt, t0, t_md, tpl)
        st.update(delta=delta, cal_frac=calf)
        if delta is None or calf < CAL_MIN:
            st["status"] = "calibration_weak"
            return st
        a = int(np.floor((t_md - t0 - delta) / 100.0)) - 1
        st["a"] = a
        if a + 1 >= len(frames) or a - N_GAP < MIN_J:
            st["status"] = "action_frame_out_of_video" if a + 1 >= len(frames) else "trial_too_short"
            return st
        ta = frame_time(t0, delta, a)
        dy_a, s_a, prior_a, ok = register(frames[a], sg, sc, ta)
        st.update(dy_a=dy_a, reg_a=s_a, prior_a=prior_a)
        if not ok:
            st["status"] = "action_registration_failed"
            return st
        ba = boxes_on(frames[a], sg, cands, dy_a)
        cx, cy = click_client
        tgt = [k for k, b in enumerate(ba) if b["visible"] and C.box_point_dist(b["box"], cx, cy) <= 3.0]
        if not tgt:
            st["status"] = "click_not_on_visible_candidate"
            return st
        k = min(tgt, key=lambda k: (ba[k]["box"][2] - ba[k]["box"][0]) * (ba[k]["box"][3] - ba[k]["box"][1]))
        st["target_text"] = cands[k]["text"]
        # control frame: last j <= a - N_GAP, j >= MIN_J
        ctl = None
        for j in range(a - N_GAP, MIN_J - 1, -1):
            tj = frame_time(t0, delta, j)
            if C.scroll_moving(sc, tj, 300):
                continue
            dy_j, s_j, prior_j, okj = register(frames[j], sg, sc, tj)
            if not okj:
                continue
            gj = cv2.cvtColor(frames[j], cv2.COLOR_RGB2GRAY)
            bj, _ = C.refine_box(gj, sg, cands[k]["box"], dy_j)
            if not C.visible(bj):
                continue
            xs, ys = C.cursor_path(mt, tj - WIN, tj + WIN)
            if len(xs) == 0 or np.isnan(xs).all():
                continue
            dmin = min(C.box_point_dist(bj, x, y) for x, y in zip(xs, ys))
            if dmin < X_FAR:
                continue
            ctl = (j, dy_j, s_j, prior_j, dmin)
            break
        if ctl is None:
            st["status"] = "no_control_frame"
            return st
        j, dy_c, s_c, prior_c, dmin = ctl
        bc = boxes_on(frames[j], sg, cands, dy_c)
        a1 = a + 1
        dy_a1, s_a1, prior_a1, ok1 = register(frames[a1], sg, sc, frame_time(t0, delta, a1))
        ba1 = boxes_on(frames[a1], sg, cands, dy_a1 if dy_a1 is not None else dy_a)
        if not (ba[k]["visible"] and bc[k]["visible"]):
            st["status"] = "target_not_visible"
            return st
        n_a = sum(b["visible"] for b in ba)
        n_c = sum(b["visible"] for b in bc)
        st.update(n_cand_act=n_a, n_cand_ctl=n_c)
        if n_a < MIN_CANDS or n_c < MIN_CANDS:
            st["status"] = "too_few_candidates"
            return st
        colour, npx = overlay_colour_est(frames, sg, shot, sc, t0, delta, a)
        mk, mdist = C.maskable(colour)
        # clean screenshot crop at the action frame's viewport
        clean = C.shot_crop(shot, dy_a)
        bclean = []
        for c in cands:
            x0, y0, x1, y1 = c["box"]
            b = [int(round(x0)), int(round(y0 - dy_a)), int(round(x1)), int(round(y1 - dy_a))]
            bclean.append({"box": b, "visible": bool(C.visible(b))})
        # cursor data (frame px, client coordinates)
        def cur(i):
            t = frame_time(t0, delta, i)
            xs, ys = C.cursor_path(mt, t - WIN, t + WIN)
            return {"t": t, "xs": [float(v) for v in xs], "ys": [float(v) for v in ys]}
        out = C.PROC / "frames"
        out.mkdir(parents=True, exist_ok=True)
        for tag, img in (("act", frames[a]), ("act1", frames[a1]), ("ctl", frames[j]), ("clean", clean)):
            Image.fromarray(img).save(out / f"{trial}_{tag}.png")
        rec = {"trial": trial, "participant": trial.split("-")[0], "t0": t0, "t_md": t_md, "delta": delta, "cal_frac": calf,
               "click_client": click_client, "click_doc": click_doc, "xpath": st["xpath"],
               "a": a, "j": j, "gap_s": (a - j) / 10.0, "dy": {"act": dy_a, "act1": dy_a1, "ctl": dy_c},
               "reg": {"act": s_a, "act1": s_a1, "ctl": s_c}, "reg_ok_act1": bool(ok1),
               "cands": [{"text": c["text"], "box_doc": [float(v) for v in c["box"]]} for c in cands], "target": k,
               "boxes": {"act": ba, "act1": ba1, "ctl": bc, "clean": bclean},
               "overlay_colour": colour, "overlay_px": npx, "maskable": bool(mk), "mask_dist": mdist,
               "cursor": {"act": cur(a), "act1": cur(a1), "ctl": cur(j)}, "ctl_cursor_min_dist": dmin}
        (C.PROC / "records").mkdir(parents=True, exist_ok=True)
        (C.PROC / "records" / f"{trial}.json").write_text(json.dumps(rec))
        st["status"] = "ok"
        st.update(j=j, gap_s=(a - j) / 10.0, maskable=bool(mk))
        return st
    except Exception as e:  # noqa: BLE001
        st["status"] = "error"
        st["error"] = repr(e) + " " + traceback.format_exc()[-400:]
        return st


def all_trials():
    return sorted(p.stem for p in (C.ADS / "mouse-movement-data" / "mouse-movement-data").glob("*.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--trials", default="")
    ap.add_argument("--dev", action="store_true", help="run on the development trials only (pipeline checks)")
    ap.add_argument("--status", default="frames_status.jsonl")
    a = ap.parse_args()
    C.arrow_template()
    if a.trials:
        trials = a.trials.split(",")
    elif a.dev:
        trials = sorted(DEV)
    else:
        trials = [t for t in all_trials() if t not in DEV]
    cv2.setNumThreads(1)
    with Pool(a.procs) as p, open(C.PROC / a.status, "w") as f:
        for i, st in enumerate(p.imap_unordered(process, trials, chunksize=2)):
            f.write(json.dumps(st) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, st["trial"], st["status"], flush=True)
