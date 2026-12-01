#!/usr/bin/env python
"""CUA-Suite / VideoCUA: sample clicks, fetch their videos, compute rule frames (R1, R1b, R2, R3, R4, R5) and crops.

Pre-registration: the registered plan (paper, Section 5.8) (2026-12-01).
  sample   draw 300 single left clicks (one per task, <=4 tasks/app, seed 20261201) from data/raw/cuasuite/logs
  fetch    download only the sampled tasks' video.mp4 (HTTP range on the HF zips) -> data/raw/cuasuite/videos/
  frames   decode each video sequentially, estimate the last pointer-movement start, pick rule frames,
           save 240x240 crops centred on the click -> data/interim/cuasuite_crops/rules/<uid>_<rule>.png
  blind    100 random clicks x {R1, R3} -> blind crops + contact sheets + hidden key
  dev      run the movement detector on the locally extracted dev apps (no crops, no measurement)
"""
import csv, io, json, os, random, sys, zipfile, secrets, urllib.parse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".")
RAW = ROOT / "data/raw/cuasuite"
INT = ROOT / "data/interim/cuasuite_crops"
SEED = 20261201
N = 300
CAP0 = 4
DEV_APPS = {"7-Zip", "Conky", "GrassGIS", "OnlyOffice Forms", "Natron"}
FPS = 30
DIFF_T = 16          # grayscale change threshold
BIG_FRAC = 0.02      # frames changing > 2% of pixels are UI redraws, not pointer motion
COMP_MAX = 200       # pointer component bbox <= 200x200
NEAR = 250           # component within 250 px of current location
MIN_SEG = 3          # a movement needs >= 3 motion frames (0.1 s); shorter bursts are jitter
SIM_FRAC = 0.01      # R5: < 1% pixels changed = same frame
RULES = ["R1", "R1b", "R2", "R3", "R4", "R5", "R4s", "R5s"]


# ---------------------------------------------------------------- sampling
def load_logs():
    out = []
    for app_dir in sorted((RAW / "logs").iterdir()):
        app = app_dir.name
        for td in sorted(app_dir.iterdir(), key=lambda p: p.name):
            al, vm = td / "action_log.json", td / "video/video_metadata.json"
            if not (al.exists() and vm.exists()):
                continue
            out.append((app, td.name, json.load(open(al)), json.load(open(vm))))
    return out


def r3_anchor(L, i):
    """(tau_a, tau_b, prev_index): CUA-Suite midpoint endpoints for click i (MOVE_TO-substitution rule)."""
    if i == 0:
        return None
    j = i - 1
    if L[j]["action_type"] == "MOVE_TO":
        if j == 0:
            return None
        return L[j - 1]["timestamp"], L[j]["timestamp"], j - 1
    return L[j]["timestamp"], L[i]["timestamp"], j


def eligible_clicks(L, meta):
    W, H = meta.get("width"), meta.get("height")
    if not meta.get("can_be_loaded") or abs(float(meta.get("fps", 0)) - FPS) > 0.01:
        return []
    out = []
    for i, a in enumerate(L):
        p = a.get("action_params", {})
        if a["action_type"] != "CLICK" or p.get("text") != "Left" or p.get("numClicks") != 1:
            continue
        if "x" not in p or not (0 <= p["x"] < W and 0 <= p["y"] < H):
            continue
        t = a["timestamp"]
        an = r3_anchor(L, i)
        if an is None or t < 0.5 or an[0] >= t:
            continue
        if int(t * FPS) >= meta.get("total_frames", 0):
            continue
        out.append(i)
    return out


def cmd_sample():
    logs = load_logs()
    cand = []
    for app, tid, d, meta in logs:
        if app in DEV_APPS:
            continue
        el = eligible_clicks(d["action_log"], meta)
        if el:
            cand.append((app, tid, el))
    rng = random.Random(SEED)
    rng.shuffle(cand)
    picks = {}
    for k, (app, tid, el) in enumerate(cand):
        picks[(app, tid)] = (k, el[rng.randrange(len(el))])  # one click per task, drawn in walk order
    cap, sel, per = CAP0, [], {}
    while len(sel) < N:
        for app, tid, el in cand:
            if len(sel) >= N:
                break
            if any(s["app"] == app and s["task_id"] == tid for s in sel) or per.get(app, 0) >= cap:
                continue
            sel.append(dict(app=app, task_id=tid, walk=picks[(app, tid)][0], action_index=picks[(app, tid)][1], cap=cap))
            per[app] = per.get(app, 0) + 1
        if len(sel) < N:
            cap += 1
            print("cap raised to", cap)
    stats = dict(n_tasks_logged=len(logs), n_tasks_eligible=len(cand), n_apps_eligible=len({c[0] for c in cand}),
                 n_eligible_clicks=sum(len(c[2]) for c in cand), final_cap=cap, n_apps_sampled=len(per))
    # backup list (next tasks in the walk) for replacement of undecodable videos
    chosen = {(s["app"], s["task_id"]) for s in sel}
    backup = [dict(app=a, task_id=t, walk=picks[(a, t)][0], action_index=picks[(a, t)][1])
              for a, t, el in cand if (a, t) not in chosen][:60]
    json.dump(dict(seed=SEED, stats=stats, sample=sel, backup=backup), open(RAW / "sample.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------- fetching
def cmd_fetch(which="sample"):
    sys.path.insert(0, str(Path(__file__).parent))
    import importlib
    idx = importlib.import_module("90_cuasuite_index")
    import requests
    S = json.load(open(RAW / "sample.json"))
    items = S["sample"] + (S["backup"] if which == "all" else [])
    by_app = {}
    for s in items:
        by_app.setdefault(s["app"], []).append(s["task_id"])
    for app, tids in sorted(by_app.items()):
        todo = [t for t in tids if not (RAW / "videos" / app / t / "video.mp4").exists()]
        if not todo:
            continue
        f = idx.HTTPFile(idx.zip_url(app), requests.Session())
        z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=32 << 20))
        for t in todo:
            out = RAW / "videos" / app / t / "video.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(f"{t}/video/video.mp4") as src, open(str(out) + ".part", "wb") as dst:
                while True:
                    b = src.read(8 << 20)
                    if not b:
                        break
                    dst.write(b)
            os.replace(str(out) + ".part", out)
        print(app, len(todo), flush=True)


# ---------------------------------------------------------------- movement detection
def decode_upto(path, last):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) <= last:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    return frames


def components(g0, g1):
    d = cv2.absdiff(g0, g1) > DIFF_T
    frac = d.mean()
    if frac == 0 or frac > BIG_FRAC:
        return frac, []
    m = cv2.dilate(d.astype(np.uint8), np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = []
    for k in range(1, n):
        x, y, w, h, _ = st[k]
        if w <= COMP_MAX and h <= COMP_MAX:
            comps.append((x, y, x + w, y + h, cen[k][0], cen[k][1]))
    return frac, comps


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0


def box_dist(c, L):
    dx = max(c[0] - L[0], 0, L[0] - c[2])
    dy = max(c[1] - L[1], 0, L[1] - c[3])
    return np.hypot(dx, dy)


def movement_start(grays, f_click, f_prev, x, y, gap):
    """Return (m, n_motion_frames, flag). comps[k] = components of change between frame k-1 and k."""
    lo = max(1, f_prev - 40)
    comps = {k: components(grays[k - 1], grays[k])[1] for k in range(lo, f_click + 1)}

    def flicker(k, c):
        for j in list(range(k - 40, k - 9)) + list(range(k + 10, k + 41)):
            for c2 in comps.get(j, []):
                if iou(c, c2) > 0.8:
                    return True
        return False

    L = (x, y)
    motion = []  # motion frames, walking backwards
    for k in range(f_click - 2, f_prev, -1):  # skip the click frame itself (press feedback)
        sel = [c for c in comps[k] if box_dist(c, L) <= NEAR and not flicker(k, c)]
        if sel:
            L = (float(np.mean([c[4] for c in sel])), float(np.mean([c[5] for c in sel])))
            motion.append(k)
    if not motion:
        return f_prev, 0, "no_motion"
    if gap is None:  # merged pre-click movement (OpenCUA action reduction): first motion after the previous action
        return max(f_prev, motion[-1] - 1), len(motion), "ok"
    segs, cur = [], [motion[0]]
    for k in motion[1:]:
        if cur[-1] - k > gap:
            segs.append(cur)
            cur = [k]
        else:
            cur.append(k)
    segs.append(cur)
    for sg in segs:  # latest segment with >= MIN_SEG motion frames; shorter ones are jitter
        if len(sg) >= MIN_SEG:
            return max(f_prev, sg[-1] - 1), len(sg), "ok"
    return max(f_prev, segs[0][-1] - 1), len(segs[0]), "micro_only"


def frac_diff(g0, g1):
    return float((cv2.absdiff(g0, g1) > DIFF_T).mean())


def backtrack(grays, m, f_click):
    r = max(m, int(f_click - 0.5 * FPS))
    best, k = r, 1
    while True:
        c = r - 3 * k
        if c < m:
            break
        if frac_diff(grays[c], grays[r]) < SIM_FRAC:
            best = c
        else:
            break
        k += 1
    return best


def rule_frames(L, i, grays):
    a = L[i]
    t = a["timestamp"]
    x, y = a["action_params"]["x"], a["action_params"]["y"]
    ta, tb, j = r3_anchor(L, i)
    f1 = int(t * FPS)
    f_prev = int(L[j]["timestamp"] * FPS)
    out = dict(R1=f1, R1b=int(max(0, t - 0.1) * FPS), R2=int((t - 0.5) * FPS), R3=int((ta + tb) / 2 * FPS))
    info = {}
    for tag, gap in [("", None), ("s", int(0.3 * FPS))]:
        m, nm, flag = movement_start(grays, f1, f_prev, x, y, gap)
        out["R4" + tag] = m
        out["R5" + tag] = backtrack(grays, m, f1)
        info["R4" + tag] = dict(n_motion=nm, flag=flag)
    return out, info, f_prev


def crop240(fr, X, Y):
    H = 120
    c = np.full((240, 240, 3), 128, np.uint8)
    h, w = fr.shape[:2]
    x0, y0, x1, y1 = max(0, X - H), max(0, Y - H), min(w, X + H), min(h, Y + H)
    c[y0 - (Y - H):y1 - (Y - H), x0 - (X - H):x1 - (X - H)] = fr[y0:y1, x0:x1]
    return c


def process(app, tid, ai, video, L, save_dir=None):
    f1 = int(L[ai]["timestamp"] * FPS)
    frames = decode_upto(video, f1)
    if len(frames) <= f1:
        return None
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    rf, info, f_prev = rule_frames(L, ai, grays)
    x, y = L[ai]["action_params"]["x"], L[ai]["action_params"]["y"]
    uid = f"{app}|{tid}|{ai}"
    if save_dir is not None:
        for r, k in rf.items():
            cv2.imwrite(str(save_dir / f"{safe(uid)}_{r}.png"), crop240(frames[k], x, y))
    return dict(uid=uid, app=app, task_id=tid, action_index=ai, x=x, y=y, t=L[ai]["timestamp"],
                frame_w=frames[0].shape[1], frame_h=frames[0].shape[0], f_prev=f_prev,
                frames=rf, lead_s={r: (f1 - k) / FPS for r, k in rf.items()}, r4_info=info)


def safe(uid):
    return uid.replace("|", "__").replace(" ", "_").replace(":", "-")


def cmd_frames():
    S = json.load(open(RAW / "sample.json"))
    out_dir = INT / "rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, replaced = [], []
    queue = list(S["sample"])
    backups = list(S["backup"])
    while queue:
        s = queue.pop(0)
        app, tid, ai = s["app"], s["task_id"], s["action_index"]
        L = json.load(open(RAW / "logs" / app / tid / "action_log.json"))["action_log"]
        v = RAW / "videos" / app / tid / "video.mp4"
        r = process(app, tid, ai, v, L, out_dir) if v.exists() else None
        if r is None:
            replaced.append(f"{app}|{tid}")
            if not backups:
                raise SystemExit("ran out of backups")
            queue.append(backups.pop(0))
            print("replace", app, tid, "->", queue[-1]["app"], queue[-1]["task_id"], flush=True)
            continue
        rows.append(r)
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
    json.dump(dict(rows=rows, replaced=replaced), open(INT / "rule_frames.json", "w"), indent=1)
    print("done", len(rows), "replaced", replaced)


def cmd_blind():
    D = json.load(open(INT / "rule_frames.json"))["rows"]
    rng = random.Random(SEED + 1)
    sub = rng.sample(D, 100)
    bdir, kdir = INT / "blind", INT / "key_hidden"
    (bdir / "sheets").mkdir(parents=True, exist_ok=True)
    kdir.mkdir(parents=True, exist_ok=True)
    key, used = [], set()
    for r in sub:
        for rule in ["R1", "R3"]:
            while True:
                cid = "%08x" % rng.getrandbits(32)
                if cid not in used:
                    used.add(cid)
                    break
            src = INT / "rules" / f"{safe(r['uid'])}_{rule}.png"
            cv2.imwrite(str(bdir / f"{cid}.png"), cv2.imread(str(src)))
            key.append(dict(crop_id=cid, uid=r["uid"], rule=rule))
    # sheets of six, the two crops of one click never on the same sheet
    for _ in range(1000):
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
    with open(kdir / "_KEY_HIDDEN.csv", "w", newline="") as f:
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
        "tip within ~25 px of the centre? Fill labels_blind_TEMPLATE.csv. Do not open ../key_hidden/.\n")
    print(len(key), "crops,", len(sheets), "sheets")


def cmd_dev():
    """Movement-detector sanity run on dev apps only (lead times; no crops, no cursor measurement)."""
    res = []
    for app in sorted(DEV_APPS):
        for td in sorted((RAW / "extracted" / app).iterdir()):
            al = td / "action_log.json"
            meta = json.load(open(td / "video/video_metadata.json"))
            L = json.load(open(al))["action_log"]
            for i in eligible_clicks(L, meta)[:2]:
                r = process(app, td.name, i, td / "video/video.mp4", L)
                if r:
                    res.append(r)
                    print(app, td.name, i, {k: round(v, 2) for k, v in r["lead_s"].items()}, r["r4_info"]["R4"], flush=True)
    json.dump(res, open(INT / "dev_movement.json", "w"), indent=1)


if __name__ == "__main__":
    INT.mkdir(parents=True, exist_ok=True)
    {"sample": cmd_sample, "fetch": cmd_fetch, "frames": cmd_frames, "blind": cmd_blind, "dev": cmd_dev}[sys.argv[1]](*sys.argv[2:])
