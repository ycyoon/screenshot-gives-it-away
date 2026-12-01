"""Shared helpers for the AdSERP action-time leakage audit (scripts/95_adserp_*.py).

Coordinate systems
  log (evtrack): pageX/pageY in CSS px of the document (evtrack TrackUI.getMousePos uses e.pageX/e.pageY); scroll rows
                 carry window scroll offsets in CSS px.
  doc:           Selenium full-page screenshot pixels = 0.9 x CSS px (screen 1280x1024 vs window 1422x1137 CSS px,
                 i.e. 90% zoom; verified visually: unscrolled video frames coincide with the screenshot top).
  frame:         recording pixels (1280x1024, 10 fps) = doc - (0, dy), dy = vertical scroll in doc px, estimated
                 per frame by template matching against the screenshot (prior: logged scroll x 0.9).
"""
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ADS = Path("data/raw/adserp")
PROC = Path("data/processed/adserp")
SCALE = 0.9
FPS = 10.0
FRAME_W, FRAME_H = 1280, 1024
VIS_Y1, VIS_X1 = 1000, 1262  # status bubble / horizontal scrollbar rows and vertical scrollbar columns excluded


def load_log(trial):
    return pd.read_csv(ADS / "mouse-movement-data" / "mouse-movement-data" / f"{trial}.csv")


def load_fix(trial):
    return pd.read_csv(ADS / "fixation-data" / "fixation-data" / f"{trial}.csv")


_vzip = None


def video_bytes(trial):
    global _vzip
    p = PROC / "videos" / f"{trial}.mp4"
    if p.exists():
        return p.read_bytes()
    if _vzip is None:
        _vzip = zipfile.ZipFile(ADS / "secreen-recordings.zip")
    return _vzip.read(f"secreen-recordings/{trial}.mp4")


def read_frames(trial, path=None):
    """All frames as RGB uint8 arrays."""
    if path is None:
        p = PROC / "videos" / f"{trial}.mp4"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(video_bytes(trial))
        path = p
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def ring_pixels(rgb, x, y, r0=9, r1=12):
    """Pixels whose Chebyshev distance from (x, y) is in [r0, r1] (the click-marker square outline)."""
    x, y = int(round(x)), int(round(y))
    H, W = rgb.shape[:2]
    ys, xs = np.mgrid[max(0, y - r1):min(H, y + r1 + 1), max(0, x - r1):min(W, x + r1 + 1)]
    d = np.maximum(np.abs(xs - x), np.abs(ys - y))
    sel = (d >= r0) & (d <= r1)
    return rgb[ys[sel], xs[sel]]


def marker_colour(pre_rgb, post_rgb, x, y):
    """Overlay colour of a trial, read from the click-marker outline: the median post-click colour of the outline-ring
    pixels (Chebyshev radius 9-12 px around the click point) that changed by > 60 (max channel) between a pre-click
    frame and a post-click frame. Returns (colour or None, number of changed pixels)."""
    a = ring_pixels(pre_rgb, x, y, 9, 12).astype(np.float32)
    b = ring_pixels(post_rgb, x, y, 9, 12).astype(np.float32)
    ch = np.abs(a - b).max(1) > 60
    if ch.sum() < 15:
        return None, int(ch.sum())
    return np.median(b[ch], 0), int(ch.sum())


def overlay_alpha(rgb, c):
    """Per-pixel estimate of alpha for the model p = a*c + (1-a)*g*(1,1,1) (overlay colour c alpha-blended over a
    grey level g; the page is mostly white/grey/black text). Returns (alpha, residual)."""
    p = rgb.astype(np.float32).reshape(-1, 3)
    cc = np.asarray(c, np.float32)
    # least squares in (a, g): p = a*(c - g*1) + g*1  -> linear in (a, a*g, g) is not linear; use a = proj of the
    # chromatic part: remove the grey component
    pc = p - p.mean(1, keepdims=True)
    cc0 = cc - cc.mean()
    n2 = float((cc0 ** 2).sum()) + 1e-6
    a = (pc @ cc0) / n2
    res = np.linalg.norm(pc - a[:, None] * cc0[None, :], axis=1)
    return a.reshape(rgb.shape[:2]), res.reshape(rgb.shape[:2])


def overlay_mask(rgb, c, a_min=0.3, res_max=25.0, dilate=3):
    """Pixels explained by the trial's overlay colour (alpha >= a_min, small chromatic residual), closed (to fill the
    duration digits inside fixation discs) and dilated."""
    a, res = overlay_alpha(rgb, c)
    m = ((a >= a_min) & (res <= res_max)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if dilate:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m > 0


def mask_overlay(rgb, mask):
    out = rgb.copy()
    out[mask] = 255
    return out


def marker_present(rgb, x, y, c, tol=40.0):
    """Fraction of the marker outline ring (Chebyshev radius 9-12 px around the click point) matching colour c."""
    p = ring_pixels(rgb, x, y, 9, 12).astype(np.float32)
    if len(p) == 0:
        return 0.0
    return float((np.abs(p - np.asarray(c, np.float32)).max(1) < tol).mean())


def register_dy(frame_rgb, shot_gray, prior=None, win=60):
    """Vertical offset dy (doc = frame + dy) by normalized cross-correlation of a central frame strip against the
    screenshot; overlay pixels are neutralised first. Returns (dy, score)."""
    g = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tpl = g[60:960, 150:760]
    Hs = shot_gray.shape[0]
    if prior is None:
        lo, hi = 0, Hs
    else:
        lo, hi = max(0, int(prior) + 60 - win), min(Hs, int(prior) + 960 + win)
    if hi - lo < tpl.shape[0]:
        lo, hi = max(0, hi - tpl.shape[0] - 1), Hs
    if hi - lo < tpl.shape[0]:
        return None, 0.0
    r = cv2.matchTemplate(shot_gray[lo:hi, 150:760], tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return lo + loc[1] - 60, float(mx)


def mouse_track(log):
    """Mouse rows with client (viewport) CSS coordinates: pageY minus the scroll offset in force at that event."""
    log = log.sort_values("timestamp", kind="stable").reset_index(drop=True)
    sc = log.ypos.where(log.event == "scroll").ffill().fillna(0.0)
    mv = log.event.isin(["mousemove", "mouseover", "mouseout", "mousedown", "mouseup", "click", "wheel"])
    m = log[mv].copy()
    m["cx"], m["cy"] = m.xpos, m.ypos - sc[mv]
    s = log[log.event == "scroll"][["timestamp", "ypos"]].rename(columns={"ypos": "scroll"})
    return m[["timestamp", "event", "cx", "cy", "xpath"]].reset_index(drop=True), s.reset_index(drop=True)


def cursor_at(mt, t):
    """Cursor position in frame px (client CSS x 0.9) at log time t (ms); NaN before the first mouse event."""
    i = np.searchsorted(mt.timestamp.to_numpy(), t, side="right") - 1
    if i < 0:
        return np.nan, np.nan
    return SCALE * mt.cx.iloc[i], SCALE * mt.cy.iloc[i]


def cursor_path(mt, t0, t1):
    """All cursor positions (frame px) in force during [t0, t1]."""
    ts = mt.timestamp.to_numpy()
    i0 = max(0, np.searchsorted(ts, t0, side="right") - 1)
    i1 = np.searchsorted(ts, t1, side="right")
    sub = mt.iloc[i0:i1]
    return SCALE * sub.cx.to_numpy(), SCALE * sub.cy.to_numpy()


def scroll_at(sc, t):
    ts = sc.timestamp.to_numpy()
    i = np.searchsorted(ts, t, side="right") - 1
    return float(sc.scroll.iloc[i]) if i >= 0 else 0.0


def scroll_moving(sc, t, half=300):
    ts = sc.timestamp.to_numpy()
    return bool(((ts >= t - half) & (ts <= t + half)).any())


def box_point_dist(box, x, y):
    x0, y0, x1, y1 = box
    dx = max(x0 - x, 0, x - x1)
    dy = max(y0 - y, 0, y - y1)
    return float(np.hypot(dx, dy))


def blue_fraction(arr, box):
    """Fraction of text pixels (luminance < 170) in the box that are link-blue/purple (b exceeds r and g by > 50)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    p = arr[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(np.int16)
    if len(p) == 0:
        return 0.0
    lum = p @ np.array([0.299, 0.587, 0.114])
    t = p[lum < 170]
    if len(t) < 15:
        return 0.0
    return float(((t[:, 2] - t[:, 0] > 50) & (t[:, 2] - t[:, 1] > 50)).mean())


def link_candidates(shot, lines, min_blue=0.5, header_y=120):
    """Candidate elements = link-blue OCR text lines of the clean screenshot (result/ad titles, shopping-card titles,
    seller links), wrapped lines merged into one block. Boxes in doc px [x0, y0, x1, y1]."""
    bl = []
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        if y0 < header_y or x1 - x0 < 25 or y1 - y0 < 9:
            continue
        if blue_fraction(shot, l["box"]) >= min_blue:
            bl.append({"text": l["text"], "box": [x0, y0, x1, y1]})
    bl.sort(key=lambda l: (l["box"][1], l["box"][0]))
    blocks = []
    for l in bl:
        x0, y0, x1, y1 = l["box"]
        h = y1 - y0
        for b in blocks:
            bx0, by0, bx1, by1 = b["box"]
            if abs(bx0 - x0) < 6 and -2 <= y0 - by1 < 0.8 * h and b["n"] < 3:
                b["text"] += " " + l["text"]
                b["box"] = [min(bx0, x0), by0, max(bx1, x1), y1]
                b["n"] += 1
                break
        else:
            blocks.append({"text": l["text"], "box": [x0, y0, x1, y1], "n": 1})
    return blocks


def dedupe_blocks(blocks, frac=0.7):
    """Drop a block if >= frac of its area lies inside a larger block."""
    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    keep = []
    order = sorted(range(len(blocks)), key=lambda i: -area(blocks[i]["box"]))
    for i in order:
        b = blocks[i]["box"]
        inside = False
        for k in keep:
            K = blocks[k]["box"]
            ix = max(0.0, min(b[2], K[2]) - max(b[0], K[0])) * max(0.0, min(b[3], K[3]) - max(b[1], K[1]))
            if area(b) > 0 and ix / area(b) >= frac:
                inside = True
                break
        if not inside:
            keep.append(i)
    return [blocks[i] for i in sorted(keep, key=lambda i: (blocks[i]["box"][1], blocks[i]["box"][0]))]


ARROW_TPL_SRC = ("p012-b6-t5", 133, (678, 278, 693, 298))  # dev trial, frame, crop (x0, y0, x1, y1); tip at (680, 280)


def arrow_template():
    p = PROC / "arrow_template.npy"
    if p.exists():
        return np.load(p)
    t, i, (x0, y0, x1, y1) = ARROW_TPL_SRC
    fr = read_frames(t)
    tpl = cv2.cvtColor(fr[i], cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1].copy()
    np.save(p, tpl)
    return tpl


def arrow_score(gray, tpl, x, y, r=4):
    """Max NCC of the arrow template with its tip within +-r px of (x, y). NaN if the window leaves the frame."""
    if np.isnan(x) or np.isnan(y):
        return np.nan
    x, y = int(round(x)), int(round(y))
    y0, x0 = y - 2 - r, x - 2 - r
    if y0 < 0 or x0 < 0 or y + 18 + r > gray.shape[0] or x + 13 + r > gray.shape[1]:
        return np.nan
    return float(cv2.matchTemplate(gray[y0:y + 18 + r, x0:x + 13 + r], tpl, cv2.TM_CCOEFF_NORMED).max())


def refine_box(frame_gray, shot_gray, box_doc, dy, sx=12, sy=4, thr=0.6):
    """Box (doc px) -> frame px, refined by NCC of the grey screenshot crop within +-sx, +-sy px. Returns (box, ncc)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box_doc]
    pad = 2
    H, W = frame_gray.shape
    tx0, ty0, tx1, ty1 = max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad
    tpl = shot_gray[ty0:ty1, tx0:tx1]
    fy0, fx0 = ty0 - dy - sy, tx0 - sx
    fy1, fx1 = ty1 - dy + sy, tx1 + sx
    base = [x0, y0 - dy, x1, y1 - dy]
    if tpl.size == 0 or fy0 < 0 or fx0 < 0 or fy1 > H or fx1 > W or tpl.std() < 1:
        return base, float("nan")
    r = cv2.matchTemplate(frame_gray[fy0:fy1, fx0:fx1].astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    if mx < thr:
        return base, float(mx)
    ddx, ddy = loc[0] - sx, loc[1] - sy
    return [x0 + ddx, y0 - dy + ddy, x1 + ddx, y1 - dy + ddy], float(mx)


def visible(box):
    x0, y0, x1, y1 = box
    return x0 >= 0 and y0 >= 0 and x1 <= VIS_X1 and y1 <= VIS_Y1


def masked_features(arr, box, excl=None):
    """leakprobe/box_appearance_features with excluded pixels left out (excl: bool HxW or None)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = arr.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    p = arr[Y0:Y1, X0:X1].astype(np.float32)
    if p.size == 0:
        return np.zeros(21, np.float32), 0.0
    keep = np.ones(p.shape[:2], bool) if excl is None else ~excl[Y0:Y1, X0:X1]
    return _feat(p, keep), float(keep.mean())


def _feat(p, keep):
    if keep.sum() < 10:
        return np.zeros(21, np.float32)
    lum = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
    lk = lum[keep]
    hist = np.histogram(lk, bins=16, range=(0, 256))[0] / lk.size
    chroma = (p.max(-1) - p.min(-1))[keep]
    if lum.shape[1] > 1:
        kx = keep[:, 1:] & keep[:, :-1]
        gx = np.abs(np.diff(lum, axis=1))[kx].mean() if kx.any() else 0.0
    else:
        gx = 0.0
    if lum.shape[0] > 1:
        ky = keep[1:] & keep[:-1]
        gy = np.abs(np.diff(lum, axis=0))[ky].mean() if ky.any() else 0.0
    else:
        gy = 0.0
    warm = float((((p[..., 0] - p[..., 2]) > 40)[keep]).mean())
    return np.concatenate([hist, [chroma.mean() / 255, chroma.max() / 255, gx / 255, gy / 255, warm]]).astype(np.float32)


def masked_ring_features(arr, box, excl=None, pad=4):
    """leakprobe.ring_features with excluded pixels left out (computed on the ring pixel list, as in leakprobe)."""
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    outer = arr[Y0:Y1, X0:X1].astype(np.float32)
    if outer.size == 0:
        return np.zeros(21, np.float32)
    mask = np.ones(outer.shape[:2], bool)
    mask[max(0, y0) - Y0:max(0, y1 - Y0), max(0, x0) - X0:max(0, x1 - X0)] = False
    if excl is not None:
        mask &= ~excl[Y0:Y1, X0:X1]
    ring = outer[mask]
    if len(ring) < 10:
        return np.zeros(21, np.float32)
    # leakprobe computes box_appearance_features on the ring as a 1 x N strip (rounded to uint8)
    strip = ring.reshape(1, -1, 3).astype(np.uint8).astype(np.float32)
    return _feat(strip, np.ones(strip.shape[:2], bool))


def geometry(box, W=FRAME_W, H=FRAME_H):
    x0, y0, x1, y1 = box
    return np.array([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H, np.log1p(max(1, (x1 - x0) * (y1 - y0)))], np.float32)


def seg_dist(c, a, b, n=256):
    """Min max-channel distance from colour c to the segment a-b."""
    t = np.linspace(0, 1, n)[:, None]
    pts = np.asarray(a, float)[None] * (1 - t) + np.asarray(b, float)[None] * t
    return float(np.abs(pts - np.asarray(c, float)[None]).max(1).min())


LINK_BLUE = (26, 13, 171)


def maskable(c, thr=50.0):
    if c is None:
        return False, float("nan")
    d = min(seg_dist(c, (0, 0, 0), (255, 255, 255)), seg_dist(c, LINK_BLUE, (255, 255, 255)), seg_dist(c, LINK_BLUE, (0, 0, 0)))
    return d >= thr, d


def overlay_raw(rgb, c, tol=40):
    return np.abs(rgb.astype(np.int16) - np.asarray(c, np.int16)[None, None]).max(-1) < tol


def overlay_full(raw, dilate=3):
    m = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m > 0


def cursor_footprint(xs, ys, shape=(FRAME_H, FRAME_W)):
    m = np.zeros(shape, bool)
    for x, y in zip(xs, ys):
        if np.isnan(x) or np.isnan(y):
            continue
        x, y = int(round(x)), int(round(y))
        m[max(0, y - 3):max(0, y + 25), max(0, x - 3):max(0, x + 17)] = True
    return m


def shot_crop(shot, dy, h=FRAME_H, w=FRAME_W):
    """Screenshot rows dy .. dy+h (white-padded where outside the screenshot)."""
    out = np.full((h, w) + shot.shape[2:], 255, shot.dtype)
    s0, s1 = max(0, dy), min(shot.shape[0], dy + h)
    if s1 > s0:
        out[s0 - dy:s1 - dy, :min(w, shot.shape[1])] = shot[s0:s1, :w]
    return out
