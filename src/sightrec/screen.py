"""Screenshot preprocessing: hover-state neutralization and resizing.
"""
import numpy as np
from PIL import Image


def orange_mask(arr):
    a = arr.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r - b) > 60) & ((r - g) > 40) & (r > 120) & (a.sum(-1) < 600)


# Quantiles (0..100%, 33 points) of text-pixel luminance in uncolored (non-hover) title boxes,
# estimated once from the first 60 valid OPeRA screenshots without using labels.
REF_TEXT_LUM = np.array([0.0, 0.0, 1.2, 4.0, 7.0, 11.0, 14.0, 17.0, 20.0, 24.0, 27.0, 31.0, 36.0, 42.0, 48.8, 56.2, 66.0,
                         76.8, 88.0, 100.9, 113.0, 125.3, 137.0, 150.0, 161.1, 172.1, 183.0, 193.0, 202.0, 209.8, 216.0,
                         221.0, 225.0], dtype=np.float32)


def neutralize_hover(img, boxes, pad=6):
    """Remove hover styling from every candidate title box, identically for all candidates.

    Each padded box becomes grayscale; its text pixels (luminance below background-30) are
    quantile-mapped onto a common reference text-luminance distribution, so color, brightness
    and contrast of title text carry no candidate-specific signal. Background pixels keep their
    (gray) luminance. Side effect: colored elements inside title boxes also become gray.
    """
    arr = np.asarray(img.convert("RGB")).copy()
    h, w = arr.shape[:2]
    q = np.linspace(0, 1, len(REF_TEXT_LUM))
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        x1, y1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
        patch = arr[y0:y1, x0:x1].astype(np.float32)
        if patch.size == 0:
            continue
        lum = patch[..., 0] * 0.299 + patch[..., 1] * 0.587 + patch[..., 2] * 0.114
        bg = np.percentile(lum, 90)
        text = lum < bg - 30
        out = lum.copy()
        if text.sum() >= 10:
            v = lum[text]
            ranks = np.argsort(np.argsort(v, kind="stable"), kind="stable") / max(1, len(v) - 1)
            out[text] = np.interp(ranks, q, REF_TEXT_LUM)
        arr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)[..., None]
    return Image.fromarray(arr)


def box_appearance_features(arr, box):
    """Generic per-box appearance descriptor for the learned leakage probe."""
    x0, y0, x1, y1 = [int(v) for v in box]
    p = arr[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
    if p.size == 0:
        return np.zeros(21, dtype=np.float32)
    lum = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
    hist = np.histogram(lum, bins=16, range=(0, 256))[0] / lum.size
    chroma = (p.max(-1) - p.min(-1))
    gx = np.abs(np.diff(lum, axis=1)).mean() if lum.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(lum, axis=0)).mean() if lum.shape[0] > 1 else 0.0
    warm = float(((p[..., 0] - p[..., 2]) > 40).mean())
    return np.concatenate([hist, [chroma.mean() / 255, chroma.max() / 255, gx / 255, gy / 255, warm]]).astype(np.float32)


def box_text_stats(arr, box):
    """Independent residual-cue probe: mean chroma and mean darkness of text pixels in a box."""
    x0, y0, x1, y1 = [int(v) for v in box]
    p = arr[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(np.float32)
    if len(p) == 0:
        return 0.0, 0.0
    lum = p @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    text = lum < np.percentile(lum, 90) - 30
    if text.sum() < 10:
        return 0.0, 0.0
    chroma = (p.max(1) - p.min(1))[text].mean()
    return float(chroma), float((255 - lum[text]).mean())


def resize_max_width(img, max_w):
    if img.width <= max_w:
        return img
    return img.resize((max_w, round(img.height * max_w / img.width)), Image.BICUBIC)
