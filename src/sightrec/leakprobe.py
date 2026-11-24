"""Dataset-agnostic action-time screenshot leakage probe.

Input: one row per (screen, candidate element) with the screenshot path, the element's pixel bbox, whether it is the
acted-on target, and a group id (user / task) for grouped CV. The probe asks whether pixel appearance alone locates
the target among the candidates of the same screen (within-screen standardized features, logistic regression,
grouped 5-fold CV). Feature families are reported separately:
  appearance  inside-box luminance histogram, chroma, edge density, warm-hue fraction (as in the OPeRA probe)
  ring        the same descriptor on a thin ring around the box minus the inside (outlines, shadows, hover backgrounds)
  geometry    box position and size (a confound control: targets may simply be a different kind of element)
A hover/cursor leak shows up as appearance/ring signal on action-time screens that is absent on a control screen of
the same page captured before the action (when the dataset has one) and is not explained by geometry.
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

from sightrec.screen import box_appearance_features
from sightrec.task import sample_metrics, user_bootstrap


def ring_features(arr, box, pad=4):
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    outer = arr[Y0:Y1, X0:X1].astype(np.float32)
    if outer.size == 0:
        return np.zeros(21, dtype=np.float32)
    mask = np.ones(outer.shape[:2], bool)
    mask[max(0, y0) - Y0:max(0, y1 - Y0), max(0, x0) - X0:max(0, x1 - X0)] = False
    ring = outer[mask]
    if len(ring) < 10:
        return np.zeros(21, dtype=np.float32)
    return box_appearance_features(ring.reshape(1, -1, 3).astype(np.uint8), [0, 0, ring.shape[0], 1])


def screen_features(img_path, boxes):
    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img)
    W, H = img.size
    rows = []
    for b in boxes:
        x0, y0, x1, y1 = b
        geo = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H, np.log1p(max(1, (x1 - x0) * (y1 - y0)))]
        rows.append((box_appearance_features(arr, b), ring_features(arr, b), np.array(geo, np.float32)))
    return rows


def build_frame(screens):
    """screens: iterable of dicts {screen_id, group, img, boxes: [[x0,y0,x1,y1],...], target: int}."""
    recs = []
    for s in screens:
        for i, (app, ring, geo) in enumerate(screen_features(s["img"], s["boxes"])):
            r = {"screen_id": s["screen_id"], "group": s["group"], "is_target": int(i == s["target"])}
            r.update({f"app_{k}": float(v) for k, v in enumerate(app)})
            r.update({f"ring_{k}": float(v) for k, v in enumerate(ring)})
            r.update({f"geo_{k}": float(v) for k, v in enumerate(geo)})
            recs.append(r)
    return pd.DataFrame(recs)


FAMILIES = {"appearance": ["app_"], "ring": ["ring_"], "app+ring": ["app_", "ring_"], "geometry": ["geo_"], "all": ["app_", "ring_", "geo_"]}


def run_probe(df, families=FAMILIES, folds=5, seed=0):
    """Grouped-CV probe per feature family. Returns metrics dict and per-screen reciprocal ranks."""
    groups = np.array(sorted(df.group.unique()))
    np.random.default_rng(seed).shuffle(groups)
    fold = df.group.map({g: i % folds for i, g in enumerate(groups)})
    out, per = {}, {}
    for name, prefixes in families.items():
        cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
        Z = df.groupby("screen_id")[cols].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6)).fillna(0.0)
        score = pd.Series(0.0, index=df.index)
        for k in range(folds):
            tr, te = fold != k, fold == k
            if not te.any() or df.loc[tr, "is_target"].nunique() < 2:
                continue
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(Z[tr], df.loc[tr, "is_target"])
            score[te] = clf.decision_function(Z[te])
        rows = []
        for sid, g in df.assign(score=score).groupby("screen_id", sort=False):
            m = sample_metrics(g.score.to_numpy(), int(np.argmax(g.is_target.to_numpy())))
            rows.append({"screen_id": sid, "user_id": g.group.iloc[0], "rr": m["rr"], "hit1": m["hit1"], "n": len(g)})
        r = pd.DataFrame(rows)
        ci = user_bootstrap(r, ["rr", "hit1"])
        out[name] = {"n_screens": int(len(r)), "MRR": float(r.rr.mean()), "MRR_CI95": ci["rr"], "Hit@1": float(r.hit1.mean()),
                     "Hit@1_CI95": ci["hit1"], "random_Hit@1": float(np.mean(1.0 / r.n)),
                     "random_MRR": float(np.mean([np.mean(1.0 / np.arange(1, n + 1)) for n in r.n]))}
        per[name] = r
    return out, per
