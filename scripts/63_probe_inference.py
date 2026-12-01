"""Post-review additional analysis (exploratory): inference for the OPeRA paired appearance probe.

(a) Fold-seed sensitivity: the probe (leakprobe.run_probe protocol: within-screen standardized features, L2 logistic
    regression C=1, 5-fold CV grouped by user) is refit with 50 fold-assignment seeds; mean and spread of the paired
    differences are reported.
(b) Within-pair permutation test: for each of the 137 decisions the "action-time" and "earlier" labels of its two
    screens are swapped with probability 1/2, both probes are refit (fold seed 0) and the paired difference in Hit@1
    and MRR recomputed; two-sided p = (1 + #{|null| >= |observed|}) / (1 + B).
(c) Chance level per set = mean over screens of 1/n_i (n_i = candidates on screen i).
(d) Is pre-action Hit@1 above chance? Within-screen label permutation: the target index on every pre-action screen is
    redrawn uniformly among that screen's candidates and the probe refit (B permutations); one-sided p. Also the cluster
    bootstrap CI of mean(hit1_i - 1/n_i).
(e) Section 3.3 neutralization: click-time screens neutralized with screen.neutralize_hover on per-screen uniform regions
    (task.uniform_regions, as in 06_baselines.py) compared with pre-action screens (raw and neutralized), same probe and
    folds, paired over the 137 decisions; with within-pair permutation test.
WebLINX: not repeated here (handled in a separate analysis).
Output: results/postreview_probe_inference.json
Run from the repository root: PYTHONPATH=src python scripts/63_probe_inference.py [--perm 2000]
"""
import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "src")
from sightrec.paths import ROOT  # noqa: E402
from sightrec.screen import box_appearance_features, neutralize_hover  # noqa: E402
from sightrec.task import uniform_regions, user_bootstrap, visible_candidates  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("geomctl", HERE / "60_geometry_control.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

FAMS = {"appearance": ["app_"], "app+ring": ["app_", "ring_"], "geometry": ["geo_"]}


class Blocks:
    """Screens of both sets stored as row blocks of one standardized feature matrix."""

    def __init__(self, frames_by_set, prefixes):
        self.Z, self.y, self.blocks = [], [], {}
        off = 0
        for setname, df in frames_by_set.items():
            cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
            Z = df.groupby("screen_id", sort=False)[cols].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6)).fillna(0.0).to_numpy()
            self.Z.append(Z)
            self.y.append(df.is_target.to_numpy())
            for sid, g in df.groupby("screen_id", sort=False):
                idx = df.index.get_indexer(g.index)
                self.blocks[(setname, sid)] = (off + idx.min(), off + idx.max() + 1, g.group.iloc[0])
            off += len(df)
        self.Z, self.y = np.vstack(self.Z), np.concatenate(self.y)


def rr_hit(scores, t):
    st = scores[t]
    higher, ties = int((scores > st).sum()), int((scores == st).sum())
    pos = higher + 1 + np.arange(ties)
    return float(np.mean(1.0 / pos)), float(np.mean(pos <= 1))


def fit_eval(B, keys, seed=0, y=None, folds=5):
    """keys: list of (set, screen_id). Grouped CV by user. Returns per-screen arrays (rr, hit1, n, user)."""
    y = B.y if y is None else y
    users = np.array(sorted({B.blocks[k][2] for k in keys}))
    np.random.default_rng(seed).shuffle(users)
    fold_of = {u: i % folds for i, u in enumerate(users)}
    kf = np.array([fold_of[B.blocks[k][2]] for k in keys])
    rows = [np.arange(B.blocks[k][0], B.blocks[k][1]) for k in keys]
    score = {}
    for f in range(folds):
        tr = np.concatenate([r for r, kk in zip(rows, kf) if kk != f])
        te = [i for i in range(len(keys)) if kf[i] == f]
        if not te:
            continue
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(B.Z[tr], y[tr])
        for i in te:
            score[i] = clf.decision_function(B.Z[rows[i]])
    out = np.array([rr_hit(score[i], int(np.argmax(y[rows[i]]))) for i in range(len(keys))])
    n = np.array([len(r) for r in rows])
    return out[:, 0], out[:, 1], n


def paired_stat(B, sids, swap, seed=0, sets=("click", "pre")):
    ka = [(sets[1] if s else sets[0], sid) for sid, s in zip(sids, swap)]
    kc = [(sets[0] if s else sets[1], sid) for sid, s in zip(sids, swap)]
    ra, ha, _ = fit_eval(B, ka, seed)
    rc, hc, _ = fit_eval(B, kc, seed)
    return ha.mean() - hc.mean(), ra.mean() - rc.mean()


_W = {}


def _perm_worker(args):
    fam, sets, i = args
    B, sids = _W[(fam, sets)]
    swap = np.random.default_rng(10_000 + i).random(len(sids)) < 0.5
    return paired_stat(B, sids, swap, 0, sets)


def _label_worker(args):
    fam, i = args
    B, sids = _W[(fam, ("click", "pre"))]
    rng = np.random.default_rng(50_000 + i)
    y = B.y.copy()
    keys = [("pre", s) for s in sids]
    for k in keys:
        a, b, _ = B.blocks[k]
        y[a:b] = 0
        y[a + rng.integers(0, b - a)] = 1
    r, h, _ = fit_eval(B, keys, 0, y)
    return h.mean(), r.mean()


def neutral_frames(pairs):
    out = {"click_raw": [], "click_neut": [], "pre_raw": [], "pre_neut": []}
    for a, c in pairs:
        for tag, s in (("click", a), ("pre", c)):
            img = Image.open(ROOT / s["screenshot_path"]).convert("RGB")
            boxes = uniform_regions(s)
            neut = np.asarray(neutralize_hover(img, list(boxes.values())))
            raw = np.asarray(img)
            for x in visible_candidates(s):
                base = {"screen_id": s["sample_id"], "group": s["user_id"], "is_target": int(x["slug"] == s["observed_choice"])}
                out[f"{tag}_raw"].append({**base, **{f"app_{k}": float(v) for k, v in enumerate(box_appearance_features(raw, boxes[x["slug"]]))}})
                out[f"{tag}_neut"].append({**base, **{f"app_{k}": float(v) for k, v in enumerate(box_appearance_features(neut, boxes[x["slug"]]))}})
    return {k: pd.DataFrame(v) for k, v in out.items()}


def summarize_null(obs, null):
    null = np.asarray(null)
    return {"observed": float(obs), "B": int(len(null)), "p_two_sided": float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (1 + len(null))),
            "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_q": [float(x) for x in np.quantile(null, [0.025, 0.5, 0.975])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    pairs = G.load_pairs()
    fa, fc = [], []
    for a, c in pairs:
        fa += G.screen_rec(a, "ocr_cache", (0.1366, 0.0120))
        fc += G.screen_rec(c, "ocr_cache_prehover", (0.1366, 0.0120))
    frames = {"click": pd.DataFrame(fa).reset_index(drop=True), "pre": pd.DataFrame(fc).reset_index(drop=True)}
    sids = [a["sample_id"] for a, _ in pairs]
    users = np.array([a["user_id"] for a, _ in pairs])
    res = {"label": "post-review additional analysis (exploratory)", "n_pairs": len(sids), "families": {}}
    for fam, pref in FAMS.items():
        B = Blocks(frames, pref)
        _W[(fam, ("click", "pre"))] = (B, sids)
        r = {}
        # (c) observed with seed 0, chance
        ra, ha, na = fit_eval(B, [("click", s) for s in sids], 0)
        rc, hc, nc = fit_eval(B, [("pre", s) for s in sids], 0)
        r["seed0"] = {"click_Hit@1": float(ha.mean()), "pre_Hit@1": float(hc.mean()), "click_MRR": float(ra.mean()), "pre_MRR": float(rc.mean()),
                      "d_Hit@1": float(ha.mean() - hc.mean()), "d_MRR": float(ra.mean() - rc.mean()),
                      "chance_Hit@1_click": float(np.mean(1 / na)), "chance_Hit@1_pre": float(np.mean(1 / nc)),
                      "chance_MRR_click": float(np.mean([np.mean(1 / np.arange(1, n + 1)) for n in na])),
                      "chance_MRR_pre": float(np.mean([np.mean(1 / np.arange(1, n + 1)) for n in nc]))}
        # (d) pre-action above chance: bootstrap of hit1 - 1/n, rr - chance rr
        dd = pd.DataFrame({"user_id": [a["user_id"] for _, a in pairs], "h": hc - 1 / nc,
                           "r": rc - np.array([np.mean(1 / np.arange(1, n + 1)) for n in nc]),
                           "hc": ha - 1 / na})
        ci = user_bootstrap(dd, ["h", "r", "hc"])
        r["pre_minus_chance"] = {"Hit@1": float(dd.h.mean()), "Hit@1_CI95": ci["h"], "MRR": float(dd.r.mean()), "MRR_CI95": ci["r"]}
        r["click_minus_chance"] = {"Hit@1": float(dd.hc.mean()), "Hit@1_CI95": ci["hc"]}
        # (a) fold seeds
        sd = []
        for s in range(args.seeds):
            ra_, ha_, _ = fit_eval(B, [("click", x) for x in sids], s)
            rc_, hc_, _ = fit_eval(B, [("pre", x) for x in sids], s)
            sd.append((ha_.mean(), hc_.mean(), ra_.mean(), rc_.mean()))
        sd = np.array(sd)
        dH, dM = sd[:, 0] - sd[:, 1], sd[:, 2] - sd[:, 3]
        r["fold_seeds"] = {"n_seeds": args.seeds, "click_Hit@1_mean": float(sd[:, 0].mean()), "pre_Hit@1_mean": float(sd[:, 1].mean()),
                           "pre_Hit@1_range": [float(sd[:, 1].min()), float(sd[:, 1].max())], "click_Hit@1_range": [float(sd[:, 0].min()), float(sd[:, 0].max())],
                           "d_Hit@1_mean": float(dH.mean()), "d_Hit@1_sd": float(dH.std(ddof=1)), "d_Hit@1_range": [float(dH.min()), float(dH.max())],
                           "d_MRR_mean": float(dM.mean()), "d_MRR_sd": float(dM.std(ddof=1)), "d_MRR_range": [float(dM.min()), float(dM.max())]}
        # (b) within-pair permutation; (d) label permutation for the pre-action set
        with Pool(args.procs) as p:
            null = np.array(p.map(_perm_worker, [(fam, ("click", "pre"), i) for i in range(args.perm)], chunksize=10))
            lab = np.array(p.map(_label_worker, [(fam, i) for i in range(args.perm)], chunksize=10)) if fam != "geometry" else None
        r["within_pair_permutation"] = {"d_Hit@1": summarize_null(r["seed0"]["d_Hit@1"], null[:, 0]), "d_MRR": summarize_null(r["seed0"]["d_MRR"], null[:, 1])}
        if lab is not None:
            r["pre_label_permutation"] = {"B": int(len(lab)), "observed_Hit@1": r["seed0"]["pre_Hit@1"], "null_Hit@1_mean": float(lab[:, 0].mean()),
                                          "null_Hit@1_q95": float(np.quantile(lab[:, 0], 0.95)),
                                          "p_one_sided_Hit@1": float((1 + (lab[:, 0] >= r["seed0"]["pre_Hit@1"] - 1e-12).sum()) / (1 + len(lab))),
                                          "observed_MRR": r["seed0"]["pre_MRR"], "null_MRR_mean": float(lab[:, 1].mean()),
                                          "p_one_sided_MRR": float((1 + (lab[:, 1] >= r["seed0"]["pre_MRR"] - 1e-12).sum()) / (1 + len(lab)))}
        res["families"][fam] = r
        print(fam, {k: v for k, v in r.items() if k != "within_pair_permutation"}, r["within_pair_permutation"], flush=True)

    # (e) neutralization
    nf = neutral_frames(pairs)
    B = Blocks(nf, ["app_"])
    _W[("neut", ("click_neut", "pre_raw"))] = (B, sids)
    _W[("neut", ("click_neut", "pre_neut"))] = (B, sids)
    _W[("neut", ("click_raw", "pre_raw"))] = (B, sids)
    ne = {}
    per = {}
    for k in nf:
        rr, hh, nn = fit_eval(B, [(k, s) for s in sids], 0)
        per[k] = (rr, hh)
        ne[k] = {"Hit@1": float(hh.mean()), "MRR": float(rr.mean()), "chance_Hit@1": float(np.mean(1 / nn))}
    for a, c in [("click_neut", "pre_raw"), ("click_neut", "pre_neut"), ("click_raw", "pre_raw"), ("click_raw", "click_neut")]:
        dd = pd.DataFrame({"user_id": users, "h": per[a][1] - per[c][1], "r": per[a][0] - per[c][0]})
        ci = user_bootstrap(dd, ["h", "r"])
        e = {"d_Hit@1": float(dd.h.mean()), "d_Hit@1_CI95": ci["h"], "d_MRR": float(dd.r.mean()), "d_MRR_CI95": ci["r"]}
        if (a, c) in [("click_neut", "pre_raw"), ("click_neut", "pre_neut")]:
            with Pool(args.procs) as p:
                null = np.array(p.map(_perm_worker, [("neut", (a, c), i) for i in range(args.perm)], chunksize=10))
            e["within_pair_permutation_Hit@1"] = summarize_null(e["d_Hit@1"], null[:, 0])
            e["within_pair_permutation_MRR"] = summarize_null(e["d_MRR"], null[:, 1])
        ne[f"{a} - {c}"] = e
    res["neutralization_uniform_regions"] = ne
    print(ne)
    G.dump(res, "postreview_probe_inference.json")


if __name__ == "__main__":
    main()
