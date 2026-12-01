"""AdSERP step 3: paired appearance probe, action-time vs control frame (the registered plan (paper, Section 5.8) Sections 4-6).

Features: leakprobe families (appearance 21, ring 21, geometry 5) computed with exclusion masks
(95_adserp_common.masked_features / masked_ring_features; identical to leakprobe when nothing is excluded).
Probe: within-screen standardization, L2 logistic regression C=1, 5-fold CV grouped by participant, fold seed 0, the two
sets fit separately with the same folds (as 63_probe_inference.py). Paired difference action - control with participant
cluster bootstrap (stats.boot_ci), participant sign-flip p (stats.signflip_p) and within-pair label-swap permutation.
Output: results/adserp_probe.json, results/adserp_probe_per_pair.csv
Run: PYTHONPATH=src python scripts/95_adserp_probe.py [--perm 2000] [--perm2 1000] [--procs 24]
"""
import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "src")
from sightrec import stats  # noqa: E402
from sightrec.paths import RESULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

FAMS = {"app+ring": ["app_", "ring_"], "appearance": ["app_"], "geometry": ["geo_"]}
FEAT_CACHE = C.PROC / "features.pkl"


def touches(raw, box, pad=4, min_px=5):
    x0, y0, x1, y1 = box
    H, W = raw.shape
    sub = raw[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    return int(sub.sum()) >= min_px


def trial_features(trial):
    """Per frame tag and mask variant: list of per-candidate feature rows (visible candidates only)."""
    r = json.loads((C.PROC / "records" / f"{trial}.json").read_text())
    out = {"trial": trial, "participant": r["participant"], "target": r["target"], "maskable": r["maskable"], "rows": [], "touch": {}}
    c = r["overlay_colour"]
    for tag in ("act", "act1", "ctl", "clean"):
        img = np.asarray(Image.open(C.PROC / "frames" / f"{trial}_{tag}.png").convert("RGB"))
        boxes = r["boxes"][tag]
        variants = {"none": None}
        if tag != "clean" and r["maskable"]:
            raw = C.overlay_raw(img, c)
            full = C.overlay_full(raw)
            cu = r["cursor"][tag]
            curm = C.cursor_footprint(cu["xs"], cu["ys"])
            variants["overlay"] = full
            variants["overlay+cursor"] = full | curm
            out["touch"][tag] = {"any": any(touches(raw, b["box"]) for b in boxes if b["visible"]),
                                 "target": touches(raw, boxes[r["target"]]["box"])}
        for vname, ex in variants.items():
            for k, b in enumerate(boxes):
                if not b["visible"]:
                    continue
                app, keep = C.masked_features(img, b["box"], ex)
                ring = C.masked_ring_features(img, b["box"], ex)
                geo = C.geometry(b["box"])
                row = {"tag": tag, "variant": vname, "cand": k, "is_target": int(k == r["target"]), "keep": keep}
                row.update({f"app_{i}": float(v) for i, v in enumerate(app)})
                row.update({f"ring_{i}": float(v) for i, v in enumerate(ring)})
                row.update({f"geo_{i}": float(v) for i, v in enumerate(geo)})
                out["rows"].append(row)
    out["reg_ok_act1"] = r["reg_ok_act1"]
    return out


def build_features(trials, procs):
    if FEAT_CACHE.exists():
        return pd.read_pickle(FEAT_CACHE)
    recs, meta = [], []
    with Pool(procs) as p:
        for o in p.imap_unordered(trial_features, trials, chunksize=4):
            for row in o["rows"]:
                row.update(trial=o["trial"], participant=o["participant"])
                recs.append(row)
            meta.append({"trial": o["trial"], "participant": o["participant"], "maskable": o["maskable"], "reg_ok_act1": o["reg_ok_act1"],
                         **{f"touch_{t}_{k}": v for t, d in o["touch"].items() for k, v in d.items()}})
    df = pd.DataFrame(recs)
    df.attrs["meta"] = meta
    pd.to_pickle((df, pd.DataFrame(meta)), FEAT_CACHE)
    return df, pd.DataFrame(meta)


# ---------------- probe (same protocol as 63_probe_inference.py) ----------------
class Blocks:
    def __init__(self, frames_by_set, prefixes):
        self.Z, self.y, self.blocks = [], [], {}
        off = 0
        for setname, df in frames_by_set.items():
            df = df.reset_index(drop=True)
            cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
            Z = df.groupby("trial", sort=False)[cols].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6)).fillna(0.0).to_numpy()
            self.Z.append(Z)
            self.y.append(df.is_target.to_numpy())
            for sid, g in df.groupby("trial", sort=False):
                idx = g.index.to_numpy()
                self.blocks[(setname, sid)] = (off + idx.min(), off + idx.max() + 1, g.participant.iloc[0])
            off += len(df)
        self.Z, self.y = np.vstack(self.Z), np.concatenate(self.y)


def rr_hit(scores, t):
    st = scores[t]
    higher, ties = int((scores > st).sum()), int((scores == st).sum())
    pos = higher + 1 + np.arange(ties)
    return float(np.mean(1.0 / pos)), float(np.mean(pos <= 1))


def fit_eval(B, keys, seed=0, folds=5):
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
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(B.Z[tr], B.y[tr])
        for i in te:
            score[i] = clf.decision_function(B.Z[rows[i]])
    out = np.array([rr_hit(score[i], int(np.argmax(B.y[rows[i]]))) for i in range(len(keys))])
    n = np.array([len(r) for r in rows])
    return out[:, 0], out[:, 1], n


def paired(B, sids, swap, sets):
    ka = [(sets[1] if s else sets[0], sid) for sid, s in zip(sids, swap)]
    kc = [(sets[0] if s else sets[1], sid) for sid, s in zip(sids, swap)]
    ra, ha, _ = fit_eval(B, ka)
    rc, hc, _ = fit_eval(B, kc)
    return ha.mean() - hc.mean(), ra.mean() - rc.mean()


_W = {}


def _perm_worker(args):
    key, i = args
    B, sids, sets = _W[key]
    swap = np.random.default_rng(10_000 + i).random(len(sids)) < 0.5
    return paired(B, sids, swap, sets)


def null_summary(obs, null):
    null = np.asarray(null)
    return {"observed": float(obs), "B": int(len(null)), "p_two_sided": float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (1 + len(null))),
            "null_q": [float(x) for x in np.quantile(null, [0.025, 0.5, 0.975])]}


def analyse(name, fa, fc, fams, procs, labels=("act", "ctl")):
    """fa, fc: feature rows of the two sets (one screen per trial); paired over trials present in both."""
    common = sorted(set(fa.trial) & set(fc.trial))
    fa, fc = fa[fa.trial.isin(common)], fc[fc.trial.isin(common)]
    # each screen needs its target among visible candidates and >= 3 candidates
    ok = []
    for t in common:
        ga, gc = fa[fa.trial == t], fc[fc.trial == t]
        if ga.is_target.sum() == 1 and gc.is_target.sum() == 1 and len(ga) >= 3 and len(gc) >= 3:
            ok.append(t)
    fa, fc = fa[fa.trial.isin(ok)].sort_values(["trial", "cand"]), fc[fc.trial.isin(ok)].sort_values(["trial", "cand"])
    res = {"n_pairs": len(ok), "n_participants": int(fa.participant.nunique()),
           "mean_candidates": {labels[0]: float(fa.groupby("trial").size().mean()), labels[1]: float(fc.groupby("trial").size().mean())}, "families": {}}
    per = []
    users = fa.groupby("trial").participant.first().loc[ok].to_numpy()
    for fam, perm_b in fams.items():
        B = Blocks({"a": fa, "c": fc}, FAMS[fam])
        ra, ha, na = fit_eval(B, [("a", s) for s in ok])
        rc, hc, nc = fit_eval(B, [("c", s) for s in ok])
        r = {labels[0]: {"Hit@1": float(ha.mean()), "MRR": float(ra.mean()), "chance_Hit@1": float(np.mean(1 / na)),
                         "chance_MRR": float(np.mean([np.mean(1 / np.arange(1, n + 1)) for n in na]))},
             labels[1]: {"Hit@1": float(hc.mean()), "MRR": float(rc.mean()), "chance_Hit@1": float(np.mean(1 / nc)),
                         "chance_MRR": float(np.mean([np.mean(1 / np.arange(1, n + 1)) for n in nc]))},
             "d_MRR": stats.summarize(ra - rc, users), "d_Hit@1": stats.summarize(ha - hc, users)}
        if perm_b:
            key = (name, fam)
            _W[key] = (B, ok, ("a", "c"))
            with Pool(procs) as p:
                null = np.array(p.map(_perm_worker, [(key, i) for i in range(perm_b)], chunksize=5))
            r["within_pair_permutation"] = {"d_Hit@1": null_summary(ha.mean() - hc.mean(), null[:, 0]),
                                            "d_MRR": null_summary(ra.mean() - rc.mean(), null[:, 1])}
            del _W[key]
        res["families"][fam] = r
        per.append(pd.DataFrame({"analysis": name, "family": fam, "trial": ok, "participant": users, "rr_a": ra, "rr_c": rc, "hit_a": ha, "hit_c": hc,
                                 "n_a": na, "n_c": nc}))
        print(f"[{name}] {fam:10s} n={len(ok)} {labels[0]} MRR {ra.mean():.3f} Hit {ha.mean():.3f} | {labels[1]} MRR {rc.mean():.3f} Hit {hc.mean():.3f} | "
              f"dMRR {r['d_MRR']['mean']:+.3f} {np.round(r['d_MRR']['CI95'], 3)} dHit {r['d_Hit@1']['mean']:+.3f} {np.round(r['d_Hit@1']['CI95'], 3)}"
              + (f" perm p MRR {r['within_pair_permutation']['d_MRR']['p_two_sided']:.4f} Hit {r['within_pair_permutation']['d_Hit@1']['p_two_sided']:.4f}" if perm_b else ""),
              flush=True)
    return res, pd.concat(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--perm2", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--status", default="frames_status.jsonl")
    a = ap.parse_args()
    st = [json.loads(l) for l in open(C.PROC / a.status)]
    trials = sorted(s["trial"] for s in st if s["status"] == "ok")
    df, meta = build_features(trials, a.procs)
    meta = meta.set_index("trial")
    mk = set(meta.index[meta.maskable])
    sel = lambda tag, var, ts: df[(df.tag == tag) & (df.variant == var) & (df.trial.isin(ts))]  # noqa: E731
    out = {"plan": "the registered plan (paper, Section 5.8) (pre-registered 2026-12-01)", "n_eligible": len(trials), "n_maskable": len(mk), "analyses": {}}
    pers = []
    P, P2 = a.perm, a.perm2
    # primary: maskable, overlay mask
    specs = [
        ("primary", "act", "ctl", "overlay", mk, {"app+ring": P, "appearance": P, "geometry": P}),
        ("S1_maskable_nomask", "act", "ctl", "none", mk, {"app+ring": P2, "appearance": 0, "geometry": 0}),
        ("S2_overlay+cursor_masked", "act", "ctl", "overlay+cursor", mk, {"app+ring": P2, "appearance": 0, "geometry": 0}),
    ]
    free_any = {t for t in mk if not meta.loc[t, "touch_act_any"] and not meta.loc[t, "touch_ctl_any"]}
    free_tgt = {t for t in mk if not meta.loc[t, "touch_act_target"] and not meta.loc[t, "touch_ctl_target"]}
    specs += [
        ("S3_overlay_free_all_candidates", "act", "ctl", "overlay", free_any, {"app+ring": P2, "appearance": 0, "geometry": 0}),
        ("S3b_overlay_free_target", "act", "ctl", "overlay", free_tgt, {"app+ring": P2, "appearance": 0, "geometry": 0}),
        ("S4_all_nomask", "act", "ctl", "none", set(trials), {"app+ring": P2, "appearance": 0, "geometry": 0}),
        ("S5_actplus1", "act1", "ctl", "overlay", {t for t in mk if meta.loc[t, "reg_ok_act1"]}, {"app+ring": P2, "appearance": 0, "geometry": 0}),
    ]
    for name, ta, tc, var, ts, fams in specs:
        res, per = analyse(name, sel(ta, var, ts), sel(tc, var, ts), fams, a.procs)
        res.update(frames=[ta, tc], mask=var)
        out["analyses"][name] = res
        pers.append(per)
    # S6: shared candidates only, primary masking
    fa, fc = sel("act", "overlay", mk), sel("ctl", "overlay", mk)
    shared = fa[["trial", "cand"]].merge(fc[["trial", "cand"]], on=["trial", "cand"])
    fa6, fc6 = fa.merge(shared, on=["trial", "cand"]), fc.merge(shared, on=["trial", "cand"])
    res, per = analyse("S6_shared_candidates", fa6, fc6, {"app+ring": P2, "appearance": 0, "geometry": 0}, a.procs)
    res.update(frames=["act", "ctl"], mask="overlay")
    out["analyses"]["S6_shared_candidates"] = res
    pers.append(per)
    # (b) regime contrast: action frame vs clean screenshot crop, same candidates (those visible in both)
    for name, var, ts in (("b_regime_action_vs_clean_all_nomask", "none", set(trials)), ("b_regime_action_vs_clean_maskable_masked", "overlay", mk)):
        fa = sel("act", var, ts)
        fcl = sel("clean", "none", ts)
        shared = fa[["trial", "cand"]].merge(fcl[["trial", "cand"]], on=["trial", "cand"])
        res, per = analyse(name, fa.merge(shared, on=["trial", "cand"]), fcl.merge(shared, on=["trial", "cand"]),
                           {"app+ring": P2, "appearance": 0, "geometry": P2}, a.procs, labels=("act", "clean"))
        res.update(frames=["act", "clean"], mask=var)
        out["analyses"][name] = res
        pers.append(per)
    json.dump(out, open(RESULTS / "adserp_probe.json", "w"), indent=1)
    pd.concat(pers).to_csv(RESULTS / "adserp_probe_per_pair.csv", index=False)


if __name__ == "__main__":
    main()
