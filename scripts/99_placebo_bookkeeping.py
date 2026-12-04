"""Exploratory reanalysis (no new model runs): WebLINX placebo DiD on all placebo pairs vs the
patch-swap x placebo intersection, for Qwen3-VL-8B and Qwen2.5-VL-7B, per sample and pooled; and the patch-swap
target-region share on all patch-swap pairs vs the intersection (Qwen3-VL-8B only; the patch swap was run only for it).

Inputs (release/results): e2_500_{qwen3vl8b,qwen25vl7b}.jsonl, e2_ext2_{qwen3vl8b,qwen25vl7b}_s*.jsonl,
e2_placebo_qwen3vl8b_s*.jsonl, e2_ext2_placebo_qwen3vl8b_s*.jsonl, placebo_qwen25vl7b_preds_{first500,ext2}_s*.jsonl,
e2_patchswap_qwen3vl8b_s*.jsonl, e2_ext2_patchswap_qwen3vl8b_s*.jsonl. Scoring as scripts/49, 71, 78c, 85:
A, C1, C2 on their own boxes; patch swap A', C' and the common-box A, C1 on C1's box.
Statistics: sightrec.stats.summarize (demonstration-clustered bootstrap 95% CI, 4,000 resamples; sign-flip p, 10,000).
Output: results/additional_placebo_bookkeeping.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.stats import summarize  # noqa: E402

E2 = {("qwen3vl8b", "first500"): "e2_500_qwen3vl8b.jsonl", ("qwen3vl8b", "ext2"): "e2_ext2_qwen3vl8b_s*.jsonl",
      ("qwen25vl7b", "first500"): "e2_500_qwen25vl7b.jsonl", ("qwen25vl7b", "ext2"): "e2_ext2_qwen25vl7b_s*.jsonl"}
C2F = {("qwen3vl8b", "first500"): "e2_placebo_qwen3vl8b_s*.jsonl", ("qwen3vl8b", "ext2"): "e2_ext2_placebo_qwen3vl8b_s*.jsonl",
       ("qwen25vl7b", "first500"): "placebo_qwen25vl7b_preds_first500_s*.jsonl",
       ("qwen25vl7b", "ext2"): "placebo_qwen25vl7b_preds_ext2_s*.jsonl"}
SW = {"first500": "e2_patchswap_qwen3vl8b_s*.jsonl", "ext2": "e2_ext2_patchswap_qwen3vl8b_s*.jsonl"}
SAMPLES = ["first500", "ext2"]


def read(pattern):
    fs = sorted(glob.glob(str(RESULTS / pattern)))
    assert fs, pattern
    return pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in fs])


def hit(px, py, b):
    return float(px is not None and px == px and b[0] <= px <= b[2] and b[1] <= py <= b[3])


def S(d, g):
    return summarize(np.asarray(d, float), np.asarray(g), equiv=False)


def load_e2(pattern):
    e = read(pattern).drop_duplicates(["screen_id", "screen"])
    A = e[e.screen == "action"].set_index("screen_id")
    C = e[e.screen == "control"].set_index("screen_id")
    d = A[["group", "px", "py", "hit"]].join(C[["px", "py", "hit"]], rsuffix="_c", how="inner")
    d["A"], d["C1"] = d.hit.astype(float), d.hit_c.astype(float)
    return d


def load_c2(pattern):
    pl = read(pattern).drop_duplicates("screen_id").set_index("screen_id")
    return pl.hit.astype(float).rename("C2")


def load_sw(pattern):
    sw = read(pattern).drop_duplicates(["screen_id", "screen"])
    out = {}
    for r in sw.itertuples():
        k = {"action_with_earlier_patch": "Ap", "earlier_with_action_patch": "Cp"}[r.screen]
        out.setdefault(r.screen_id, {"box_earlier": r.box_earlier})[k] = hit(r.px, r.py, r.box_earlier)
    return pd.DataFrame.from_dict(out, orient="index").dropna()


def placebo_block(d):
    g = d.group
    return {"n_pairs": int(len(d)), "n_demos": int(g.nunique()), "hit_rates": {k: float(d[k].mean()) for k in ["A", "C1", "C2"]},
            "A_minus_C1": S(d.A - d.C1, g), "C1_minus_C2": S(d.C1 - d.C2, g), "DiD": S((d.A - d.C1) - (d.C1 - d.C2), g)}


def swap_block(d):
    g = d.group
    A_E = np.array([hit(x, y, b) for x, y, b in zip(d.px, d.py, d.box_earlier)])
    C1_E = np.array([hit(x, y, b) for x, y, b in zip(d.px_c, d.py_c, d.box_earlier)])
    tot, tr, rem = S(A_E - C1_E, g), S(d.Cp - C1_E, g), S(A_E - d.Ap, g)
    return {"n_pairs": int(len(d)), "n_demos": int(g.nunique()),
            "hit_rates": {"A_E": float(A_E.mean()), "C1_E": float(C1_E.mean()), "Ap": float(d.Ap.mean()), "Cp": float(d.Cp.mean())},
            "total_A_minus_C1_common_box": tot, "target_region_Cp_minus_C1": tr, "remainder_A_minus_Ap": rem,
            "target_region_share_of_total": tr["mean"] / tot["mean"] if tot["mean"] else None}


def main():
    sw = {s: load_sw(SW[s]) for s in SAMPLES}
    e8 = {s: load_e2(E2[("qwen3vl8b", s)]) for s in SAMPLES}
    pl8 = {s: load_c2(C2F[("qwen3vl8b", s)]) for s in SAMPLES}
    # intersection = Qwen3-VL-8B pairs with patch swap, placebo, and A/C1 (as scripts/71, 78c, 85)
    inter = {s: sorted(set(sw[s].index) & set(pl8[s].index) & set(e8[s].index)) for s in SAMPLES}
    res = {"label": "exploratory bookkeeping (existing per-pair predictions; no new model runs)",
           "sets": {s: {"placebo_pairs": int(len(pl8[s])), "patch_swap_pairs": int(len(sw[s])), "intersection": len(inter[s])}
                    for s in SAMPLES},
           "placebo": {}, "patch_swap_qwen3vl8b": {}}
    for m in ["qwen3vl8b", "qwen25vl7b"]:
        D = {}
        for s in SAMPLES:
            e = e8[s] if m == "qwen3vl8b" else load_e2(E2[(m, s)])
            c2 = load_c2(C2F[(m, s)])
            assert set(c2.index) == set(pl8[s].index), (m, s)
            d = e[["group", "A", "C1"]].join(c2, how="inner")
            assert len(d) == len(c2), (m, s, len(d), len(c2))
            D[s] = d.assign(sample=s)
        allp = pd.concat([D[s] for s in SAMPLES])
        intp = pd.concat([D[s].loc[inter[s]] for s in SAMPLES])
        res["placebo"][m] = {
            "all_placebo_pairs": {"first500": placebo_block(D["first500"]), "ext2": placebo_block(D["ext2"]), "pooled": placebo_block(allp)},
            "intersection": {"first500": placebo_block(D["first500"].loc[inter["first500"]]),
                             "ext2": placebo_block(D["ext2"].loc[inter["ext2"]]), "pooled": placebo_block(intp)},
            "placebo_not_in_intersection_pooled": placebo_block(allp[~allp.index.isin(intp.index)])}
    for label, pick in [("all_patch_swap_pairs", lambda s: sw[s].index), ("intersection", lambda s: inter[s])]:
        blocks = {}
        for s in SAMPLES:
            ids = [i for i in pick(s) if i in e8[s].index]
            blocks[s] = e8[s].loc[ids].join(sw[s][["Ap", "Cp", "box_earlier"]], how="inner")
        res["patch_swap_qwen3vl8b"][label] = {"first500": swap_block(blocks["first500"]), "ext2": swap_block(blocks["ext2"]),
                                             "pooled": swap_block(pd.concat([blocks["first500"], blocks["ext2"]]))}
    # cross-check against the released Qwen2.5-VL-7B per-pair file
    pp = pd.DataFrame([json.loads(l) for l in open(RESULTS / "placebo_qwen25vl7b_per_pair.jsonl")]).set_index("screen_id")
    ip = set(inter["first500"]) | set(inter["ext2"])
    res["check_qwen25vl7b_per_pair_file"] = {"n": int(len(pp)), "in_common_flag_matches": bool(set(pp.index[pp.in_qwen3vl8b_common_set]) == ip)}
    json.dump(res, open(RESULTS / "additional_placebo_bookkeeping.json", "w"), indent=1)

    def f(v):
        return f"{v['mean']:+.3f} [{v['CI95'][0]:+.3f}, {v['CI95'][1]:+.3f}] p={v['perm_p']:.4f}"
    print("sets", res["sets"], res["check_qwen25vl7b_per_pair_file"])
    for m, r in res["placebo"].items():
        for st in ["all_placebo_pairs", "intersection"]:
            for s, b in r[st].items():
                print(f"{m:10s} {st:18s} {s:8s} n={b['n_pairs']:5d} demos={b['n_demos']:3d} | A-C1 {f(b['A_minus_C1'])} | C1-C2 {f(b['C1_minus_C2'])} | DiD {f(b['DiD'])}")
        b = r["placebo_not_in_intersection_pooled"]
        print(f"{m:10s} placebo-not-in-intersection pooled n={b['n_pairs']} | A-C1 {f(b['A_minus_C1'])} | C1-C2 {f(b['C1_minus_C2'])} | DiD {f(b['DiD'])}")
    for st, r in res["patch_swap_qwen3vl8b"].items():
        for s, b in r.items():
            print(f"swap {st:20s} {s:8s} n={b['n_pairs']:5d} total {f(b['total_A_minus_C1_common_box'])} | C'-C1 {f(b['target_region_Cp_minus_C1'])} | share {b['target_region_share_of_total']:.3f}")


if __name__ == "__main__":
    main()
