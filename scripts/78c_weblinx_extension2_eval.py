"""Evaluate the second WebLINX extension (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)).

Inputs (results/): e2_ext2_{qwen3vl8b,qwen25vl7b}_s*.jsonl, e2_ext2_placebo_qwen3vl8b_s*.jsonl, e2_ext2_patchswap_qwen3vl8b_s*.jsonl
(scripts/78b) and, for pooling, the existing per-pair predictions used by scripts/71 (e2_500_*.jsonl, e2_placebo_qwen3vl8b_s*.jsonl,
e2_patchswap_qwen3vl8b_s*.jsonl). All estimates: demonstration-clustered bootstrap 95% CI (sightrec.stats.summarize, 4,000
resamples) and two-sided sign-flip p (10,000 flips). Scoring as in scripts/47, 49 and 71: A, C1, C2 on their own boxes
(placebo, DiD); patch swap A', C' and the common-box A, C1 on C1's box.

  (i)   extension sample alone: A-C1 on all pairs; placebo set C1-C2, A-C1, DiD; patch-swap set A-C1, C'-C1, A-A'
  (ii)  extension common set (pairs with both patch swap and placebo): the scripts/71 decomposition
  (iii) (ii) pooled with the existing 1,375-pair common set
  (iv)  all pairs pooled with the existing 2,628 (A-C1) and the placebo sets pooled with the existing 1,708 pairs
Pre-registered interpretation: pooled DiD (iii) CI lower bound > 0 -> "action-time gain beyond recency";
otherwise "the leak part is not distinguishable from 0".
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

LABEL = "pre-registered second extension sample (the registered plan (paper, Section 5.8)); reported in the paper as an additional analysis"


def hit(px, py, b):
    return float(px is not None and px == px and b[0] <= px <= b[2] and b[1] <= py <= b[3])


def S(d, g):
    d, g = np.asarray(d, float), np.asarray(g)
    return summarize(d, g, equiv=False) if len(d) else None


def read(pattern):
    fs = sorted(glob.glob(str(RESULTS / pattern)))
    return pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in fs]) if fs else pd.DataFrame()


def load_e2(pattern):
    e = read(pattern).drop_duplicates(["screen_id", "screen"])
    A = e[e.screen == "action"].set_index("screen_id")
    C = e[e.screen == "control"].set_index("screen_id")
    d = A[["group", "px", "py", "box", "hit"]].join(C[["px", "py", "box", "hit"]], rsuffix="_c", how="inner")
    d["A"], d["C1"] = d.hit.astype(float), d.hit_c.astype(float)
    return d


def load_placebo(pattern):
    pl = read(pattern).drop_duplicates("screen_id").set_index("screen_id")
    return pl.assign(C2=pl.hit.astype(float))


def load_patchswap(pattern):
    sw = read(pattern).drop_duplicates(["screen_id", "screen"])
    out = {}
    for r in sw.itertuples():
        k = {"action_with_earlier_patch": "Ap", "earlier_with_action_patch": "Cp"}[r.screen]
        out.setdefault(r.screen_id, {"box_earlier": r.box_earlier})[k] = hit(r.px, r.py, r.box_earlier)
    return pd.DataFrame.from_dict(out, orient="index").dropna()


def add_common_box(d):
    d = d.copy()
    d["A_E"] = [hit(x, y, b) for x, y, b in zip(d.px, d.py, d.box_earlier)]
    d["C1_E"] = [hit(x, y, b) for x, y, b in zip(d.px_c, d.py_c, d.box_earlier)]
    return d


def placebo_block(d):
    g = d.group
    return {"n_pairs": int(len(d)), "n_demos": int(g.nunique()), "hit_rates": {k: float(d[k].mean()) for k in ["A", "C1", "C2"]},
            "action_A_minus_C1": S(d.A - d.C1, g), "placebo_C1_minus_C2": S(d.C1 - d.C2, g),
            "DiD_A_minus_C1_minus_C1_minus_C2": S((d.A - d.C1) - (d.C1 - d.C2), g)}


def swap_block(d):
    g = d.group
    out = {"n_pairs": int(len(d)), "n_demos": int(g.nunique()), "hit_rates": {k: float(d[k].mean()) for k in ["A_E", "C1_E", "Ap", "Cp"]},
           "total_A_minus_C1": S(d.A_E - d.C1_E, g), "leak_part_Cp_minus_C1": S(d.Cp - d.C1_E, g), "remainder_A_minus_Ap": S(d.A_E - d.Ap, g)}
    t = out["total_A_minus_C1"]["mean"]
    out["leak_share_of_total"] = out["leak_part_Cp_minus_C1"]["mean"] / t if t else None
    return out


def common_block(d):
    """Same quantities as scripts/71 block()."""
    g = d.group
    out = {"n_pairs": int(len(d)), "n_demos": int(g.nunique()),
           "hit_rates": {k: float(d[k].mean()) for k in ["A", "C1", "A_E", "C1_E", "Ap", "Cp", "C2"]},
           "total_own_boxes_A_minus_C1": S(d.A - d.C1, g),
           "total_common_box_A_minus_C1": S(d.A_E - d.C1_E, g),
           "target_region_Cp_minus_C1": S(d.Cp - d.C1_E, g),
           "remainder_A_minus_Ap": S(d.A_E - d.Ap, g),
           "recency_placebo_C1_minus_C2": S(d.C1 - d.C2, g),
           "DiD_own_boxes": S((d.A - d.C1) - (d.C1 - d.C2), g),
           "DiD_common_box": S((d.A_E - d.C1_E) - (d.C1_E - d.C2), g)}
    t = out["total_common_box_A_minus_C1"]["mean"]
    out["shares_of_common_box_total"] = {"target_region": out["target_region_Cp_minus_C1"]["mean"] / t,
                                         "recency": out["recency_placebo_C1_minus_C2"]["mean"] / t,
                                         "DiD": out["DiD_common_box"]["mean"] / t} if t else None
    return out


def common(e, pl, sw):
    ids = sorted(set(sw.index) & set(pl.index) & set(e.index))
    return add_common_box(e.loc[ids].join(sw[["Ap", "Cp", "box_earlier"]]).join(pl[["C2"]]))


def main():
    new = {"e8": load_e2("e2_ext2_qwen3vl8b_s*.jsonl"), "pl": load_placebo("e2_ext2_placebo_qwen3vl8b_s*.jsonl"),
           "sw": load_patchswap("e2_ext2_patchswap_qwen3vl8b_s*.jsonl")}
    old = {"e8": load_e2("e2_500_qwen3vl8b.jsonl"), "pl": load_placebo("e2_placebo_qwen3vl8b_s*.jsonl"),
           "sw": load_patchswap("e2_patchswap_qwen3vl8b_s*.jsonl")}
    assert not set(new["e8"].group) & set(old["e8"].group), "extension demos overlap the existing 500"
    res = {"label": LABEL, "model": "Qwen/Qwen3-VL-8B-Instruct (sightrec.models.REVISIONS)"}

    # (i) extension sample alone
    e8, pl, sw = new["e8"], new["pl"], new["sw"]
    pj = pl[["C2"]].join(e8, how="inner")
    sj = add_common_box(e8.join(sw[["Ap", "Cp", "box_earlier"]], how="inner"))
    res["i_extension"] = {"next_click_all_pairs": {"n_pairs": int(len(e8)), "n_demos": int(e8.group.nunique()),
                                                   "hit_rates": {"A": float(e8.A.mean()), "C1": float(e8.C1.mean())},
                                                   "A_minus_C1": S(e8.A - e8.C1, e8.group)},
                          "placebo_set": placebo_block(pj), "patch_swap_set": swap_block(sj)}
    # (ii) extension common set
    dn = common(e8, pl, sw)
    res["ii_extension_common_set"] = common_block(dn)
    # (iii) pooled with the existing common set (1,375 pairs)
    do = common(old["e8"], old["pl"], old["sw"])
    res["existing_common_set_n_pairs"] = int(len(do))
    res["iii_pooled_common_set"] = common_block(pd.concat([do, dn]))
    # (iv) pooled all pairs (A-C1) and pooled placebo sets
    eall = pd.concat([old["e8"], e8])
    pall = pd.concat([old["pl"][["C2"]].join(old["e8"], how="inner"), pj])
    res["iv_pooled_all"] = {"next_click_all_pairs": {"n_pairs": int(len(eall)), "n_demos": int(eall.group.nunique()),
                                                     "hit_rates": {"A": float(eall.A.mean()), "C1": float(eall.C1.mean())},
                                                     "A_minus_C1": S(eall.A - eall.C1, eall.group)},
                            "existing_placebo_pairs": int(len(old["pl"][["C2"]].join(old["e8"], how="inner"))),
                            "placebo_set": placebo_block(pall)}
    # Qwen2.5-VL-7B (A vs C1 only), if run
    e7n = load_e2("e2_ext2_qwen25vl7b_s*.jsonl") if glob.glob(str(RESULTS / "e2_ext2_qwen25vl7b_s*.jsonl")) else None
    if e7n is not None and len(e7n):
        e7o = load_e2("e2_500_qwen25vl7b.jsonl")
        e7a = pd.concat([e7o, e7n])
        res["qwen25vl7b_A_minus_C1"] = {
            "extension": {"n_pairs": int(len(e7n)), "n_demos": int(e7n.group.nunique()),
                          "hit_rates": {"A": float(e7n.A.mean()), "C1": float(e7n.C1.mean())}, "A_minus_C1": S(e7n.A - e7n.C1, e7n.group)},
            "pooled_all": {"n_pairs": int(len(e7a)), "n_demos": int(e7a.group.nunique()),
                           "hit_rates": {"A": float(e7a.A.mean()), "C1": float(e7a.C1.mean())}, "A_minus_C1": S(e7a.A - e7a.C1, e7a.group)}}
    did = res["iii_pooled_common_set"]["DiD_own_boxes"]
    res["preregistered_decision_pooled_DiD"] = ("action-time gain beyond recency" if did["CI95"][0] > 0
                                                else "leak part not distinguishable from 0")
    json.dump(res, open(RESULTS / "weblinx_extension2_eval.json", "w"), indent=1)

    def fmt(v):
        return "n/a" if v is None else f"{v['mean']:+.4f} [{v['CI95'][0]:+.4f}, {v['CI95'][1]:+.4f}] p={v['perm_p']:.4f} (n={v['n']}, demos={v['clusters']})"

    def show(name, b):
        print("==", name, {k: v for k, v in b.items() if not isinstance(v, dict)})
        for k, v in b.items():
            if isinstance(v, dict) and "mean" in v:
                print(f"  {k:36s} {fmt(v)}")
            elif isinstance(v, dict) and k == "hit_rates":
                print("  hit", {a: round(x, 4) for a, x in v.items()})
            elif isinstance(v, dict):
                show(name + "/" + k, v)
    for k in ["i_extension", "ii_extension_common_set", "iii_pooled_common_set", "iv_pooled_all", "qwen25vl7b_A_minus_C1"]:
        if k in res:
            show(k, res[k])
    print("decision:", res["preregistered_decision_pooled_DiD"])


if __name__ == "__main__":
    main()
