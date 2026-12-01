#!/usr/bin/env python
"""CUA-Suite: per-rule cursor-near-click rates, McNemar tests, rendering check. Pre-registration: the registered plan (paper, Section 5.8).

Inputs : data/interim/cuasuite_crops/rule_frames.json, release/results/cuasuite_rater2_scores.json,
         data/raw/cuasuite/sample.json
Output : release/results/cuasuite_frame_rules.json
"""
import json, random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(".")
INT = ROOT / "data/interim/cuasuite_crops"
SEED = 20261201
RULES = ["R1", "R1b", "R2", "R3", "R4", "R5", "R4s", "R5s"]
PRIMARY = [("R1", "R2"), ("R1", "R3"), ("R1", "R4"), ("R1", "R5")]
SECONDARY = [("R3", "R4"), ("R3", "R5"), ("R1", "R1b"), ("R1", "R4s"), ("R1", "R5s")]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def mcnemar(a, b):
    b_ = int((a & ~b).sum())
    c_ = int((~a & b).sum())
    p = float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0
    return b_, c_, p


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    rows = json.load(open(INT / "rule_frames.json"))["rows"]
    replaced = json.load(open(INT / "rule_frames.json"))["replaced"]
    S = json.load(open(ROOT / "release/results/cuasuite_rater2_scores.json"))
    sc = S["scores"]
    n = len(rows)
    tasks = [f"{r['app']}|{r['task_id']}" for r in rows]
    assert len(set(tasks)) == n  # one click per task -> task-cluster bootstrap = row bootstrap
    Y = {rule: np.array([sc[f"{r['uid']}#{rule}"] > 0.5 for r in rows]) for rule in RULES}
    rng = np.random.default_rng(SEED)
    B = rng.integers(0, n, size=(2000, n))

    res = dict(prereg="the registered plan (paper, Section 5.8) (2026-12-01)", rater=S["model"], threshold=0.5, n_clicks=n, n_tasks=len(set(tasks)),
               n_apps=len({r["app"] for r in rows}), replaced_undecodable=replaced,
               sample_stats=json.load(open(ROOT / "data/raw/cuasuite/sample.json"))["stats"])
    res["resolution_counts"] = dict(Counter(f"{r['frame_w']}x{r['frame_h']}" for r in rows).most_common())
    res["rules"] = {}
    for rule in RULES:
        y = Y[rule]
        k = int(y.sum())
        boots = y[B].mean(1)
        lead = np.array([r["lead_s"][rule] for r in rows])
        res["rules"][rule] = dict(near=f"{k}/{n}", rate=k / n, wilson95=wilson(k, n),
                                  boot95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                  mean_score=float(np.mean([sc[f"{r['uid']}#{rule}"] for r in rows])),
                                  lead_s_pctl_10_25_50_75_90=np.percentile(lead, [10, 25, 50, 75, 90]).round(3).tolist())
    res["r4_flags"] = dict(Counter(r["r4_info"]["R4"]["flag"] for r in rows))
    res["r4s_flags"] = dict(Counter(r["r4_info"]["R4s"]["flag"] for r in rows))
    res["same_frame_shares"] = {f"{a}=={b}": float(np.mean([r["frames"][a] == r["frames"][b] for r in rows]))
                                for a, b in [("R4", "R5"), ("R4s", "R5s"), ("R3", "R4"), ("R1", "R1b")]}

    def comp(a, b):
        b_, c_, p = mcnemar(Y[a], Y[b])
        d = (Y[a][B].mean(1) - Y[b][B].mean(1))
        return dict(pair=f"{a} vs {b}", rate_a=float(Y[a].mean()), rate_b=float(Y[b].mean()), diff=float(Y[a].mean() - Y[b].mean()),
                    diff_boot95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    a_only=b_, b_only=c_, mcnemar_exact_p=p)
    prim = [comp(a, b) for a, b in PRIMARY]
    for c, h in zip(prim, holm([c["mcnemar_exact_p"] for c in prim])):
        c["holm_p"] = h
    res["primary_tests"] = prim
    res["secondary_tests"] = [comp(a, b) for a, b in SECONDARY]

    # rendering check subset: identical draw to 90_cuasuite_frames.py blind (Random(SEED+1).sample(rows, 100))
    sub = random.Random(SEED + 1).sample(rows, 100)
    idx = {r["uid"]: i for i, r in enumerate(rows)}
    ii = np.array([idx[r["uid"]] for r in sub])
    a, b = Y["R1"][ii], Y["R3"][ii]
    b_, c_, p = mcnemar(a, b)
    res["rendering_check_100"] = dict(R1_rendered=f"{int(a.sum())}/100", R1_rate=float(a.mean()), R1_wilson95=wilson(int(a.sum()), 100),
                                      R3_near=f"{int(b.sum())}/100", R3_rate=float(b.mean()), R3_wilson95=wilson(int(b.sum()), 100),
                                      R1_only=b_, R3_only=c_, mcnemar_exact_p=p,
                                      note="rater 2 on the same 200 crops saved blinded in data/interim/cuasuite_crops/blind/")
    # EXPLORATORY (not pre-registered): rates among clicks whose R1 crop is judged rendered (conditional on rendering)
    m = Y["R1"]
    res["EXPLORATORY_not_preregistered_conditional_on_R1_near"] = {rule: f"{int(Y[rule][m].sum())}/{int(m.sum())}" for rule in RULES}
    out = ROOT / "release/results/cuasuite_frame_rules.json"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
