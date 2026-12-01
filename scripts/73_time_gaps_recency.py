"""Post-review additional analysis (exploratory): elapsed time between the screens and the linear-recency assumption of the placebo.

Gap g1 = ts(A) - ts(C1), g2 = ts(C1) - ts(C2), from the replay timestamps (seconds from recording start) of the browser events the
screenshots are attached to; the exact capture time of each screenshot is not released. Events between the screens are counted from
the replay (browser events and chat utterances). Some gaps are negative because replay order and timestamps are not always consistent
(asynchronous logging; WebLINX App. A.5); those pairs are counted and excluded from the gap regressions.
Analyses (Qwen3-VL-8B for the placebo; both models for A - C1):
  distributions (median, IQR) of g1 (all 2,628 pairs) and of g1, g2 on the 1,708 placebo pairs;
  A - C1 and C1 - C2 by quartile of their own gap and by number of intervening replay events;
  OLS of the per-pair hit difference on log(1 + gap), with demonstration-level cluster bootstrap CIs for the coefficients;
  pooled model on the placebo pairs, stacking the two contrasts:  y = a*[action contrast] + b*log(1+gap) (+ c), so that the recency
  term scales with elapsed time instead of being one constant per screen step; a = action-specific excess (leak-attributable under
  this model). Without c, recency is forced to 0 at gap 0.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
rng = np.random.default_rng(1)


def q(x):
    x = pd.Series(x).dropna()
    return {"n": int(len(x)), "median": float(x.median()), "q25": float(x.quantile(.25)), "q75": float(x.quantile(.75)),
            "share_negative": float((x < 0).mean()), "share_le_1s": float((x <= 1).mean()), "share_gt_60s": float((x > 60).mean())}


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def boot_coef(df, cols, y, nb=2000):
    """Cluster bootstrap (demonstration) of OLS coefficients; df has columns group, cols, y."""
    X, Y = df[cols].to_numpy(float), df[y].to_numpy(float)
    est = ols(X, Y)
    groups = df.group.to_numpy()
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    bs = []
    for _ in range(nb):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(ols(X[pick], Y[pick]))
    bs = np.array(bs)
    return {c: {"coef": float(est[i]), "CI95": [float(np.quantile(bs[:, i], .025)), float(np.quantile(bs[:, i], .975))]} for i, c in enumerate(cols)}


m = rc.pair_meta()
m["g1"] = m.ts_A - m.ts_C1
m["g2"] = m.ts_C1 - m.ts_C2
m["k1"] = m.between_C1_A.map(len)
m["k2"] = m.between_C2_C1.map(lambda v: len(v) if isinstance(v, list) else np.nan)
res = {"label": rc.LABEL, "gaps_seconds": {"g1_all_pairs": q(m.g1), "g1_placebo_pairs": q(m.g1[m.ts_C2.notna()]), "g2_placebo_pairs": q(m.g2),
                                           "events_between_C1_A_all": q(m.k1), "events_between_C2_C1": q(m.k2)}}
pl = rc.load_placebo()
for model in ["qwen3vl8b", "qwen25vl7b"]:
    e = rc.load_e2(model)[["group", "A", "C1"]].join(m[["g1", "g2", "k1", "k2"]])
    e["dA"] = e.A - e.C1
    r = {}
    ok = e[e.g1 >= 0].copy()
    ok["bin"] = pd.qcut(ok.g1, 4)
    r["A_minus_C1_by_g1_quartile"] = {str(k): {"n": int(len(g)), "median_gap": float(g.g1.median()), "diff": rc.S(g.dA, g.group)} for k, g in ok.groupby("bin", observed=True)}
    e["kbin"] = pd.cut(e.k1, [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"])
    r["A_minus_C1_by_events_between"] = {str(k): {"n": int(len(g)), "diff": rc.S(g.dA, g.group)} for k, g in e.groupby("kbin", observed=True)}
    ok["lg"], ok["one"] = np.log1p(ok.g1), 1.0
    r["A_minus_C1_on_log1p_gap"] = boot_coef(ok, ["one", "lg"], "dA")
    r["n_negative_gap_excluded"] = int((e.g1 < 0).sum())
    if model == "qwen3vl8b":
        p = e.join(pl[["C2"]], how="inner")
        p["dP"] = p.C1 - p.C2
        r["placebo_pairs"] = int(len(p))
        okp = p[(p.g2 >= 0) & (p.g1 >= 0)].copy()
        r["placebo_pairs_nonnegative_gaps"] = int(len(okp))
        okp["bin"] = pd.qcut(okp.g2, 4)
        r["C1_minus_C2_by_g2_quartile"] = {str(k): {"n": int(len(g)), "median_gap": float(g.g2.median()), "diff": rc.S(g.dP, g.group)} for k, g in okp.groupby("bin", observed=True)}
        p["kbin2"] = pd.cut(p.k2, [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"])
        r["C1_minus_C2_by_events_between"] = {str(k): {"n": int(len(g)), "diff": rc.S(g.dP, g.group)} for k, g in p.groupby("kbin2", observed=True)}
        okp["lg2"], okp["one"] = np.log1p(okp.g2), 1.0
        r["C1_minus_C2_on_log1p_gap"] = boot_coef(okp, ["one", "lg2"], "dP")
        r["median_log1p_gap"] = {"g1": float(np.log1p(okp.g1).median()), "g2": float(np.log1p(okp.g2).median())}
        r["paired_gap_ratio_g1_over_g2_median"] = float((okp.g1 / okp.g2.replace(0, np.nan)).median())
        st = pd.concat([pd.DataFrame({"group": okp.group, "y": okp.dA, "act": 1.0, "lg": np.log1p(okp.g1), "one": 1.0}),
                        pd.DataFrame({"group": okp.group, "y": okp.dP, "act": 0.0, "lg": np.log1p(okp.g2), "one": 1.0})])
        r["pooled_no_intercept_y_on_act_and_log1p_gap"] = boot_coef(st, ["act", "lg"], "y")
        r["pooled_with_intercept"] = boot_coef(st, ["act", "lg", "one"], "y")
        r["linear_recency_DiD_same_pairs"] = rc.S(okp.dA - okp.dP, okp.group)
        # placebo restricted to pairs whose C2->C1 gap is at least as long as the C1->A gap (recency can't be larger for A-C1 under monotone recency)
        sub = okp[okp.g2 >= okp.g1]
        r["DiD_pairs_g2_ge_g1"] = {"n": int(len(sub)), "action": rc.S(sub.dA, sub.group), "placebo": rc.S(sub.dP, sub.group), "DiD": rc.S(sub.dA - sub.dP, sub.group)}
    res[model] = r
json.dump(res, open(rc.RESULTS / "73_time_gaps_recency.json", "w"), indent=1, default=str)
print(json.dumps(res["gaps_seconds"], indent=0))
for model in ["qwen3vl8b", "qwen25vl7b"]:
    r = res[model]
    print("==", model)
    for k, v in r.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(f"  {k:42s} {kk:22s}", rc.fmt(vv["diff"]) if isinstance(vv, dict) and "diff" in vv else (rc.fmt(vv) if isinstance(vv, dict) and "mean" in vv else vv))
        else:
            print(" ", k, v)
