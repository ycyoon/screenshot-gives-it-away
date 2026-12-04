"""AdSERP placebo and union masking (the registered plan, 2026-12-04), step 3: comparisons.

Per-trial reciprocal rank (rr) and Hit@1 of the clicked result (sightrec.task.sample_metrics, expected under ties).
Comparisons (paired within trials; participant-cluster bootstrap 95% CI, 4,000 resamples; two-sided participant-level
sign-flip p, 10,000; sightrec.stats.summarize):
  placebo  C1 - C2
  gain     A - C1
  DiD      (A - C1) - (C1 - C2) = A - 2 C1 + C2   (per trial)
for: released frames (trials with C2), u3 union masks (maskable trials with C2; REGISTERED masked variant), the released
frames on the same u3 trials (reference), u2 union masks A - C1 (all maskable trials), and exploratory cursor + status-bar
only masks (cb3 on trials with C2; cb2 A - C1 on all 1,772).
Registered interpretation: if the masked variant's A - C1 and DiD both have 95% CI lower bound > 0 -> "an action-time
gain beyond recency remains with cursor and status bar masked".
Inputs: release/results/adserp_case_scores_8b_s*.jsonl (T_act_raw, T_ctl_raw reused), additional_adserp_placebo_scores_*.jsonl
Output: release/results/additional_adserp_placebo.json, additional_adserp_placebo_per_trial.csv
Run (project root): PYTHONPATH=release/src python release/scripts/99_adserp_placebo_eval.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec import stats  # noqa: E402
from sightrec.task import sample_metrics  # noqa: E402

RES = Path("release/results")
ITEMS = Path("data/processed/adserp/placebo/items.jsonl")


def load():
    recs = []
    for f in sorted(glob.glob(str(RES / "adserp_case_scores_8b_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            if r["condition"] in ("T_act_raw", "T_ctl_raw"):
                r["condition"] = {"T_act_raw": "T_act_raw", "T_ctl_raw": "T_c1_raw"}[r["condition"]]
                recs.append(r)
    for f in sorted(glob.glob(str(RES / "additional_adserp_placebo_scores_*.jsonl"))):
        recs += [json.loads(l) for l in open(f)]
    rows = []
    for r in recs:
        m = sample_metrics(r["scores"], r["letters"].index(r["target"]))
        rows.append({"trial": r["trial"], "participant": r["participant"], "condition": r["condition"],
                     "rr": m["rr"], "hit1": m["hit1"], "letter_mass": r["letter_mass"], "scores": r["scores"]})
    return pd.DataFrame(rows).drop_duplicates(["trial", "condition"])


def wide(df, metric):
    return df.pivot(index="trial", columns="condition", values=metric)


def contrast(W, part, trials, expr):
    """expr: dict condition -> coefficient."""
    sub = W.loc[sorted(trials)]
    sub = sub[[c for c in expr]].dropna()
    d = sum(coef * sub[c] for c, coef in expr.items())
    return stats.summarize(d.to_numpy(), part.loc[sub.index].to_numpy())


def block(Wr, Wh, part, trials, a, c1, c2=None):
    out = {"n_trials": len(trials), "conditions": {}}
    conds = [a, c1] + ([c2] if c2 else [])
    for c in conds:
        out["conditions"][c] = {"MRR": float(Wr.loc[sorted(trials), c].mean()), "Hit@1": float(Wh.loc[sorted(trials), c].mean()),
                                "n": int(Wr.loc[sorted(trials), c].notna().sum())}
    specs = {"gain_A_minus_C1": {a: 1, c1: -1}}
    if c2:
        specs["placebo_C1_minus_C2"] = {c1: 1, c2: -1}
        specs["DiD_(A-C1)-(C1-C2)"] = {a: 1, c1: -2, c2: 1}
    for name, e in specs.items():
        out[name] = {"MRR": contrast(Wr, part, trials, e), "Hit@1": contrast(Wh, part, trials, e)}
    return out


def main():
    items = {json.loads(l)["trial"]: json.loads(l) for l in open(ITEMS)}
    df = load()
    df = df[df.trial.isin(items)]
    part = pd.Series({t: it["participant"] for t, it in items.items()})
    Wr, Wh = wide(df, "rr"), wide(df, "hit1")
    have_c2 = {t for t, it in items.items() if it["c2"] is not None}
    mk = {t for t, it in items.items() if it["maskable"]}
    counts = df.groupby("condition").trial.nunique().to_dict()
    expected = {"T_act_raw": len(items), "T_c1_raw": len(items), "T_c2_raw": len(have_c2),
                "T_act_u3": len(have_c2 & mk), "T_c1_u3": len(have_c2 & mk), "T_c2_u3": len(have_c2 & mk),
                "T_act_u2": len(mk), "T_c1_u2": len(mk),
                "T_act_cb3": len(have_c2), "T_c1_cb3": len(have_c2), "T_c2_cb3": len(have_c2),
                "T_act_cb2": len(items), "T_c1_cb2": len(items)}
    complete = {c: counts.get(c, 0) == n for c, n in expected.items()}
    c2s = [items[t]["c2"] for t in have_c2]
    out = {"label": "ADDITIONAL ANALYSIS (the registered plan, registered 2026-12-04, part F; paper: 'additional analysis')",
           "model": "Qwen/Qwen3-VL-8B-Instruct (pinned revision), prompt and letter scoring as 98_adserp_case_rank.py",
           "stats": "participant-cluster bootstrap 95% CI (4,000), two-sided participant-level sign-flip p (10,000), sightrec.stats",
           "masks": {"overlay": "audit colour mask overlay_full(overlay_raw(frame, trial overlay colour)) (tol 40, 9x9 close, 3 px dilate); maskable trials only",
                     "cursor": "every logged cursor position within +-150 ms of the frame time; footprint x-3..x+17, y-3..y+25 enlarged by 12 px on every side (audit b_strict)",
                     "status_bar": "rows y >= 1000 of 1024 (audit strict row criterion, VIS_Y1)",
                     "union": "pixelwise union in frame coordinates over the frames of the set, painted identically into each frame",
                     "fill": "white (255,255,255), the SERP page background",
                     "u3": "overlay+cursor+rows over {A,C1,C2}, maskable trials with C2 (registered masked variant)",
                     "u2": "overlay+cursor+rows over {A,C1}, all maskable trials",
                     "cb3": "cursor+rows over {A,C1,C2}, trials with C2 (exploratory; overlay not masked)",
                     "cb2": "cursor+rows over {A,C1}, all trials (exploratory; overlay not masked)"},
           "n_trials": len(items), "n_participants": int(part.nunique()),
           "n_with_c2": len(have_c2), "n_participants_with_c2": len({items[t]["participant"] for t in have_c2}),
           "n_maskable": len(mk), "n_maskable_with_c2": len(have_c2 & mk),
           "n_participants_maskable_with_c2": len({items[t]["participant"] for t in have_c2 & mk}),
           "gap_C1_minus_C2_s": {"median": float(np.median([c["gap_c1_c2_s"] for c in c2s])),
                                 "mean": float(np.mean([c["gap_c1_c2_s"] for c in c2s])),
                                 "q10_q90": [float(np.quantile([c["gap_c1_c2_s"] for c in c2s], q)) for q in (0.1, 0.9)]},
           "gap_A_minus_C1_s_on_c2_trials": {"median": float(np.median([items[t]["gap_s"] for t in have_c2])),
                                             "mean": float(np.mean([items[t]["gap_s"] for t in have_c2]))},
           "counts": counts, "expected": expected, "complete": complete}
    out["released_c2_trials"] = block(Wr, Wh, part, have_c2, "T_act_raw", "T_c1_raw", "T_c2_raw")
    out["released_u3_trials"] = block(Wr, Wh, part, have_c2 & mk, "T_act_raw", "T_c1_raw", "T_c2_raw")
    out["masked_u3"] = block(Wr, Wh, part, have_c2 & mk, "T_act_u3", "T_c1_u3", "T_c2_u3")
    out["masked_u2_all_maskable"] = block(Wr, Wh, part, mk, "T_act_u2", "T_c1_u2")
    out["released_all_maskable"] = block(Wr, Wh, part, mk, "T_act_raw", "T_c1_raw")
    out["exploratory_cb3_c2_trials"] = block(Wr, Wh, part, have_c2, "T_act_cb3", "T_c1_cb3", "T_c2_cb3")
    out["exploratory_cb2_all"] = block(Wr, Wh, part, set(items), "T_act_cb2", "T_c1_cb2")
    out["released_all"] = block(Wr, Wh, part, set(items), "T_act_raw", "T_c1_raw")
    m = out["masked_u3"]
    lo_gain, lo_did = m["gain_A_minus_C1"]["MRR"]["CI95"][0], m["DiD_(A-C1)-(C1-C2)"]["MRR"]["CI95"][0]
    out["registered_rule"] = {"masked_A_minus_C1_MRR_CI_low": lo_gain, "masked_DiD_MRR_CI_low": lo_did,
                              "met": bool(lo_gain > 0 and lo_did > 0)}
    # reproducibility of reused scores
    rr = {}
    for new, old in (("T_act_raw_rerun", "T_act_raw"), ("T_c1_raw_rerun", "T_c1_raw")):
        a = df[df.condition == new].set_index("trial")
        b = df[df.condition == old].set_index("trial")
        j = a.join(b, rsuffix="_old", how="inner")
        if len(j):
            diffs = [float(np.max(np.abs(np.array(x) - np.array(y)))) for x, y in zip(j.scores, j.scores_old)]
            rr[old] = {"n": len(j), "max_abs_logp_diff": float(np.max(diffs)), "median_max_abs_logp_diff": float(np.median(diffs)),
                       "rr_identical_frac": float((np.abs(j.rr - j.rr_old) < 1e-9).mean())}
    out["reuse_check"] = rr
    (RES / "additional_adserp_placebo.json").write_text(json.dumps(out, indent=1))
    pt = Wr.add_prefix("rr_").join(Wh.add_prefix("hit1_"))
    pt.insert(0, "participant", part.loc[pt.index])
    pt.insert(1, "maskable", [items[t]["maskable"] for t in pt.index])
    pt.insert(2, "has_c2", [items[t]["c2"] is not None for t in pt.index])
    pt.insert(3, "gap_A_C1_s", [items[t]["gap_s"] for t in pt.index])
    pt.insert(4, "gap_C1_C2_s", [items[t]["c2"]["gap_c1_c2_s"] if items[t]["c2"] else np.nan for t in pt.index])
    pt.to_csv(RES / "additional_adserp_placebo_per_trial.csv")
    print(json.dumps({k: out[k] for k in ("n_with_c2", "n_maskable_with_c2", "counts", "complete", "reuse_check", "registered_rule")}, indent=1))
    for name in ("released_c2_trials", "released_u3_trials", "masked_u3", "masked_u2_all_maskable", "released_all_maskable",
                 "exploratory_cb3_c2_trials", "exploratory_cb2_all", "released_all"):
        b = out[name]
        print(f"== {name} n={b['n_trials']} " + " ".join(f"{c}={v['MRR']:.3f}" for c, v in b["conditions"].items()))
        for k in ("placebo_C1_minus_C2", "gain_A_minus_C1", "DiD_(A-C1)-(C1-C2)"):
            if k in b:
                for met in ("MRR", "Hit@1"):
                    s = b[k][met]
                    print(f"   {k:22s} {met:5s} {s['mean']:+.3f} [{s['CI95'][0]:+.3f}, {s['CI95'][1]:+.3f}] p={s['perm_p']:.4f} n={s['n']} cl={s['clusters']}")


if __name__ == "__main__":
    main()
