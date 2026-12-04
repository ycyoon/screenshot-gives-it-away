"""AdSERP case study (registered plan), step 3: metrics and the pre-registered comparisons.

Reads release/results/adserp_case_scores_<tag>_s*.jsonl, writes release/results/adserp_case_<tag>.json and
adserp_case_per_trial_<tag>.csv. Run (project root): PYTHONPATH=release/src python release/scripts/98_adserp_case_eval.py --tag 8b
"""
import argparse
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
PRIMARY = ("T_ctl_clean", "T")
SECONDARY = {"S1": ("T_ctl_clean", "T_ocr"), "S2": ("T_act_raw", "T_ctl_raw"), "S3": ("T_act_masked", "T_ctl_masked"),
             "S4": ("T_ctl_raw", "T"), "S5": ("T_ocr", "T")}
EXTRA = {"X1": ("T_act_raw", "T_ctl_clean"), "X2": ("T_act_raw", "T")}


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def compare(df, a, b, trials=None):
    pa = df[df.condition == a].set_index("trial")
    pb = df[df.condition == b].set_index("trial")
    j = pa[["participant", "rr", "hit1"]].join(pb[["rr", "hit1"]], rsuffix="_b", how="inner")
    if trials is not None:
        j = j[j.index.isin(trials)]
    out = {"a": a, "b": b, "MRR_a": float(j.rr.mean()), "MRR_b": float(j.rr_b.mean()),
           "Hit1_a": float(j.hit1.mean()), "Hit1_b": float(j.hit1_b.mean())}
    out["d_MRR"] = stats.summarize((j.rr - j.rr_b).to_numpy(), j.participant.to_numpy())
    out["d_Hit1"] = stats.summarize((j.hit1 - j.hit1_b).to_numpy(), j.participant.to_numpy())
    out["n_better"], out["n_worse"] = int((j.rr > j.rr_b + 1e-9).sum()), int((j.rr < j.rr_b - 1e-9).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="8b")
    ap.add_argument("--items", default="data/processed/adserp/case/items.jsonl")
    a = ap.parse_args()
    items = {json.loads(l)["trial"]: json.loads(l) for l in open(a.items)}
    recs = []
    for f in sorted(glob.glob(str(RES / f"adserp_case_scores_{a.tag}_s*.jsonl"))):
        recs += [json.loads(l) for l in open(f)]
    rows = []
    for r in recs:
        t = r["letters"].index(r["target"])
        m = sample_metrics(r["scores"], t)
        rows.append({"trial": r["trial"], "participant": r["participant"], "condition": r["condition"],
                     "n_cands": len(r["letters"]), "pred": r["letters"][int(np.argmax(r["scores"]))], "target": r["target"],
                     "letter_mass": r["letter_mass"], "n_input_tokens": r["n_input_tokens"], **m})
    df = pd.DataFrame(rows).drop_duplicates(["trial", "condition"])
    mask_trials = {t for t, it in items.items() if it["maskable"]}
    expected = {c: (len(mask_trials) if "masked" in c else len(items)) for c in df.condition.unique()}
    counts = df.groupby("condition").trial.nunique().to_dict()
    complete = all(counts.get(c, 0) == expected[c] for c in expected)
    out = {"plan": "registered plan", "tag": a.tag, "complete": complete,
           "counts": counts, "expected": expected, "n_trials": len(items),
           "n_participants": len({it["participant"] for it in items.values()}),
           "cands_per_trial_mean": float(np.mean([len(it["cands"]) for it in items.values()])), "conditions": {}}
    # references
    ro = [sample_metrics(-np.arange(len(it["cands"])), [c["letter"] for c in it["cands"]].index(it["target"])) for it in items.values()]
    out["reading_order"] = {"MRR": float(np.mean([m["rr"] for m in ro])), "Hit@1": float(np.mean([m["hit1"] for m in ro]))}
    out["random"] = {"MRR": float(np.mean([np.mean(1 / np.arange(1, len(it["cands"]) + 1)) for it in items.values()])),
                     "Hit@1": float(np.mean([1 / len(it["cands"]) for it in items.values()]))}
    for c, d in df.groupby("condition"):
        out["conditions"][c] = {"n": int(len(d)), "MRR": float(d.rr.mean()),
                                "MRR_CI95": stats.boot_ci(d.rr.to_numpy(), d.participant.to_numpy()),
                                "Hit@1": float(d.hit1.mean()),
                                "Hit@1_CI95": stats.boot_ci(d.hit1.to_numpy(), d.participant.to_numpy()),
                                "mean_letter_mass": float(d.letter_mass.mean()),
                                "pred_is_first": float((d.pred == "A").mean())}
    have = set(df.condition)
    if set(PRIMARY) <= have:
        out["primary"] = compare(df, *PRIMARY)
    out["secondary"] = {k: compare(df, *v) for k, v in SECONDARY.items() if set(v) <= have}
    if out["secondary"]:
        hp = holm({k: v["d_MRR"]["perm_p"] for k, v in out["secondary"].items()})
        for k in hp:
            out["secondary"][k]["d_MRR"]["perm_p_holm"] = hp[k]
    out["extra"] = {k: compare(df, *v) for k, v in EXTRA.items() if set(v) <= have}
    # exploratory (labelled): by target kind, maskable subset
    expl = {}
    for kind in ("organic", "ads"):
        ts = {t for t, it in items.items() if (it["target_kind"] == "organic") == (kind == "organic")}
        expl[f"primary_target_{kind}"] = compare(df, *PRIMARY, trials=ts) if set(PRIMARY) <= have else None
    expl["primary_maskable"] = compare(df, *PRIMARY, trials=mask_trials) if set(PRIMARY) <= have else None
    out["exploratory"] = expl
    (RES / f"adserp_case_{a.tag}.json").write_text(json.dumps(out, indent=1))
    df.to_csv(RES / f"adserp_case_per_trial_{a.tag}.csv", index=False)
    print(json.dumps({k: out[k] for k in ("complete", "counts", "reading_order", "random")}, indent=1))
    for c, v in out["conditions"].items():
        print(f"{c:14s} n={v['n']:5d} MRR={v['MRR']:.3f} {np.round(v['MRR_CI95'], 3)} Hit@1={v['Hit@1']:.3f} mass={v['mean_letter_mass']:.3f}")
    for name, v in [("primary", out.get("primary"))] + list(out["secondary"].items()) + list(out["extra"].items()) + list(expl.items()):
        if v:
            d, h = v["d_MRR"], v["d_Hit1"]
            print(f"{name:24s} {v['a']}-{v['b']} n={d['n']} dMRR={d['mean']:+.3f} {np.round(d['CI95'], 3)} 90%{np.round(d['CI90'], 3)} "
                  f"p={d['perm_p']:.4f} holm={d.get('perm_p_holm', float('nan')):.4f} eq={d['equivalent_within_0_05']} | "
                  f"dHit1={h['mean']:+.3f} {np.round(h['CI95'], 3)} p={h['perm_p']:.4f}")


if __name__ == "__main__":
    main()
