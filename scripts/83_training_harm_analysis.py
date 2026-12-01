"""Training-harm experiment (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)), step 4: analysis.

Inputs: results/training_harm_preds_{base,M_A,M_C}_s*.jsonl (scripts/82). Per-pair hit indicators; demonstration-level
cluster bootstrap 95% CI (4,000 resamples) and sign-flip permutation p (10,000) from src/sightrec/stats.py.
  primary     hit on C1 (no-leak screen): M_C - M_A                                      (2,628 pairs)
  secondary   each model's A - C1; difference of differences (M_A's A - C1) - (M_C's A - C1)   (2,628 pairs)
              patch-swap pairs: each model's C' - C1 (leak part); (M_A's C' - C1) - (M_C's C' - C1)
Pre-registered reading: primary CI lower bound > 0 -> "training on action-time screens lowers accuracy on no-leak
screens"; a secondary difference with CI lower bound > 0 -> "relies more on the leak"; otherwise "no harm detected".
Output: results/training_harm_analysis.json
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.stats import summarize  # noqa: E402

SC = {"action": "A", "control": "C1", "earlier_with_action_patch": "Cp"}
MODELS = ["base", "M_A", "M_C"]


def load(model):
    files = sorted(glob.glob(str(RESULTS / f"training_harm_preds_{model}_s*.jsonl")))
    df = pd.DataFrame([json.loads(l) for f in files for l in open(f)]).drop_duplicates(["screen_id", "screen"])
    p = df.pivot(index="screen_id", columns="screen", values="hit").rename(columns=SC).astype(float)
    p["group"] = df.drop_duplicates("screen_id").set_index("screen_id").group
    p["parsed"] = df.groupby("screen_id").px.apply(lambda s: s.notna().mean())
    return p


def main():
    P = {m: load(m) for m in MODELS}
    ids = sorted(P["base"].index)
    for m in MODELS:
        assert sorted(P[m].index) == ids and P[m][["A", "C1"]].notna().all().all(), m
    g = P["base"].loc[ids, "group"]
    sw = P["base"].index[P["base"].Cp.notna()]
    for m in MODELS:
        assert set(P[m].index[P[m].Cp.notna()]) == set(sw), m
    gs = g.loc[sw]
    res = {"n_pairs": len(ids), "n_demos": int(g.nunique()), "n_swap_pairs": len(sw), "n_swap_demos": int(gs.nunique()),
           "accuracy": {m: {"A": float(P[m].loc[ids, "A"].mean()), "C1": float(P[m].loc[ids, "C1"].mean()),
                            "swap_pairs_C1": float(P[m].loc[sw, "C1"].mean()), "swap_pairs_Cprime": float(P[m].loc[sw, "Cp"].mean()),
                            "parse_rate": float(P[m].parsed.mean())} for m in MODELS}}
    res["primary_C1_M_C_minus_M_A"] = summarize(P["M_C"].loc[ids, "C1"] - P["M_A"].loc[ids, "C1"], g, equiv=False)
    sec = {}
    for m in MODELS:
        sec[f"{m}_A_minus_C1"] = summarize(P[m].loc[ids, "A"] - P[m].loc[ids, "C1"], g, equiv=False)
    sec["did_A_minus_C1_M_A_minus_M_C"] = summarize((P["M_A"].loc[ids, "A"] - P["M_A"].loc[ids, "C1"])
                                                    - (P["M_C"].loc[ids, "A"] - P["M_C"].loc[ids, "C1"]), g, equiv=False)
    for m in MODELS:
        sec[f"{m}_leak_part_Cprime_minus_C1"] = summarize(P[m].loc[sw, "Cp"] - P[m].loc[sw, "C1"], gs, equiv=False)
    sec["did_leak_part_M_A_minus_M_C"] = summarize((P["M_A"].loc[sw, "Cp"] - P["M_A"].loc[sw, "C1"])
                                                   - (P["M_C"].loc[sw, "Cp"] - P["M_C"].loc[sw, "C1"]), gs, equiv=False)
    sec["A_M_A_minus_M_C"] = summarize(P["M_A"].loc[ids, "A"] - P["M_C"].loc[ids, "A"], g, equiv=False)
    for m in ["M_A", "M_C"]:
        sec[f"{m}_minus_base_C1"] = summarize(P[m].loc[ids, "C1"] - P["base"].loc[ids, "C1"], g, equiv=False)
        sec[f"{m}_minus_base_A"] = summarize(P[m].loc[ids, "A"] - P["base"].loc[ids, "A"], g, equiv=False)
    res["secondary"] = sec
    harm = res["primary_C1_M_C_minus_M_A"]["CI95"][0] > 0
    rel = {k: sec[k]["CI95"][0] > 0 for k in ["did_A_minus_C1_M_A_minus_M_C", "did_leak_part_M_A_minus_M_C"]}
    res["decision"] = {
        "primary": "training on action-time screens lowers accuracy on no-leak screens" if harm else "no harm detected",
        "secondary": {k: ("relies more on the leak" if v else "no harm detected") for k, v in rel.items()},
    }
    json.dump(res, open(RESULTS / "training_harm_analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
