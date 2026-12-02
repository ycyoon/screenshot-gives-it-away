"""STA setting (the registered plan) step 4: analysis.

Per test unit, correctness averaged over seeds per (model, screen). User-cluster bootstrap 95% CI (4,000) and user-level
sign-flip p (10,000) from src/sightrec/stats.py.
  primary    D = (T+I_act - T) - (T+I_pre - T), exact match, all test units
  secondary  T+I_pre - T
  also       T+I_act - T; click-only and click-target versions; cross-evaluation gaps (same model, act - pre)
Output: release/results/sta_analysis.json
"""
import glob
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
from sightrec.stats import summarize  # noqa: E402

SEEDS = [20261202, 20261203]
RUNS = {"T": ("T", "none"), "Iact": ("I_act", "act"), "Ipre": ("I_pre", "pre"),
        "Iact_on_pre": ("I_act", "pre"), "Ipre_on_act": ("I_pre", "act")}


def load(cond, seed, screen):
    fs = sorted(glob.glob(str(REL / f"results/sta_preds_{cond}_s{seed}_on_{screen}*.jsonl")))
    df = pd.DataFrame([json.loads(l) for f in fs for l in open(f)]).drop_duplicates("unit_id").set_index("unit_id")
    return df


def main():
    _spec = importlib.util.spec_from_file_location("sc", REL / "scripts/96_sta_common.py")
    sc = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sc)
    units = pd.DataFrame(sc.load_units("test")).set_index("unit_id")
    ids = list(units.index)
    res = {"n_units": len(ids), "n_users": int(units.user.nunique()), "n_by_type": units.type.value_counts().to_dict(),
           "seeds": SEEDS, "per_seed": {}, "seed_mean": {}}
    M = {}
    for key, (cond, screen) in RUNS.items():
        per = []
        for s in SEEDS:
            df = load(cond, s, screen)
            assert set(df.index) == set(ids), (key, s, len(df))
            df = df.loc[ids]
            per.append(df)
            clicks = df[df.type == "click"]
            res["per_seed"][f"{key}_s{s}"] = {
                "exact": float(df.exact.mean()), "exact_click": float(clicks.exact.mean()),
                "exact_scroll": float(df[df.type == "scroll"].exact.mean()),
                "click_target_acc": float(clicks.target_ok.astype(float).mean()), "type_acc": float(df.type_ok.mean()),
                "parse_rate": float(df.parsed.mean()),
                "pred_type_dist": df.raw.str.extract(r'"type"\s*:\s*"(\w+)"')[0].fillna("unparsed").value_counts(normalize=True).to_dict()}
        m = pd.DataFrame({c: sum(p[c].astype(float) for p in per) / len(per) for c in ["exact", "type_ok", "parsed"]})
        m["target_ok"] = sum(p["target_ok"].astype(float) for p in per) / len(per)
        M[key] = m
        click = units.type == "click"
        res["seed_mean"][key] = {"exact": float(m.exact.mean()), "exact_click": float(m.exact[click].mean()),
                                 "exact_scroll": float(m.exact[~click].mean()),
                                 "click_target_acc": float(m.target_ok[click].mean()), "type_acc": float(m.type_ok.mean()),
                                 "parse_rate": float(m.parsed.mean())}
    u = units.user
    click = units.type == "click"
    uc = u[click]

    def contrast(a, b, metric="exact", mask=None):
        d = M[a][metric] - M[b][metric]
        if mask is not None:
            return summarize(d[mask], u[mask], equiv=False)
        return summarize(d, u, equiv=False)

    did = (M["Iact"].exact - M["T"].exact) - (M["Ipre"].exact - M["T"].exact)
    res["primary_DiD_exact"] = summarize(did, u, equiv=False)
    res["secondary_Ipre_minus_T_exact"] = contrast("Ipre", "T")
    res["also"] = {
        "Iact_minus_T_exact": contrast("Iact", "T"),
        "click_only": {"DiD_exact": contrast("Iact", "Ipre", mask=click), "Ipre_minus_T": contrast("Ipre", "T", mask=click),
                       "Iact_minus_T": contrast("Iact", "T", mask=click)},
        "scroll_only": {"DiD_exact": contrast("Iact", "Ipre", mask=~click), "Ipre_minus_T": contrast("Ipre", "T", mask=~click),
                        "Iact_minus_T": contrast("Iact", "T", mask=~click)},
        "click_target": {"DiD": summarize((M["Iact"].target_ok - M["Ipre"].target_ok)[click], uc, equiv=False),
                         "Ipre_minus_T": summarize((M["Ipre"].target_ok - M["T"].target_ok)[click], uc, equiv=False),
                         "Iact_minus_T": summarize((M["Iact"].target_ok - M["T"].target_ok)[click], uc, equiv=False)},
        "cross_eval_Iact_model_act_minus_pre": contrast("Iact", "Iact_on_pre"),
        "cross_eval_Iact_model_act_minus_pre_click_target": summarize((M["Iact"].target_ok - M["Iact_on_pre"].target_ok)[click], uc, equiv=False),
        "cross_eval_Ipre_model_act_minus_pre": contrast("Ipre_on_act", "Ipre"),
        "cross_eval_Ipre_model_act_minus_pre_click_target": summarize((M["Ipre_on_act"].target_ok - M["Ipre"].target_ok)[click], uc, equiv=False),
    }
    p = res["primary_DiD_exact"]
    res["reading_primary"] = ("action-time > earlier (CI lower > 0)" if p["CI95"][0] > 0 else
                              "earlier > action-time (CI upper < 0)" if p["CI95"][1] < 0 else "no difference detected")
    s = res["secondary_Ipre_minus_T_exact"]
    res["reading_secondary"] = "earlier screenshots help (CI lower > 0)" if s["CI95"][0] > 0 else "no gain from earlier screenshots detected"
    g = res["also"]["Iact_minus_T_exact"]
    res["sta_gain_reproduced"] = bool(g["CI95"][0] > 0)
    json.dump(res, open(REL / "results/sta_analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
