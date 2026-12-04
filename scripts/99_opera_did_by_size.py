"""Exploratory analysis (; no new model runs): OPeRA held-out click-ranking difference-in-differences per model size.

DiD = [MRR(Text + screenshot) - MRR(Text)] on click-time screens - the same gain on the earlier (pre-action) screens, on the
held-out decisions that have both (76 decisions, 16 users), as scripts/46 ("opera_reversal_did") does for Qwen3-VL-2B.
Conditions: B3_raw = Text + screenshot, B1 = Text. Inputs (release/results):
  click-time   vlm_per_sample_holdout_users{suf}.csv
  pre-action   vlm_per_sample_holdout_users_prehover{suf}.csv
with suf = "" (2B), "_q4b", "_q8b", "_q32b". Sizes lacking either file are reported as unavailable (not run).
Statistics: sightrec.stats.summarize (user-clustered bootstrap 95% CI, 4,000; sign-flip p, 10,000); Holm across the sizes
with a DiD. Output: results/additional_opera_did_by_size.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.stats import summarize  # noqa: E402

SIZES = {"Qwen3-VL-2B": "", "Qwen3-VL-4B": "_q4b", "Qwen3-VL-8B": "_q8b", "Qwen3-VL-32B": "_q32b"}


def pivot(path):
    d = pd.read_csv(path)
    p = d.pivot_table(index=["sample_id", "user_id"], columns="condition", values="rr").reset_index()
    return p.dropna(subset=["B3_raw", "B1"]).set_index("sample_id")


def holm(ps):
    k = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, n in enumerate(k):
        run = max(run, min(1.0, (len(k) - i) * ps[n]))
        out[n] = run
    return out


def main():
    res = {"label": "exploratory (existing per-sample results; no new model runs)", "sizes": {}}
    ref_ids = None
    for name, suf in SIZES.items():
        fc, fp = RESULTS / f"vlm_per_sample_holdout_users{suf}.csv", RESULTS / f"vlm_per_sample_holdout_users_prehover{suf}.csv"
        if not (fc.exists() and fp.exists()):
            res["sizes"][name] = {"available": False, "click_time_file": fc.exists(), "pre_action_file": fp.exists()}
            continue
        ct, ph = pivot(fc), pivot(fp)
        j = ph[["user_id"]].join((ct.B3_raw - ct.B1).rename("click")).join((ph.B3_raw - ph.B1).rename("pre")).dropna()
        ids = sorted(j.index)
        ref_ids = ref_ids or ids
        res["sizes"][name] = {"available": True, "n_decisions": len(j), "n_users": int(j.user_id.nunique()),
                              "same_76_as_2B": ids == ref_ids,
                              "click_gain": summarize(j.click, j.user_id, equiv=False),
                              "pre_gain": summarize(j.pre, j.user_id, equiv=False),
                              "difference_in_differences": summarize(j.click - j.pre, j.user_id, equiv=False)}
    avail = {n: v["difference_in_differences"]["perm_p"] for n, v in res["sizes"].items() if v["available"]}
    for n, p in holm(avail).items():
        res["sizes"][n]["DiD_holm_p_across_sizes"] = p
    res["holm_family"] = sorted(avail)
    json.dump(res, open(RESULTS / "additional_opera_did_by_size.json", "w"), indent=1)

    def f(v):
        return f"{v['mean']:+.3f} [{v['CI95'][0]:+.3f}, {v['CI95'][1]:+.3f}] p={v['perm_p']:.4f}"
    for n, v in res["sizes"].items():
        if not v["available"]:
            print(n, "unavailable", v)
            continue
        print(f"{n:13s} n={v['n_decisions']} users={v['n_users']} same76={v['same_76_as_2B']} | click {f(v['click_gain'])} | pre {f(v['pre_gain'])} "
              f"| DiD {f(v['difference_in_differences'])} Holm={v['DiD_holm_p_across_sizes']:.4f}")


if __name__ == "__main__":
    main()
