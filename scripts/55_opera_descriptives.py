"""Descriptive numbers of the OPeRA case study quoted in the paper (Sections 3.4, 5.1, 7.1, 7.2, 7.4).

Needs the outputs of scripts 03, 05, 11, 12, 24/25 and 04 in data/processed/ (raw OPeRA required to recreate them).
  decisions          product-link clicks, exclusions by reason, search-result decisions, valid decisions, split sizes
  preaction          decisions with an earlier screen of the same page, visible-candidate task (137), exclusion reasons,
                     median gap between the earlier screen and the click, median DOM rank of the clicked card
  ocr_box_height     click-time screens of the development set (169 decisions): mean normalized height (box height /
                     screenshot height) of the OCR box of the clicked title when it shows Amazon's hover colour
                     (hover_frac > 0.02, the target_hovered rule of 08_eval_vlm.py) versus the other visible titles on
                     the same screens
  visible_candidates mean number of visible candidates in the visible-candidate task
  exposure           share of the 316 page-wide decisions whose clicked card was read by OCR on the pre-action screen
                     and on any earlier screenshot of the page (session screens of 24_session_screens.py)
Output: results/opera_descriptives.json
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED, RESULTS
from sightrec.task import visible_candidates


def jl(name):
    return [json.loads(l) for l in open(PROCESSED / name)]


res = {}
samples, ex = jl("opera_choice_samples.jsonl"), pd.read_csv(PROCESSED / "opera_exclusions.csv")
ex_screen = pd.read_csv(PROCESSED / "opera_exclusions_screen.csv")
valid = jl("opera_choice_valid.jsonl")
res["decisions"] = {
    "product_link_clicks": len(samples) + len(ex),
    "excluded_by_reason": ex.reason.str.split(":").str[0].value_counts().to_dict(),
    "search_result_decisions": len(samples),
    "excluded_on_click_time_screen": ex_screen.reason.value_counts().to_dict(),
    "valid": len(valid), "users": len({s["user_id"] for s in valid}),
    "split": {sp: {"decisions": sum(s["split"] == sp for s in valid), "users": len({s["user_id"] for s in valid if s["split"] == sp})}
              for sp in ["dev_pilot", "holdout_users"]},
}

sel = pd.read_csv(PROCESSED / "opera_prehover_selection.csv").set_index("sample_id")
ex_pre = pd.read_csv(PROCESSED / "opera_exclusions_prehover.csv")
pre = jl("opera_choice_prehover_valid.jsonl")
by_id = {s["sample_id"]: s for s in valid}


def dom_rank(sid):
    s = by_id[sid]
    return next(c["dom_rank"] for c in s["candidate_items"] if c["slug"] == s["observed_choice"])


groups = {"visible_candidate_task": [s["sample_id"] for s in pre],
          "target_not_visible": list(ex_pre[ex_pre.reason == "target_not_visible_on_prehover_screen"].sample_id),
          "excluded_with_earlier_screen": list(ex_pre[ex_pre.reason != "no_prior_same_url_screen"].sample_id),
          "all_with_earlier_screen": list(sel[sel.status == "ok"].index)}
res["preaction"] = {
    "with_earlier_screen": int((sel.status == "ok").sum()), "excluded_by_reason": ex_pre.reason.value_counts().to_dict(),
    "visible_candidate_task": {"decisions": len(pre), "users": len({s["user_id"] for s in pre}),
                               "split": {sp: sum(s["split"] == sp for s in pre) for sp in ["dev_pilot", "holdout_users"]}},
    "groups": {g: {"n": len(ids), "median_gap_s": float(sel.loc[ids].gap_s.median()),
                   "median_dom_rank_of_clicked_card": float(np.median([dom_rank(i) for i in ids]))} for g, ids in groups.items()},
}

th, oh = [], []
for s in valid:
    if s["split"] != "dev_pilot":
        continue
    cs = visible_candidates(s)
    t = next(c for c in cs if c["slug"] == s["observed_choice"])
    if t["hover_frac"] > 0.02:
        for c in cs:
            (th if c is t else oh).append(c["box_norm"][3] - c["box_norm"][1])
res["ocr_box_height"] = {"split": "dev_pilot", "screens": "click-time", "hovered_clicked_title": {"n": len(th), "mean": float(np.mean(th))},
                         "other_titles_same_screens": {"n": len(oh), "mean": float(np.mean(oh))}}

nv = pd.DataFrame([{"split": s["split"], "n": len(visible_candidates(s))} for s in pre])
res["visible_candidates"] = {"mean_all_137": float(nv.n.mean()), **{f"mean_{sp}": float(nv[nv.split == sp].n.mean()) for sp in ["dev_pilot", "holdout_users"]}}

feats = {f["sample_id"]: f for f in jl("opera_prehover_screen_features.jsonl")}
expo = jl("opera_traj_exposure.jsonl")
target = {s["sample_id"]: s["observed_choice"] for s in valid}
on_pre = [target[o["sample_id"]] in {c["slug"] for c in feats[o["sample_id"]]["candidates"] if c["visible"]} for o in expo]
on_any = [o["cards"].get(target[o["sample_id"]], {}).get("ocr_seen", 0) > 0 for o in expo]
res["exposure"] = {"decisions": len(expo), "clicked_card_on_preaction_screen": float(np.mean(on_pre)),
                   "clicked_card_on_any_earlier_screen": float(np.mean(on_any)),
                   "screens_per_decision_median": float(np.median([o["n_screens"] for o in expo])),
                   "screens_per_decision_max": int(max(o["n_screens"] for o in expo))}
json.dump(res, open(RESULTS / "opera_descriptives.json", "w"), indent=1)
print(json.dumps(res, indent=1))
