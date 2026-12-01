"""Sanity check of the generic leak probe (src/sightrec/leakprobe.py) on OPeRA: click-time vs pre-action screens.

Candidates = visible search-result titles (OCR boxes), target = clicked card, group = user.
Click-time: all 353 valid decisions; pre-action: the 137 decisions whose target is visible on the pre-action screen,
plus the same 137 decisions on their click-time screens (paired comparison).
"""
import json
import sys

sys.path.insert(0, "src")
from sightrec.leakprobe import build_frame, run_probe
from sightrec.paths import PROCESSED, RESULTS, ROOT
from sightrec.task import user_bootstrap, visible_candidates


def screens(path):
    for l in open(PROCESSED / path):
        s = json.loads(l)
        c = visible_candidates(s)
        boxes = [next(f["title_box"] for f in s["screen"]["candidates"] if f["slug"] == x["slug"]) for x in c]
        yield {"screen_id": s["sample_id"], "group": s["user_id"], "img": ROOT / s["screenshot_path"], "boxes": boxes,
               "target": [x["slug"] for x in c].index(s["observed_choice"])}


pre = list(screens("opera_choice_prehover_valid.jsonl"))
ids = {s["screen_id"] for s in pre}
click_all = list(screens("opera_choice_valid.jsonl"))
res, pers = {}, {}
for name, sc in [("clicktime_all", click_all), ("clicktime_paired", [s for s in click_all if s["screen_id"] in ids]), ("prehover_paired", pre)]:
    out, per = run_probe(build_frame(sc))
    res[name], pers[name] = out, per
    print("==", name, len(sc))
    for fam, m in out.items():
        print(f"  {fam:10s} Hit@1 {m['Hit@1']:.3f} [{m['Hit@1_CI95'][0]:.3f}, {m['Hit@1_CI95'][1]:.3f}]  MRR {m['MRR']:.3f}  random Hit@1 {m['random_Hit@1']:.3f}")
res["paired_diff_clicktime_minus_prehover"] = {}
for fam in pers["prehover_paired"]:
    j = pers["clicktime_paired"][fam].merge(pers["prehover_paired"][fam], on=["screen_id", "user_id"], suffixes=("_a", "_c"))
    j["d"], j["dh"] = j.rr_a - j.rr_c, j.hit1_a - j.hit1_c
    ci = user_bootstrap(j, ["d", "dh"])
    res["paired_diff_clicktime_minus_prehover"][fam] = {"d_MRR": float(j.d.mean()), "d_MRR_CI95": ci["d"], "d_Hit@1": float(j.dh.mean()), "d_Hit@1_CI95": ci["dh"], "n": int(len(j))}
    print(f"paired diff {fam:10s} dMRR {j.d.mean():+.3f} [{ci['d'][0]:+.3f}, {ci['d'][1]:+.3f}]  dHit@1 {j.dh.mean():+.3f} [{ci['dh'][0]:+.3f}, {ci['dh'][1]:+.3f}]")
json.dump(res, open(RESULTS / "leak_probe_opera.json", "w"), indent=1)
import pandas as pd
pd.concat([pers[n][f].assign(set=n, family=f) for n in ["clicktime_paired", "prehover_paired"] for f in pers[n]]).to_csv(
    RESULTS / "leak_probe_opera_per_screen.csv", index=False)
