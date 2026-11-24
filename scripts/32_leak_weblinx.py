"""Action-time screenshot leak probe on WebLINX human demonstrations (generic probe: src/sightrec/leakprobe.py).

Per click turn with screenshot_status == "good":
  screen     the turn's screenshot; element boxes from bboxes/bboxes-<page>.json (CSS px, viewport coordinates),
             scaled to screenshot pixels by screenshot width / viewportWidth
  target     the clicked element (data-webtasks-id)
  candidates elements fully inside the viewport, 200 css px^2 <= area <= 20% of the viewport, not intersecting the
             target box (wrappers/children share the target's pixels), identical rectangles deduplicated;
             the target itself must satisfy the same size bounds (page/container-level clicks are skipped)
  control    the most recent EARLIER turn on the same URL with a good screenshot in which the target and the same
             candidates are inside the viewport (paired: identical candidate ids on both screens)
Variants: all candidates; size-matched candidates (area within 4x of the target). Group = demonstration.
"""
import argparse
import json
import sys

sys.path.insert(0, "src")
from sightrec.leakprobe import build_frame, run_probe
from sightrec.paths import RESULTS, ROOT
from sightrec.task import user_bootstrap
from sightrec.weblinx import build as _build

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/raw/weblinx/demonstrations")
ap.add_argument("--out", default="leak_probe_weblinx.json")
ap.add_argument("--min_cands", type=int, default=3)
ap.add_argument("--demos", default=None, help="file of demo ids to use (default: all downloaded)")
args = ap.parse_args()


res = {}
for size_match in [False, True]:
    act, ctl, stats = _build(args.root, size_match, args.min_cands, args.demos)
    name = "size_matched" if size_match else "all_candidates"
    out_act, _ = run_probe(build_frame(act))
    res[name] = {"stats": stats, "action_time": out_act}
    if len(ctl) >= 20:
        # paired: the same turns and the same candidate ids on the action-time screen and on the earlier control screen
        by = {a["screen_id"]: a for a in act}
        pa = [{**by[c["screen_id"]], "boxes": [by[c["screen_id"]]["boxes"][by[c["screen_id"]]["ids"].index(i)] for i in c["keep"]]} for c in ctl]
        res[name]["paired_action_time"], per_a = run_probe(build_frame(pa))
        res[name]["paired_control"], per_c = run_probe(build_frame(ctl))
        res[name]["paired_diff_action_minus_control"] = {}
        for fam in per_a:
            j = per_a[fam].merge(per_c[fam], on=["screen_id", "user_id"], suffixes=("_a", "_c"))
            j["d"], j["dh"] = j.rr_a - j.rr_c, j.hit1_a - j.hit1_c
            ci = user_bootstrap(j, ["d", "dh"])
            res[name]["paired_diff_action_minus_control"][fam] = {"d_MRR": float(j.d.mean()), "d_MRR_CI95": ci["d"],
                                                                   "d_Hit@1": float(j.dh.mean()), "d_Hit@1_CI95": ci["dh"], "n": int(len(j))}
    print("==", name, stats)
    for fam, v in res[name].get("paired_diff_action_minus_control", {}).items():
        print(f"  paired diff {fam:10s} dMRR {v['d_MRR']:+.3f} [{v['d_MRR_CI95'][0]:+.3f}, {v['d_MRR_CI95'][1]:+.3f}]  dHit@1 {v['d_Hit@1']:+.3f} [{v['d_Hit@1_CI95'][0]:+.3f}, {v['d_Hit@1_CI95'][1]:+.3f}] n={v['n']}")
    for part in ["action_time", "paired_action_time", "paired_control"]:
        for k, v in res[name].get(part, {}).items():
            print(f"  {part:19s} {k:10s} Hit@1 {v['Hit@1']:.3f} [{v['Hit@1_CI95'][0]:.3f}, {v['Hit@1_CI95'][1]:.3f}] random {v['random_Hit@1']:.3f}  n={v['n_screens']}")
json.dump(res, open(RESULTS / args.out, "w"), indent=1, default=str)
