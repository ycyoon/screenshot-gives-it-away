"""Post-review additional analysis (exploratory): decompose the WebLINX next-click gap on ONE common pair set.

Existing checks used different pair sets, all with Qwen3-VL-8B (the patch swap and the placebo were run only for Qwen3-VL-8B):
  patch swap  (scripts/45, 47): 2,051 pairs with the target at the same position (<3 px) and equal screenshot size; scored on C1's box
  placebo     (scripts/48, 49): 1,708 pairs with a second earlier qualifying screen C2; each screen scored on its own box
Common set = intersection. On it we report, with demonstration-level cluster bootstrap CIs and sign-flip p:
  total            A - C1                  (own boxes, and C1's box for both = patch-swap scoring)
  target-region    C' - C1                 (C1 with the action-time target patch)
  remainder        A - A'                  (A with C1's target patch)
  recency/placebo  C1 - C2
  DiD              (A - C1) - (C1 - C2)    single leak-attributable estimate
  DiD_patch        (C' - C1) - 0           shown for comparison only
Sensitivity: the subset of the common set where C2's target box also lies within 3 px of C1's box (all four screens scored on one box).
Qwen2.5-VL-7B: only A and C1 exist, so only the total on the common set is reported.
"""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

e8 = rc.load_e2("qwen3vl8b")
pl = rc.load_placebo()
sw = rc.load_patchswap()
common = sorted(set(sw.index) & set(pl.index) & set(e8.index))
d = e8.loc[common].join(sw[["Ap", "Cp", "box_earlier"]]).join(pl[["C2", "box"]].rename(columns={"box": "box_C2"}))
d["A_E"] = [rc.hit(x, y, b) for x, y, b in zip(d.px, d.py, d.box_earlier)]
d["C1_E"] = [rc.hit(x, y, b) for x, y, b in zip(d.px_c, d.py_c, d.box_earlier)]


def block(d):
    g = d.group
    out = {"n_pairs": int(len(d)), "n_demos": int(g.nunique()),
           "hit_rates": {k: float(d[k].mean()) for k in ["A", "C1", "A_E", "C1_E", "Ap", "Cp", "C2"]},
           "total_own_boxes_A_minus_C1": rc.S(d.A - d.C1, g),
           "total_common_box_A_minus_C1": rc.S(d.A_E - d.C1_E, g),
           "target_region_Cp_minus_C1": rc.S(d.Cp - d.C1_E, g),
           "remainder_A_minus_Ap": rc.S(d.A_E - d.Ap, g),
           "recency_placebo_C1_minus_C2": rc.S(d.C1 - d.C2, g),
           "DiD_own_boxes": rc.S((d.A - d.C1) - (d.C1 - d.C2), g),
           "DiD_common_box": rc.S((d.A_E - d.C1_E) - (d.C1_E - d.C2), g)}
    t = out["total_common_box_A_minus_C1"]["mean"]
    out["shares_of_common_box_total"] = {"target_region": out["target_region_Cp_minus_C1"]["mean"] / t,
                                         "recency": out["recency_placebo_C1_minus_C2"]["mean"] / t,
                                         "DiD": out["DiD_common_box"]["mean"] / t} if t else None
    return out


res = {"label": rc.LABEL, "models": {"patch_swap": "Qwen3-VL-8B only", "placebo": "Qwen3-VL-8B only",
                                     "next_click_A_C1": "Qwen3-VL-8B and Qwen2.5-VL-7B"},
       "existing_sets": {"patch_swap_pairs": int(len(sw)), "placebo_pairs": int(len(pl)), "next_click_pairs": int(len(e8))},
       "qwen3vl8b_common_set": block(d)}
same2 = [max(abs(u - v) for u, v in zip(a, b)) < 3 for a, b in zip(d.box_C2, d.box_earlier)]
res["qwen3vl8b_common_set_C2_box_unmoved"] = block(d[same2])
e7 = rc.load_e2("qwen25vl7b").loc[common]
res["qwen25vl7b_common_set_total_A_minus_C1"] = rc.S(e7.A - e7.C1, e7.group)
json.dump(res, open(rc.RESULTS / "71_same_subset_decomposition.json", "w"), indent=1)
for k in ["qwen3vl8b_common_set", "qwen3vl8b_common_set_C2_box_unmoved"]:
    print("==", k, res[k]["n_pairs"], res[k]["n_demos"], {a: round(b, 3) for a, b in res[k]["hit_rates"].items()})
    for kk, v in res[k].items():
        if isinstance(v, dict) and "mean" in v:
            print(f"  {kk:32s} {rc.fmt(v)}")
    print("  shares", res[k]["shares_of_common_box_total"])
print("qwen25vl7b total", rc.fmt(res["qwen25vl7b_common_set_total_A_minus_C1"]))
