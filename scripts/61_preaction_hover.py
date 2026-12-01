"""Post-review additional analysis (exploratory): hover styling on pre-action OPeRA screens, and re-analyses that
exclude pre-action screens on which a non-target title is hovered.

Detector. For every visible title, the OCR lines inside its title box that look like title text (>= 4 letters, mostly
letters, not "prime") are taken; in each line, text pixels are those darker than the line's 90th-percentile luminance
minus 60, and the line's warmth is the median red-minus-blue of the darker half of its text pixels. A title is flagged
as hovered when its warmest line has warmth >= 25 (Amazon hover orange gives about +45 to +90 after JPEG compression,
black title text about 0). This replaces the per-box orange-pixel fraction of 04/06 (orange_mask), which also fires on
orange rating stars that OCR merges into the title block. The threshold lies in an empty gap of the warmth distribution
and is validated on click-time screens, where hover on the clicked title is common.

Re-analyses on the remaining decisions: paired appearance probe (refit), OPeRA difference-in-differences (held-out 76),
visible-candidate Text+screenshot - Text (and - Text+OCR) at 2B/4B/8B/32B and Gemma-3-12B, the pre-registered 2B
held-out comparison, page-wide Visibility+screenshot - Visibility at all sizes and the 2B held-out comparison.
Exclusion variants: screens with a flagged non-target title (automatic), with any flagged title, and with a non-target
title flagged after visual review of every flagged pre-action title (5 detector false positives removed: two product
images, a book cover, a red "Save 5%" badge and the orange search-query echo in the results heading).
Output: results/postreview_preaction_hover.json
Run from the repository root: PYTHONPATH=src python scripts/61_preaction_hover.py
"""
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "src")
from sightrec.leakprobe import run_probe  # noqa: E402
from sightrec.paths import PROCESSED, RESULTS, ROOT  # noqa: E402
from sightrec.task import sample_metrics, user_bootstrap  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _load("geomctl", HERE / "60_geometry_control.py")  # detector, probe-frame builder, stats module, dump()
ST, dump, WARM_T = G.ST, G.dump, G.WARM_T

VISUAL_FALSE_POSITIVES = {  # (pre-action sample_id, candidate slug), found by viewing all 39 flagged pre-action titles
    ("opera_1751be7d-9535-4108-aa01-70e61d463f95", "bond_maintenance_system_kit"),
    ("opera_2cd81ff9-dbf2-42ad-a480-9db60012fe41", "garnier_micellar_water_for_waterproof_makeup_hydrating_facial_cleanser_makeup_remover_suitable_for_sensitive_skin_vegan_cruelty_free_13_5_fl_oz_400ml_2_count"),
    ("opera_6a7efae7-6b59-4721-ac2e-833c57738163", "case_album_for_polaroid_go_9035_9071_9070_instant_mini_camera_hard_organizer_portable_carry_travel_cover_storage_bag_black"),
    ("opera_7a9ff54e-9bde-4f92-bece-6bae3281a654", "ceramic_nonstick_12_pc_cookware_set"),
    ("opera_d96e2dbe-c5b6-41c9-8958-464facbe7e41", "becoming_who_i_was"),
}


def _screen_titles(item):
    kind, s_path, cache, sid, user, split, target, cands = item
    arr = np.asarray(Image.open(ROOT / s_path).convert("RGB"))
    lines = json.loads(cache.read_text())
    return [{"kind": kind, "sample_id": sid, "user_id": user, "split": split, "slug": c["slug"], "is_target": c["slug"] == target,
             "warm": G.title_warmth(arr, c["title_box"], lines), "orange_frac": c["hover_frac"]} for c in cands if c["visible"]]


def title_table():
    items = []
    for l in open(PROCESSED / "opera_choice_valid.jsonl"):
        s = json.loads(l)
        items.append(("click353", s["screenshot_path"], PROCESSED / "ocr_cache" / (s["sample_id"] + ".json"), s["sample_id"], s["user_id"],
                      s["split"], s["observed_choice"], s["screen"]["candidates"]))
    inp = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_prehover_input.jsonl")}
    for l in open(PROCESSED / "opera_prehover_screen_features.jsonl"):
        f = json.loads(l)
        s = inp[f["sample_id"]]
        items.append(("pre316", s["screenshot_path"], PROCESSED / "ocr_cache_prehover" / (s["sample_id"] + ".json"), s["sample_id"], s["user_id"],
                      s["split"], s["observed_choice"], f["candidates"]))
    with Pool(6) as p:
        out = p.map(_screen_titles, items)
    d = pd.DataFrame([r for o in out for r in o])
    d["hover"] = d.warm >= WARM_T
    d["hover_reviewed"] = d.hover & ~d.apply(lambda r: r.kind == "pre316" and (r.sample_id, r.slug) in VISUAL_FALSE_POSITIVES, axis=1)
    return d


# ---------------- Part II per-sample differences (shared with 62_equivalence_margins.py) ----------------

def _pivot(path, conds, extra=()):
    d = pd.read_csv(RESULTS / path)
    p = d.pivot_table(index=["sample_id", "user_id", *extra], columns="condition", values="rr").reset_index()
    return p.dropna(subset=conds)


def part2_diffs():
    """name -> DataFrame(sample_id, user_id, d) for the Part II comparisons and the OPeRA difference-in-differences."""
    out = {}
    p = _pivot("vlm_per_sample_holdout_users_prehover.csv", ["B3_raw", "B1"])
    out["visible 2B held-out (pre-registered primary) T+S - T"] = p.assign(d=p.B3_raw - p.B1)
    for m, suf in [("2B", ""), ("4B", "_q4b"), ("8B", "_q8b"), ("32B", "_q32b")]:
        q = pd.concat([_pivot(f"vlm_per_sample_{sp}_prehover{suf}.csv", ["B3_raw", "B1", "B1_ocr"]) for sp in ["dev_pilot", "holdout_users"]])
        out[f"visible 137 {m} T+S - T"] = q.assign(d=q.B3_raw - q.B1)
        out[f"visible 137 {m} T+S - T+OCR"] = q.assign(d=q.B3_raw - q.B1_ocr)
    gpath = RESULTS / "vlm_scores_prehover_gemma12b.jsonl"
    if gpath.exists():
        rows = []
        for l in open(gpath):
            r = json.loads(l)
            rows.append({"sample_id": r["sample_id"], "user_id": r["user_id"], "cond": r["condition"], "rr": sample_metrics(r["scores"], r["slugs"].index(r["target"]))["rr"]})
        v = pd.DataFrame(rows).pivot_table(index=["sample_id", "user_id"], columns="cond", values="rr").reset_index()
        out["visible 137 Gemma-12B T+S - T"] = v.assign(d=v.B3_raw - v.B1)
        out["visible 137 Gemma-12B T+S - T+OCR"] = v.assign(d=v.B3_raw - v.B1_ocr)
    for m in ["q2b", "q4b", "q8b", "q32b", "gemma12b"]:
        q = _pivot(f"page_metrics_{m}_per_sample.csv", ["P3_raw", "P1_vis"], extra=("split",))
        out[f"page-wide 316 {m} V+S - V"] = q.assign(d=q.P3_raw - q.P1_vis)
        if m == "q2b":
            h = q[q.split == "holdout_users"]
            out["page-wide 2B held-out (pre-registered) V+S - V"] = h.assign(d=h.P3_raw - h.P1_vis)
    q = _pivot("traj_metrics_q8b_per_sample.csv", ["T1_ocr", "P1_vis", "T3_traj"], extra=("split",))
    out["exposure history 8B 316 V+H - V"] = q.assign(d=q.T1_ocr - q.P1_vis)
    out["exposure history 8B 316 V+H+S - V+H"] = q.assign(d=q.T3_traj - q.T1_ocr)
    ct = _pivot("vlm_per_sample_holdout_users.csv", ["B3_raw", "B1"]).set_index("sample_id")
    ph = _pivot("vlm_per_sample_holdout_users_prehover.csv", ["B3_raw", "B1"]).set_index("sample_id")
    j = ph[["user_id"]].join((ct.B3_raw - ct.B1).rename("click")).join((ph.B3_raw - ph.B1).rename("pre")).dropna()
    out["DiD held-out 76 (click gain - pre gain)"] = j.reset_index().assign(d=j.click.values - j.pre.values)
    return {k: v[["sample_id", "user_id", "d"]].reset_index(drop=True) for k, v in out.items()}


def summ(df):
    return ST.summarize(df.d.to_numpy(), df.user_id.to_numpy())


def probe_subset(fa, fc, keep):
    a, c = fa[fa.screen_id.isin(keep)], fc[fc.screen_id.isin(keep)]
    fams = {"appearance": ["app_"], "app+ring": ["app_", "ring_"], "geometry": ["geo_"]}
    oa, pa = run_probe(a, fams)
    oc, pc = run_probe(c, fams)
    out = {}
    for f in fams:
        out[f] = {"clicktime_Hit@1": oa[f]["Hit@1"], "preaction_Hit@1": oc[f]["Hit@1"], "clicktime_MRR": oa[f]["MRR"], "preaction_MRR": oc[f]["MRR"],
                  **G.paired(pa[f], pc[f])}
    return out


def main():
    d = title_table()
    res = {"label": "post-review additional analysis (exploratory)", "detector": {"rule": "max over title OCR lines of median(R-B) of darker text pixels >= 25",
                                                                                   "threshold": WARM_T}}
    # ---- validation on click-time screens ----
    c = d[d.kind == "click353"]
    scr = c.groupby("sample_id").apply(lambda g: pd.Series({"t": bool((g.is_target & g.hover).any()), "nt": bool((~g.is_target & g.hover).any())}))
    gap = int(((d.warm >= 10) & (d.warm < 40)).sum())
    res["validation_clicktime_353"] = {
        "target_flagged_rate": float(c[c.is_target].hover.mean()), "non_target_title_flagged_rate": float(c[~c.is_target].hover.mean()),
        "screens_target_flagged": int(scr.t.sum()), "screens_non_target_flagged": int(scr.nt.sum()),
        "screens_non_target_flagged_without_target_flag": int((scr.nt & ~scr.t).sum()),
        "orange_frac>=0.1_target_rate": float((c[c.is_target].orange_frac >= 0.1).mean()),
        "orange_frac>=0.1_non_target_rate": float((c[~c.is_target].orange_frac >= 0.1).mean()),
        "titles_with_warmth_in_[10,40)_all_screens": gap, "titles_total_all_screens": int(len(d)),
        "note": "On click-time screens most flagged non-target titles co-occur with a flagged target (duplicate listings or fragments of the "
                "hovered title matched to another card), since only one title can be under the pointer."}
    # ---- prevalence on pre-action screens ----
    p = d[d.kind == "pre316"]
    sets = {"page-wide 316": set(p.sample_id)}
    s137 = [json.loads(l) for l in open(PROCESSED / "opera_choice_prehover_valid.jsonl")]
    sets["visible/audit 137"] = {s["sample_id"] for s in s137}
    sets["visible held-out 76"] = {s["sample_id"] for s in s137 if s["split"] == "holdout_users"}
    sets["page-wide held-out 167"] = set(p[p.split == "holdout_users"].sample_id)
    per = p.groupby("sample_id").apply(lambda g: pd.Series({
        "any": bool(g.hover.any()), "target": bool((g.is_target & g.hover).any()), "nontarget": bool((~g.is_target & g.hover).any()),
        "nontarget_reviewed": bool((~g.is_target & g.hover_reviewed).any()), "any_reviewed": bool(g.hover_reviewed.any()),
        "n_vis": int(len(g)), "n_flag": int(g.hover.sum())}))
    prev = {}
    for name, ids in sets.items():
        x = per.loc[sorted(ids)]
        tt = p[p.sample_id.isin(ids)]
        prev[name] = {"screens": int(len(x)), "screens_any_hover": int(x["any"].sum()), "screens_target_hover": int(x.target.sum()),
                      "screens_nontarget_hover": int(x.nontarget.sum()), "screens_nontarget_hover_after_review": int(x.nontarget_reviewed.sum()),
                      "screens_any_hover_after_review": int(x.any_reviewed.sum()),
                      "titles": int(len(tt)), "target_titles_flagged": int((tt.is_target & tt.hover).sum()),
                      "non_target_titles_flagged": int((~tt.is_target & tt.hover).sum()),
                      "non_target_titles_flagged_after_review": int((~tt.is_target & tt.hover_reviewed).sum())}
    res["preaction_prevalence"] = prev
    res["visual_review"] = {"flagged_preaction_titles": int(p.hover.sum()), "false_positives": len(VISUAL_FALSE_POSITIVES)}
    print(json.dumps(res, indent=1))

    excl = {"nontarget_hover": set(per.index[per.nontarget]), "any_hover": set(per.index[per["any"]]),
            "nontarget_hover_reviewed": set(per.index[per.nontarget_reviewed])}

    # ---- probe refit ----
    pairs = G.load_pairs()
    fa, fc = [], []
    fixed = (0.1366, 0.0120)
    for a, cc in pairs:
        fa += G.screen_rec(a, "ocr_cache", fixed)
        fc += G.screen_rec(cc, "ocr_cache_prehover", fixed)
    fa, fc = pd.DataFrame(fa), pd.DataFrame(fc)
    fa = fa[[x for x in fa.columns if x in ("screen_id", "group", "is_target") or x[:4] in ("app_", "ring", "geo_")]]
    fc = fc[fa.columns]
    ids = sorted(sets["visible/audit 137"])
    res["probe"] = {"all": probe_subset(fa, fc, set(ids))}
    for k, ex in excl.items():
        res["probe"][f"excl_{k}"] = probe_subset(fa, fc, set(ids) - ex)
        res["probe"][f"excl_{k}"]["n_excluded"] = len(set(ids) & ex)

    # ---- Part II and DiD ----
    P = part2_diffs()
    res["part2"] = {}
    for name, df in P.items():
        r = {"all": summ(df)}
        for k, ex in excl.items():
            keep = df[~df.sample_id.isin(ex)]
            r[f"excl_{k}"] = {**summ(keep), "n_excluded": int(len(df) - len(keep))}
        res["part2"][name] = r
    dump(res, "postreview_preaction_hover.json")
    for k, v in res["probe"].items():
        a = v["appearance"]
        print(f"probe {k:28s} n={a['n']} appearance Hit@1 {a['clicktime_Hit@1']:.3f} vs {a['preaction_Hit@1']:.3f} dHit1 {a['d_Hit@1']:+.3f} "
              f"[{a['d_Hit@1_CI95'][0]:+.3f}, {a['d_Hit@1_CI95'][1]:+.3f}] dMRR {a['d_MRR']:+.3f} [{a['d_MRR_CI95'][0]:+.3f}, {a['d_MRR_CI95'][1]:+.3f}]"
              f" | geometry dMRR {v['geometry']['d_MRR']:+.3f} [{v['geometry']['d_MRR_CI95'][0]:+.3f}, {v['geometry']['d_MRR_CI95'][1]:+.3f}]")
    for name, r in res["part2"].items():
        print("==", name)
        for k, x in r.items():
            print(f"   {k:28s} n={x['n']:3d} excl={x.get('n_excluded', 0):3d} {x['mean']:+.3f} [{x['CI95'][0]:+.3f}, {x['CI95'][1]:+.3f}] p={x['perm_p']:.3f}"
                  f" 90% [{x['CI90'][0]:+.3f}, {x['CI90'][1]:+.3f}]")


if __name__ == "__main__":
    main()
