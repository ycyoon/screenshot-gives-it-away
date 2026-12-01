"""Unblind and analyse the AgentNet Windows/macOS extension sample (the registered plan (paper, Section 5.8)).

Inputs
  --labels  rater 1's blind labels, one row per crop: crop, cursor (0/1), hover (0/1), unclear (0/1)
  --scores  rater 2's scores (scripts/35b_agentnet_extension_rater2.py): crop, vlm_score, vlm_cursor
  --key     the hidden key (scripts/34b_agentnet_extension_sample_and_crop.py): crop, step_uid, kind, image, X, Y
  existing sample (pooled analysis): selections/agentnet_winmac_cursor_labels_rater1.csv (rater 1, yes/no/unclear) and
            results/leak_agentnet_vlm_rater.csv (rater 2, per crop), restricted to the 56 steps that have both crops.

Pre-registered comparisons, for the extension alone and pooled with the 56 existing pairs:
  * action vs control rates (Wilson 95% CI) for rater-1 cursor, rater-2 cursor, rater-1 hover, rater-1 hover incl. unclear
  * exact McNemar (two-sided binomial test on the discordant pairs b = action only, c = control only) for the same four
  * Cohen's kappa between rater 1 and rater 2 on the cursor label (all crops of the pairs)
Rater-1 cursor = cursor == 1 (an unclear crop counts as no cursor, as in script 35). Hover incl. unclear = hover or unclear.
Existing labels are mapped as cursor = (cursor == "yes"), hover = (hover == "yes"), unclear = (hover == "unclear") by default
(the hover-specific unclear, which is what "hover incl. unclear" meant for the existing 5/0 and 8/1 counts);
--existing_unclear any also counts cursor == "unclear".

Output: results/leak_agentnet_extension.json (and the unblinded per-crop table next to the key, --unblinded).
Run from the repository root: python scripts/36_agentnet_extension_eval.py --labels L.csv [--data DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
MEASURES = ["r1_cursor", "r2_cursor", "r1_hover", "r1_hover_or_unclear"]


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return {"n_crops": int(len(x)), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None,
            "both_yes": int((x & y).sum()), "r1_only": int((x & ~y).sum()), "r2_only": int((~x & y).sum()), "both_no": int((~x & ~y).sum())}


def analyse(df):
    """df: one row per crop with step_uid, kind and the MEASURES columns (0/1); only steps with both crops are used."""
    a, c = df[df.kind == "action"], df[df.kind == "control"]
    p = a.merge(c, on="step_uid", suffixes=("_a", "_c"))
    out = {"pairs": int(len(p))}
    for m in MEASURES:
        x, y = p[m + "_a"].astype(bool), p[m + "_c"].astype(bool)
        b_, c_ = int((x & ~y).sum()), int((~x & y).sum())
        out[m] = {"action": f"{int(x.sum())}/{len(p)}", "action_rate": float(x.mean()), "action_CI95": wilson(int(x.sum()), len(p)),
                  "control": f"{int(y.sum())}/{len(p)}", "control_rate": float(y.mean()), "control_CI95": wilson(int(y.sum()), len(p)),
                  "b_action_only": b_, "c_control_only": c_, "both": int((x & y).sum()), "neither": int((~x & ~y).sum()),
                  "mcnemar_exact_p": float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else None}
    crops = df[df.step_uid.isin(p.step_uid)]
    out["kappa_cursor_r1_r2"] = kappa(crops.r1_cursor, crops.r2_cursor)
    return out


def load_extension(args):
    key = pd.read_csv(args.key, dtype={"crop": str})
    lab = pd.read_csv(args.labels, dtype={"crop": str})
    sc = pd.read_csv(args.scores, dtype={"crop": str})
    for name, t, cols in [("labels", lab, ["crop", "cursor", "hover", "unclear"]), ("scores", sc, ["crop", "vlm_score"])]:
        miss = [c for c in cols if c not in t.columns]
        assert not miss, f"{name}: missing columns {miss}"
        assert t.crop.is_unique, f"{name}: duplicate crop names"
    for col in ["cursor", "hover", "unclear"]:
        bad = ~lab[col].isin([0, 1])
        assert not bad.any(), f"labels: {col} must be 0/1 (rows {list(lab.index[bad])[:10]})"
    ks, ls_, ss = set(key.crop), set(lab.crop), set(sc.crop)
    assert ls_ == ks, f"labels vs key: {len(ks - ls_)} crops unlabelled, {len(ls_ - ks)} unknown crops"
    assert ss == ks, f"scores vs key: {len(ks - ss)} crops unscored, {len(ss - ks)} unknown crops"
    d = key.merge(lab, on="crop").merge(sc, on="crop")
    d["r1_cursor"] = d.cursor.astype(int)
    d["r2_cursor"] = (d.vlm_score > 0.5).astype(int)  # pre-registered threshold
    d["r1_hover"] = d.hover.astype(int)
    d["r1_hover_or_unclear"] = (d.hover.astype(bool) | d.unclear.astype(bool)).astype(int)
    d["sample"] = "extension"
    return d


def load_existing(args):
    r1 = pd.read_csv(ROOT / "selections/agentnet_winmac_cursor_labels_rater1.csv", dtype={"crop_id": str})
    r2 = pd.read_csv(ROOT / "results/leak_agentnet_vlm_rater.csv", dtype={"crop_id": str})
    r2 = r2[r2.platform != "Ubuntu"][["crop_id", "vlm_score"]]
    d = r1.merge(r2, on="crop_id", how="left")
    assert d.vlm_score.notna().all(), "existing Win/Mac crops without a rater-2 score"
    unclear = d.hover.eq("unclear") | (d.cursor.eq("unclear") if args.existing_unclear == "any" else False)
    d = d.rename(columns={"crop_id": "crop"})
    d["r1_cursor"] = d.cursor.eq("yes").astype(int)
    d["r2_cursor"] = (d.vlm_score > 0.5).astype(int)
    d["r1_hover"] = d.hover.eq("yes").astype(int)
    d["r1_hover_or_unclear"] = (d.hover.eq("yes") | unclear).astype(int)
    d["sample"] = "existing"
    paired = set(d[d.kind == "action"].step_uid) & set(d[d.kind == "control"].step_uid)
    return d[d.step_uid.isin(paired)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="rater-1 label CSV (crop, cursor, hover, unclear)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--scores", default=None, help="default: DATA/interim/agentnet_crops_ext/rater2_scores.csv")
    ap.add_argument("--key", default=None, help="default: DATA/interim/agentnet_crops_ext/key_hidden/key.csv")
    ap.add_argument("--out", default=str(ROOT / "results/leak_agentnet_extension.json"))
    ap.add_argument("--unblinded", default=None, help="default: DATA/interim/agentnet_crops_ext/key_hidden/unblinded.csv")
    ap.add_argument("--existing_unclear", choices=["hover", "any"], default="hover")
    a = ap.parse_args()
    D = Path(a.data) / "interim/agentnet_crops_ext"
    a.scores = a.scores or D / "rater2_scores.csv"
    a.key = a.key or D / "key_hidden/key.csv"
    a.unblinded = a.unblinded or D / "key_hidden/unblinded.csv"

    ext = load_extension(a)
    old = load_existing(a)
    assert not set(ext.step_uid.str.split("#").str[0]) & set(old.step_uid.str.split("#").str[0]), "task overlap with existing sample"
    cols = ["sample", "crop", "step_uid", "kind"] + MEASURES + ["vlm_score"]
    pooled = pd.concat([ext[cols], old[cols]], ignore_index=True)
    ext[["crop", "step_uid", "kind", "image", "X", "Y", "cursor", "hover", "unclear", "vlm_score"] + MEASURES].sort_values(
        ["step_uid", "kind"]).to_csv(a.unblinded, index=False)

    res = {"labels": str(a.labels), "rater2": "Qwen/Qwen3-VL-8B-Instruct, P(Yes)/(P(Yes)+P(No)) > 0.5",
           "existing_unclear_mapping": a.existing_unclear,
           "extension": analyse(ext), "existing_56": analyse(old), "pooled": analyse(pooled)}
    for sysname in ["Windows", "Darwin"]:  # descriptive only (not pre-registered)
        steps = json.load(open(ROOT / "selections/agentnet_winmac_steps_ext.json"))
        uids = {s["step_uid"] for s in steps if s["system"] == sysname}
        res[f"extension_{sysname}_descriptive"] = analyse(ext[ext.step_uid.isin(uids)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for part in ["extension", "existing_56", "pooled"]:
        r = res[part]
        print(f"== {part}: {r['pairs']} pairs; kappa(cursor) = {r['kappa_cursor_r1_r2']['kappa']:.3f} on {r['kappa_cursor_r1_r2']['n_crops']} crops")
        for m in MEASURES:
            q = r[m]
            p = "NA" if q["mcnemar_exact_p"] is None else f"{q['mcnemar_exact_p']:.3g}"
            print(f"  {m:22s} action {q['action']:>8s}  control {q['control']:>8s}  b/c {q['b_action_only']}/{q['c_control_only']}  p = {p}")
    print("->", a.out)
