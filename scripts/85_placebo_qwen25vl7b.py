"""WebLINX placebo control with Qwen2.5-VL-7B (pre-registered 2026-12-02, registered plan).

Zero-shot Qwen/Qwen2.5-VL-7B-Instruct (pinned revision in sightrec.models.REVISIONS), prompt, decoding (greedy, max 32
new tokens), parsing and scoring of scripts/41 for Qwen2.5-VL (pixel coordinates of the processor-resized image, original
resolution, hit = point inside the shown screen's own target box). Screen: C2 of scripts/48 (the next earlier qualifying
same-URL screen) for
  first500   the 1,708 placebo pairs of the 500 demonstrations (selections/weblinx_demos_all500.txt)
  ext2       the 1,810 placebo pairs of the second extension (selections/weblinx_demos_extension2_500.txt)
The pair sets and C2 screens are checked against the Qwen3-VL-8B placebo files (e2_placebo_qwen3vl8b_s*.jsonl,
e2_ext2_placebo_qwen3vl8b_s*.jsonl). A and C1 predictions are the existing Qwen2.5-VL-7B files (e2_500_qwen25vl7b.jsonl,
e2_ext2_qwen25vl7b_s*.jsonl).
Analysis: DiD = (A - C1) - (C1 - C2) per sample and pooled (3,518 pairs), plus on the Qwen3-VL-8B common sets (pairs with
patch swap and placebo; 1,375 + 1,475). Demonstration-clustered bootstrap 95% CI (4,000) and sign-flip p (10,000).
Pre-registered reading (as for Qwen3-VL-8B): pooled DiD CI lower bound > 0 -> "action-time gain beyond recency".

  python release/scripts/85_placebo_qwen25vl7b.py infer --sample first500|ext2 --shard K --nshards N   (project root, GPU)
  python release/scripts/85_placebo_qwen25vl7b.py analyze
Outputs: results/placebo_qwen25vl7b_preds_<sample>_s<K>.jsonl (resumable), results/placebo_qwen25vl7b.json,
results/placebo_qwen25vl7b_per_pair.jsonl
"""
import argparse
import glob
import importlib.util
import json
import re
import sys
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
import sightrec.models  # noqa: E402,F401
from sightrec.paths import RESULTS  # noqa: E402

DEMOS = {"first500": REL / "selections/weblinx_demos_all500.txt", "ext2": REL / "selections/weblinx_demos_extension2_500.txt"}
Q3_PLACEBO = {"first500": "e2_placebo_qwen3vl8b_s*.jsonl", "ext2": "e2_ext2_placebo_qwen3vl8b_s*.jsonl"}
Q7_E2 = {"first500": "e2_500_qwen25vl7b.jsonl", "ext2": "e2_ext2_qwen25vl7b_s*.jsonl"}
Q3_SWAP = {"first500": "e2_patchswap_qwen3vl8b_s*.jsonl", "ext2": "e2_ext2_patchswap_qwen3vl8b_s*.jsonl"}
Q3_E2 = {"first500": "e2_500_qwen3vl8b.jsonl", "ext2": "e2_ext2_qwen3vl8b_s*.jsonl"}
LABEL = "pre-registered 2026-12-02 (registered plan)"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, REL / "scripts" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(pattern):
    import pandas as pd
    fs = sorted(glob.glob(str(RESULTS / pattern)))
    return pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in fs]) if fs else pd.DataFrame()


def cmd_infer(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    e2 = _load("e2", "41_weblinx_next_click.py")
    from sightrec.weblinx import build
    mid, rev = e2.MODELS["qwen25vl7b"]
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()
    print("model loaded", mid, rev, flush=True)
    act, ctl, stats = build(e2.ROOT, False, demos=DEMOS[args.sample], second_control=True)
    by = {a["screen_id"]: a for a in act}
    pairs = sorted([c for c in ctl if "ctl2" in c], key=lambda c: c["screen_id"])
    q3 = read(Q3_PLACEBO[args.sample]).drop_duplicates("screen_id").set_index("screen_id")
    assert sorted(q3.index) == [c["screen_id"] for c in pairs], "placebo pairs differ from the Qwen3-VL-8B placebo files"
    assert all(q3.ctl2_shot[c["screen_id"]] == c["ctl2"]["ctl_shot"] for c in pairs), "C2 screens differ"
    pairs = pairs[args.shard::args.nshards]
    print(stats, "placebo pairs in shard", len(pairs), flush=True)
    out_path = RESULTS / f"placebo_qwen25vl7b_preds_{args.sample}_s{args.shard}.jsonl"
    done = {json.loads(l)["screen_id"] for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, c in enumerate(pairs):
        if c["screen_id"] in done:
            continue
        a, c2 = by[c["screen_id"]], c["ctl2"]
        chat = e2.chat_before(c["group"], a["turn_index"])
        img = Image.open(c2["img"]).convert("RGB")
        W, H = img.size
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": e2.PROMPT.format(chat=chat, coord=e2.COORD["qwen25vl7b"])}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
        if m:  # absolute pixels on the smart-resized image (as scripts/41)
            rh, rw = int(inp["image_grid_thw"][0][1]) * 14, int(inp["image_grid_thw"][0][2]) * 14
            px, py = float(m.group(1)) / rw * W, float(m.group(2)) / rh * H
        else:
            px = py = None
        box = c2["boxes"][0]
        hit = bool(m) and box[0] <= px <= box[2] and box[1] <= py <= box[3]
        fo.write(json.dumps({"screen_id": c["screen_id"], "group": c["group"], "screen": "control2", "sample": args.sample, "W": W, "H": H,
                             "box": box, "px": px, "py": py, "hit": hit, "ctl2_shot": c2["ctl_shot"], "raw": txt[:100]}) + "\n")
        fo.flush()
        if k % 50 == 0:
            print(k, len(pairs), flush=True)
    print("done", flush=True)


def cmd_analyze(args):
    import numpy as np
    import pandas as pd
    from sightrec.stats import summarize

    def S(d, g):
        return summarize(np.asarray(d, float), np.asarray(g), equiv=False)

    def block(d):
        g = d.group
        return {"n_pairs": int(len(d)), "n_demos": int(g.nunique()), "hit_rates": {k: float(d[k].mean()) for k in ["A", "C1", "C2"]},
                "parse_rate_C2": float(d.C2_parsed.mean()),
                "action_A_minus_C1": S(d.A - d.C1, g), "placebo_C1_minus_C2": S(d.C1 - d.C2, g),
                "DiD_A_minus_C1_minus_C1_minus_C2": S((d.A - d.C1) - (d.C1 - d.C2), g)}

    D, common = {}, {}
    for smp in ["first500", "ext2"]:
        c2 = read(f"placebo_qwen25vl7b_preds_{smp}_s*.jsonl").drop_duplicates("screen_id").set_index("screen_id")
        q3 = read(Q3_PLACEBO[smp]).drop_duplicates("screen_id").set_index("screen_id")
        assert sorted(c2.index) == sorted(q3.index), (smp, len(c2), len(q3))
        assert (c2.ctl2_shot == q3.ctl2_shot.loc[c2.index]).all()
        e = read(Q7_E2[smp]).drop_duplicates(["screen_id", "screen"])
        A = e[e.screen == "action"].set_index("screen_id").hit.astype(float)
        C1 = e[e.screen == "control"].set_index("screen_id").hit.astype(float)
        d = c2[["group"]].assign(C2=c2.hit.astype(float), C2_parsed=c2.px.notna().astype(float), sample=smp)
        d = d.join(A.rename("A")).join(C1.rename("C1"))
        assert d[["A", "C1"]].notna().all().all(), smp
        D[smp] = d
        # Qwen3-VL-8B common set (scripts/71 / 78c: pairs with patch swap and placebo and A/C1)
        sw = read(Q3_SWAP[smp]).drop_duplicates(["screen_id", "screen"])
        sw_ok = sw.groupby("screen_id").screen.nunique()
        sw_ids = set(sw_ok.index[sw_ok == 2])
        e3 = read(Q3_E2[smp]).drop_duplicates(["screen_id", "screen"])
        e3_ok = e3.groupby("screen_id").screen.nunique()
        common[smp] = sorted(sw_ids & set(q3.index) & set(e3_ok.index[e3_ok == 2]))
    res = {"label": LABEL, "model": "Qwen/Qwen2.5-VL-7B-Instruct (sightrec.models.REVISIONS)",
           "first500": block(D["first500"]), "ext2": block(D["ext2"]), "pooled": block(pd.concat([D["first500"], D["ext2"]]))}
    cs = {smp: D[smp].loc[[i for i in common[smp] if i in D[smp].index]] for smp in D}
    assert all(len(cs[s]) == len(common[s]) for s in D)
    res["common_set"] = {"note": "Qwen3-VL-8B common-set pair IDs (patch swap + placebo); Qwen2.5-VL-7B A, C1, C2 on own boxes",
                         "first500": block(cs["first500"]), "ext2": block(cs["ext2"]), "pooled": block(pd.concat([cs["first500"], cs["ext2"]]))}
    did = res["pooled"]["DiD_A_minus_C1_minus_C1_minus_C2"]
    pla = res["pooled"]["placebo_C1_minus_C2"]
    res["preregistered_decision_pooled_DiD"] = "action-time gain beyond recency" if did["CI95"][0] > 0 else "leak part not distinguishable from 0"
    res["placebo_reading_scripts49_rule"] = ("action-time gain not explained by recency" if pla["CI95"][0] <= 0 <= pla["CI95"][1] and did["CI95"][0] > 0
                                             else "recency component present" if pla["CI95"][0] > 0 else "inconclusive")
    json.dump(res, open(RESULTS / "placebo_qwen25vl7b.json", "w"), indent=1)
    allp = pd.concat([D["first500"], D["ext2"]])
    cset = set(common["first500"]) | set(common["ext2"])
    with open(RESULTS / "placebo_qwen25vl7b_per_pair.jsonl", "w") as f:
        for sid, r in allp.iterrows():
            f.write(json.dumps({"screen_id": sid, "group": r.group, "sample": r["sample"], "A": int(r.A), "C1": int(r.C1), "C2": int(r.C2),
                                "C2_parsed": bool(r.C2_parsed), "in_qwen3vl8b_common_set": sid in cset}) + "\n")

    def fmt(v):
        return f"{v['mean']:+.4f} [{v['CI95'][0]:+.4f}, {v['CI95'][1]:+.4f}] p={v['perm_p']:.4f} (n={v['n']}, demos={v['clusters']})"
    for name, b in [("first500", res["first500"]), ("ext2", res["ext2"]), ("pooled", res["pooled"]),
                    ("common first500", res["common_set"]["first500"]), ("common ext2", res["common_set"]["ext2"]),
                    ("common pooled", res["common_set"]["pooled"])]:
        print("==", name, {k: round(v, 4) for k, v in b["hit_rates"].items()}, "parse C2", round(b["parse_rate_C2"], 3))
        for k in ["action_A_minus_C1", "placebo_C1_minus_C2", "DiD_A_minus_C1_minus_C1_minus_C2"]:
            print(f"  {k:36s} {fmt(b[k])}")
    print("decision:", res["preregistered_decision_pooled_DiD"], "|", res["placebo_reading_scripts49_rule"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("infer")
    a.add_argument("--sample", required=True, choices=list(DEMOS))
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--nshards", type=int, default=1)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"infer": cmd_infer, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
