"""Second WebLINX extension (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)part A): next-click predictions on the new 500 demos.

One pass per pair with the model loaded once (before the slow pair building, so the GPU memory is reserved first).
Pairs, prompt, decoding and scoring are those of the existing scripts, unchanged:
  scripts/41  next-click pairs (action-time A, earlier same-URL screen C1), own-box hit  -> e2_ext2_{MODEL}_sK.jsonl
  scripts/48  placebo screen C2 (next earlier qualifying screen), own-box hit           -> e2_ext2_placebo_qwen3vl8b_sK.jsonl
  scripts/45  patch swap on pairs with the target at the same position (<3 px) and equal
              screenshot size; A' = A with C1's patch, C' = C1 with A's patch (+8 px)   -> e2_ext2_patchswap_qwen3vl8b_sK.jsonl
Record formats are identical to e2_500_*.jsonl, e2_placebo_*.jsonl and e2_patchswap_*.jsonl. Qwen2.5-VL-7B: A and C1 only.

  python scripts/78b_weblinx_extension2_infer.py --model qwen3vl8b --shard K --nshards N   (from the repo root, GPU)
Resumable: records already in the output files are skipped.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.weblinx import build  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e2 = _load("e2", "41_weblinx_next_click.py")
ps = _load("ps", "45_weblinx_patch_swap.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="selections/weblinx_demos_extension2_500.txt")
    ap.add_argument("--model", default="qwen3vl8b", choices=list(e2.MODELS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--weblinx_root", default=str(e2.ROOT))
    ap.add_argument("--tag", default="ext2", help="output name tag (e2_{tag}_...); used for the reproduction check")
    ap.add_argument("--out_dir", default=str(RESULTS))
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
    mid, rev = e2.MODELS[args.model]
    cls = Qwen3VLForConditionalGeneration if args.model == "qwen3vl8b" else Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = cls.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()
    print("model loaded", mid, rev, flush=True)

    root = Path(args.weblinx_root)
    e2.ROOT = root
    act, ctl, stats = build(root, False, demos=args.demos, second_control=True)
    by = {a["screen_id"]: a for a in act}
    pairs = sorted(ctl, key=lambda c: c["screen_id"])[args.shard::args.nshards]
    print(stats, "pairs in shard", len(pairs), flush=True)

    def predict(img, chat):
        W, H = img.size
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": e2.PROMPT.format(chat=chat, coord=e2.COORD[args.model])}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
        if not m:
            px = py = None
        elif args.model == "qwen3vl8b":
            px, py = float(m.group(1)) / 1000 * W, float(m.group(2)) / 1000 * H
        else:  # absolute pixels on the smart-resized image (as scripts/41)
            rh, rw = int(inp["image_grid_thw"][0][1]) * 14, int(inp["image_grid_thw"][0][2]) * 14
            px, py = float(m.group(1)) / rw * W, float(m.group(2)) / rh * H
        return W, H, px, py, bool(m), txt

    def hit(ok, px, py, box):
        return ok and box[0] <= px <= box[2] and box[1] <= py <= box[3]

    def opened(name):
        p = Path(args.out_dir) / name
        recs = [json.loads(l) for l in open(p)] if p.exists() else []
        return open(p, "a"), {(r["screen_id"], r["screen"]) for r in recs}

    f_e2, d_e2 = opened(f"e2_{args.tag}_{args.model}_s{args.shard}.jsonl")
    q3 = args.model == "qwen3vl8b"
    if q3:
        f_pl, d_pl = opened(f"e2_{args.tag}_placebo_qwen3vl8b_s{args.shard}.jsonl")
        f_sw, d_sw = opened(f"e2_{args.tag}_patchswap_qwen3vl8b_s{args.shard}.jsonl")
    n_sw = n_pl = 0
    for k, c in enumerate(pairs):
        a = by[c["screen_id"]]
        sid = c["screen_id"]
        chat = e2.chat_before(c["group"], a["turn_index"])
        # next-click test (scripts/41)
        for screen, img_path, box in [("action", a["img"], a["boxes"][0]), ("control", c["img"], c["boxes"][0])]:
            if (sid, screen) in d_e2:
                continue
            W, H, px, py, ok, txt = predict(Image.open(img_path).convert("RGB"), chat)
            f_e2.write(json.dumps({"screen_id": sid, "group": c["group"], "screen": screen, "W": W, "H": H, "box": box,
                                   "px": px, "py": py, "hit": hit(ok, px, py, box), "raw": txt[:100]}) + "\n")
            f_e2.flush()
        if not q3:
            continue
        # placebo (scripts/48)
        if "ctl2" in c:
            n_pl += 1
            if (sid, "control2") not in d_pl:
                c2 = c["ctl2"]
                box = c2["boxes"][0]
                W, H, px, py, ok, txt = predict(Image.open(c2["img"]).convert("RGB"), chat)
                f_pl.write(json.dumps({"screen_id": sid, "group": c["group"], "screen": "control2", "W": W, "H": H, "box": box,
                                       "px": px, "py": py, "hit": hit(ok, px, py, box), "ctl2_shot": c2["ctl_shot"], "raw": txt[:100]}) + "\n")
                f_pl.flush()
        # patch swap (scripts/45): same position (<3 px) and same screenshot size
        ba, bc = a["boxes"][0], c["boxes"][0]
        if max(abs(u - v) for u, v in zip(ba, bc)) >= 3:
            continue
        A, C = Image.open(a["img"]).convert("RGB"), Image.open(c["img"]).convert("RGB")
        if A.size != C.size:
            continue
        W0, H0 = A.size
        P = ps.PAD
        if min(W0, int(bc[2]) + P) <= max(0, int(bc[0]) - P) or min(H0, int(bc[3]) + P) <= max(0, int(bc[1]) - P):
            print("skip patch swap (target patch outside the screenshot)", sid, flush=True)
            continue
        n_sw += 1
        for name, img in [("action_with_earlier_patch", ps.swap(A, C, bc)), ("earlier_with_action_patch", ps.swap(C, A, bc))]:
            if (sid, name) in d_sw:
                continue
            W, H, px, py, ok, txt = predict(img, chat)
            f_sw.write(json.dumps({"screen_id": sid, "group": c["group"], "screen": name, "W": W, "H": H, "box_earlier": bc,
                                   "box_action": ba, "px": px, "py": py, "raw": txt[:100]}) + "\n")
            f_sw.flush()
        if k % 25 == 0:
            print(k, len(pairs), "placebo", n_pl, "swap", n_sw, flush=True)
    print("done", len(pairs), "placebo", n_pl, "swap", n_sw, flush=True)


if __name__ == "__main__":
    main()
