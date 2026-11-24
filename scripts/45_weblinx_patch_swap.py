"""Target-patch swap on WebLINX: attribute the action-time accuracy gain to the target region.

Pairs: all 500 demos, target at the same position on both screens (<3 px per coordinate) and equal screenshot sizes.
Patch = target box + 8 px margin. Images:
  A' = action-time screen with the earlier screen's patch      C' = earlier screen with the action-time patch
Same prompt and model as the next-click test (Qwen3-VL-8B). Original A/C predictions are reused from e2_500_qwen3vl8b.jsonl.
Scoring for the common-box re-scoring and the patch swap uses the earlier screen's box (see scripts/46_robustness_analyses.py).
"""
import argparse
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.weblinx import build

spec = importlib.util.spec_from_file_location("e2", "scripts/41_weblinx_next_click.py")
e2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2)
PAD = 8


def same_pairs(demos):
    act, ctl, _ = build(e2.ROOT, False, demos=demos)
    by = {a["screen_id"]: a for a in act}
    out = []
    for c in ctl:
        a = by[c["screen_id"]]
        ba, bc = a["boxes"][0], c["boxes"][0]
        if max(abs(u - v) for u, v in zip(ba, bc)) >= 3:
            continue
        ia, ic = Image.open(a["img"]), Image.open(c["img"])
        if ia.size != ic.size:
            continue
        out.append((a, c))
    return out


def swap(dst, src, box):
    W, H = dst.size
    x0, y0, x1, y1 = max(0, int(box[0]) - PAD), max(0, int(box[1]) - PAD), min(W, int(box[2]) + PAD), min(H, int(box[3]) + PAD)
    out = dst.copy()
    out.paste(src.crop((x0, y0, x1, y1)), (x0, y0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/raw/weblinx/demo_ids_500.txt")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="e2_patchswap_qwen3vl8b.jsonl")
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    mid, rev = e2.MODELS["qwen3vl8b"]
    proc = AutoProcessor.from_pretrained(mid, revision=rev)  # load first: pair selection is slow and GPUs are shared
    model = Qwen3VLForConditionalGeneration.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()
    pairs = sorted(same_pairs(args.demos), key=lambda p: p[0]["screen_id"])
    pairs = pairs[args.shard::args.nshards]
    print("pairs in shard", len(pairs), flush=True)
    out_path = RESULTS / args.out
    done = {(json.loads(l)["screen_id"], json.loads(l)["screen"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, (a, c) in enumerate(pairs):
        chat = e2.chat_before(c["group"], a["turn_index"])
        A, C = Image.open(a["img"]).convert("RGB"), Image.open(c["img"]).convert("RGB")
        box = c["boxes"][0]
        W0, H0 = A.size
        if min(W0, int(box[2]) + PAD) <= max(0, int(box[0]) - PAD) or min(H0, int(box[3]) + PAD) <= max(0, int(box[1]) - PAD):
            print("skip (target patch outside the screenshot)", c["screen_id"], flush=True)
            continue
        for name, img in [("action_with_earlier_patch", swap(A, C, box)), ("earlier_with_action_patch", swap(C, A, box))]:
            if (c["screen_id"], name) in done:
                continue
            W, H = img.size
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": e2.PROMPT.format(chat=chat, coord=e2.COORD["qwen3vl8b"])}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=32, do_sample=False)
            txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
            px, py = (float(m.group(1)) / 1000 * W, float(m.group(2)) / 1000 * H) if m else (None, None)
            fo.write(json.dumps({"screen_id": c["screen_id"], "group": c["group"], "screen": name, "W": W, "H": H, "box_earlier": box,
                                 "box_action": a["boxes"][0], "px": px, "py": py, "raw": txt[:100]}) + "\n")
            fo.flush()
        if k % 50 == 0:
            print(k, len(pairs), flush=True)


if __name__ == "__main__":
    main()
