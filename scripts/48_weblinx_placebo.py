"""WebLINX placebo comparison: next-click accuracy on a second, earlier screen C2 of the same page.

For the next-click test pairs (action-time A, earlier screen C1) that also have an earlier qualifying screen C2 of the same URL, run the
same model and prompt (same conversation context as the action) on C2. A and C1 predictions come from
e2_500_qwen3vl8b.jsonl. Placebo difference = hit(C1) - hit(C2); see scripts/49_placebo_eval.py.
"""
import argparse
import importlib.util
import json
import re
import sys

import torch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.paths import RESULTS
from sightrec.weblinx import build

spec = importlib.util.spec_from_file_location("e2", "scripts/41_weblinx_next_click.py")
e2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/raw/weblinx/demo_ids_500.txt")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="e2_placebo_qwen3vl8b.jsonl")
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    mid, rev = e2.MODELS["qwen3vl8b"]
    proc = AutoProcessor.from_pretrained(mid, revision=rev)  # load first: GPUs are shared and pair selection is slow
    model = Qwen3VLForConditionalGeneration.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()
    act, ctl, stats = build(e2.ROOT, False, demos=args.demos, second_control=True)
    by = {a["screen_id"]: a for a in act}
    pairs = sorted([c for c in ctl if "ctl2" in c], key=lambda c: c["screen_id"])[args.shard::args.nshards]
    print(stats, "pairs in shard", len(pairs), flush=True)
    out_path = RESULTS / args.out
    done = {json.loads(l)["screen_id"] for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, c in enumerate(pairs):
        if c["screen_id"] in done:
            continue
        a, c2 = by[c["screen_id"]], c["ctl2"]
        chat = e2.chat_before(c["group"], a["turn_index"])
        img = Image.open(c2["img"]).convert("RGB")
        W, H = img.size
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": e2.PROMPT.format(chat=chat, coord=e2.COORD["qwen3vl8b"])}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
        px, py = (float(m.group(1)) / 1000 * W, float(m.group(2)) / 1000 * H) if m else (None, None)
        box = c2["boxes"][0]
        hit = bool(m) and box[0] <= px <= box[2] and box[1] <= py <= box[3]
        fo.write(json.dumps({"screen_id": c["screen_id"], "group": c["group"], "screen": "control2", "W": W, "H": H, "box": box,
                             "px": px, "py": py, "hit": hit, "ctl2_shot": c2["ctl_shot"], "raw": txt[:100]}) + "\n")
        fo.flush()
        if k % 50 == 0:
            print(k, len(pairs), flush=True)


if __name__ == "__main__":
    main()
