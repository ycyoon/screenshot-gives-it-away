"""WebLINX next-click test: does the action-time screenshot raise a VLM's next-click accuracy over an earlier screenshot?

Pairs = the WebLINX click turns of the demonstrations in --demos that have an earlier same-URL control screen
(src/sightrec/weblinx.py, all candidates): 633 pairs for the initial 120 demonstrations, 1,995 for the 380 replication
demonstrations, 2,628 for all 500. Input: the last <=6 chat utterances before the click + one screenshot (action-time or
control). The target element's text is NOT given. Qwen3-VL-8B outputs click(x, y) in [0, 1000] relative coordinates;
Qwen2.5-VL-7B outputs pixels of its resized image. hit = point inside the target bbox on the screen shown.
--n N keeps the first N pairs of a seeded shuffle (the pre-registered pilot used --n 100); --n 0 keeps all pairs.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.models import REVISIONS
from sightrec.paths import RESULTS
from sightrec.weblinx import build

MODELS = {k: (m, REVISIONS[m]) for k, m in [("qwen3vl8b", "Qwen/Qwen3-VL-8B-Instruct"), ("qwen25vl7b", "Qwen/Qwen2.5-VL-7B-Instruct")]}
ROOT = Path("data/raw/weblinx/demonstrations")
PROMPT = ("You are a web navigator helping a user through a chat. Below is the recent conversation and a screenshot of the "
          "browser. Predict where the navigator clicks next. Answer only with click(x, y), where {coord}.\n\n## Conversation\n{chat}")
COORD = {"qwen3vl8b": "x and y are integers in [0, 1000] relative to the image width and height",
         "qwen25vl7b": "x and y are pixel coordinates in the image"}


def chat_before(demo, turn_index, k=6):
    rp = json.load(open(ROOT / demo / "replay.json"))["data"][:turn_index]
    u = [f"{t['speaker']}: {t['utterance']}" for t in rp if t.get("type") == "chat" and t.get("utterance")]
    return "\n".join(u[-k:]) or "(no conversation yet)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3vl8b", choices=list(MODELS))
    ap.add_argument("--demos", default=None, help="file of demo ids, e.g. selections/weblinx_demos_initial120.txt (default: all downloaded)")
    args = ap.parse_args()
    act, ctl, _ = build(ROOT, False, demos=args.demos)
    by = {a["screen_id"]: a for a in act}
    pairs = sorted(ctl, key=lambda c: c["screen_id"])
    random.Random(20261108).shuffle(pairs)
    pairs = pairs[: args.n] if args.n else pairs

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
    mid, rev = MODELS[args.model]
    cls = Qwen3VLForConditionalGeneration if args.model == "qwen3vl8b" else Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = cls.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()
    out_path = RESULTS / args.out
    done = {(json.loads(l)["screen_id"], json.loads(l)["screen"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, c in enumerate(pairs):
        a = by[c["screen_id"]]
        chat = chat_before(c["group"], a["turn_index"])
        for screen, img_path, box in [("action", a["img"], a["boxes"][0]), ("control", c["img"], c["boxes"][0])]:
            if (c["screen_id"], screen) in done:
                continue
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT.format(chat=chat, coord=COORD[args.model])}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=32, do_sample=False)
            txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
            if not m:
                px = py = None
            elif args.model == "qwen3vl8b":
                px, py = float(m.group(1)) / 1000 * W, float(m.group(2)) / 1000 * H
            else:  # absolute pixels on the smart-resized image
                rh, rw = int(inp["image_grid_thw"][0][1]) * 14, int(inp["image_grid_thw"][0][2]) * 14
                px, py = float(m.group(1)) / rw * W, float(m.group(2)) / rh * H
            hit = bool(m) and box[0] <= px <= box[2] and box[1] <= py <= box[3]
            fo.write(json.dumps({"screen_id": c["screen_id"], "group": c["group"], "screen": screen, "W": W, "H": H, "box": box,
                                 "px": px, "py": py, "hit": hit, "raw": txt[:100]}) + "\n")
            fo.flush()
        if k % 10 == 0:
            print(k, len(pairs), flush=True)


if __name__ == "__main__":
    main()
