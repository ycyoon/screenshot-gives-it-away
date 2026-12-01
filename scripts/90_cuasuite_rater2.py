#!/usr/bin/env python
"""CUA-Suite: rater 2 (Qwen3-VL-8B) on every rule crop. Pre-registration: the registered plan (paper, Section 5.8).

Same prompt / scoring as scripts/35_agentnet_cursor_rater.py: 240x240 crop centred on the click point, upscaled
to 480x480 (LANCZOS); score = P(Yes)/(P(Yes)+P(No)) at the first answer token; cursor near click = score > 0.5.
Input : data/interim/cuasuite_crops/rule_frames.json + rules/<uid>_<rule>.png  (from 90_cuasuite_frames.py)
Output: release/results/cuasuite_rater2_scores.json
"""
import json, os, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "release/src"))
from sightrec.models import REVISIONS  # noqa: E402

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = REVISIONS[MODEL]
INT = ROOT / "data/interim/cuasuite_crops"
OUT = ROOT / "release/results/cuasuite_rater2_scores.json"
PROMPT = ("This image is a crop of a computer screen. Look at the exact centre of the image. "
          "Is a mouse pointer (an arrow, a pointing hand, or a text I-beam cursor) visible with its tip within about "
          "25 pixels of the centre (in the original 240x240 crop, i.e. about 50 pixels in this enlarged image)? Answer Yes or No.")
RULES = ["R1", "R1b", "R2", "R3", "R4", "R5", "R4s", "R5s"]


def safe(uid):
    return uid.replace("|", "__").replace(" ", "_").replace(":", "-")


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda:0").eval()
    yes, no = [proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ["Yes", "No"]]
    rows = json.load(open(INT / "rule_frames.json"))["rows"]
    scores = {}
    for n, r in enumerate(rows):
        for rule in RULES:
            img = Image.open(INT / "rules" / f"{safe(r['uid'])}_{rule}.png").convert("RGB").resize((480, 480), Image.LANCZOS)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                lp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
            scores[f"{r['uid']}#{rule}"] = float(torch.sigmoid(lp[yes] - lp[no]))
        if n % 50 == 0:
            print(n, flush=True)
    json.dump(dict(model=f"{MODEL}@{REV[:8]}", threshold=0.5, prompt=PROMPT, scores=scores), open(OUT, "w"), indent=0)
    print("wrote", OUT, len(scores))


if __name__ == "__main__":
    main()
