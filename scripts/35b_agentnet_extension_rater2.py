"""Rater 2 for the AgentNet Windows/macOS extension sample (the registered plan (paper, Section 5.8)), blind to action/control.

Same model, revision, prompt, input size and rule as scripts/35_agentnet_cursor_rater.py: each 240x240 crop is enlarged
to 480x480 and Qwen3-VL-8B is asked whether a pointer tip lies within ~25 px of the centre; score = P(Yes)/(P(Yes)+P(No))
at the first answer token; cursor = score > 0.5. Reads only the blind crop directory written by
scripts/34b_agentnet_extension_sample_and_crop.py (never the key) and writes scores keyed by crop name:
  data/interim/agentnet_crops_ext/rater2_scores.csv  (crop, vlm_score, vlm_cursor)
Unblinding and analysis: scripts/36_agentnet_extension_eval.py.
Run from the repository root: python scripts/35b_agentnet_extension_rater2.py [--data DIR] [--device cuda:0]
"""
import argparse
import ast
import csv
import os
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sightrec.models import REVISIONS  # noqa: E402


def prompt_of_script35():
    """The PROMPT constant of script 35, read from its source so that both runs use the identical text."""
    tree = ast.parse((ROOT / "scripts/35_agentnet_cursor_rater.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("PROMPT not found in script 35")


MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = REVISIONS[MODEL]
PROMPT = prompt_of_script35()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    D = Path(a.data) / "interim/agentnet_crops_ext"
    crops = sorted(p.stem for p in (D / "blind/crops").glob("*.png"))
    out = D / "rater2_scores.csv"

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map=a.device).eval()
    yes, no = [proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ["Yes", "No"]]
    print("model loaded", MODEL, REV, "on", a.device, flush=True)

    rows = []
    for k, cid in enumerate(crops):
        img = Image.open(D / "blind/crops" / f"{cid}.png").convert("RGB").resize((480, 480), Image.LANCZOS)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(a.device)
        with torch.no_grad():
            lp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
        s = float(torch.sigmoid(lp[yes] - lp[no]))
        rows.append(dict(crop=cid, vlm_score=s, vlm_cursor=int(s > 0.5)))
        if (k + 1) % 50 == 0:
            print(k + 1, "/", len(crops), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop", "vlm_score", "vlm_cursor"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "crops scored ->", out, f"(model {MODEL}@{REV[:8]}, threshold 0.5)")
