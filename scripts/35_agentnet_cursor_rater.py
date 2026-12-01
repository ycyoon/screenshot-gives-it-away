"""Reproducible second rater for the AgentNet cursor check: an open VLM labels every crop, blind to action/control.

Each 240x240 crop (centred on the click point) is upscaled 2x and the model is asked whether a mouse pointer has its
tip within ~25 px of the centre. Score = P(Yes) / (P(Yes) + P(No)) at the first answer token; "cursor" = score > 0.5
(fixed before looking at results). Reports action vs control rates (paired McNemar) per platform and Cohen's kappa
against the blinded labels of rater 1 (selections/agentnet_*_cursor_labels_rater1.csv).
Inputs: the crops written by scripts/34_agentnet_sample_and_crop.py (data/interim/agentnet_crops/, .../winmac/).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import binomtest

sys.path.insert(0, "src")
from sightrec.models import REVISIONS  # noqa: E402

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = REVISIONS[MODEL]
BASE = Path("data/interim/agentnet_crops")
PROMPT = ("This image is a crop of a computer screen. Look at the exact centre of the image. "
          "Is a mouse pointer (an arrow, a pointing hand, or a text I-beam cursor) visible with its tip within about "
          "25 pixels of the centre (in the original 240x240 crop, i.e. about 50 pixels in this enlarged image)? Answer Yes or No.")

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda:0").eval()
yes, no = [proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ["Yes", "No"]]

rows = []
for sub, platform_col, labels in [(BASE, None, "selections/agentnet_ubuntu_cursor_labels_rater1.csv"),
                                  (BASE / "winmac", "system", "selections/agentnet_winmac_cursor_labels_rater1.csv")]:
    lab = pd.read_csv(labels)  # rater 1 labels; crops are recreated under these names by scripts/34_agentnet_sample_and_crop.py
    for r in lab.itertuples():
        img = Image.open(sub / f"{r.crop_id}.png").convert("RGB").resize((480, 480), Image.LANCZOS)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            lp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
        s = float(torch.sigmoid(lp[yes] - lp[no]))
        rows.append({"crop_id": r.crop_id, "step_uid": r.step_uid, "kind": r.kind, "platform": getattr(r, platform_col) if platform_col else "Ubuntu",
                     "llm_cursor": r.cursor, "vlm_score": s, "vlm_cursor": s > 0.5})
df = pd.DataFrame(rows)
df.to_csv("results/leak_agentnet_vlm_rater.csv", index=False)


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


res = {"model": f"{MODEL}@{REV[:8]}", "threshold": 0.5}
for name, d in [("Ubuntu", df[df.platform == "Ubuntu"]), ("Win+Mac", df[df.platform != "Ubuntu"]),
                ("Windows", df[df.platform == "Windows"]), ("macOS", df[df.platform == "Darwin"])]:
    a, c = d[d.kind == "action"], d[d.kind == "control"]
    p = a.merge(c, on="step_uid", suffixes=("_a", "_c"))
    b_, c_ = int((p.vlm_cursor_a & ~p.vlm_cursor_c).sum()), int((~p.vlm_cursor_a & p.vlm_cursor_c).sum())
    y, v = d.llm_cursor.eq("yes"), d.vlm_cursor
    po = float((y == v).mean())
    pe = float(y.mean() * v.mean() + (1 - y.mean()) * (1 - v.mean()))
    res[name] = {"action": f"{int(a.vlm_cursor.sum())}/{len(a)}", "action_rate": float(a.vlm_cursor.mean()), "action_CI95": wilson(int(a.vlm_cursor.sum()), len(a)),
                 "control": f"{int(c.vlm_cursor.sum())}/{len(c)}", "control_rate": float(c.vlm_cursor.mean()), "control_CI95": wilson(int(c.vlm_cursor.sum()), len(c)),
                 "pairs": int(len(p)), "b_action_only": b_, "c_control_only": c_,
                 "mcnemar_p": float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else None,
                 "agreement_with_llm_labels": po, "kappa_with_llm_labels": (po - pe) / (1 - pe) if pe < 1 else None}
print(json.dumps(res, indent=1))
json.dump(res, open("results/leak_agentnet_vlm_rater.json", "w"), indent=1)
