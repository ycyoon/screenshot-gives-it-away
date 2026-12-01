"""Training-harm experiment (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)), step 3: evaluation.

Models: base Qwen2.5-VL-3B-Instruct (pinned revision), M_A and M_C (LoRA adapters of scripts/81, merged for inference).
Pairs: the original evaluation set, i.e. the 2,628 next-click pairs of the 500 demonstrations
(selections/weblinx_demos_all500.txt; scripts/41 with --n 0). Screens per pair:
  action                     action-time screenshot A, scored with A's target box
  control                    earlier same-URL screenshot C1, scored with C1's target box
  earlier_with_action_patch  C' of scripts/45 (C1 with A's target box + 8 px pasted from A; pairs with the target at the
                             same position (<3 px) and equal screenshot sizes, patch inside the screenshot), scored with
                             C1's box as in scripts/45/47. Regenerated on the fly with scripts/45's swap().
Prompt, greedy decoding (max 32 new tokens), answer parsing and the pixel-to-original conversion are those of scripts/41
for Qwen2.5-VL; as in training (scripts/81) the image is first downscaled to at most 1,280 px width, and the predicted
point is mapped back to the original screenshot pixels.

  python release/scripts/82_eval_finetuned.py --model base|M_A|M_C [--shard K --nshards N]
Output: results/training_harm_preds_<model>_s<K>.jsonl (resumable; finished records are skipped).
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
import sightrec.models  # noqa: E402,F401  (import the release package before scripts/41 prepends the cwd's src/)
from sightrec.paths import RESULTS  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, REL / "scripts" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e2 = _load("e2", "41_weblinx_next_click.py")
_cwd = os.getcwd()
os.chdir(REL)  # scripts/45 loads scripts/41 by a path relative to the repository root
ps = _load("ps", "45_weblinx_patch_swap.py")
os.chdir(_cwd)  # data paths (data/raw/weblinx/...) are relative to the working directory
ft = _load("ft", "81_finetune_lora.py")
ADAPTERS = {"base": None, "M_A": "checkpoints/training_harm/M_A/final", "M_C": "checkpoints/training_harm/M_C/final"}


def eval_items(demos):
    act, ctl, _ = e2.build(e2.ROOT, False, demos=demos)
    by = {a["screen_id"]: a for a in act}
    swap_ids = {c["screen_id"] for _, c in ps.same_pairs(demos)}
    items = []
    for c in sorted(ctl, key=lambda c: c["screen_id"]):
        a = by[c["screen_id"]]
        items.append((c, a, "action"))
        items.append((c, a, "control"))
        if c["screen_id"] in swap_ids:
            box = c["boxes"][0]
            W0, H0 = Image.open(a["img"]).size
            if min(W0, int(box[2]) + ps.PAD) <= max(0, int(box[0]) - ps.PAD) or min(H0, int(box[3]) + ps.PAD) <= max(0, int(box[1]) - ps.PAD):
                continue  # target patch outside the screenshot (scripts/45 skips these)
            items.append((c, a, "earlier_with_action_patch"))
    return items


def screen_image(c, a, screen):
    if screen == "action":
        return Image.open(a["img"]).convert("RGB"), a["boxes"][0]
    if screen == "control":
        return Image.open(c["img"]).convert("RGB"), c["boxes"][0]
    A, C = Image.open(a["img"]).convert("RGB"), Image.open(c["img"]).convert("RGB")
    return ps.swap(C, A, c["boxes"][0]), c["boxes"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ADAPTERS))
    ap.add_argument("--adapter", default=None, help="override the adapter directory")
    ap.add_argument("--demos", default=str(REL / "selections/weblinx_demos_all500.txt"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(ft.MODEL_ID, revision=ft.MODEL_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ft.MODEL_ID, revision=ft.MODEL_REV, dtype=torch.bfloat16, device_map="cuda:0")
    adapter = args.adapter or ADAPTERS[args.model]
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    items = eval_items(args.demos)
    n_pairs = len({c["screen_id"] for c, _, _ in items})
    items = items[args.shard::args.nshards]
    print("pairs", n_pairs, "items in shard", len(items), flush=True)
    out_path = RESULTS / f"training_harm_preds_{args.model}_s{args.shard}.jsonl"
    done = {(json.loads(l)["screen_id"], json.loads(l)["screen"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, (c, a, screen) in enumerate(items):
        if (c["screen_id"], screen) in done:
            continue
        orig, box = screen_image(c, a, screen)
        W, H = orig.size
        img, s = ft.load_image_pil(orig)
        chat = e2.chat_before(c["group"], a["turn_index"])
        inp = proc.apply_chat_template(ft.messages(img, chat), tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
        if m:  # absolute pixels on the smart-resized image -> shown image -> original screenshot
            rh, rw = int(inp["image_grid_thw"][0][1]) * 14, int(inp["image_grid_thw"][0][2]) * 14
            w, h = img.size
            px, py = float(m.group(1)) / rw * w * s, float(m.group(2)) / rh * h * s
        else:
            px = py = None
        hit = bool(m) and box[0] <= px <= box[2] and box[1] <= py <= box[3]
        fo.write(json.dumps({"screen_id": c["screen_id"], "group": c["group"], "screen": screen, "model": args.model, "W": W, "H": H,
                             "box": box, "px": px, "py": py, "hit": hit, "raw": txt[:100]}) + "\n")
        fo.flush()
        if k % 100 == 0:
            print(k, len(items), flush=True)


if __name__ == "__main__":
    main()
