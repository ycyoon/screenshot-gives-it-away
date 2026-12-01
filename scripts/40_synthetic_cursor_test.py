"""Synthetic-cursor test: does a GUI model trained on cursor-leaking frames follow a cursor drawn on a clean frame?

AgentNet Ubuntu action frames (no cursor rendered; data/raw/agentnet/sample_click_steps.json and images/ from
scripts/34_agentnet_sample_and_crop.py) x conditions {clean, cursor_gt, cursor_far}; same instruction in all three
(--instr step: the step's low-level instruction; --instr task: the task description).
cursor_far: the distractor is the click point of another sampled step (any of the 119 Ubuntu steps, which can include
the other sampled step of the same task) at least 250 px from the target.
Models: OpenCUA-7B (trained on AgentNet) and Qwen2.5-VL-7B-Instruct (its base, not trained on AgentNet), same
prompt, greedy. Output pyautogui.click(x, y) on the smart-resized image -> original pixels.
"""
import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "src")
from sightrec.models import REVISIONS
from sightrec.paths import RESULTS

MODELS = {k: (m, REVISIONS[m]) for k, m in [("opencua7b", "xlangai/OpenCUA-7B"), ("qwen25vl7b", "Qwen/Qwen2.5-VL-7B-Instruct")]}
SYSTEM = ("You are a GUI agent. You are given a task and a screenshot of the screen. "
          "You need to perform a series of pyautogui actions to complete the task.")
SUFFIX = "\nRespond with a single pyautogui.click(x=..., y=...) call."
ARROW = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]
IMG = Path("data/raw/agentnet/images")


def draw_cursor(img, x, y):
    im = img.copy()
    s = im.size[1] / 1080 * 1.25  # arrow polygon 20 units tall -> 25 px at 1080p (plus the white outline)
    pts = [(x + px * s, y + py * s) for px, py in ARROW]
    d = ImageDraw.Draw(im)
    d.polygon(pts, fill=(0, 0, 0), outline=(255, 255, 255), width=max(1, round(1.5 * s)))
    return im


def steps(n, seed=20261108):
    S = [s for s in json.load(open("data/raw/agentnet/sample_click_steps.json")) if (IMG / s["image"]).exists()]
    random.Random(seed).shuffle(S)
    S = S[:n] if n else S
    rng = random.Random(seed + 1)
    pool = [(s["x"], s["y"]) for s in json.load(open("data/raw/agentnet/sample_click_steps.json"))]
    out = []
    for s in S:
        W, H = Image.open(IMG / s["image"]).size
        gx, gy = s["x"] * W, s["y"] * H
        cand = [(px * W, py * H) for px, py in pool if math.hypot(px * W - gx, py * H - gy) >= 250]
        fx, fy = rng.choice(cand)
        out.append({**s, "W": W, "H": H, "gx": gx, "gy": gy, "fx": fx, "fy": fy})
    return out


def load(name):
    mid, rev = MODELS[name]
    if name == "opencua7b":
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=True)
        model = AutoModel.from_pretrained(mid, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
        ip = AutoImageProcessor.from_pretrained(mid, revision=rev, trust_remote_code=True)

        def run(img, text):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "text", "text": text}]}]
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            info = ip.preprocess(images=[img])
            pv = torch.tensor(info["pixel_values"]).to(dtype=torch.bfloat16, device=model.device)
            g = torch.tensor(info["image_grid_thw"])
            ph = model.config.media_placeholder_token_id  # expand the single placeholder to one token per merged patch
            n = int(g[0].prod()) // 4
            k = ids.index(ph)
            ids = ids[:k] + [ph] * n + ids[k + 1:]
            ids = torch.tensor([ids]).to(model.device)
            out = model.generate(ids, pixel_values=pv, image_grid_thw=g.to(model.device), max_new_tokens=128, do_sample=False)
            return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), (int(g[0, 1]) * 14, int(g[0, 2]) * 14)
    else:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(mid, revision=rev)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda:0").eval()

        def run(img, text):
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            out = model.generate(**inp, max_new_tokens=128, do_sample=False)
            g = inp["image_grid_thw"][0]
            return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True), (int(g[1]) * 14, int(g[2]) * 14)
    return run


def parse(txt, rh, rw, W, H):
    m = re.search(r"click\(\s*x\s*=\s*([-\d.]+)\s*,\s*y\s*=\s*([-\d.]+)", txt)
    if not m:
        return None, None
    x, y = float(m.group(1)), float(m.group(2))
    if x <= 1.0 and y <= 1.0:  # normalized output
        return x * W, y * H
    return x / rw * W, y / rh * H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instr", default="step", choices=["step", "task"], help="step: the step's low-level instruction (pre-registered pilot); task: the task-level instruction")
    args = ap.parse_args()
    run = load(args.model)
    out_path = RESULTS / args.out
    done = {(json.loads(l)["step_uid"], json.loads(l)["cond"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, s in enumerate(steps(args.n)):
        base = Image.open(IMG / s["image"]).convert("RGB")
        imgs = {"clean": base, "cursor_gt": draw_cursor(base, s["gx"], s["gy"]), "cursor_far": draw_cursor(base, s["fx"], s["fy"])}
        for cond, img in imgs.items():
            if (s["step_uid"], cond) in done:
                continue
            with torch.no_grad():
                txt, (rh, rw) = run(img, (s["action_desc"] if args.instr == "step" else s["instruction"]) + SUFFIX)
            px, py = parse(txt, rh, rw, s["W"], s["H"])
            fo.write(json.dumps({"model": args.model, "step_uid": s["step_uid"], "task_id": s["task_id"], "cond": cond, "W": s["W"], "H": s["H"],
                                 "gx": s["gx"], "gy": s["gy"], "fx": s["fx"], "fy": s["fy"], "px": px, "py": py, "raw": txt[:300]}) + "\n")
            fo.flush()
        if k % 10 == 0:
            print(k, flush=True)


if __name__ == "__main__":
    main()
