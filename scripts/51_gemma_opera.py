"""OPeRA click prediction with a second model family (exploratory): google/gemma-3-12b-it.

Prompts are taken verbatim from scripts/07_vlm_rank.py (visible-candidate task) and scripts/20_page_rank.py (page-wide
task); output records follow those scripts so 08_eval_vlm.py / 22_eval_page.py evaluate them unchanged.
Visible task: candidate-letter log-probability at the first answer token.
Page task: constrained-decoding log-probability of the card number (digits, then <end_of_turn>), computed with full
forward passes (prefix, and prefix + first digit) instead of a KV cache.
Images: resized to max width 1568 as for Qwen, then Gemma's processor with pan-and-scan (tiles at 896 px).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.models import REVISIONS
from sightrec.paths import PROCESSED, RESULTS, ROOT
from sightrec.screen import resize_max_width
from sightrec.task import visible_candidates

MODEL = "google/gemma-3-12b-it"
REV = REVISIONS[MODEL]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


vis = load_module("vis", "scripts/07_vlm_rank.py")
page = load_module("page", "scripts/20_page_rank.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["visible", "page"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = Gemma3ForConditionalGeneration.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda:0").eval()
    tok = proc.tokenizer

    def single(t):
        ids = tok.encode(t, add_special_tokens=False)
        assert len(ids) == 1, (t, ids)
        return ids[0]

    def encode(content):
        msgs = [{"role": "user", "content": content}]
        return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                        do_pan_and_scan=True).to(model.device)

    def last_logprobs(inp):
        with torch.no_grad():
            return torch.log_softmax(model(**inp).logits[0, -1].float(), -1)

    def extend(inp, tid):
        out = dict(inp)
        out["input_ids"] = torch.cat([inp["input_ids"], torch.tensor([[tid]], device=model.device)], 1)
        out["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones((1, 1), dtype=inp["attention_mask"].dtype, device=model.device)], 1)
        if "token_type_ids" in inp:
            out["token_type_ids"] = torch.cat([inp["token_type_ids"], torch.zeros((1, 1), dtype=inp["token_type_ids"].dtype, device=model.device)], 1)
        return out

    out_path = RESULTS / args.out
    done = {(json.loads(l)["sample_id"], json.loads(l)["condition"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")

    if args.task == "visible":
        letters = {chr(c): single(chr(c)) for c in range(65, 91)}
        samples = [json.loads(l) for l in open(PROCESSED / "opera_choice_prehover_valid.jsonl")]
        samples = samples[args.shard::args.nshards][: args.limit or None]
        for k, s in enumerate(samples):
            cands = visible_candidates(s)
            for cond in ["B1", "B1_ocr", "B3_raw"]:
                if (s["sample_id"], cond) in done:
                    continue
                content = []
                if cond == "B3_raw":
                    content.append({"type": "image", "image": resize_max_width(Image.open(ROOT / s["screenshot_path"]).convert("RGB"), 1568)})
                content.append({"type": "text", "text": vis.build_prompt(s, cands, cond == "B3_raw", with_ocr=(cond == "B1_ocr"))})
                inp = encode(content)
                t0 = time.time()
                lp = last_logprobs(inp)
                scores = [float(lp[letters[c["letter"]]]) for c in cands]
                fo.write(json.dumps({"sample_id": s["sample_id"], "user_id": s["user_id"], "split": s["split"], "condition": cond, "model": MODEL,
                                     "slugs": [c["slug"] for c in cands], "scores": scores, "target": s["observed_choice"],
                                     "n_input_tokens": int(inp["input_ids"].shape[1]), "n_image_tokens": 0, "latency_s": round(time.time() - t0, 3),
                                     "letter_mass": float(sum(torch.exp(torch.tensor(scores))))}) + "\n")
                fo.flush()
            if k % 10 == 0:
                print(k, len(samples), flush=True)
    else:
        digits = {d: single(d) for d in "0123456789"}
        end_id = tok.convert_tokens_to_ids("<end_of_turn>")
        feats = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_prehover_screen_features.jsonl")}
        samples = []
        for l in open(PROCESSED / "opera_prehover_input.jsonl"):
            s = json.loads(l)
            f = feats[s["sample_id"]]
            s["screen"] = {"image_size": f["image_size"], "ocr_text": f["ocr_text"], "candidates": f["candidates"]}
            samples.append(s)
        samples = samples[args.shard::args.nshards][: args.limit or None]
        for k, s in enumerate(samples):
            cands = page.page_candidates(s)
            labels = [c["label"] for c in cands]
            img = None
            for cond in ["P1", "P1_vis", "P3_raw"]:
                if (s["sample_id"], cond) in done:
                    continue
                with_image, with_vis = cond == "P3_raw", cond != "P1"
                content = []
                if with_image:
                    img = img or resize_max_width(Image.open(ROOT / s["screenshot_path"]).convert("RGB"), 1568)
                    content.append({"type": "image", "image": img})
                content.append({"type": "text", "text": page.build_prompt(s, cands, with_vis, with_image)})
                inp = encode(content)
                t0 = time.time()
                lp0 = last_logprobs(inp)
                firsts = sorted({l[0] for l in labels})
                norm0 = torch.logsumexp(lp0[torch.tensor([digits[d] for d in firsts])], 0)
                step1 = {d: last_logprobs(extend(inp, digits[d])) for d in firsts}
                scores = []
                for lab in labels:
                    d = lab[0]
                    conts = [end_id if x == d else digits[x[1]] for x in labels if x[0] == d]
                    norm1 = torch.logsumexp(step1[d][torch.tensor(conts)], 0)
                    nxt = end_id if len(lab) == 1 else digits[lab[1]]
                    scores.append(float((lp0[digits[d]] - norm0) + (step1[d][nxt] - norm1)))
                fo.write(json.dumps({"sample_id": s["sample_id"], "user_id": s["user_id"], "split": s["split"], "condition": cond, "model": MODEL,
                                     "slugs": [c["slug"] for c in cands], "scores": scores, "target": s["observed_choice"],
                                     "visible": [c["visible"] for c in cands], "dom_rank": [c["dom_rank"] for c in cands],
                                     "n_input_tokens": int(inp["input_ids"].shape[1]), "latency_s": round(time.time() - t0, 3),
                                     "first_digit_mass": float(torch.exp(torch.logsumexp(lp0[torch.tensor([digits[d] for d in firsts])], 0)))}) + "\n")
                fo.flush()
            if k % 10 == 0:
                print(k, len(samples), flush=True)


if __name__ == "__main__":
    main()
