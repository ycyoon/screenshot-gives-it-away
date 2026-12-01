"""Zero-shot listwise scoring of visible candidates with one VLM under different input conditions.

Conditions (same model, same persona/history/candidates; only the input modality differs):
  B1          text: persona + history + query + visible candidate attributes + layout (title anchor, page rank)
              (the paper's Text condition; B1_ocr = Text + OCR)
  B3_neutral  B1 + screenshot with hover styling neutralized in same-size regions at every title (click-time
              screens; sightrec.screen.neutralize_hover)
  B3_raw      B1 + raw screenshot (on pre-action screens: the paper's Text + screenshot condition)
  B1_ocr      B1 + OCR text of the same screenshot (text-only control: does a screenshot gain come from screen text?)
Score = next-token log-probability of each candidate letter after the assistant prefix.
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.models import revision
from sightrec.paths import PROCESSED, RESULTS, ROOT
from sightrec.screen import neutralize_hover, resize_max_width
from sightrec.task import candidate_text, history_text, persona_text, uniform_regions, visible_candidates

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

INSTR = (
    "You are predicting the behavior of a specific real Amazon shopper. "
    "Given the shopper's profile, their earlier actions, and the products currently visible on their screen, "
    "predict which visible product the shopper clicks next. Answer with the letter of one product only."
)


def build_prompt(s, cands, with_image, with_ocr=False, ocr_chars=4000):
    parts = [INSTR, "", "## Shopper profile", persona_text(s), "", "## History", history_text(s), ""]
    parts += [f"## Current search query: {s['search_query'] or '(unknown)'}", ""]
    if with_image:
        parts += ["The attached image is the shopper's current browser screen.", ""]
    if with_ocr:
        # all text read from the same screenshot by OCR (reading order), as a text-only control for B3
        parts += ["## Text read from the shopper's current screen (OCR)", s["screen"]["ocr_text"][:ocr_chars], ""]
    parts += ["## Visible products (in screen reading order)"] + [candidate_text(c) for c in cands]
    parts += ["", "Which product does the shopper click next? Answer with a single letter."]
    return "\n".join(parts)


def placement(max_memory):
    if not max_memory:
        return {"device_map": "cuda:0"}
    mm = {int(k): v for k, v in (x.split(":") for x in max_memory.split(","))}
    return {"device_map": "auto", "max_memory": mm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_pilot")
    ap.add_argument("--samples", default="opera_choice_valid.jsonl")
    ap.add_argument("--conditions", default="B1,B3_neutral,B3_raw")
    ap.add_argument("--max_width", type=int, default=1568)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="vlm_scores.jsonl")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--max_memory", default="", help="split one model over GPUs, e.g. '0:22GiB,1:22GiB' (default: all on cuda:0)")
    ap.add_argument("--revision", default=None, help="default: the pinned revision in sightrec.models.REVISIONS")
    args = ap.parse_args()
    args.revision = revision(args.model, args.revision)

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))  # avoid CPU thread oversubscription
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, **placement(args.max_memory)
    ).eval()
    tok = processor.tokenizer
    letter_ids = {}
    for L in [chr(c) for c in range(65, 91)]:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        letter_ids[L] = ids[0]

    samples = [json.loads(l) for l in open(PROCESSED / args.samples)]
    samples = [s for s in samples if s["split"] == args.split]
    if args.limit:
        samples = samples[: args.limit]
    conds = args.conditions.split(",")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / args.out
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["sample_id"], json.loads(l)["condition"]) for l in open(out_path)}
    fo = open(out_path, "a")
    for k, s in enumerate(samples):
        cands = visible_candidates(s)
        img_raw = None
        for cond in conds:
            if (s["sample_id"], cond) in done:
                continue
            with_image = cond.startswith("B3")
            content = []
            if with_image:
                if img_raw is None:
                    img_raw = Image.open(ROOT / s["screenshot_path"]).convert("RGB")
                img = img_raw
                if cond == "B3_neutral":
                    img = neutralize_hover(img_raw, list(uniform_regions(s).values()))
                content.append({"type": "image", "image": resize_max_width(img, args.max_width)})
            content.append({"type": "text", "text": build_prompt(s, cands, with_image, with_ocr=(cond == "B1_ocr"))})
            msgs = [{"role": "user", "content": content}]
            inputs = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(model.device)
            t0 = time.time()
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float()
            lat = time.time() - t0
            logp = torch.log_softmax(logits, -1)
            scores = [float(logp[letter_ids[c["letter"]]]) for c in cands]
            n_img_tok = int((inputs["input_ids"] == model.config.image_token_id).sum()) if with_image else 0
            rec = {
                "sample_id": s["sample_id"],
                "user_id": s["user_id"],
                "condition": cond,
                "model": args.model,
                "slugs": [c["slug"] for c in cands],
                "scores": scores,
                "target": s["observed_choice"],
                "n_input_tokens": int(inputs["input_ids"].shape[1]),
                "n_image_tokens": n_img_tok,
                "latency_s": round(lat, 3),
                "letter_mass": float(sum(torch.exp(torch.tensor(scores)))),
            }
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        if k % 10 == 0:
            print(k, len(samples), flush=True)
    fo.close()


if __name__ == "__main__":
    main()
