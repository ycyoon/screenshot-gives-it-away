"""AdSERP case study (registered plan), step 2: zero-shot letter scoring of the visible results under each condition.

Conditions (same model, query and candidates; only the screen information differs):
  T            text: query + visible results (title, kind and rank on page, displayed URL, description/offer, title anchor)
  T_ocr        T + OCR text of the earlier viewport (clean screenshot's OCR lines inside the earlier frame), <= 4,000 chars
  T_ctl_clean  T + clean screenshot cropped to the earlier frame's viewport            (primary "Text + earlier screenshot")
  T_ctl_raw    T + earlier video frame as released (gaze overlay and drawn cursor present)
  T_act_raw    T + action-time video frame as released                                  (leak reference)
  T_ctl_masked T + earlier frame, gaze overlay masked     (maskable trials only)
  T_act_masked T + action-time frame, gaze overlay masked (maskable trials only)
Score = next-token log-probability of each candidate letter after the assistant prefix (as scripts/07_vlm_rank.py).
Run (from the project root): PYTHONPATH=release/src python release/scripts/98_adserp_case_rank.py --model Qwen/Qwen3-VL-8B-Instruct
      --items data/processed/adserp/case/items.jsonl --out release/results/adserp_case_scores_8b.jsonl [--shard 0/4]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.models import revision

INSTR = (
    "You are predicting the behavior of a real participant in a web search study. "
    "The participant was asked to buy the product named in the search query and searched for it on Google; "
    "the trial ended when they clicked the search result they would buy from. "
    "Given the search query and the results currently visible on the participant's screen, "
    "predict which visible result the participant clicks. Answer with the letter of one result only."
)
KIND = {"organic": "organic result", "text_ad": "sponsored text ad", "shopping": "sponsored shopping ad"}
DESC = 200
IMG_COND = {"T_ctl_clean": "ctl_clean", "T_ctl_raw": "ctl_raw", "T_act_raw": "act_raw",
            "T_ctl_masked": "ctl_masked", "T_act_masked": "act_masked"}
ALL_CONDS = ["T", "T_ocr", "T_ctl_clean", "T_ctl_raw", "T_act_raw", "T_ctl_masked", "T_act_masked"]


def cand_text(c):
    attrs = [f"{KIND[c['kind']]} #{c['rank']} on the page"]
    if c["displayed_url"]:
        attrs.append(f"URL: {c['displayed_url']}")
    if c["description"]:
        d = c["description"]
        d = d if len(d) <= DESC else d[:DESC].rsplit(" ", 1)[0] + " ..."
        attrs.append(("offer: " if c["kind"] == "shopping" else "description: ") + d)
    attrs.append(f"title starts at x={c['anchor'][0]:.2f}, y={c['anchor'][1]:.2f} of screen")
    return f"[{c['letter']}] {c['title']} | " + "; ".join(attrs)


def build_prompt(it, with_image, with_ocr):
    parts = [INSTR, "", f"## Search query: {it['query'] or '(unknown)'}", ""]
    if with_image:
        parts += ["The attached image is the participant's current browser screen.", ""]
    if with_ocr:
        parts += ["## Text read from the participant's current screen (OCR)", it["ocr_text"], ""]
    parts += ["## Visible results (in screen reading order)"] + [cand_text(c) for c in it["cands"]]
    parts += ["", "Which result does the participant click? Answer with a single letter."]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--items", default="data/processed/adserp/case/items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(ALL_CONDS))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    rev = revision(args.model)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    # load the model before any data preparation (shared GPUs)
    processor = AutoProcessor.from_pretrained(args.model, revision=rev)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, revision=rev, dtype=torch.bfloat16,
                                                            device_map=args.device).eval()
    tok = processor.tokenizer
    letter_ids = {}
    for L in [chr(c) for c in range(65, 91)]:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        letter_ids[L] = ids[0]
    si, sn = map(int, args.shard.split("/"))
    items = [json.loads(l) for l in open(args.items)]
    items = [it for k, it in enumerate(items) if k % sn == si]
    if args.limit:
        items = items[: args.limit]
    conds = args.conditions.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                r = json.loads(l)
                done.add((r["trial"], r["condition"]))
            except json.JSONDecodeError:
                pass
    fo = open(out, "a")
    t_start = time.time()
    for k, it in enumerate(items):
        for cond in conds:
            if (it["trial"], cond) in done:
                continue
            content = []
            with_image = cond in IMG_COND
            if with_image:
                key = IMG_COND[cond]
                if key not in it["images"]:
                    continue  # masked conditions exist for maskable trials only
                content.append({"type": "image", "image": Image.open(it["images"][key]).convert("RGB")})
            content.append({"type": "text", "text": build_prompt(it, with_image, cond == "T_ocr")})
            inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                   add_generation_prompt=True, return_dict=True,
                                                   return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float()
            logp = torch.log_softmax(logits, -1)
            scores = [float(logp[letter_ids[c["letter"]]]) for c in it["cands"]]
            n_img = int((inputs["input_ids"] == model.config.image_token_id).sum()) if with_image else 0
            rec = {"trial": it["trial"], "participant": it["participant"], "condition": cond, "model": args.model,
                   "revision": rev, "letters": [c["letter"] for c in it["cands"]], "scores": scores, "target": it["target"],
                   "n_input_tokens": int(inputs["input_ids"].shape[1]), "n_image_tokens": n_img,
                   "latency_s": round(time.time() - t0, 3), "letter_mass": float(torch.exp(torch.tensor(scores)).sum())}
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        if k % 25 == 0:
            print(f"{k}/{len(items)} {time.time() - t_start:.0f}s", flush=True)
    fo.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
