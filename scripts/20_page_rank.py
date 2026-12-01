"""Page-wide candidate task: rank ALL search-result cards on the page, no visibility filter.

Conditions (same model, persona, history, candidate list in page order; only screen information differs):
  P1      text: persona + history + query + every card's attributes + page rank
  P1_vis  P1 + per card: visible on the pre-action screen or not, and OCR title anchor (text form of layout)
  P3_raw  P1_vis + raw pre-action screenshot
  T1_ocr, T1_scroll, T3_traj  trajectory exposure conditions
Cards are numbered 1..N. Score = constrained-decoding log-probability of the number's digit tokens followed by
the end-of-turn token, renormalized at each step over the tokens that continue a valid label.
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
from sightrec.screen import resize_max_width
from sightrec.task import history_text, persona_text

INSTR = (
    "You are predicting the behavior of a specific real Amazon shopper. "
    "Given the shopper's profile, their earlier actions, and all products on the current search results page, "
    "predict which product the shopper clicks next. Answer with the number of one product only."
)


def page_candidates(s):
    """All cards in page (DOM) order with pre-action visibility from OCR."""
    vis = {f["slug"]: f for f in s["screen"]["candidates"] if f["visible"]}
    w, h = s["screen"]["image_size"]
    out = []
    for i, c in enumerate(sorted(s["candidate_items"], key=lambda c: c["dom_rank"])):
        c = dict(c, label=str(i + 1))
        f = vis.get(c["slug"])
        c["visible"] = f is not None
        c["anchor"] = (round(f["title_box"][0] / w, 2), round(f["title_box"][1] / h, 2)) if f else None
        out.append(c)
    return out


def exposure_text(e, kind):
    """Trajectory exposure; times are relative to the current screen."""
    if kind == "ocr":
        if e["ocr_seen"] == 0:
            return f"not seen in the {e['n_screens']} screenshot(s) of this page so far"
        return f"seen in {e['ocr_seen']} of {e['n_screens']} screenshot(s) of this page so far, last {e['ocr_last_seen_s']:.0f}s ago"
    if e["inview_s"] is None:
        return "earlier on-screen time unknown"
    if e["last_inview_s"] is None:
        return "not on screen while scrolling this page so far"
    return f"on screen for about {e['inview_s']:.0f}s while scrolling this page so far, last {e['last_inview_s']:.0f}s ago"


def card_text(c, with_vis, expo=None):
    attrs = []
    if c.get("price"):
        attrs.append(f"price {c['price']}")
    if c.get("rating") is not None:
        attrs.append(f"rating {c['rating']}/5")
    if c.get("rating_count") is not None:
        attrs.append(f"{int(c['rating_count'])} ratings")
    if c.get("delivery"):
        attrs.append(f"delivery: {c['delivery'][:80]}")
    if c.get("sponsored_link"):
        attrs.append("sponsored")
    attrs.append(f"result #{c['dom_rank'] + 1} on page")
    if with_vis:
        attrs.append(f"on current screen, title starts at x={c['anchor'][0]:.2f}, y={c['anchor'][1]:.2f}" if c["visible"] else "not on current screen")
    if expo:
        attrs.append(exposure_text(c["exposure"], expo))
    return f"[{c['label']}] {c['title'][:200]} | " + "; ".join(attrs)


def build_prompt(s, cands, with_vis, with_image, expo=None, n_images=1):
    parts = [INSTR, "", "## Shopper profile", persona_text(s), "", "## History", history_text(s), ""]
    parts += [f"## Current search query: {s['search_query'] or '(unknown)'}", ""]
    if with_image and n_images == 1:
        parts += ["The attached image is the shopper's current browser screen (part of the page).", ""]
    elif with_image:
        parts += [f"The {n_images} attached images are the shopper's screens of this page so far, oldest first; the last one is the current screen.", ""]
    parts += ["## Products on the page (in page order)"] + [card_text(c, with_vis, expo) for c in cands]
    parts += ["", "Which product does the shopper click next? Answer with the product number only."]
    return "\n".join(parts)


def label_scores(model, inputs, labels, digit_ids, end_id):
    """log P(label) under constrained decoding: digits then end token, renormalized over valid continuations."""
    out = model(**inputs, use_cache=True)
    cache = out.past_key_values
    L = inputs["input_ids"].shape[1]
    lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
    firsts = sorted({l[0] for l in labels})
    valid0 = torch.tensor([digit_ids[d] for d in firsts])
    norm0 = torch.logsumexp(lp0[valid0], 0)
    step1 = {}
    for d in firsts:
        cache.crop(L)
        am = torch.ones((1, L + 1), dtype=inputs["attention_mask"].dtype, device=model.device)
        o = model(input_ids=torch.tensor([[digit_ids[d]]], device=model.device), attention_mask=am,
                  past_key_values=cache, cache_position=torch.tensor([L], device=model.device), use_cache=True)
        step1[d] = torch.log_softmax(o.logits[0, -1].float(), -1)
    scores = []
    for l in labels:
        d = l[0]
        conts = [end_id if x == d else digit_ids[x[1]] for x in labels if x[0] == d and len(x) <= 2]
        lp1 = step1[d]
        norm1 = torch.logsumexp(lp1[torch.tensor(conts)], 0)
        nxt = end_id if len(l) == 1 else digit_ids[l[1]]
        sc = (lp0[digit_ids[d]] - norm0) + (lp1[nxt] - norm1)
        scores.append(float(sc))
    raw_mass = float(torch.exp(torch.logsumexp(lp0[valid0], 0)))
    return scores, raw_mass


def placement(max_memory):
    if not max_memory:
        return {"device_map": "cuda:0"}
    mm = {int(k): v for k, v in (x.split(":") for x in max_memory.split(","))}
    return {"device_map": "auto", "max_memory": mm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="opera_prehover_input.jsonl")
    ap.add_argument("--features", default="opera_prehover_screen_features.jsonl")
    ap.add_argument("--splits", default="dev_pilot")
    ap.add_argument("--conditions", default="P1,P1_vis,P3_raw")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--max_memory", default="", help="split one model over GPUs, e.g. '0:22GiB,1:22GiB' (default: all on cuda:0)")
    ap.add_argument("--revision", default=None, help="default: the pinned revision in sightrec.models.REVISIONS")
    ap.add_argument("--max_width", type=int, default=1568)
    ap.add_argument("--max_cands", type=int, default=99)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure", default="opera_traj_exposure.jsonl")
    ap.add_argument("--traj_screens", default="opera_traj_screens_input.jsonl")
    ap.add_argument("--traj_k", type=int, default=4)
    args = ap.parse_args()
    args.revision = revision(args.model, args.revision)

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16, **placement(args.max_memory)).eval()
    tok = processor.tokenizer
    digit_ids = {}
    for d in "0123456789":
        ids = tok.encode(d, add_special_tokens=False)
        assert len(ids) == 1
        digit_ids[d] = ids[0]
    assert tok.encode("12", add_special_tokens=False) == [digit_ids["1"], digit_ids["2"]]
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    feats = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / args.features)}
    splits = set(args.splits.split(","))
    samples = []
    for l in open(PROCESSED / args.samples):
        s = json.loads(l)
        if s["split"] not in splits or s["sample_id"] not in feats:
            continue
        f = feats[s["sample_id"]]
        s["screen"] = {"image_size": f["image_size"], "ocr_text": f["ocr_text"], "candidates": f["candidates"]}
        samples.append(s)
    if args.limit:
        samples = samples[: args.limit]
    conds_all = args.conditions.split(",")
    if any(c.startswith("T") for c in conds_all):
        expo = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / args.exposure)}
        traj = {}
        for l in open(PROCESSED / args.traj_screens):
            r = json.loads(l)
            traj.setdefault(r["parent"], []).append((r["k"], r["screenshot_path"]))
        for s in samples:
            s["exposure"] = expo[s["sample_id"]]["cards"]
            s["traj_paths"] = [p for _, p in sorted(traj[s["sample_id"]])][-args.traj_k:]
            assert s["traj_paths"][-1] == s["screenshot_path"]
    out_path = RESULTS / args.out
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["sample_id"], json.loads(l)["condition"]) for l in open(out_path)}
    fo = open(out_path, "a")
    for k, s in enumerate(samples):
        cands = page_candidates(s)[: args.max_cands]
        if "exposure" in s:
            for c in cands:
                c["exposure"] = s["exposure"][c["slug"]]
        if s["observed_choice"] not in {c["slug"] for c in cands}:
            continue  # target not among page cards (excluded upstream rules; reported by the evaluator)
        for cond in conds_all:
            if (s["sample_id"], cond) in done:
                continue
            with_image, with_vis = cond in ("P3_raw", "T3_traj"), cond != "P1"
            expo_kind = {"T1_ocr": "ocr", "T3_traj": "ocr", "T1_scroll": "scroll"}.get(cond)
            paths = s["traj_paths"] if cond == "T3_traj" else [s["screenshot_path"]]
            content = []
            if with_image:
                for pth in paths:
                    content.append({"type": "image", "image": resize_max_width(Image.open(ROOT / pth).convert("RGB"), args.max_width)})
            content.append({"type": "text", "text": build_prompt(s, cands, with_vis, with_image, expo_kind, len(paths))})
            inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                scores, mass = label_scores(model, inputs, [c["label"] for c in cands], digit_ids, end_id)
            rec = {"sample_id": s["sample_id"], "user_id": s["user_id"], "split": s["split"], "condition": cond, "model": args.model,
                   "slugs": [c["slug"] for c in cands], "scores": scores, "target": s["observed_choice"],
                   "visible": [c["visible"] for c in cands], "dom_rank": [c["dom_rank"] for c in cands],
                   "n_input_tokens": int(inputs["input_ids"].shape[1]), "n_images": len(paths) if with_image else 0, "latency_s": round(time.time() - t0, 3), "first_digit_mass": mass}
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        if k % 10 == 0:
            print(k, len(samples), flush=True)
    fo.close()


if __name__ == "__main__":
    main()
