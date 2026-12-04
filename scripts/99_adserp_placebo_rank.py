"""AdSERP placebo and union masking (the registered plan, 2026-12-04), step 2: zero-shot letter scoring.

Same model (Qwen3-VL-8B-Instruct, pinned revision), prompt (98_adserp_case_rank.build_prompt, image variant), candidates,
letters and scoring (next-token log-probability of each letter, one forward pass, bf16) as the case study.
Conditions (image key in data/processed/adserp/placebo/items.jsonl "images"):
  T_c2_raw                          C2 as released                         (trials with C2)
  T_act_u3, T_c1_u3, T_c2_u3        union mask over {A,C1,C2}: overlay + cursor + rows>=1000 (maskable trials with C2)
  T_act_u2, T_c1_u2                 union mask over {A,C1}                                  (maskable trials)
  T_act_cb3, T_c1_cb3, T_c2_cb3     cursor + rows>=1000 only, union over {A,C1,C2}           (trials with C2; exploratory)
  T_act_cb2, T_c1_cb2               cursor + rows>=1000 only, union over {A,C1}              (all trials; exploratory)
  T_act_raw_rerun, T_c1_raw_rerun   reproducibility check of the reused case-study scores (subset, --limit)
T_act_raw and T_ctl_raw (= C1 as released) are reused from release/results/adserp_case_scores_8b_s*.jsonl (identical
images, prompt, candidates, model revision).
Run (project root): PYTHONPATH=release/src python release/scripts/99_adserp_placebo_rank.py --out release/results/additional_adserp_placebo_scores_<k>.jsonl
      --conditions T_c2_raw,T_act_u3,... [--shard i/n] [--device cuda:0]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from sightrec.models import revision  # noqa: E402

_spec = importlib.util.spec_from_file_location("case_rank", HERE / "98_adserp_case_rank.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

IMG = {"T_c2_raw": "c2_raw", "T_act_raw_rerun": "act_raw", "T_c1_raw_rerun": "c1_raw"}
for v in ("u3", "cb3"):
    for t in ("act", "c1", "c2"):
        IMG[f"T_{t}_{v}"] = f"{t}_{v}"
for v in ("u2", "cb2"):
    for t in ("act", "c1"):
        IMG[f"T_{t}_{v}"] = f"{t}_{v}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--items", default="data/processed/adserp/placebo/items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only-c2", action="store_true", help="restrict to trials with C2 (used with --limit for the rerun check)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    rev = revision(args.model)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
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
    if args.only_c2:
        items = [it for it in items if it["c2"] is not None]
    items = [it for k, it in enumerate(items) if k % sn == si]
    if args.limit:
        items = items[: args.limit]
    conds = args.conditions.split(",")
    assert all(c in IMG for c in conds), conds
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
            if (it["trial"], cond) in done or IMG[cond] not in it["images"]:
                continue
            content = [{"type": "image", "image": Image.open(it["images"][IMG[cond]]).convert("RGB")},
                       {"type": "text", "text": R.build_prompt(it, True, False)}]
            for attempt in range(1000):
                try:
                    inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                           add_generation_prompt=True, return_dict=True,
                                                           return_tensors="pt").to(model.device)
                    t0 = time.time()
                    with torch.no_grad():
                        logits = model(**inputs).logits[0, -1].float()
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print("OOM, waiting", flush=True)
                    time.sleep(30)
            logp = torch.log_softmax(logits, -1)
            scores = [float(logp[letter_ids[c["letter"]]]) for c in it["cands"]]
            n_img = int((inputs["input_ids"] == model.config.image_token_id).sum())
            rec = {"trial": it["trial"], "participant": it["participant"], "condition": cond, "model": args.model,
                   "revision": rev, "image": it["images"][IMG[cond]], "letters": [c["letter"] for c in it["cands"]],
                   "scores": scores, "target": it["target"], "n_input_tokens": int(inputs["input_ids"].shape[1]),
                   "n_image_tokens": n_img, "latency_s": round(time.time() - t0, 3),
                   "letter_mass": float(torch.exp(torch.tensor(scores)).sum())}
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        if k % 25 == 0:
            print(f"{k}/{len(items)} {time.time() - t_start:.0f}s", flush=True)
    fo.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
