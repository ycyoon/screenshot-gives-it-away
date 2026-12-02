"""STA setting (the registered plan) step 3: greedy next-action prediction on the test units.

  --cond T|I_act|I_pre --seed S      model = checkpoints/sta/<cond>_s<seed>/final (LoRA merged)
  --screen none|act|pre              screenshot given at test time (T uses none; image models act/pre incl. cross-evaluation)
Greedy decoding, max 192 new tokens (the registered plan: 96 was too short for the longest gold answers); answer parsed as the first JSON object; scored with 96_sta_common.score.
Output: release/results/sta_preds_<cond>_s<seed>_on_<screen>[_shardK].jsonl (resumable).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location("sc", Path(__file__).resolve().parent / "96_sta_common.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["T", "I_act", "I_pre"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--screen", required=True, choices=["none", "act", "pre"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    assert (args.cond == "T") == (args.screen == "none")
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(sc.MODEL_ID, revision=sc.MODEL_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(sc.MODEL_ID, revision=sc.MODEL_REV, dtype=torch.bfloat16, device_map="cuda:0")
    adapter = f"checkpoints/sta/{args.cond}_s{args.seed}/final"
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    units = sc.load_units("test")[args.shard::args.nshards]
    sfx = f"_shard{args.shard}" if args.nshards > 1 else ""
    out = sc.REL / f"results/sta_preds_{args.cond}_s{args.seed}_on_{args.screen}{sfx}.jsonl"
    done = {json.loads(l)["unit_id"] for l in open(out)} if out.exists() else set()
    fo = open(out, "a")
    print("units", len(units), "done", len(done), flush=True)
    for k, u in enumerate(units):
        if u["unit_id"] in done:
            continue
        img = sc.load_image(u[f"img_{args.screen}"]) if args.screen != "none" else None
        inp = proc.apply_chat_template(sc.messages(u, img), tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=192, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        s = sc.score(u, sc.parse_answer(txt))
        fo.write(json.dumps({"unit_id": u["unit_id"], "user": u["user"], "type": u["type"], "cond": args.cond, "seed": args.seed,
                             "screen": args.screen, **s, "raw": txt[:400]}, ensure_ascii=False) + "\n")
        fo.flush()
        if k % 50 == 0:
            print(k, len(units), flush=True)


if __name__ == "__main__":
    main()
