"""Training-harm experiment (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)), step 2: LoRA fine-tuning.

Two conditions on the same training pairs (scripts/80), same order, same hyperparameters, same seed:
  --cond A   M_A: action-time screenshot A, answer = centre of the target box on A
  --cond C1  M_C: earlier same-URL screenshot C1, answer = centre of the target box on C1
Model Qwen/Qwen2.5-VL-3B-Instruct (rev 66285546d2b821cf421d4f5eb2576359d3770cd3); LoRA r=16, alpha=32, dropout 0.05 on
the language model's attention and MLP projections (q/k/v/o, gate/up/down); vision encoder and merger frozen.
lr 1e-4, cosine schedule, 3% warmup, 1 epoch, effective batch 16 (per-device batch x gradient accumulation x GPUs),
bf16, gradient checkpointing, seed 20261201. Other optimiser settings are the transformers Trainer defaults (AdamW,
weight decay 0, max grad norm 1.0). Images are downscaled to at most 1,280 px width (aspect kept) before the Qwen
processor. Prompt = scripts/41 Qwen2.5-VL prompt (last <=6 chat utterances; pixel coordinates); answer
"click(x, y)" in integer pixels of the processor-resized image (the coordinate frame scripts/41 decodes for
Qwen2.5-VL). Loss on the answer tokens only. Training order = the order of the pairs file (seeded shuffle in
scripts/80); the Trainer's sampler is replaced by a sequential one so both conditions see identical batches.
Resumable: re-running the same command continues from the last checkpoint in --out_dir.

  python release/scripts/81_finetune_lora.py --cond A  --out_dir checkpoints/training_harm/M_A
  python release/scripts/81_finetune_lora.py --cond C1 --out_dir checkpoints/training_harm/M_C
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
import sightrec.models  # noqa: E402,F401  (import the release package before scripts/41 prepends the cwd's src/)
_spec = importlib.util.spec_from_file_location("e2", REL / "scripts/41_weblinx_next_click.py")
e2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2)

MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
MAX_W = 1280
SEED = 20261201
LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def chat_before(root, demo, turn_index, k=6):
    """scripts/41 chat_before with the demonstrations root as a parameter (identical text)."""
    rp = json.load(open(Path(root) / demo / "replay.json"))["data"][:turn_index]
    u = [f"{t['speaker']}: {t['utterance']}" for t in rp if t.get("type") == "chat" and t.get("utterance")]
    return "\n".join(u[-k:]) or "(no conversation yet)"


def load_image(path):
    """RGB image downscaled to at most MAX_W px width; returns (image, scale = original width / shown width)."""
    return load_image_pil(Image.open(path).convert("RGB"))


def load_image_pil(img):
    W, H = img.size
    if W > MAX_W:
        img = img.resize((MAX_W, round(H * MAX_W / W)), Image.BICUBIC)
    return img, W / img.size[0]


def messages(img, chat):
    return [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": e2.PROMPT.format(chat=chat, coord=e2.COORD["qwen25vl7b"])}]}]


class Collator:
    def __init__(self, proc, root, cond):
        self.proc, self.root, self.cond = proc, root, cond

    def __call__(self, batch):
        assert len(batch) == 1
        p = batch[0]
        img, s = load_image(p[f"img_{self.cond}"])
        box = p[f"box_{self.cond}"]
        chat = chat_before(self.root, p["group"], p["turn_index"])
        msgs = messages(img, chat)
        prompt = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        rh, rw = int(prompt["image_grid_thw"][0][1]) * 14, int(prompt["image_grid_thw"][0][2]) * 14
        w, h = img.size
        cx, cy = (box[0] + box[2]) / 2 / s, (box[1] + box[3]) / 2 / s  # centre in shown-image pixels
        ans = f"click({round(cx / w * rw)}, {round(cy / h * rh)})"
        full = self.proc.apply_chat_template(msgs + [{"role": "assistant", "content": [{"type": "text", "text": ans}]}],
                                             tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
        n = prompt["input_ids"].shape[1]
        assert torch.equal(full["input_ids"][0, :n], prompt["input_ids"][0]), "prompt is not a prefix of the full sequence"
        labels = full["input_ids"].clone()
        labels[:, :n] = -100
        ids = full["input_ids"][0].tolist()
        end = self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        last = max(i for i, t in enumerate(ids) if t == end)
        labels[:, last + 1:] = -100  # train on the answer and its <|im_end|>, not the template's trailing newline
        return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "pixel_values": full["pixel_values"],
                "image_grid_thw": full["image_grid_thw"], "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["A", "C1"])
    ap.add_argument("--pairs", default="data/interim/training_harm/train_pairs.jsonl")
    ap.add_argument("--root", default="data/raw/weblinx_train/demonstrations")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--per_device_batch", type=int, default=1)
    ap.add_argument("--max_steps_debug", type=int, default=-1, help="debug only: stop after this many optimiser steps")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from torch.utils.data import SequentialSampler
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments, set_seed

    set_seed(SEED)
    world = int(__import__("os").environ.get("WORLD_SIZE", "1"))
    assert 16 % (args.per_device_batch * world) == 0
    accum = 16 // (args.per_device_batch * world)
    pairs = [json.loads(l) for l in open(args.pairs)]
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    assert not any("visual" in n for n, p in model.named_parameters() if p.requires_grad)
    model.print_trainable_parameters()

    class SeqTrainer(Trainer):
        def _get_train_sampler(self, *a, **k):
            return SequentialSampler(self.train_dataset)

    targs = TrainingArguments(
        output_dir=args.out_dir, per_device_train_batch_size=args.per_device_batch, gradient_accumulation_steps=accum,
        num_train_epochs=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1,
        save_strategy="steps", save_steps=25, save_total_limit=3, seed=SEED, data_seed=SEED, report_to=[],
        remove_unused_columns=False, dataloader_num_workers=2, max_steps=args.max_steps_debug, ddp_find_unused_parameters=False)
    tr = SeqTrainer(model=model, args=targs, train_dataset=pairs, data_collator=Collator(proc, args.root, args.cond))
    resume = any(Path(args.out_dir).glob("checkpoint-*"))
    print("examples", len(pairs), "optimiser steps", math.ceil(len(pairs) / 16), "grad accum", accum, "resume", resume, flush=True)
    res = tr.train(resume_from_checkpoint=True if resume else None)
    if tr.is_world_process_zero():
        model.save_pretrained(Path(args.out_dir) / "final")
        json.dump({"cond": args.cond, "n_examples": len(pairs), "train_result": res.metrics, "log_history": tr.state.log_history,
                   "model": MODEL_ID, "revision": MODEL_REV, "resumed": resume},
                  open(Path(args.out_dir) / "final" / "train_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
