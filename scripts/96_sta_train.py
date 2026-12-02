"""STA setting (the registered plan) step 2: LoRA fine-tuning of Qwen2.5-VL-3B-Instruct for next-action prediction.

  --cond T | I_act | I_pre   text only / + action-time screenshot / + earlier same-page screenshot
  --seed 20261202 | 20261203
LoRA r 16, alpha 32, dropout 0.05 on language-model q/k/v/o/gate/up/down (vision frozen); lr 1e-4 cosine, warmup 3%,
2 epochs, effective batch 16, bf16, gradient checkpointing, AdamW (Trainer defaults). Loss on the answer and <|im_end|>
only; logits are computed only for the answer span. Training order = seeded shuffle of the training units (same for all
conditions of a seed), sequential sampler. Resumable: re-running continues from the last checkpoint in --out_dir.

  python release/scripts/96_sta_train.py --cond I_act --seed 20261202 --out_dir checkpoints/sta/I_act_s20261202
"""
import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location("sc", Path(__file__).resolve().parent / "96_sta_common.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
EPOCHS, LR, EFF_BATCH = 2, 1e-4, 16


class Collator:
    def __init__(self, proc, cond):
        self.proc, self.cond = proc, cond

    def __call__(self, batch):
        assert len(batch) == 1
        u = batch[0]
        img = sc.load_image(u[f"img_{self.cond[2:]}"]) if self.cond != "T" else None
        msgs = sc.messages(u, img)
        ans = sc.action_json(u)
        kw = dict(tokenize=True, return_dict=True, return_tensors="pt")
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, **kw)
        full = self.proc.apply_chat_template(msgs + [{"role": "assistant", "content": [{"type": "text", "text": ans}]}],
                                             add_generation_prompt=False, **kw)
        n = prompt["input_ids"].shape[1]
        assert torch.equal(full["input_ids"][0, :n], prompt["input_ids"][0]), "prompt is not a prefix"
        ids = full["input_ids"][0].tolist()
        end = self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        last = max(i for i, t in enumerate(ids) if t == end)
        L = last + 1  # drop the template's trailing newline
        labels = full["input_ids"][:, :L].clone()
        labels[:, :n] = -100
        out = {"input_ids": full["input_ids"][:, :L], "attention_mask": full["attention_mask"][:, :L], "labels": labels,
               "n_keep": torch.tensor(L - n + 1)}
        if img is not None:
            out.update(pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["T", "I_act", "I_pre"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_steps_debug", type=int, default=-1)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from torch.utils.data import SequentialSampler
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    units = sorted(sc.load_units("train"), key=lambda u: u["unit_id"])
    random.Random(args.seed).shuffle(units)
    proc = AutoProcessor.from_pretrained(sc.MODEL_ID, revision=sc.MODEL_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(sc.MODEL_ID, revision=sc.MODEL_REV, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    assert not any("visual" in n for n, p in model.named_parameters() if p.requires_grad)
    model.print_trainable_parameters()

    class STATrainer(Trainer):
        def _get_train_sampler(self, *a, **k):
            return SequentialSampler(self.train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            keep = int(inputs.pop("n_keep"))
            out = model(**inputs, logits_to_keep=keep, use_cache=False)
            logits = out.logits[:, :-1].float()
            tgt = labels[:, -keep + 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum")
            n = num_items_in_batch if num_items_in_batch is not None else (tgt != -100).sum()
            loss = loss / n
            return (loss, out) if return_outputs else loss

    targs = TrainingArguments(
        output_dir=args.out_dir, per_device_train_batch_size=1, gradient_accumulation_steps=EFF_BATCH,
        num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1,
        save_strategy="steps", save_steps=20, save_total_limit=2, seed=args.seed, data_seed=args.seed, report_to=[],
        remove_unused_columns=False, dataloader_num_workers=2, max_steps=args.max_steps_debug)
    tr = STATrainer(model=model, args=targs, train_dataset=units, data_collator=Collator(proc, args.cond))
    resume = any(Path(args.out_dir).glob("checkpoint-*"))
    print("units", len(units), "steps", math.ceil(len(units) / EFF_BATCH) * EPOCHS, "resume", resume, flush=True)
    res = tr.train(resume_from_checkpoint=True if resume else None)
    if args.max_steps_debug < 0:
        model.save_pretrained(Path(args.out_dir) / "final")
        json.dump({"cond": args.cond, "seed": args.seed, "n_units": len(units), "train_result": res.metrics,
                   "log_history": tr.state.log_history, "model": sc.MODEL_ID, "revision": sc.MODEL_REV, "resumed": resume},
                  open(Path(args.out_dir) / "final" / "train_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
