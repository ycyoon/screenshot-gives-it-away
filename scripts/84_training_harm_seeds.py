"""Training-harm experiment, seed replication and placebo control (pre-registered 2026-12-02, registered plan;
reported in the paper as a).

Same setting as scripts/80-83 (the 2026-12-01 registration); only the seed changes. Seeds 20261201 (the existing M_A, M_C
in checkpoints/training_harm/), 20261202 and 20261203.

What "the seed" covers, following scripts/80-81 exactly:
  * scripts/81 passes its SEED to transformers set_seed (LoRA initialisation, dropout) and to TrainingArguments(seed,
    data_seed); the batches are drawn with a sequential sampler, so the order is that of the pairs file;
  * the pairs file is the deterministic pair list of scripts/80 shuffled with random.Random(20261201). The data order is
    therefore tied to the seed, and for a seed S the pairs are re-ordered with random.Random(S) applied to the same
    pre-shuffle list (recovered exactly by inverting the 20261201 permutation; for S = 20261201 this reproduces the
    original file byte for byte). M_A and M_C of one seed share one order.
Hyperparameters are those of scripts/81, unchanged (scripts/81 is imported and only its module-level SEED is replaced).

Evaluation (scripts/82 pipeline: images downscaled to <= 1,280 px width, greedy, max 32 new tokens, scripts/41 parsing,
point mapped back to the original screenshot and scored with the shown screen's own target box):
  A, C1  the 2,628 next-click pairs of the 500 demonstrations (seed 20261201 models: the existing scripts/82 predictions)
  C2     the 1,708 placebo pairs of scripts/48 (the next earlier qualifying screen of the same URL), for all six models

  python release/scripts/84_training_harm_seeds.py pairs --seed S
  python release/scripts/84_training_harm_seeds.py train --cond A|C1 --seed S
  python release/scripts/84_training_harm_seeds.py eval  --model M_A|M_C --seed S [--shard K --nshards N]
  python release/scripts/84_training_harm_seeds.py analyze
Run from the project root (data/, checkpoints/ relative to the working directory, as scripts/81-82).
Outputs: data/interim/training_harm/train_pairs_seed<S>.jsonl, checkpoints/training_harm_seeds/<model>_seed<S>/,
results/training_harm_seeds_preds_<model>_seed<S>_s<K>.jsonl (resumable), results/training_harm_seeds.json and
results/training_harm_seeds_per_pair.jsonl.
"""
import argparse
import glob
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
import sightrec.models  # noqa: E402,F401
from sightrec.paths import RESULTS  # noqa: E402

SEEDS = [20261201, 20261202, 20261203]
ORIG_SEED = 20261201
ORIG_PAIRS = "data/interim/training_harm/train_pairs.jsonl"
LABEL = "pre-registered 2026-12-02 (registered plan)"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, REL / "scripts" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pairs_path(seed):
    return ORIG_PAIRS if seed == ORIG_SEED else f"data/interim/training_harm/train_pairs_seed{seed}.jsonl"


def adapter_dir(model, seed):
    return f"checkpoints/training_harm/{model}/final" if seed == ORIG_SEED else f"checkpoints/training_harm_seeds/{model}_seed{seed}/final"


def cmd_pairs(args):
    lines = open(ORIG_PAIRS).read().splitlines()
    n = len(lines)
    perm = list(range(n))
    random.Random(ORIG_SEED).shuffle(perm)  # shuffled[i] = base[perm[i]]
    base = [None] * n
    for i, j in enumerate(perm):
        base[j] = lines[i]
    chk = list(base)
    random.Random(ORIG_SEED).shuffle(chk)
    assert chk == lines
    new = list(base)
    random.Random(args.seed).shuffle(new)
    out = Path(pairs_path(args.seed)) if args.seed != ORIG_SEED else None
    if out is None:
        print("seed", ORIG_SEED, "uses the original file", ORIG_PAIRS)
        return
    out.write_text("\n".join(new) + "\n")
    same_pos = sum(a == b for a, b in zip(new, lines))
    info = {"seed": args.seed, "pairs": n, "source": ORIG_PAIRS, "same_set": sorted(new) == sorted(lines),
            "positions_identical_to_seed20261201_order": same_pos,
            "rule": "scripts/80 pre-shuffle pair list (recovered by inverting random.Random(20261201)) shuffled with random.Random(seed)"}
    json.dump(info, open(out.with_suffix(".info.json"), "w"), indent=1)
    print(info)


def cmd_train(args):
    ft = _load("ft", "81_finetune_lora.py")
    ft.SEED = args.seed  # the only change; main() reads the module-level SEED (set_seed, seed, data_seed)
    name = {"A": "M_A", "C1": "M_C"}[args.cond]
    out_dir = f"checkpoints/training_harm_seeds/{name}_seed{args.seed}"
    assert args.seed != ORIG_SEED
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sys.argv = ["81_finetune_lora.py", "--cond", args.cond, "--pairs", pairs_path(args.seed), "--out_dir", out_dir]
    ft.main()
    if int(os.environ.get("RANK", "0")) == 0:
        json.dump({"seed": args.seed, "pairs": pairs_path(args.seed), "cond": args.cond},
                  open(Path(out_dir) / "final" / "seed.json", "w"), indent=1)


def eval_items(demos):
    """(screen_id, group, turn_index, screen, image path, box) for A and C1 of all pairs and C2 of the placebo pairs."""
    e2 = _load("e2", "41_weblinx_next_click.py")
    from sightrec.weblinx import build
    act, ctl, _ = build(e2.ROOT, False, demos=demos, second_control=True)
    by = {a["screen_id"]: a for a in act}
    items = []
    for c in sorted(ctl, key=lambda c: c["screen_id"]):
        a = by[c["screen_id"]]
        items.append((c["screen_id"], c["group"], a["turn_index"], "action", a["img"], a["boxes"][0], None))
        items.append((c["screen_id"], c["group"], a["turn_index"], "control", c["img"], c["boxes"][0], None))
        if "ctl2" in c:
            c2 = c["ctl2"]
            items.append((c["screen_id"], c["group"], a["turn_index"], "control2", c2["img"], c2["boxes"][0], c2["ctl_shot"]))
    return items, e2


def cmd_eval(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import PeftModel
    ft = _load("ft", "81_finetune_lora.py")
    proc = AutoProcessor.from_pretrained(ft.MODEL_ID, revision=ft.MODEL_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ft.MODEL_ID, revision=ft.MODEL_REV, dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(model, adapter_dir(args.model, args.seed)).merge_and_unload().eval()
    print("model loaded", args.model, args.seed, adapter_dir(args.model, args.seed), flush=True)
    items, e2 = eval_items(args.demos)
    screens = set(args.screens.split(","))
    if args.seed == ORIG_SEED:
        screens &= {"control2"}  # A and C1 of the seed-20261201 models: existing scripts/82 predictions
    n_pairs = len({i[0] for i in items})
    n_pl = sum(i[3] == "control2" for i in items)
    items = [i for i in items if i[3] in screens][args.shard::args.nshards]
    print("pairs", n_pairs, "placebo pairs", n_pl, "items in shard", len(items), flush=True)
    out_path = RESULTS / f"training_harm_seeds_preds_{args.model}_seed{args.seed}_s{args.shard}.jsonl"
    done = {(json.loads(l)["screen_id"], json.loads(l)["screen"]) for l in open(out_path)} if out_path.exists() else set()
    fo = open(out_path, "a")
    for k, (sid, group, turn, screen, img_path, box, shot) in enumerate(items):
        if (sid, screen) in done:
            continue
        orig = Image.open(img_path).convert("RGB")
        W, H = orig.size
        img, s = ft.load_image_pil(orig)
        chat = e2.chat_before(group, turn)
        inp = proc.apply_chat_template(ft.messages(img, chat), tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", txt)
        if m:
            rh, rw = int(inp["image_grid_thw"][0][1]) * 14, int(inp["image_grid_thw"][0][2]) * 14
            w, h = img.size
            px, py = float(m.group(1)) / rw * w * s, float(m.group(2)) / rh * h * s
        else:
            px = py = None
        hit = bool(m) and box[0] <= px <= box[2] and box[1] <= py <= box[3]
        rec = {"screen_id": sid, "group": group, "screen": screen, "model": args.model, "seed": args.seed, "W": W, "H": H,
               "box": box, "px": px, "py": py, "hit": hit, "raw": txt[:100]}
        if shot:
            rec["ctl2_shot"] = shot
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        if k % 100 == 0:
            print(k, len(items), flush=True)
    print("done", flush=True)


def cmd_analyze(args):
    import numpy as np
    import pandas as pd
    from sightrec.stats import summarize

    def read(pattern):
        fs = sorted(glob.glob(str(RESULTS / pattern)))
        return pd.DataFrame([json.loads(l) for f in fs for l in open(f)])

    def pivot(df):
        df = df.drop_duplicates(["screen_id", "screen"])
        p = df.pivot(index="screen_id", columns="screen", values="hit").astype(float)
        p["group"] = df.drop_duplicates("screen_id").set_index("screen_id").group
        return p

    # placebo pair definition = the Qwen3-VL-8B placebo files of scripts/48
    q3 = read("e2_placebo_qwen3vl8b_s*.jsonl").drop_duplicates("screen_id").set_index("screen_id")
    P = {}
    for seed in SEEDS:
        for m in ["M_A", "M_C"]:
            new = read(f"training_harm_seeds_preds_{m}_seed{seed}_s*.jsonl")
            if seed == ORIG_SEED:
                old = read(f"training_harm_preds_{m}_s*.jsonl")
                new = pd.concat([old[old.screen.isin(["action", "control"])], new])
            p = pivot(new).rename(columns={"action": "A", "control": "C1", "control2": "C2"})
            P[(m, seed)] = p
            c2ids = set(p.index[p.C2.notna()])
            assert c2ids == set(q3.index), (m, seed, len(c2ids))
            shots = new[new.screen == "control2"].drop_duplicates("screen_id").set_index("screen_id").ctl2_shot
            assert (shots.loc[q3.index] == q3.ctl2_shot).all(), (m, seed)
    ids = sorted(P[("M_A", ORIG_SEED)].index)
    for k, p in P.items():
        assert sorted(p.index) == ids and p.loc[ids, ["A", "C1"]].notna().all().all(), k
    pl = sorted(q3.index)
    g, gp = P[("M_A", ORIG_SEED)].loc[ids, "group"], P[("M_A", ORIG_SEED)].loc[pl, "group"]
    assert len(ids) == 2628 and len(pl) == 1708

    def S(d, grp):
        return summarize(np.asarray(d, float), np.asarray(grp), equiv=False)

    def quantities(get):
        """get(m, col, index) -> per-pair series (single seed or seed mean)."""
        q = {}
        q["primary_C1_M_C_minus_M_A"] = S(get("M_C", "C1", ids) - get("M_A", "C1", ids), g)
        for m in ["M_A", "M_C"]:
            q[f"{m}_A_minus_C1"] = S(get(m, "A", ids) - get(m, "C1", ids), g)
        q["gap_difference_M_A_minus_M_C"] = S((get("M_A", "A", ids) - get("M_A", "C1", ids))
                                              - (get("M_C", "A", ids) - get("M_C", "C1", ids)), g)
        did = {}
        for m in ["M_A", "M_C"]:
            a, c1, c2 = get(m, "A", pl), get(m, "C1", pl), get(m, "C2", pl)
            q[f"placebo_set_{m}_A_minus_C1"] = S(a - c1, gp)
            q[f"placebo_set_{m}_C1_minus_C2"] = S(c1 - c2, gp)
            did[m] = (a - c1) - (c1 - c2)
            q[f"placebo_set_{m}_DiD"] = S(did[m], gp)
        q["placebo_set_gap_difference_M_A_minus_M_C"] = S((get("M_A", "A", pl) - get("M_A", "C1", pl))
                                                          - (get("M_C", "A", pl) - get("M_C", "C1", pl)), gp)
        q["placebo_set_recency_difference_M_A_minus_M_C"] = S((get("M_A", "C1", pl) - get("M_A", "C2", pl))
                                                              - (get("M_C", "C1", pl) - get("M_C", "C2", pl)), gp)
        q["placebo_corrected_difference_M_A_minus_M_C"] = S(did["M_A"] - did["M_C"], gp)
        return q

    def acc(get):
        return {m: {"A": float(get(m, "A", ids).mean()), "C1": float(get(m, "C1", ids).mean()),
                    "placebo_set_A": float(get(m, "A", pl).mean()), "placebo_set_C1": float(get(m, "C1", pl).mean()),
                    "placebo_set_C2": float(get(m, "C2", pl).mean())} for m in ["M_A", "M_C"]}

    res = {"label": LABEL, "seeds": SEEDS, "n_pairs": len(ids), "n_demos": int(g.nunique()), "n_placebo_pairs": len(pl),
           "n_placebo_demos": int(gp.nunique()), "per_seed": {}}
    train = {}
    for seed in SEEDS:
        get = lambda m, c, ix, seed=seed: P[(m, seed)].loc[ix, c]  # noqa: E731
        res["per_seed"][str(seed)] = {"accuracy": acc(get), **quantities(get)}
        for m in ["M_A", "M_C"]:
            ts = json.load(open(Path(adapter_dir(m, seed)) / "train_summary.json"))
            train[f"{m}_seed{seed}"] = {"train_loss": ts["train_result"]["train_loss"], "runtime_s": ts["train_result"]["train_runtime"],
                                        "resumed": ts["resumed"], "steps": max(h.get("step", 0) for h in ts["log_history"])}
    res["training"] = train
    mean = lambda m, c, ix: sum(P[(m, s)].loc[ix, c] for s in SEEDS) / len(SEEDS)  # noqa: E731
    res["seed_mean"] = {"accuracy": acc(mean), **quantities(mean)}
    res["seed_range"] = {k: [min(res["per_seed"][str(s)][k]["mean"] for s in SEEDS), max(res["per_seed"][str(s)][k]["mean"] for s in SEEDS)]
                         for k in res["seed_mean"] if k != "accuracy"}
    sm = res["seed_mean"]
    res["decision"] = {
        "primary": ("training on action-time screens lowers accuracy on no-leak screens"
                    if sm["primary_C1_M_C_minus_M_A"]["CI95"][0] > 0 else "no harm detected"),
        "gap_difference": ("relies more on the leak" if sm["gap_difference_M_A_minus_M_C"]["CI95"][0] > 0 else "no harm detected"),
        "placebo_corrected": ("leak reliance grows beyond recency" if sm["placebo_corrected_difference_M_A_minus_M_C"]["CI95"][0] > 0
                              else "not distinguishable from recency"),
    }
    json.dump(res, open(RESULTS / "training_harm_seeds.json", "w"), indent=1)
    with open(RESULTS / "training_harm_seeds_per_pair.jsonl", "w") as f:
        for sid in ids:
            r = {"screen_id": sid, "group": g.loc[sid], "placebo_pair": sid in q3.index}
            for (m, seed), p in P.items():
                for c in ["A", "C1", "C2"]:
                    v = p.loc[sid, c]
                    if v == v:
                        r[f"{m}_seed{seed}_{c}"] = int(v)
            f.write(json.dumps(r) + "\n")

    def fmt(v):
        return f"{v['mean']:+.4f} [{v['CI95'][0]:+.4f}, {v['CI95'][1]:+.4f}] p={v['perm_p']:.4f}"
    for name, blk in [*[(s, res["per_seed"][str(s)]) for s in SEEDS], ("seed_mean", sm)]:
        print("==", name, json.dumps({m: {k: round(x, 4) for k, x in a.items()} for m, a in blk["accuracy"].items()}))
        for k, v in blk.items():
            if k != "accuracy":
                print(f"  {k:48s} {fmt(v)}")
    print("seed range", json.dumps(res["seed_range"]))
    print("training", json.dumps(train))
    print("decision", res["decision"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pairs")
    a.add_argument("--seed", type=int, required=True)
    a = sub.add_parser("train")
    a.add_argument("--cond", required=True, choices=["A", "C1"])
    a.add_argument("--seed", type=int, required=True)
    a = sub.add_parser("eval")
    a.add_argument("--model", required=True, choices=["M_A", "M_C"])
    a.add_argument("--seed", type=int, required=True, choices=SEEDS)
    a.add_argument("--screens", default="action,control,control2")
    a.add_argument("--demos", default=str(REL / "selections/weblinx_demos_all500.txt"))
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--nshards", type=int, default=1)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"pairs": cmd_pairs, "train": cmd_train, "eval": cmd_eval, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
