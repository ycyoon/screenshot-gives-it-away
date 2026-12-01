"""Training-harm experiment (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)), step 1: training pairs.

Training demonstrations = every WebLINX demonstration (McGill-NLP/WebLINX-full, 2,337) except the 1,000 used for
evaluation (selections/weblinx_demos_all500.txt + selections/weblinx_demos_extension2_500.txt). Pairs follow the
next-click rules of scripts/32 and 41 unchanged (src/sightrec/weblinx.build, all candidates): click turn with an
action-time screenshot A and the most recent earlier same-URL screenshot C1 on which the target is visible.

  python release/scripts/80_build_train_pairs.py ids        # write selections/weblinx_demos_train_rest.txt
  python release/scripts/80_build_train_pairs.py download [--shard K --nshards N]   # minimal download (resumable)
  python release/scripts/80_build_train_pairs.py build      # write the training pairs (jsonl)

The download fetches replay.json, then only the bbox files that the pairing rule reads and the two screenshots (A, C1)
of every resulting pair: weblinx.build is run with bbox files fetched on demand and screenshots assumed present for
turns with screenshot_status == "good" (as 31b fetches them). If a selected screenshot is missing on the Hub (404) the
pairing is re-run for that demonstration with the file treated as absent. `build` then runs weblinx.build on the
local files, so the pairs are exactly those of the unchanged rule (turns whose screenshot was not fetched cannot be
a C1, because every screen the rule selects was fetched).
Run from the project root (data paths are relative to the working directory).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL / "src"))
import sightrec.weblinx as wl  # noqa: E402

REPO = "McGill-NLP/WebLINX-full"
EVAL_LISTS = [REL / "selections/weblinx_demos_all500.txt", REL / "selections/weblinx_demos_extension2_500.txt"]
IDS = REL / "selections/weblinx_demos_train_rest.txt"


def get(local_root, path, missing):
    from huggingface_hub import hf_hub_download
    if (local_root / path).exists():
        return local_root / path
    if path in missing:
        return None
    for _ in range(30):
        try:
            time.sleep(0.34)
            return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=local_root))
        except Exception as e:
            if "429" in str(e):
                print("429, sleeping", flush=True)
                time.sleep(310)
            elif "404" in str(e) or "EntryNotFound" in type(e).__name__:
                missing.add(path)
                return None
            else:
                print("error", path, str(e)[:100], flush=True)
                time.sleep(10)
    raise RuntimeError(f"download failed: {path}")


def cmd_ids(args):
    from huggingface_hub import HfApi
    demos = sorted(f.path.split("/")[-1] for f in HfApi().list_repo_tree(REPO, path_in_repo="demonstrations", repo_type="dataset"))
    excl = set()
    for f in EVAL_LISTS:
        s = set(f.read_text().split())
        assert len(s) == 500 and s <= set(demos), f
        excl |= s
    rest = [d for d in demos if d not in excl]
    print(len(demos), "demonstrations;", len(excl), "excluded (evaluation);", len(rest), "for training")
    IDS.write_text("\n".join(rest) + "\n")


class _Size:  # stand-in for PIL images while planning the download (only .size[0] is read)
    size = (1, 1)


def plan_demo(root, d, missing):
    """Run weblinx.build on one demonstration with bboxes fetched on demand and good screenshots assumed present."""
    local_root = root.parent
    demo_dir = root / d
    orig_exists, orig_open, orig_load = Path.exists, wl.Image.open, wl.load_boxes

    def exists(p):
        s = str(p)
        if s.startswith(str(demo_dir / "screenshots")):
            return f"demonstrations/{d}/screenshots/{p.name}" not in missing
        return orig_exists(p)

    def load_boxes(demo, page):
        get(local_root, f"demonstrations/{d}/bboxes/bboxes-{page}.json", missing)
        return orig_load(demo, page)

    Path.exists, wl.Image.open, wl.load_boxes = exists, (lambda p: _Size()), load_boxes
    tmp = root.parent / f".plan_{d}.txt"
    try:
        tmp.write_text(d + "\n")
        act, ctl, _ = wl.build(root, False, demos=tmp)
    finally:
        Path.exists, wl.Image.open, wl.load_boxes = orig_exists, orig_open, orig_load
        tmp.unlink(missing_ok=True)
    by = {a["screen_id"]: a for a in act}
    return [(by[c["screen_id"]]["img"], c["img"]) for c in ctl]


def cmd_download(args):
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    local_root = root.parent
    mfile = local_root / f"missing_on_hub_{args.shard}{'r' if args.reverse else ''}.txt"
    missing = set(mfile.read_text().split()) if mfile.exists() else set()
    ids = IDS.read_text().split()[args.shard::args.nshards]
    if args.reverse:  # a second worker on the same shard, starting from the end (finished demos are skipped)
        ids = ids[::-1]
    t0 = time.time()
    for k, d in enumerate(ids):
        if (root / d / ".pairs_done").exists():
            continue
        if get(local_root, f"demonstrations/{d}/replay.json", missing) is None:
            print("no replay", d, flush=True)
            continue
        for _ in range(20):  # re-plan while a selected screenshot turns out to be missing on the Hub
            n_missing = len(missing)
            pairs = plan_demo(root, d, missing)
            for a, c in pairs:
                for p in (a, c):
                    get(local_root, str(Path(p).relative_to(local_root)), missing)
            if len(missing) == n_missing:
                break
        mfile.write_text("\n".join(sorted(missing)) + "\n")
        (root / d / ".pairs_done").write_text(str(len(pairs)))
        print(f"demo {k + 1}/{len(ids)} {d} pairs {len(pairs)} elapsed {time.time() - t0:.0f}s", flush=True)
    print("done")


def cmd_build(args):
    act, ctl, stats = wl.build(args.root, False, demos=IDS)
    by = {a["screen_id"]: a for a in act}
    pairs = []
    for c in sorted(ctl, key=lambda c: c["screen_id"]):
        a = by[c["screen_id"]]
        pairs.append({"pair_id": f"{c['group']}:{a['turn_index']}", "group": c["group"], "turn_index": a["turn_index"],
                      "img_A": str(a["img"]), "box_A": a["boxes"][0], "img_C1": str(c["img"]), "box_C1": c["boxes"][0]})
    random.Random(20261201).shuffle(pairs)  # one fixed order, shared by M_A and M_C
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    info = {"demos_listed": len(IDS.read_text().split()), "demos_with_pairs": len({p["group"] for p in pairs}),
            "pairs": len(pairs), "build_stats": stats}
    json.dump(info, open(out.with_suffix(".info.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ids", "download", "build"])
    ap.add_argument("--root", default="data/raw/weblinx_train/demonstrations")
    ap.add_argument("--out", default="data/interim/training_harm/train_pairs.jsonl")
    ap.add_argument("--shard", type=int, default=0, help="download: process every nshards-th demonstration")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    {"ids": cmd_ids, "download": cmd_download, "build": cmd_build}[args.cmd](args)
