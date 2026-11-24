"""Download a seeded random subset of WebLINX-full demonstrations (replay, bboxes, screenshots only).
"""
import random
import sys
import time

from huggingface_hub import HfApi, snapshot_download

N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
api = HfApi()
demos = sorted(f.path.split("/")[-1] for f in api.list_repo_tree("McGill-NLP/WebLINX-full", path_in_repo="demonstrations", repo_type="dataset"))
pick = sorted(random.Random(20261108).sample(demos, N))
open("data/raw/weblinx/demo_ids.txt", "w").write("\n".join(pick) + "\n")
pats = [f"demonstrations/{d}/{p}" for d in pick for p in ["replay.json", "metadata.json", "bboxes/*", "screenshots/*"]]
for attempt in range(30):  # the Hub rate-limits to 1000 requests / 5 min; completed files are skipped on retry
    try:
        snapshot_download("McGill-NLP/WebLINX-full", repo_type="dataset", local_dir="data/raw/weblinx",
                          allow_patterns=pats + ["splits.json", "README.md"], max_workers=2)
        break
    except Exception as e:
        print("retry after error:", str(e)[:120], flush=True)
        time.sleep(310)
print("done", len(pick))
