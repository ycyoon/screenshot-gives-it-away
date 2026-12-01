"""Draw the WebLINX demonstration samples (seeded) from the 2,337 demonstrations of McGill-NLP/WebLINX-full.

  initial sample (pre-registered):  120 demonstrations, random.Random(20261108).sample(all, 120)
  replication sample:               380 of the remaining 2,217, random.Random(20261109).sample(rest, 380)
Both lists are drawn from the sorted list of demonstration ids and written sorted, one id per line, to
selections/weblinx_demos_initial120.txt and selections/weblinx_demos_replication380.txt (the released files); their
union is selections/weblinx_demos_all500.txt. Afterwards fetch the needed files with scripts/31b_weblinx_download.py.
--download additionally downloads every screenshot of the drawn demonstrations (much larger than 31b's selection).
"""
import argparse
import random
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out_dir", default="selections")
ap.add_argument("--download", action="store_true")
args = ap.parse_args()
demos = sorted(f.path.split("/")[-1] for f in HfApi().list_repo_tree("McGill-NLP/WebLINX-full", path_in_repo="demonstrations", repo_type="dataset"))
print(len(demos), "demonstrations")
init = sorted(random.Random(20261108).sample(demos, 120))
rest = [d for d in demos if d not in set(init)]
ext = sorted(random.Random(20261109).sample(rest, 380))
out = Path(args.out_dir)
for name, ids in [("weblinx_demos_initial120.txt", init), ("weblinx_demos_replication380.txt", ext), ("weblinx_demos_all500.txt", sorted(init + ext))]:
    f = out / name
    if f.exists() and set(f.read_text().split()) != set(ids):
        print("WARNING: differs from the existing", f)
    elif not f.exists():
        f.write_text("\n".join(ids) + "\n")
    print(name, len(ids), "ids")
if args.download:
    pats = [f"demonstrations/{d}/{p}" for d in init + ext for p in ["replay.json", "metadata.json", "bboxes/*", "screenshots/*"]]
    for attempt in range(30):  # the Hub rate-limits to 1000 requests / 5 min; completed files are skipped on retry
        try:
            snapshot_download("McGill-NLP/WebLINX-full", repo_type="dataset", local_dir="data/raw/weblinx",
                              allow_patterns=pats + ["splits.json", "README.md"], max_workers=2)
            break
        except Exception as e:
            print("retry after error:", str(e)[:120], flush=True)
            time.sleep(310)
