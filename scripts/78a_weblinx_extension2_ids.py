"""Second WebLINX extension sample (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)).

Same procedure as scripts/31_weblinx_sample_ids.py: from the sorted list of the 2,337 demonstration ids of
McGill-NLP/WebLINX-full, remove the existing 500 (selections/weblinx_demos_all500.txt) and draw
sorted(random.Random(20261201).sample(rest, 500)). Written to selections/weblinx_demos_extension2_500.txt.
Then fetch the needed files with: python scripts/31b_weblinx_download.py selections/weblinx_demos_extension2_500.txt
"""
import random
from pathlib import Path

from huggingface_hub import HfApi

demos = sorted(f.path.split("/")[-1] for f in HfApi().list_repo_tree("McGill-NLP/WebLINX-full", path_in_repo="demonstrations", repo_type="dataset"))
print(len(demos), "demonstrations")
old = set(Path("selections/weblinx_demos_all500.txt").read_text().split())
assert len(old) == 500 and old <= set(demos)
rest = [d for d in demos if d not in old]
ext2 = sorted(random.Random(20261201).sample(rest, 500))
f = Path("selections/weblinx_demos_extension2_500.txt")
if f.exists() and set(f.read_text().split()) != set(ext2):
    print("WARNING: differs from the existing", f)
elif not f.exists():
    f.write_text("\n".join(ext2) + "\n")
print(len(rest), "remaining;", len(ext2), "drawn")
