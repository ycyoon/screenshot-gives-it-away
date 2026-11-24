"""Build a slim OPeRA filtered action index (no HTML) plus an image index.
"""
import glob
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from sightrec.paths import INTERIM, OPERA

act_files = sorted(glob.glob(str(OPERA / "OPeRA_filtered/action/*.parquet")))
cols = [c for c in pq.read_schema(act_files[0]).names if c != "simplified_html"]
frames = []
for f in act_files:
    t = pq.read_table(f, columns=cols).to_pandas()
    t["split"] = f.split("/")[-1].split("-")[0]
    t["src_file"] = f.split("/")[-1]
    t["row_in_file"] = range(len(t))
    frames.append(t)
a = pd.concat(frames, ignore_index=True)
a.to_parquet(INTERIM / "opera_filtered_actions_meta.parquet")
a.sort_values(["session_id", "timestamp"]).reset_index(drop=True).to_parquet(INTERIM / "opera_filtered_actions_meta_sorted.parquet")

img_rows = []
for f in sorted(glob.glob(str(OPERA / "OPeRA_filtered/images/*.parquet"))):
    names = pq.read_table(f, columns=["image_name"]).column("image_name").to_pylist()
    img_rows += [(n, f.split("/")[-1], i) for i, n in enumerate(names)]
imgs = pd.DataFrame(img_rows, columns=["image_name", "img_file", "img_row"])
imgs.to_parquet(INTERIM / "opera_filtered_images_index.parquet")
print(a.shape, imgs.shape)
