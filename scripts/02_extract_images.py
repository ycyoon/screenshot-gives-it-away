"""Extract OPeRA filtered screenshots from parquet into individual JPEG files (bytes copied as-is).
"""
import glob
import sys

import pyarrow.parquet as pq

sys.path.insert(0, "src")
from sightrec.paths import INTERIM, OPERA

out = INTERIM / "opera_images"
out.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(glob.glob(str(OPERA / "OPeRA_filtered/images/*.parquet"))):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=32, columns=["image", "image_name"]):
        for img, name in zip(batch.column("image").to_pylist(), batch.column("image_name").to_pylist()):
            (out / name).write_bytes(img["bytes"])
            n += 1
print("extracted", n)
