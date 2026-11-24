"""Random-access helpers for OPeRA filtered parquet files (HTML and screenshots).
"""
import io
from functools import lru_cache

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from .paths import INTERIM, OPERA


@lru_cache(maxsize=1)
def image_index():
    return pd.read_parquet(INTERIM / "opera_filtered_images_index.parquet").set_index("image_name")


@lru_cache(maxsize=16)
def _pf(path):
    return pq.ParquetFile(path)


def _read_row(path, row, column):
    pf = _pf(str(path))
    start = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if row < start + n:
            t = pf.read_row_group(rg, columns=[column])
            return t.column(column)[row - start].as_py()
        start += n
    raise IndexError(row)


def load_html(src_file, row_in_file):
    return _read_row(OPERA / "OPeRA_filtered/action" / src_file, row_in_file, "simplified_html")


def load_image(image_name):
    if not image_name:
        return None
    idx = image_index()
    if image_name not in idx.index:
        return None
    r = idx.loc[image_name]
    v = _read_row(OPERA / "OPeRA_filtered/images" / r.img_file, int(r.img_row), "image")
    return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
