"""Selective WebLINX download (rate-limit friendly): for each demo in a list of demonstration ids (default
selections/weblinx_demos_all500.txt; any file written by 31_weblinx_sample_ids.py) fetch replay.json + metadata.json,
then only the screenshots and bbox files of browser turns on URLs that have a click (click turns and their possible
same-URL control turns). ~3 requests/s, retries on HTTP 429.
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, ROOT = "McGill-NLP/WebLINX-full", Path("data/raw/weblinx")


def get(path):
    if (ROOT / path).exists():
        return ROOT / path
    for _ in range(20):
        try:
            time.sleep(0.34)
            return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=ROOT))
        except Exception as e:
            if "429" in str(e):
                print("429, sleeping", flush=True)
                time.sleep(310)
            elif "404" in str(e) or "EntryNotFound" in type(e).__name__:
                return None
            else:
                print("error", path, str(e)[:100], flush=True)
                time.sleep(10)
    return None


IDS = sys.argv[1] if len(sys.argv) > 1 else "selections/weblinx_demos_all500.txt"
for k, d in enumerate(open(IDS).read().split()):
    base = f"demonstrations/{d}"
    rp = get(f"{base}/replay.json")
    get(f"{base}/metadata.json")
    if rp is None:
        continue
    turns = [t for t in json.load(open(rp))["data"] if t.get("type") == "browser"]
    click_urls = {((t.get("action") or {}).get("arguments") or {}).get("metadata", {}).get("url") for t in turns
                  if (t.get("action") or {}).get("intent") == "click"}
    for t in turns:
        st = t.get("state") or {}
        url = ((t.get("action") or {}).get("arguments") or {}).get("metadata", {}).get("url")
        if url not in click_urls or st.get("screenshot_status") != "good" or not st.get("screenshot"):
            continue
        get(f"{base}/screenshots/{st['screenshot']}")
        pg = (st.get("page") or "").replace("page-", "").split("-")[0]
        if pg:
            get(f"{base}/bboxes/bboxes-{pg}.json")
    print("demo", k + 1, d, flush=True)
print("done")
