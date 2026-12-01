"""Post-review additional analysis (exploratory): re-run the paired WebLINX appearance probe (scripts/32, unchanged code) to keep the
per-pair reciprocal-rank differences that the original run did not save, so that sign-flip p-values by demonstration can be computed
for the Holm correction (scripts/77_holm_part1.py). CPU only.

Output: results/77a_weblinx_probe_per_pair.json  {sample: {variant: {family: {"screen_id": [...], "group": [...], "d_rr": [...]}}}}
plus the reproduced mean differences, to be checked against results/leak_probe_weblinx{,_ext,_500}.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.leakprobe import build_frame, run_probe  # noqa: E402
from sightrec.paths import RESULTS  # noqa: E402
from sightrec.weblinx import build  # noqa: E402

ROOT = "data/raw/weblinx/demonstrations"
SAMPLES = {"initial": "data/raw/weblinx/demo_ids.txt", "replication": "data/raw/weblinx/demo_ids_ext.txt", "all500": "data/raw/weblinx/demo_ids_500.txt"}
FAMS = {"appearance": ["app_"], "app+ring": ["app_", "ring_"], "geometry": ["geo_"]}
res = {}
for sample, ids in SAMPLES.items():
    res[sample] = {}
    for size_match in [False, True]:
        name = "size_matched" if size_match else "all_candidates"
        act, ctl, stats = build(ROOT, size_match, 3, ids)
        by = {a["screen_id"]: a for a in act}
        pa = [{**by[c["screen_id"]], "boxes": [by[c["screen_id"]]["boxes"][by[c["screen_id"]]["ids"].index(i)] for i in c["keep"]]} for c in ctl]
        _, per_a = run_probe(build_frame(pa), families=FAMS)
        _, per_c = run_probe(build_frame(ctl), families=FAMS)
        res[sample][name] = {}
        for fam in FAMS:
            j = per_a[fam].merge(per_c[fam], on=["screen_id", "user_id"], suffixes=("_a", "_c"))
            d = (j.rr_a - j.rr_c)
            res[sample][name][fam] = {"n": int(len(j)), "d_MRR": float(d.mean()), "screen_id": j.screen_id.tolist(), "group": j.user_id.tolist(),
                                      "d_rr": d.round(6).tolist(), "d_hit1": (j.hit1_a - j.hit1_c).tolist()}
            print(sample, name, fam, len(j), round(float(d.mean()), 4), flush=True)
json.dump(res, open(RESULTS / "77a_weblinx_probe_per_pair.json", "w"))
