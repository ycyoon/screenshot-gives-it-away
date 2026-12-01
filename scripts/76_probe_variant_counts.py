"""Post-review additional analysis (exploratory): pair counts and paired differences of the WebLINX probe variants.

Reads results/leak_probe_weblinx{,_ext,_500}.json (scripts/32) and tabulates, per sample and candidate variant (all candidates vs
size-matched: candidate area within 1/4..4x the target's), the selection counts and the paired MRR differences per feature family.
Why the size-matched sample is smaller: with size matching fewer candidates qualify, so more action screens fall below min_cands=3
(target + >= 2 candidates; counted in few_cands) and some earlier screens no longer keep >= 3 of the (smaller) id set, in which case
the search moves to an older same-URL screen or finds none (src/sightrec/weblinx.py, candidates() and build()). The size-matched pairs
are therefore not a strict subset of the all-candidate pairs, and the candidate sets differ for every pair.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sightrec.paths import RESULTS  # noqa: E402

out = {"label": "post-review additional analysis (exploratory; not pre-registered)"}
for sample, f in [("initial_120", "leak_probe_weblinx.json"), ("replication_380", "leak_probe_weblinx_ext.json"), ("all_500", "leak_probe_weblinx_500.json")]:
    d = json.load(open(RESULTS / f))
    out[sample] = {var: {"stats": d[var]["stats"],
                         "paired_dMRR": {fam: {"d_MRR": v["d_MRR"], "CI95": v["d_MRR_CI95"], "n": v["n"]}
                                         for fam, v in d[var]["paired_diff_action_minus_control"].items()}}
                   for var in ["all_candidates", "size_matched"]}
json.dump(out, open(RESULTS / "76_probe_variant_counts.json", "w"), indent=1)
for s in ["initial_120", "replication_380", "all_500"]:
    for var in ["all_candidates", "size_matched"]:
        st = out[s][var]["stats"]
        a = out[s][var]["paired_dMRR"]["appearance"]
        print(f"{s:16s} {var:15s} used={st['used']} few_cands={st['few_cands']} pairs={st['with_control']}  appearance dMRR {a['d_MRR']:+.3f} [{a['CI95'][0]:+.3f}, {a['CI95'][1]:+.3f}]")
