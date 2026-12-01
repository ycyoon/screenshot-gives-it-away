"""Post-review additional analysis (exploratory): Holm correction across the Part I tests of Tables 4 and 5.

p-values:
  OPeRA probe (Table 4) and OPeRA difference-in-differences (Table 5): demonstration/user-level sign-flip p from
      results/robustness_analyses.json (scripts/46; sightrec.stats.signflip_p, 10,000 flips).
  WebLINX probe rows (Table 4): sign-flip by demonstration on the per-pair reciprocal-rank differences re-computed with the unchanged
      probe code (scripts/77a -> results/77a_weblinx_probe_per_pair.json; means reproduce leak_probe_weblinx*.json).
  WebLINX next-click rows (Table 5): sign-flip by demonstration on the per-pair hit differences (initial and replication from
      robustness_analyses.json; all 500 demonstrations recomputed here from e2_500_*.jsonl).
  AgentNet (Table 4): exact two-sided McNemar (binomial on the discordant pairs) with the counts printed in Table 4
      (rater 1 from the paper; rater 2 from results/leak_agentnet_vlm_rater.json).
  Multimodal-Mind2Web (Table 4) has no paired comparison and no reported test (CI against chance only); it is not in the family.
Holm-Bonferroni step-down over the whole family, and separately within WebLINX-only tests. Note that the "all 500" rows overlap
the initial and replication rows (not independent); Holm is valid under any dependence.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


rob = json.load(open(rc.RESULTS / "robustness_analyses.json"))
P = rob["permutation"]
tests = []  # (table, name, estimate, p, source)
tests += [("T4", "OPeRA appearance probe Hit@1", P["OPeRA probe appearance dHit1"]["mean"], P["OPeRA probe appearance dHit1"]["perm_p"], "robustness_analyses.json"),
          ("T4", "OPeRA appearance probe MRR", P["OPeRA probe appearance dMRR"]["mean"], P["OPeRA probe appearance dMRR"]["perm_p"], "robustness_analyses.json"),
          ("T4", "OPeRA geometry probe MRR", P["OPeRA probe geometry dMRR"]["mean"], P["OPeRA probe geometry dMRR"]["perm_p"], "robustness_analyses.json")]
pp = json.load(open(rc.RESULTS / "77a_weblinx_probe_per_pair.json"))
for sample, rows in [("initial", [("all_candidates", "appearance"), ("all_candidates", "app+ring"), ("all_candidates", "geometry")]),
                     ("replication", [("all_candidates", "appearance"), ("all_candidates", "app+ring"), ("size_matched", "appearance")]),
                     ("all500", [("all_candidates", "appearance"), ("all_candidates", "app+ring")])]:
    for var, fam in rows:
        v = pp[sample][var][fam]
        tests.append(("T4", f"WebLINX {sample} {fam} probe MRR ({var}, n={v['n']})", float(np.mean(v["d_rr"])),
                      rc.signflip_p(np.array(v["d_rr"]), np.array(v["group"])), "77a_weblinx_probe_per_pair.json"))
for name, b, c in [("AgentNet Win/macOS cursor rater 1", 18, 0), ("AgentNet Win/macOS cursor rater 2", 25, 2), ("AgentNet Win/macOS hover rater 1", 5, 0),
                   ("AgentNet Ubuntu cursor rater 1", 0, 0), ("AgentNet Ubuntu cursor rater 2", 2, 2)]:
    tests.append(("T4", name + f" (McNemar {b}/{c})", None, float(binomtest(b, b + c).pvalue) if b + c else 1.0, "exact McNemar on Table 4 counts"))
did = rob["opera_reversal_did"]["difference_in_differences"]
tests.append(("T5", "OPeRA held-out 2B screenshot-gain DiD", did["mean"], did["perm_p"], "robustness_analyses.json"))
for k in ["WebLINX next-click Qwen3-VL-8B initial", "WebLINX next-click Qwen2.5-VL-7B initial", "WebLINX next-click Qwen3-VL-8B replication",
          "WebLINX next-click Qwen2.5-VL-7B replication"]:
    tests.append(("T5", k, P[k]["mean"], P[k]["perm_p"], "robustness_analyses.json"))
for model, lab in [("qwen3vl8b", "Qwen3-VL-8B"), ("qwen25vl7b", "Qwen2.5-VL-7B")]:
    d = rc.load_e2(model)
    tests.append(("T5", f"WebLINX next-click {lab} all 500", float((d.A - d.C1).mean()), rc.signflip_p((d.A - d.C1).to_numpy(), d.group.to_numpy()), "e2_500 recomputed"))
adj = holm([t[3] for t in tests])
wl = [i for i, t in enumerate(tests) if t[1].startswith("WebLINX")]
adj_wl = dict(zip(wl, holm([tests[i][3] for i in wl])))
out = {"label": rc.LABEL, "method": "Holm step-down; sign-flip p by demonstration/user (min attainable 1/10001) or exact McNemar",
       "n_tests": len(tests), "tests": [{"table": t[0], "test": t[1], "estimate": t[2], "p": t[3], "p_holm_all": float(a),
                                         "p_holm_weblinx_only": float(adj_wl[i]) if i in adj_wl else None, "reject_0.05_holm_all": bool(a < 0.05), "source": t[4]}
                                        for i, (t, a) in enumerate(zip(tests, adj))],
       "excluded": "Multimodal-Mind2Web absolute probe level (no paired test reported)"}
json.dump(out, open(rc.RESULTS / "77_holm_part1.json", "w"), indent=1)
for r in out["tests"]:
    est = "" if r["estimate"] is None else f"{r['estimate']:+.3f}"
    print(f"{r['table']} {r['test']:62s} est={est:>7s} p={r['p']:.5f} holm={r['p_holm_all']:.5f} holm_wl={r['p_holm_weblinx_only']} {'*' if r['reject_0.05_holm_all'] else ''}")
