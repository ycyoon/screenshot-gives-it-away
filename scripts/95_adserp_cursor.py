"""AdSERP secondary (a): cursor at the click point, action vs control frame; plus descriptive overlay checks.

For every eligible pair (frames_status ok):
  logged_near   any logged cursor position in force during [t-150, t+150] ms of the frame time lies within 25 px of the
                click point (page-relative click point mapped into the frame: doc click point minus the frame's dy)
  drawn_near    the cursor-arrow template (dev trial p012-b6-t5) matches with NCC > 0.6 with its tip within 25 px of
                the click point
  drawn_at_log  arrow NCC > 0.6 within +-4 px of any logged cursor position in force during [t-150, t+150] ms (is the logged cursor drawn?)
Descriptive (exploratory): click-marker presence (outline ring of the overlay colour around the click point, fraction of
ring pixels within 40 of the colour >= 0.4) in frames a and a+1, for trials with an estimated overlay colour.
Output: results/adserp_cursor.json
Run: PYTHONPATH=src python scripts/95_adserp_cursor.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.stats import binomtest

sys.path.insert(0, "src")
from sightrec import stats  # noqa: E402
from sightrec.paths import RESULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
R = 25.0


def drawn_near(gray, tpl, x, y, r=R):
    """Max arrow NCC over tip positions within r px (Euclidean) of (x, y)."""
    H, W = gray.shape
    x0, y0 = int(round(x - r)) - 2, int(round(y - r)) - 2  # template tip is at (2, 2)
    x1, y1 = int(round(x + r)) - 2 + tpl.shape[1], int(round(y + r)) - 2 + tpl.shape[0]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 - cx0 < tpl.shape[1] or cy1 - cy0 < tpl.shape[0]:
        return float("nan")
    res = cv2.matchTemplate(gray[cy0:cy1, cx0:cx1], tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.mgrid[0:res.shape[0], 0:res.shape[1]]
    tipx, tipy = xs + cx0 + 2, ys + cy0 + 2
    m = (tipx - x) ** 2 + (tipy - y) ** 2 <= r * r
    return float(res[m].max()) if m.any() else float("nan")


def main():
    tpl = C.arrow_template()
    st = [json.loads(l) for l in open(C.PROC / "frames_status.jsonl")]
    trials = sorted(s["trial"] for s in st if s["status"] == "ok")
    rows = []
    for t in trials:
        r = json.loads((C.PROC / "records" / f"{t}.json").read_text())
        row = {"trial": t, "participant": r["participant"], "maskable": r["maskable"]}
        for tag in ("act", "ctl", "act1"):
            img = np.asarray(Image.open(C.PROC / "frames" / f"{t}_{tag}.png").convert("RGB"))
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            dy = r["dy"][tag] if r["dy"][tag] is not None else r["dy"]["act"]
            px, py = r["click_doc"][0], r["click_doc"][1] - dy
            cu = r["cursor"][tag]
            d = [np.hypot(x - px, y - py) for x, y in zip(cu["xs"], cu["ys"])]
            row[f"{tag}_logged_near"] = int(len(d) > 0 and min(d) <= R)
            s = drawn_near(g, tpl, px, py)
            row[f"{tag}_drawn_near_ncc"] = s
            row[f"{tag}_drawn_near"] = int(s > 0.6) if not np.isnan(s) else 0
            sl = [C.arrow_score(g, tpl, x, y) for x, y in zip(cu["xs"], cu["ys"])]
            sl = [v for v in sl if not np.isnan(v)]
            row[f"{tag}_drawn_at_log"] = int(max(sl) > 0.6) if sl else -1
            if r["overlay_colour"] is not None and tag in ("act", "act1"):
                row[f"{tag}_marker"] = int(C.marker_present(img, px, py, r["overlay_colour"]) >= 0.4)
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    out = {"n_pairs": len(df), "n_participants": int(df.participant.nunique()), "radius_px": R}
    for m in ("logged_near", "drawn_near"):
        a, c = df[f"act_{m}"].to_numpy(), df[f"ctl_{m}"].to_numpy()
        b10, b01 = int(((a == 1) & (c == 0)).sum()), int(((a == 0) & (c == 1)).sum())
        out[m] = {"act_rate": float(a.mean()), "ctl_rate": float(c.mean()), "diff": stats.summarize(a - c, df.participant.to_numpy(), equiv=False),
                  "discordant_act_only": b10, "discordant_ctl_only": b01,
                  "mcnemar_exact_p": float(binomtest(b10, b10 + b01, 0.5).pvalue) if b10 + b01 else 1.0,
                  "act1_rate": float(df[f"act1_{m}"].mean())}
    for tag in ("act", "ctl"):
        v = df[f"{tag}_drawn_at_log"]
        out[f"{tag}_drawn_at_logged_position_rate"] = float((v[v >= 0] == 1).mean())
        out[f"{tag}_drawn_at_logged_position_n"] = int((v >= 0).sum())
    for tag in ("act", "act1"):
        if f"{tag}_marker" in df:
            v = df[f"{tag}_marker"].dropna()
            out[f"click_marker_present_{tag}"] = {"rate": float(v.mean()), "n": int(len(v)),
                                                  "rate_maskable": float(df.loc[df.maskable, f"{tag}_marker"].mean())}
    out["label"] = "secondary (a) pre-registered; drawn_at_log and click-marker presence are descriptive"
    json.dump(out, open(RESULTS / "adserp_cursor.json", "w"), indent=1)
    df.to_csv(RESULTS / "adserp_cursor_per_pair.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
