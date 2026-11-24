"""WebLINX click turns, candidate elements and same-URL earlier control screens (shared by scripts 32 and 41).
See scripts/32_leak_weblinx.py for the selection rules.
"""
import json
from pathlib import Path

from PIL import Image


def rect(b):
    return [b["left"], b["top"], b["right"], b["bottom"]]


def inter(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def load_boxes(demo, page):
    f = demo / "bboxes" / f"bboxes-{page}.json"
    return json.load(open(f)) if f.exists() else None


def candidates(boxes, tid, vw, vh, size_match):
    t = rect(boxes[tid])
    ta = (t[2] - t[0]) * (t[3] - t[1])
    seen, out = {tuple(round(v) for v in t)}, []
    for k, b in boxes.items():
        r = rect(b)
        a = (r[2] - r[0]) * (r[3] - r[1])
        if k == tid or not (r[0] >= 0 and r[1] >= 0 and r[2] <= vw and r[3] <= vh) or not (200 <= a <= 0.2 * vw * vh):
            continue
        if inter(r, t) or (size_match and not (ta / 4 <= a <= ta * 4)):
            continue
        key = tuple(round(v) for v in r)
        if key in seen:
            continue
        seen.add(key)
        out.append(k)
    return out


def turns(demo):
    rp = json.load(open(demo / "replay.json"))["data"]
    vw = vh = None
    hist = []  # earlier good browser turns: (url, page, screenshot)
    for ti, t in enumerate(rp):
        if t.get("type") != "browser":
            continue
        st, act = t.get("state") or {}, t.get("action") or {}
        md = (act.get("arguments") or {}).get("metadata") or {}
        url = md.get("url")
        page = (st.get("page") or "").replace("page-", "").split("-")[0]
        shot = st.get("screenshot")
        good = st.get("screenshot_status") == "good" and shot and (demo / "screenshots" / shot).exists()
        if act.get("intent") == "click" and good:
            el = (act.get("arguments") or {}).get("element") or {}
            tid = (el.get("attributes") or {}).get("data-webtasks-id")
            yield {"index": ti, "url": url, "page": page, "shot": shot, "tid": tid, "vw": md.get("viewportWidth"), "vh": md.get("viewportHeight"),
                   "hist": list(hist)}
        if good and url:
            hist.append((url, page, shot, md.get("viewportWidth"), md.get("viewportHeight")))


def build(root, size_match, min_cands=3, demos=None, second_control=False):
    """demos: optional file with demonstration ids (one per line); default = every directory under root.
    second_control: also attach the next earlier qualifying screen (placebo control) as c["ctl2"] when it exists."""
    keep_ids = set(open(demos).read().split()) if demos else None
    act, ctl, stats = [], [], {"click_turns": 0, "no_boxes": 0, "few_cands": 0, "used": 0, "with_control": 0}
    for demo in sorted(Path(root).iterdir()):
        if keep_ids is not None and demo.name not in keep_ids:
            continue
        if not (demo / "replay.json").exists():
            continue
        for k, t in enumerate(turns(demo)):
            stats["click_turns"] += 1
            boxes = load_boxes(demo, t["page"])
            if not boxes or t["tid"] not in boxes or not t["vw"]:
                stats["no_boxes"] += 1
                continue
            img = demo / "screenshots" / t["shot"]
            W = Image.open(img).size[0]
            sc = W / t["vw"]
            vh = t["vh"]
            vw = t["vw"]
            cands = candidates(boxes, t["tid"], vw, vh, size_match)
            tb = rect(boxes[t["tid"]])
            ta = (tb[2] - tb[0]) * (tb[3] - tb[1])
            if not (200 <= ta <= 0.2 * vw * vh):  # page/container-level click targets do not identify an element
                stats["target_size"] = stats.get("target_size", 0) + 1
                continue
            if len(cands) + 1 < min_cands or not (tb[0] >= 0 and tb[1] >= 0 and tb[2] <= vw and tb[3] <= vh):
                stats["few_cands"] += 1
                continue
            ids = [t["tid"]] + cands
            sid = f"{demo.name}:{k}"
            act.append({"screen_id": sid, "group": demo.name, "img": img, "boxes": [[v * sc for v in rect(boxes[i])] for i in ids], "target": 0, "ids": ids,
                        "turn_index": t["index"]})
            stats["used"] += 1
            # paired control: most recent earlier good screen of the same URL with all ids inside its viewport
            found = None
            for url, page, shot, cvw, cvh in reversed(t["hist"]):
                if url != t["url"] or shot == t["shot"] or not cvw:
                    continue
                if found is not None and shot == found["ctl_shot"]:
                    continue
                cb = load_boxes(demo, page)
                if not cb:
                    continue
                keep = [i for i in ids if i in cb and rect(cb[i])[0] >= 0 and rect(cb[i])[1] >= 0 and rect(cb[i])[2] <= cvw and rect(cb[i])[3] <= cvh]
                if t["tid"] not in keep or len(keep) < min_cands:
                    continue
                cimg = demo / "screenshots" / shot
                csc = Image.open(cimg).size[0] / cvw
                rec = {"screen_id": sid, "group": demo.name, "img": cimg, "boxes": [[v * csc for v in rect(cb[i])] for i in keep], "target": 0,
                       "keep": keep, "turn_index": t["index"], "ctl_shot": shot}
                if found is None:
                    found = rec
                    ctl.append(rec)
                    stats["with_control"] += 1
                    if not second_control:
                        break
                else:  # placebo control: the next earlier qualifying screen of the same URL
                    found["ctl2"] = rec
                    stats["with_control2"] = stats.get("with_control2", 0) + 1
                    break
    return act, ctl, stats


