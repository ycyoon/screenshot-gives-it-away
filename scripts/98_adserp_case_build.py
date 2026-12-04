"""AdSERP case study (registered plan), step 1: build the per-trial model inputs (no model is run here).

For every eligible pair of the AdSERP audit (data/processed/adserp/frames_status.jsonl, status ok; records/<trial>.json):
  * result units parsed from the SERP HTML (data/raw/adserp/serps/<trial>.html):
      organic  = a[h3] inside #rso                      (rank = order among organic units in the DOM)
      text_ad  = a containing div[role=heading] inside #tads / #tadsb  (rank = order among text ads)
      shopping = a.pla-unit-title-link                  (rank = order among shopping units)
    with title, displayed URL (cite / "Ad · url" / seller), and a description (rest of the unit's text, 300 chars).
  * the target unit = the unit containing the logged mousedown element (xpath).
  * candidates = units whose title matches (normalised text) a link-blue OCR candidate block of the audit that is visible on
    the earlier (control) frame; anchor = top-left of the topmost matching block on that frame.
  * images: earlier frame (raw), action frame (raw), clean screenshot crop at the earlier frame's scroll offset, and for
    maskable trials the overlay-masked earlier and action frames (overlay pixels painted white, audit mask).
  * OCR text of the earlier viewport: the clean screenshot's OCR lines inside the earlier frame's visible region, reading order.
Output: data/processed/adserp/case/items.jsonl (+ images in case/imgs/), and a funnel in case/build_status.json.
Run (from release/): PYTHONPATH=src python scripts/98_adserp_case_build.py [--procs 16] [--trials a,b] [--dev]
"""
import argparse
import importlib.util
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from lxml import html as LH
from PIL import Image

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("adserp_common", HERE / "95_adserp_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

SERPS = C.ADS / "serps"
META = C.ADS / "trial-metadata" / "trial-metadata"
OUT = C.PROC / "case"
LETTERS = [chr(c) for c in range(65, 91)]
MATCH_THR = 0.8
DESC_CHARS = 300
OCR_CHARS = 4000


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").lower()
    s = s.replace("...", " ").replace("…", " ")
    return re.sub(r"[^0-9a-z]", "", s)


def clean_ws(s):
    return re.sub(r"\s+", " ", (s or "").replace("\xa0", " ")).strip()


SKIP_TAGS = {"script", "style", "noscript"}


def txt(el):
    """Visible-ish text of an element: text nodes outside script/style, joined with spaces (no run-together words)."""
    out = []

    def rec(e):
        if not isinstance(e.tag, str) or e.tag in SKIP_TAGS:
            return
        if e.text:
            out.append(e.text)
        for ch in e:
            rec(ch)
            if ch.tail:
                out.append(ch.tail)
    rec(el)
    return clean_ws(" ".join(out))


def unit_root(a, stop_ids):
    """Highest ancestor of the link that contains no other title link of the same kind (stops below #rso/#tads...)."""
    e = a
    while True:
        p = e.getparent()
        if p is None or p.get("id") in stop_ids or p.tag in ("body", "html"):
            return e
        n = len(p.xpath(".//a[.//h3] | .//a[.//div[@role='heading']] | .//a[contains(@class,'pla-unit-title-link')]"))
        if n > 1:
            return e
        e = p


def parse_units(trial):
    doc = LH.parse(str(SERPS / f"{trial}.html")).getroot()
    units = []
    k_org = k_ad = k_sh = 0
    seen = set()
    for a in doc.xpath("//a"):
        cls = a.get("class") or ""
        kind = None
        if "pla-unit-title-link" in cls:
            kind = "shopping"
        elif a.xpath(".//h3") and a.xpath("ancestor::*[@id='rso']"):
            kind = "organic"
        elif a.xpath(".//div[@role='heading']") and a.xpath("ancestor::*[@id='tads' or @id='tadsb']"):
            kind = "text_ad"
        if kind is None or id(a) in seen:
            continue
        seen.add(id(a))
        if kind == "organic":
            title = txt(a.xpath(".//h3")[0])
            root = unit_root(a, {"rso"})
            cites = [txt(c) for c in root.xpath(".//cite")]
            durl = cites[0] if cites else ""
            k_org += 1
            rank = k_org
            desc = txt(root).replace(title, " ", 1)
            for c in cites:
                desc = desc.replace(c, " ")
            desc = desc.replace("Translate this page", " ")
        elif kind == "text_ad":
            title = txt(a.xpath(".//div[@role='heading']")[0])
            root = unit_root(a, {"tads", "tadsb"})
            full = txt(root)
            m = re.search(r"Ad\s*·\s*(https?://\S+?)(?=Ad\s*·|\s|$)", full)
            durl = m.group(1) if m else ""
            k_ad += 1
            rank = k_ad
            desc = re.sub(r"(Sponsored|Ad)\s*·\s*https?://\S+?(?=Ad\s*·|\s|$)", " ", full.replace(title, " ", 1))
        else:
            title = txt(a)
            root = a.xpath("ancestor::div[contains(concat(' ', normalize-space(@class), ' '), ' pla-unit ')]")
            root = root[-1] if root else a
            durl = ""
            k_sh += 1
            rank = k_sh
            full = txt(root)
            i0 = full.find(title)
            rest = full[i0 + len(title):] if i0 >= 0 else full
            i1 = rest.find(title[:20]) if title else -1  # the card repeats its content in a hidden pop-up
            desc = rest[:i1] if i1 > 0 else rest
        if not title:
            continue
        desc = clean_ws(desc)
        units.append({"kind": kind, "rank": rank, "title": title, "displayed_url": durl, "description": desc[:DESC_CHARS],
                      "_root": root, "_a": a})
    return doc, units


def target_unit(doc, units, xpath):
    try:
        el = doc.xpath(xpath)
    except Exception:  # noqa: BLE001
        return None
    if not el:
        return None
    el = el[0]
    anc = set(el.iterancestors()) | {el}
    for i, u in enumerate(units):
        if u["_a"] in anc or el in set(u["_a"].iter()):
            return i
    for i, u in enumerate(units):  # click inside the unit but outside its title link
        if u["_root"] in anc:
            return i
    return None


def match_score(ocr_text, title):
    a, b = norm(ocr_text), norm(title)
    if len(a) < 4 or not b:
        return 0.0
    if b.startswith(a) and len(a) >= min(12, len(b)):  # displayed titles are often truncated at the end ("...")
        return 1.0
    return SequenceMatcher(None, a, b[: len(a) + 5]).ratio()


def query_of(trial):
    x = (META / f"{trial}.xml").read_text(errors="ignore")
    m = re.search(r"<task>[^|<]*\|\s*([^<]+)</task>", x)
    slug = m.group(1).strip() if m else ""
    return slug.replace("-", " ").strip()


def ocr_viewport_text(lines, dy):
    vis = []
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        fy0, fy1 = y0 - dy, y1 - dy
        if fy0 >= 0 and fy1 <= C.VIS_Y1 and x1 <= C.VIS_X1:
            vis.append((x0, fy0, l["text"]))
    vis.sort(key=lambda t: (round(t[1] / (0.02 * C.FRAME_H)), t[0]))
    return "\n".join(t[2] for t in vis)[:OCR_CHARS]


def process(trial):
    st = {"trial": trial}
    try:
        rec = json.loads((C.PROC / "records" / f"{trial}.json").read_text())
        doc, units = parse_units(trial)
        st["n_units_page"] = len(units)
        tu = target_unit(doc, units, rec["xpath"])
        if tu is None:
            st["status"] = "target_not_a_result_unit"
            return st
        st["target_kind"] = units[tu]["kind"]
        # map visible OCR candidate blocks (earlier frame) to units
        vis_blocks = [(k, b["box"]) for k, b in enumerate(rec["boxes"]["ctl"]) if b["visible"]]
        # one-to-one greedy assignment: blocks in reading order of the earlier frame; each block takes the unused unit
        # with the highest score (>= MATCH_THR), ties to the earlier unit in DOM order (truncated shopping titles repeat)
        anchor = {}
        blk_unit = {}
        vis_blocks.sort(key=lambda kb: (round(kb[1][1] / (0.08 * C.FRAME_H)), kb[1][0]))
        for k, box in vis_blocks:
            txt = rec["cands"][k]["text"]
            sc = [(-1.0 if i in anchor else match_score(txt, u["title"])) for i, u in enumerate(units)]
            if not sc:
                continue
            i = int(np.argmax(sc))
            if sc[i] < MATCH_THR:
                continue
            anchor[i] = box
            blk_unit[k] = i
        # the audit's target block must be the target unit's title
        tb = rec["target"]
        tsc = match_score(rec["cands"][tb]["text"], units[tu]["title"])
        st["target_block_match"] = tsc
        if tsc < MATCH_THR:
            st["status"] = "target_block_not_target_title"
            return st
        if blk_unit.get(tb) != tu:
            st["status"] = "target_block_not_assigned_to_target_unit"
            return st
        if tu not in anchor:
            st["status"] = "target_unit_not_matched_on_earlier_frame"
            return st
        # reading order on the earlier frame (row bands of 0.08 x frame height, then x), as OPeRA
        order = sorted(anchor, key=lambda i: (round(anchor[i][1] / (0.08 * C.FRAME_H)), anchor[i][0]))
        st["n_cands_full"] = len(order)
        order = order[: len(LETTERS)]
        if tu not in order:
            st["status"] = "target_beyond_26"
            return st
        if len(order) < 2:
            st["status"] = "fewer_than_2_candidates"
            return st
        cands = []
        for li, i in enumerate(order):
            u = units[i]
            x0, y0 = anchor[i][0], anchor[i][1]
            cands.append({"letter": LETTERS[li], "unit": i, "kind": u["kind"], "rank": u["rank"], "title": u["title"],
                          "displayed_url": u["displayed_url"], "description": u["description"],
                          "anchor": [round(x0 / C.FRAME_W, 3), round(y0 / C.FRAME_H, 3)]})
        target_letter = LETTERS[order.index(tu)]
        # images
        idir = OUT / "imgs"
        idir.mkdir(parents=True, exist_ok=True)
        fdir = C.PROC / "frames"
        imgs = {"ctl_raw": str(fdir / f"{trial}_ctl.png"), "act_raw": str(fdir / f"{trial}_act.png")}
        shot = np.asarray(Image.open(C.PROC / "screenshots" / f"{trial}.png").convert("RGB"))
        p = idir / f"{trial}_ctl_clean.png"
        if not p.exists():
            Image.fromarray(C.shot_crop(shot, int(rec["dy"]["ctl"]))).save(p)
        imgs["ctl_clean"] = str(p)
        if rec["maskable"]:
            col = rec["overlay_colour"]
            for tag in ("ctl", "act"):
                p = idir / f"{trial}_{tag}_masked.png"
                if not p.exists():
                    img = np.asarray(Image.open(fdir / f"{trial}_{tag}.png").convert("RGB"))
                    m = C.overlay_full(C.overlay_raw(img, col))
                    Image.fromarray(C.mask_overlay(img, m)).save(p)
                imgs[f"{tag}_masked"] = str(p)
        lines = json.loads((C.PROC / "ocr" / f"{trial}.json").read_text())["lines"]
        item = {"trial": trial, "participant": rec["participant"], "query": query_of(trial), "maskable": rec["maskable"],
                "gap_s": rec["gap_s"], "cands": cands, "target": target_letter, "target_kind": units[tu]["kind"],
                "n_units_page": len(units), "images": imgs, "ocr_text": ocr_viewport_text(lines, int(rec["dy"]["ctl"]))}
        st["status"] = "ok"
        st["n_cands"] = len(cands)
        st["item"] = item
        return st
    except Exception as e:  # noqa: BLE001
        import traceback
        st["status"] = "error"
        st["error"] = repr(e) + traceback.format_exc()[-300:]
        return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--trials", default="")
    ap.add_argument("--dev", action="store_true", help="development trials of the audit (records that exist for them)")
    ap.add_argument("--out", default="items.jsonl")
    a = ap.parse_args()
    if a.trials:
        trials = a.trials.split(",")
    else:
        fn = "frames_status_dev.jsonl" if a.dev else "frames_status.jsonl"
        trials = sorted(json.loads(l)["trial"] for l in open(C.PROC / fn) if json.loads(l)["status"] == "ok")
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as p:
        res = p.map(process, trials, chunksize=4)
    items = [r.pop("item") for r in res if r["status"] == "ok"]
    with open(OUT / a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    funnel = Counter(r["status"] for r in res)
    summ = {"n_pairs_in": len(trials), "funnel": dict(funnel), "n_items": len(items),
            "n_participants": len({i["participant"] for i in items}),
            "n_maskable_items": sum(i["maskable"] for i in items),
            "cands_per_item": {"mean": float(np.mean([len(i["cands"]) for i in items])) if items else None,
                               "median": float(np.median([len(i["cands"]) for i in items])) if items else None,
                               "min": min((len(i["cands"]) for i in items), default=None),
                               "max": max((len(i["cands"]) for i in items), default=None)},
            "target_kind": dict(Counter(i["target_kind"] for i in items)),
            "per_trial": res}
    (OUT / a.out.replace(".jsonl", "_status.json")).write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_trial"}, indent=1))
