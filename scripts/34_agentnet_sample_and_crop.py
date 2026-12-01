"""AgentNet cursor check: sample click steps, fetch only the needed frames, and cut the blinded 240x240 crops.

The frames of AgentNet (xlangai/AgentNet) are stored in split ZIP archives of several GB. Instead of downloading them,
this script reads the ZIP central directory and then each needed frame with HTTP range requests.

Steps (run from the repository root, in this order, for --os ubuntu and --os winmac):
  download  the trajectory files agentnet_ubuntu_5k.jsonl, agentnet_win_mac_18k.jsonl, meta_data_merged.jsonl
  index     central directory of the image archive -> data/raw/agentnet/{ubuntu,win_mac}_zip_index.json
  sample    single left-click steps (seed 20261108) -> data/raw/agentnet/sample_click_steps[_winmac].json
            Ubuntu: 60 random tasks with a click, up to 2 random click steps each (119 steps).
            Windows/macOS: random tasks, 1 random click step each, until 60 steps whose frames are in the archive.
  fetch     the action frame and the previous step's frame of every sampled step -> data/raw/agentnet/images[_winmac]/
  crops     240x240 crops centred on the click point (same coordinates in both frames; out-of-frame area grey),
            saved under random 8-hex-digit names with a hidden key file (_KEY_HIDDEN.json) that maps crops to frames,
            plus contact sheets of six crops (sheets/) in which the two crops of a step never share a sheet.
            -> data/interim/agentnet_crops/ (Ubuntu) and data/interim/agentnet_crops/winmac/
  unblind   join rater 1's blind labels (labels_blind.csv in the crop directory) with the key -> labels_unblinded.csv

Crop names were drawn at random for blinding. To recreate the released crops under the released names (so that
scripts/35_agentnet_cursor_rater.py and scripts/50_figures.py find them), `crops` reuses the crop_id of each
(step, action/control) pair from selections/agentnet_{ubuntu,winmac}_cursor_labels_rater1.csv when that file exists;
pass --fresh_ids to draw new random names instead. The sampled steps are also released as
selections/agentnet_{ubuntu,winmac}_steps.json; `sample` reproduces them exactly.
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import secrets
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "xlangai/AgentNet"
REVISION = "d76ee50a63fad81cfdbe576416757d7c2091ed50"  # dataset revision used in the paper (main as of November 2026)
RAW = Path("data/raw/agentnet")
CROPS = Path("data/interim/agentnet_crops")
SEL = Path("selections")
PART = 5368709120  # size of each .z01, .z02, ... part of the split archives (5 GiB)
SEED = 20261108
CLICK = re.compile(r"^pyautogui\.click\(x=([0-9.]+), y=([0-9.]+)\)$")
OS = {  # archive (last part), number of the last part, trajectory file, outputs
    "ubuntu": dict(zip="ubuntu_images/images.zip", last=13, traj="agentnet_ubuntu_5k.jsonl", index="ubuntu_zip_index.json",
                   steps="sample_click_steps.json", images="images", crops=CROPS, sheet_seed=SEED + 1,
                   released_steps="agentnet_ubuntu_steps.json", released_labels="agentnet_ubuntu_cursor_labels_rater1.csv"),
    "winmac": dict(zip="win_mac_images/images.zip", last=23, traj="agentnet_win_mac_18k.jsonl", index="win_mac_zip_index.json",
                   steps="sample_click_steps_winmac.json", images="images_winmac", crops=CROPS / "winmac", sheet_seed=SEED + 2,
                   released_steps="agentnet_winmac_steps.json", released_labels="agentnet_winmac_cursor_labels_rater1.csv"),
}


def http_range(path, a, b):
    import requests
    from huggingface_hub import hf_hub_url

    tok = os.environ.get("HF_TOKEN")
    headers = {"Range": f"bytes={a}-{b}", **({"Authorization": f"Bearer {tok}"} if tok else {})}
    r = requests.get(hf_hub_url(REPO, path, repo_type="dataset", revision=REVISION), headers=headers, timeout=120, allow_redirects=True)
    assert r.status_code == 206, (r.status_code, r.text[:200])
    return r.content


def part_name(cfg, disk):
    return cfg["zip"] if disk == cfg["last"] else cfg["zip"][:-4] + f".z{disk + 1:02d}"


def read_span(cfg, disk, off, n):
    """Read n bytes starting at offset off of part `disk`, continuing into the next parts if needed."""
    out = b""
    while n > 0:
        take = min(n, PART - off) if disk < cfg["last"] else n
        out += http_range(part_name(cfg, disk), off, off + take - 1)
        n -= take
        disk += 1
        off = 0
    return out


def cmd_download(cfg, args):
    from huggingface_hub import hf_hub_download

    for f in [cfg["traj"], "meta_data_merged.jsonl"]:
        hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=RAW)


def cmd_index(cfg, args):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    size = get_hf_file_metadata(hf_hub_url(REPO, cfg["zip"], repo_type="dataset", revision=REVISION)).size
    tail = http_range(cfg["zip"], size - 65536, size - 1)
    k = tail.rfind(b"PK\x06\x06")  # ZIP64 end of central directory record
    (_, _, _, _, disk, cddisk, nthis, ntot, cdsize, cdoff) = struct.unpack("<IQHHIIQQQQ", tail[k:k + 56])
    assert cddisk == cfg["last"], (cddisk, cfg["last"])
    cd = http_range(cfg["zip"], cdoff, cdoff + cdsize - 1)
    p, out = 0, {}
    while p < len(cd):
        (sig, vm, vn, fl, meth, t, d, crc, csz, usz, nl, el, cl, dsk, ia, ea, off) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        assert sig == 0x02014B50
        name = cd[p + 46:p + 46 + nl].decode("utf8", "replace")
        ex, q = cd[p + 46 + nl:p + 46 + nl + el], 0
        while q < len(ex):  # ZIP64 extra field
            hid, hl = struct.unpack("<HH", ex[q:q + 4])
            body, r = ex[q + 4:q + 4 + hl], 0
            if hid == 1:
                if usz == 0xFFFFFFFF:
                    usz = struct.unpack("<Q", body[r:r + 8])[0]
                    r += 8
                if csz == 0xFFFFFFFF:
                    csz = struct.unpack("<Q", body[r:r + 8])[0]
                    r += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", body[r:r + 8])[0]
                    r += 8
                if dsk == 0xFFFF:
                    dsk = struct.unpack("<I", body[r:r + 4])[0]
                    r += 4
            q += 4 + hl
        key = name if args.os == "ubuntu" else name.split("/")[-1]  # trajectory files refer to frames by these names
        out[key] = dict(disk=dsk, off=off, csz=csz, usz=usz, meth=meth)
        p += 46 + nl + el + cl
    json.dump(out, open(RAW / cfg["index"], "w"))
    print(len(out), "archive entries")


def click_tasks(path):
    for line in open(path):
        d = json.loads(line)
        traj = sorted(d["traj"], key=lambda s: s["index"])
        clicks = [(i, float(m.group(1)), float(m.group(2))) for i, s in enumerate(traj) for m in [CLICK.match(s["value"]["code"].strip())] if m]
        if clicks:
            yield d, traj, clicks


def cmd_sample(cfg, args):
    idx = json.load(open(RAW / cfg["index"]))
    rnd = random.Random(SEED)
    S = []
    if args.os == "ubuntu":
        tasks = list(click_tasks(RAW / cfg["traj"]))
        rnd.shuffle(tasks)
        for d, traj, clicks in tasks[:60]:
            for i, x, y in sorted(rnd.sample(clicks, min(2, len(clicks)))):
                s, prev = traj[i], (traj[i - 1] if i > 0 else None)
                S.append(dict(step_uid=f"{d['task_id']}#{s['index']}", task_id=d["task_id"], domain=d["domain"], instruction=d["instruction"],
                              index=s["index"], pos=i, x=x, y=y, image=s["image"], image_in_zip=s["image"] in idx,
                              prev_image=prev["image"] if prev else None, prev_code=prev["value"]["code"] if prev else None,
                              code=s["value"]["code"], action_desc=s["value"]["action"]))
    else:
        meta = {json.loads(l)["task_id"]: json.loads(l) for l in open(RAW / "meta_data_merged.jsonl")}
        tasks = list(click_tasks(RAW / cfg["traj"]))
        rnd.shuffle(tasks)
        for d, traj, clicks in tasks:
            if len(S) >= 60:
                break
            m = meta.get(d["task_id"], {})
            i, x, y = rnd.choice(clicks)
            s, prev = traj[i], (traj[i - 1] if i > 0 else None)
            if s["image"] not in idx or (prev and prev["image"] not in idx):
                continue
            S.append(dict(step_uid=f"{d['task_id']}#{s['index']}", task_id=d["task_id"], system=m.get("system"), apps=m.get("applications"),
                          websites=m.get("websites"), screen=(m.get("screen_width"), m.get("screen_height")), instruction=d["instruction"],
                          index=s["index"], pos=i, x=x, y=y, image=s["image"], prev_image=prev["image"] if prev else None,
                          code=s["value"]["code"], action_desc=s["value"]["action"]))
    json.dump(S, open(RAW / cfg["steps"], "w"), indent=1, ensure_ascii=False)
    print(len(S), "steps from", len({s["task_id"] for s in S}), "tasks;", sum(s["prev_image"] is not None for s in S), "with a previous-step frame")
    rel = SEL / cfg["released_steps"]
    if rel.exists():
        print("identical to", rel, ":", json.load(open(rel)) == json.loads(json.dumps(S)))


def cmd_fetch(cfg, args):
    idx = json.load(open(RAW / cfg["index"]))
    S = json.load(open(RAW / cfg["steps"]))
    need = sorted({s["image"] for s in S} | {s["prev_image"] for s in S if s["prev_image"]})
    od = RAW / cfg["images"]
    od.mkdir(parents=True, exist_ok=True)

    def get(n):
        p = od / n
        if p.exists():
            return 0
        e = idx[n]
        raw = read_span(cfg, e["disk"], e["off"], 30 + e["csz"] + 1024)  # local header + data (+ slack for name/extra)
        sig, _, _, _, _, _, _, _, _, nl, el = struct.unpack("<IHHHHHIIIHH", raw[:30])
        assert sig == 0x04034B50
        data = raw[30 + nl + el:30 + nl + el + e["csz"]]
        png = zlib.decompress(data, -15) if e["meth"] == 8 else data
        assert len(png) == e["usz"]
        p.write_bytes(png)
        return len(raw)

    with ThreadPoolExecutor(8) as ex:
        tot = sum(ex.map(get, need))
    print(len(need), "frames,", round(tot / 1e6, 1), "MB transferred")


def cmd_crops(cfg, args):
    from PIL import Image, ImageDraw

    S = json.load(open(RAW / cfg["steps"]))
    D = cfg["crops"]
    (D / "sheets").mkdir(parents=True, exist_ok=True)
    released = {}
    rel = SEL / cfg["released_labels"]
    if rel.exists() and not args.fresh_ids:
        released = {(r["step_uid"], r["kind"]): r["crop_id"] for r in csv.DictReader(open(rel))}
    H = 120

    def crop(im, X, Y):
        c = Image.new("RGB", (240, 240), (128, 128, 128))
        x0, y0, x1, y1 = max(0, X - H), max(0, Y - H), min(im.size[0], X + H), min(im.size[1], Y + H)
        c.paste(im.crop((x0, y0, x1, y1)), (x0 - (X - H), y0 - (Y - H)))
        return c

    key, items = {}, []
    for s in S:
        W, Hh = Image.open(RAW / cfg["images"] / s["image"]).size
        X, Y = round(s["x"] * W), round(s["y"] * Hh)
        for kind, img in [("action", s["image"]), ("control", s["prev_image"])]:
            if img is None:
                continue
            im = Image.open(RAW / cfg["images"] / img).convert("RGB")
            assert im.size == (W, Hh), (img, im.size, (W, Hh))
            cid = released.get((s["step_uid"], kind)) or secrets.token_hex(4)
            crop(im, X, Y).save(D / f"{cid}.png")
            key[cid] = dict(step_uid=s["step_uid"], kind=kind, image=img, X=X, Y=Y)
            items.append((cid, s["step_uid"]))
    rnd = random.Random(cfg["sheet_seed"])
    for _ in range(1000):  # sheets of six; the two crops of a step never on the same sheet
        rnd.shuffle(items)
        sheets = [items[i:i + 6] for i in range(0, len(items), 6)]
        if all(len({u for _, u in sh}) == len(sh) for sh in sheets):
            break
    order, SC, PAD, LAB = [], 2, 14, 22
    T = 240 * SC
    for k, sh in enumerate(sheets):
        canvas = Image.new("RGB", (3 * (T + 2 * PAD), 2 * (T + 2 * PAD + LAB)), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for j, (cid, _) in enumerate(sh):
            r, c = divmod(j, 3)
            ox, oy = c * (T + 2 * PAD) + PAD, r * (T + 2 * PAD + LAB) + LAB + PAD
            dr.text((ox, oy - LAB - 2 + PAD // 2), cid, fill=(0, 0, 0))
            canvas.paste(Image.open(D / f"{cid}.png").resize((T, T), Image.NEAREST), (ox, oy))
            cx, cy, rr = ox + T // 2, oy + T // 2, 25 * SC
            for d in (-rr, 0, rr):  # ticks outside the crop: centre (red) and 25 px radius (blue)
                col = (255, 0, 0) if d == 0 else (0, 0, 255)
                dr.line([(cx + d, oy - PAD), (cx + d, oy - (4 if d else 1))], fill=col, width=2)
                dr.line([(cx + d, oy + T + (4 if d else 1)), (cx + d, oy + T + PAD)], fill=col, width=2)
                dr.line([(ox - PAD, cy + d), (ox - (4 if d else 1), cy + d)], fill=col, width=2)
                dr.line([(ox + T + (4 if d else 1), cy + d), (ox + T + PAD, cy + d)], fill=col, width=2)
            order.append(cid)
        canvas.save(D / "sheets" / f"sheet_{k:02d}.png")
    json.dump(key, open(D / "_KEY_HIDDEN.json", "w"), indent=1)
    (D / "sheets" / "order.txt").write_text("\n".join(order))
    print(len(key), "crops,", len(sheets), "sheets", "(released crop names)" if released else "(new random names)")


def cmd_unblind(cfg, args):
    D = cfg["crops"]
    key = json.load(open(D / "_KEY_HIDDEN.json"))
    S = {s["step_uid"]: s for s in json.load(open(RAW / cfg["steps"]))}
    L = {r["crop_id"]: r for r in csv.DictReader(open(D / "labels_blind.csv"))}
    rows = []
    for cid, k in key.items():
        s, lab = S[k["step_uid"]], L[cid]
        extra = {"domain": s["domain"]} if args.os == "ubuntu" else {"system": s["system"], "apps": ";".join(s["apps"] or [])}
        rows.append(dict(crop_id=cid, step_uid=k["step_uid"], kind=k["kind"], **extra, cursor=lab["cursor_within25"],
                         hover=lab["hover_on_center_element"], note=lab["note"], action_desc=s["action_desc"]))
    rows.sort(key=lambda r: (r["step_uid"], r["kind"]))
    with open(D / "labels_unblinded.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["step_uid"]][r["kind"]] = r["cursor"]
    pairs = [v for v in by.values() if "control" in v]
    b = sum(v["action"] == "yes" and v["control"] != "yes" for v in pairs)
    c = sum(v["action"] != "yes" and v["control"] == "yes" for v in pairs)
    print(len(rows), "labelled crops;", len(pairs), "pairs; cursor only in action crop:", b, "only in control crop:", c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "index", "sample", "fetch", "crops", "unblind"])
    ap.add_argument("--os", required=True, choices=list(OS))
    ap.add_argument("--fresh_ids", action="store_true", help="crops: draw new random crop names instead of the released ones")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.step}"](OS[a.os], a)
