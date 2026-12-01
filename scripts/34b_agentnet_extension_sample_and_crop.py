"""AgentNet Windows/macOS extension sample (pre-registered 2026-12-01, the registered plan (paper, Section 5.8)).

Same frame access and crop rule as scripts/34_agentnet_sample_and_crop.py (HTTP range reads from the split ZIP archives,
240x240 crops centred on the click point, previous-step frame cut at the same coordinates, out-of-frame area grey),
with a stronger blinding layout for a rater who never sees the key:

  sample  seed 20261201; tasks of agentnet_win_mac_18k.jsonl whose metadata system is Windows or Darwin, excluding the
          60 tasks of selections/agentnet_winmac_steps.json. A step is eligible if its code is a single left click
          (`pyautogui.click(x=.., y=..)`, the regex of script 34), it is not the first step of the task (so a previous-step
          frame exists) and both frames are in the archive index. Tasks with an eligible step are shuffled; the first 200
          are taken, one eligible step drawn at random per task.  -> selections/agentnet_winmac_steps_ext.json
  fetch   action and previous-step frames -> data/raw/agentnet/images_winmac_ext/
  crops   data/interim/agentnet_crops_ext/blind/crops/<random 8 hex>.png  (written in random order)
          data/interim/agentnet_crops_ext/blind/sheets/sheet_XX.png        (six crops each, labelled 1..6; the two crops
                                                                             of a step never share a sheet)
          data/interim/agentnet_crops_ext/blind/sheet_index.csv            (sheet, position -> crop; no frame type)
          data/interim/agentnet_crops_ext/key_hidden/key.csv               (crop -> step_uid, kind, frame, X, Y)

Run from the repository root:  python scripts/34b_agentnet_extension_sample_and_crop.py {sample,fetch,crops} [--data DIR]
Rerunning `crops` draws new random crop names (secrets) and must not be done once rater 1 has started.
"""
import argparse
import csv
import importlib.util
import json
import random
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("s34", Path(__file__).with_name("34_agentnet_sample_and_crop.py"))
s34 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s34)

SEED = 20261201
N = 200
CFG = s34.OS["winmac"]
SEL = Path(__file__).resolve().parents[1] / "selections"
STEPS = SEL / "agentnet_winmac_steps_ext.json"
EXISTING = SEL / "agentnet_winmac_steps.json"
RAW = IMAGES = OUT = BLIND = KEY = None  # set from --data in __main__


def set_paths(data):
    global RAW, IMAGES, OUT, BLIND, KEY
    RAW = Path(data) / "raw/agentnet"
    IMAGES = RAW / "images_winmac_ext"
    OUT = Path(data) / "interim/agentnet_crops_ext"
    BLIND, KEY = OUT / "blind", OUT / "key_hidden"


def cmd_sample(args):
    idx = json.load(open(RAW / CFG["index"]))
    meta = {}
    for l in open(RAW / "meta_data_merged.jsonl"):
        m = json.loads(l)
        meta[m["task_id"]] = m
    old = {s["task_id"] for s in json.load(open(EXISTING))}
    tasks = []
    n_click = n_os = 0
    for d, traj, clicks in s34.click_tasks(RAW / CFG["traj"]):
        n_click += 1
        m = meta.get(d["task_id"], {})
        if m.get("system") not in ("Windows", "Darwin"):
            continue
        n_os += 1
        if d["task_id"] in old:
            continue
        ok = [(i, x, y) for i, x, y in clicks if i > 0 and traj[i]["image"] in idx and traj[i - 1]["image"] in idx]
        if ok:
            tasks.append((d, traj, ok, m))
    tasks.sort(key=lambda t: t[0]["task_id"])  # file order independent
    rnd = random.Random(SEED)
    rnd.shuffle(tasks)
    S = []
    for d, traj, ok, m in tasks[:N]:
        i, x, y = rnd.choice(ok)
        s, prev = traj[i], traj[i - 1]
        S.append(dict(step_uid=f"{d['task_id']}#{s['index']}", task_id=d["task_id"], system=m.get("system"), apps=m.get("applications"),
                      websites=m.get("websites"), screen=(m.get("screen_width"), m.get("screen_height")), instruction=d["instruction"],
                      index=s["index"], pos=i, x=x, y=y, image=s["image"], prev_image=prev["image"],
                      code=s["value"]["code"], action_desc=s["value"]["action"]))
    json.dump(S, open(STEPS, "w"), indent=1, ensure_ascii=False)
    print(f"{n_click} win/mac-file tasks with a click; {n_os} with system Windows/Darwin; {len(old)} excluded (existing sample); "
          f"{len(tasks)} eligible; {len(S)} sampled ({sum(s['system'] == 'Windows' for s in S)} Windows, {sum(s['system'] == 'Darwin' for s in S)} macOS)")


def cmd_fetch(args):
    import struct
    import zlib

    idx = json.load(open(RAW / CFG["index"]))
    S = json.load(open(STEPS))
    need = sorted({s["image"] for s in S} | {s["prev_image"] for s in S})
    IMAGES.mkdir(parents=True, exist_ok=True)

    def get(n):
        p = IMAGES / n
        if p.exists():
            return 0
        e = idx[n]
        raw = s34.read_span(CFG, e["disk"], e["off"], 30 + e["csz"] + 1024)
        sig, _, _, _, _, _, _, _, _, nl, el = struct.unpack("<IHHHHHIIIHH", raw[:30])
        assert sig == 0x04034B50
        data = raw[30 + nl + el:30 + nl + el + e["csz"]]
        png = zlib.decompress(data, -15) if e["meth"] == 8 else data
        assert len(png) == e["usz"]
        p.write_bytes(png)
        return len(raw)

    with ThreadPoolExecutor(8) as ex:
        tot = sum(ex.map(get, need))
    print(len(need), "frames needed;", sum((IMAGES / n).exists() for n in need), "present;", round(tot / 1e6, 1), "MB transferred")


def cmd_crops(args):
    from PIL import Image, ImageDraw

    S = json.load(open(STEPS))
    (BLIND / "crops").mkdir(parents=True, exist_ok=True)
    (BLIND / "sheets").mkdir(parents=True, exist_ok=True)
    KEY.mkdir(parents=True, exist_ok=True)
    assert not any((BLIND / "crops").iterdir()), "blind/crops is not empty; crops are made once"
    H = 120

    def crop(im, X, Y):  # identical to script 34
        c = Image.new("RGB", (240, 240), (128, 128, 128))
        x0, y0, x1, y1 = max(0, X - H), max(0, Y - H), min(im.size[0], X + H), min(im.size[1], Y + H)
        c.paste(im.crop((x0, y0, x1, y1)), (x0 - (X - H), y0 - (Y - H)))
        return c

    key, imgs, items, skipped = [], {}, [], []
    used = set()
    for s in S:
        W, Hh = Image.open(IMAGES / s["image"]).size
        X, Y = round(s["x"] * W), round(s["y"] * Hh)
        if Image.open(IMAGES / s["prev_image"]).size != (W, Hh):
            skipped.append(s["step_uid"])
            continue
        for kind, img in [("action", s["image"]), ("control", s["prev_image"])]:
            cid = secrets.token_hex(4)
            while cid in used:
                cid = secrets.token_hex(4)
            used.add(cid)
            imgs[cid] = crop(Image.open(IMAGES / img).convert("RGB"), X, Y)
            key.append(dict(crop=cid, step_uid=s["step_uid"], kind=kind, image=img, X=X, Y=Y))
            items.append((cid, s["step_uid"]))
    sysr = random.SystemRandom()
    for cid in sysr.sample(list(imgs), len(imgs)):  # write order carries no frame-type information
        imgs[cid].save(BLIND / "crops" / f"{cid}.png")
    rnd = random.Random(SEED + 2)
    for _ in range(10000):
        rnd.shuffle(items)
        sheets = [items[i:i + 6] for i in range(0, len(items), 6)]
        if all(len({u for _, u in sh}) == len(sh) for sh in sheets):
            break
    else:
        raise RuntimeError("no valid sheet assignment")
    SC, PAD, LAB = 2, 14, 22
    T = 240 * SC
    rows = []
    for k, sh in enumerate(sheets):
        canvas = Image.new("RGB", (3 * (T + 2 * PAD), 2 * (T + 2 * PAD + LAB)), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for j, (cid, _) in enumerate(sh):
            r, c = divmod(j, 3)
            ox, oy = c * (T + 2 * PAD) + PAD, r * (T + 2 * PAD + LAB) + LAB + PAD
            dr.text((ox, oy - LAB - 2 + PAD // 2), f"sheet {k:02d} / crop {j + 1}", fill=(0, 0, 0))
            canvas.paste(imgs[cid].resize((T, T), Image.NEAREST), (ox, oy))
            cx, cy, rr = ox + T // 2, oy + T // 2, 25 * SC
            for d in (-rr, 0, rr):  # ticks outside the crop: centre (red) and 25 px radius (blue), as in script 34
                col = (255, 0, 0) if d == 0 else (0, 0, 255)
                dr.line([(cx + d, oy - PAD), (cx + d, oy - (4 if d else 1))], fill=col, width=2)
                dr.line([(cx + d, oy + T + (4 if d else 1)), (cx + d, oy + T + PAD)], fill=col, width=2)
                dr.line([(ox - PAD, cy + d), (ox - (4 if d else 1), cy + d)], fill=col, width=2)
                dr.line([(ox + T + (4 if d else 1), cy + d), (ox + T + PAD, cy + d)], fill=col, width=2)
            rows.append(dict(sheet=f"{k:02d}", position=j + 1, crop=cid))
        canvas.save(BLIND / "sheets" / f"sheet_{k:02d}.png")
    with open(BLIND / "sheet_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sheet", "position", "crop"])
        w.writeheader()
        w.writerows(rows)
    key.sort(key=lambda r: r["crop"])
    with open(KEY / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(len(imgs), "crops,", len(sheets), "sheets;", len(skipped), "steps skipped (frame size mismatch)", skipped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "fetch", "crops"])
    ap.add_argument("--data", default="data", help="data directory (default: data/ under the working directory)")
    a = ap.parse_args()
    set_paths(a.data)
    globals()[f"cmd_{a.step}"](a)
