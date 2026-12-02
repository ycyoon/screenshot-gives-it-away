"""See-Think-Act (STA) setting on OPeRA with action-time vs earlier screenshots (the registered plan): shared definitions.

Prompt, observation outline, answer format, answer parsing and scoring, image loading. Imported by scripts 96_sta_*.
Run all 96_sta_* scripts from the project root (data paths are relative to the working directory).
"""
import json
import re
from pathlib import Path

from PIL import Image

REL = Path(__file__).resolve().parents[1]
MODEL_ID, MODEL_REV = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
MAX_W = 1280
OBS_BUDGET = 8192          # tokens of the observation outline
TXT_CHARS = 50             # characters of own text per outline line
URL_CHARS = 150
N_HIST = 3
DATA = Path("data/interim/sta")
CLICK_TYPES = ["purchase", "search", "review", "filter", "quantity", "product_option", "cart_side_bar", "suggested_term",
               "nav_bar", "page_related", "cart_page_select", "product_link", "other"]

# STA App. A action space (rationale key removed: no rationales are trained or generated here).
INSTRUCTION = """You are simulating a real customer shopping on amazon.com. Given the customer's recent actions and the current web page, predict the customer's next action.

# Action Space
An action is represented in JSON format, and there are three primary types of actions:
## 1. `input`:
Click on an input field and type text into it.
{"type": "input", "text": "input_text"}
## 2. `click`:
Click on a button or clickable element identified by `name`.
It's further classified with `click_type` including:
- `purchase`: Click on any purchase intention related buttons, including add cart, buy now, subscibe, checkout, etc.
- `search`: Click on search buttons or search boxes
- `review`: Click on review-related elements
- `filter`: Click on filters
- `quantity`: Click on quantity-related elements (quantity increase/decrease, delete item)
- `product_option`: Click on product option selections
- `cart_side_bar`: Click on shopping cart sidebar elements
- `suggested_term`: Click on suggested search terms
- `nav_bar`: Click on navigation bar elements
- `page_related`: Click on pagination elements or carousel navigation buttons
- `cart_page_select`: Click on cart page selection elements (e.g. item checkbox)
- `product_link`: Click on product links or product images
- `other`: Other types of clicks not covered by the above categories
{"type": "click", "click_type": "click_type", "name": "element_name"}
## 3. `scroll`:
Scroll the page up or down for more products.
{"type": "scroll"}

The current page is given as an outline of its named elements. Each line is an element name followed by its text; an indented line starting with "." belongs to the element above it, and its full name is the parent's full name followed by that suffix (for example "nav_bar" then ".search_button" means "nav_bar.search_button"). Use the full element name in a click action."""

USER_TMPL = """{instruction}

# Recent actions (oldest first)
{history}

# Current page
Title: {title}
URL: {url}

# Page outline
{outline}

Answer with the next action as a single JSON object and nothing else."""


def action_json(u):
    """Answer / history string of a unit dict (keys type, click_type, name, input_text)."""
    if u["type"] == "click":
        return json.dumps({"type": "click", "click_type": u["click_type"], "name": u["name"]}, ensure_ascii=False)
    if u["type"] == "input":
        t = u.get("input_text")
        return json.dumps({"type": "input", "text": t if isinstance(t, str) else ""}, ensure_ascii=False)
    return json.dumps({"type": "scroll"})


def history_text(hist):
    if not hist:
        return "(none: this is the first action of the session)"
    return "\n".join(f"{i + 1}. {action_json(h)} on page \"{h['title']}\"" for i, h in enumerate(hist))


def user_text(unit):
    return USER_TMPL.format(instruction=INSTRUCTION, history=history_text(unit["history"]), title=unit["title"],
                            url=unit["url"][:URL_CHARS], outline=unit["outline"])


def messages(unit, img=None):
    content = ([{"type": "image", "image": img}] if img is not None else []) + [{"type": "text", "text": user_text(unit)}]
    return [{"role": "user", "content": content}]


def load_image(path):
    img = Image.open(path).convert("RGB")
    W, H = img.size
    if W > MAX_W:
        img = img.resize((MAX_W, round(H * MAX_W / W)), Image.BICUBIC)
    return img


# ---------------------------------------------------------------- observation outline (the registered plan)
def _own_text(el):
    parts = []

    def rec(e, top):
        if not top and isinstance(e.tag, str) and e.get("name"):
            if e.tail:
                parts.append(e.tail)
            return
        if isinstance(e.tag, str) and e.text:
            parts.append(e.text)
        for ch in e:
            rec(ch, False)
        if not top and e.tail:
            parts.append(e.tail)

    rec(el, True)
    return " ".join(" ".join(parts).split())


def outline_lines(html):
    """[(full_name, line)] for elements with a name attribute, document order, indented by named nesting."""
    from lxml import html as LH
    root = LH.fromstring(html)
    out = []

    def walk(e, parent, depth):
        for ch in e:
            if not isinstance(ch.tag, str):
                continue
            n = ch.get("name")
            if n:
                rel = n[len(parent):] if parent and n.startswith(parent + ".") else n
                txt = _own_text(ch)
                if ch.tag in ("input", "select", "textarea"):
                    v = ch.get("value") or ch.get("aria-label") or ch.get("title") or ""
                    txt = (txt + " " + v).strip()
                if len(txt) > TXT_CHARS:
                    txt = txt[:TXT_CHARS] + "…"
                out.append((n, " " * depth + f"{rel} {txt}".rstrip()))
                walk(ch, n, depth + 1)
            else:
                walk(ch, parent, depth)

    walk(root, "", 0)
    return out


def page_title(html):
    m = re.search(r"<title>(.*?)</title>", html or "", re.S)
    return " ".join(m.group(1).split()) if m else ""


# ---------------------------------------------------------------- parsing and scoring (the registered plan)
def parse_answer(txt):
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    return d if isinstance(d, dict) and "type" in d else None


def score(unit, pred):
    """dict(parsed, type_ok, exact, target_ok) for a unit and a parsed prediction (or None)."""
    if pred is None:
        return {"parsed": False, "type_ok": False, "exact": False, "target_ok": False if unit["type"] == "click" else None}
    ptype = str(pred.get("type", "")).strip()
    type_ok = ptype == unit["type"]
    if unit["type"] == "click":
        name_ok = type_ok and str(pred.get("name", "")).strip() == unit["name"].strip()
        ct_ok = type_ok and str(pred.get("click_type", "")).strip() == unit["click_type"].strip()
        return {"parsed": True, "type_ok": type_ok, "exact": bool(name_ok and ct_ok), "target_ok": bool(name_ok)}
    return {"parsed": True, "type_ok": type_ok, "exact": type_ok, "target_ok": None}


def load_units(split):
    return [json.loads(l) for l in open(DATA / f"units_{split}.jsonl")]
