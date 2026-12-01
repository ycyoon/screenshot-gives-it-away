"""Shared task construction (visible candidate set, text rendering) and evaluation metrics.
"""
import numpy as np

LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

SURVEY_KEYS = [
    ("Demographic Information", ["Gender", "Age", "Employment status", "Yearly household income or stipend"]),
    ("Shopping Preference", ["Online shopping frequency", "Monthly online shopping spend $", "Amazon Prime membership"]),
]


def visible_candidates(sample):
    """Visible candidates in screen reading order (row bands, then x). Order uses OCR boxes only."""
    by_slug = {c["slug"]: c for c in sample["candidate_items"]}
    vis = [f for f in sample["screen"]["candidates"] if f["visible"]]
    w, h = sample["screen"]["image_size"]
    vis.sort(key=lambda f: (round(f["title_box"][1] / (0.08 * h)), f["title_box"][0]))
    out = []
    for i, f in enumerate(vis[: len(LETTERS)]):
        c = dict(by_slug[f["slug"]])
        x0, y0, x1, y1 = f["title_box"]
        c.update(
            letter=LETTERS[i],
            screen_order=i,
            box_norm=[round(x0 / w, 3), round(y0 / h, 3), round(x1 / w, 3), round(y1 / h, 3)],
            hover_frac=f["hover_frac"],
        )
        out.append(c)
    return out


def uniform_regions(sample, max_frac_h=0.15):
    """Same-size regions anchored at each visible title's top-left corner.

    Width/height = the largest visible title box on this screen (height capped), so every
    candidate gets an identical region regardless of hover-dependent OCR box extent.
    """
    w, h = sample["screen"]["image_size"]
    vis = [f for f in sample["screen"]["candidates"] if f["visible"]]
    bw = max(f["title_box"][2] - f["title_box"][0] for f in vis)
    bh = min(max(f["title_box"][3] - f["title_box"][1] for f in vis), max_frac_h * h)
    return {f["slug"]: [f["title_box"][0], f["title_box"][1], min(w, f["title_box"][0] + bw), min(h, f["title_box"][1] + bh)] for f in vis}


def persona_text(sample):
    sv = (sample.get("user_context_available_before_decision") or {}).get("survey")
    if not sv:
        return "No survey available."
    lines = []
    for sec, keys in SURVEY_KEYS:
        d = sv.get(sec, {})
        lines += [f"{k}: {d[k]}" for k in keys if d.get(k)]
    stm = sv.get("Shopping Preference", {}).get("To what extent do you agree with the following statements", {})
    lines += [f'"{k}" -> {v}' for k, v in stm.items() if v]
    desc = sv.get("Self Description", {}).get("Two sentence description")
    if desc:
        lines.append(f"Self description: {desc.strip()[:300]}")
    return "\n".join(lines)


def history_text(sample, max_in=12, max_prior=12):
    h = sample["history_before_decision"]
    fmt = lambda e: f"- [{e['type']}] {e['text']}"
    parts = ["Earlier in this session:"] + ([fmt(e) for e in h["in_session"][-max_in:]] or ["- (none)"])
    parts += ["Previous sessions (most recent last):"] + ([fmt(e) for e in h["prior_sessions"][-max_prior:]] or ["- (none)"])
    if h.get("cart_items_on_page"):
        parts += ["Items currently in cart:"] + [f"- {t}" for t in h["cart_items_on_page"][:5]]
    return "\n".join(parts)


def candidate_text(c, with_layout=True):
    s = f"[{c['letter']}] {c['title']}"
    attrs = []
    if c.get("price"):
        attrs.append(f"price {c['price']}")
    if c.get("rating") is not None:
        attrs.append(f"rating {c['rating']}/5")
    if c.get("rating_count") is not None:
        attrs.append(f"{int(c['rating_count'])} ratings")
    if c.get("delivery"):
        attrs.append(f"delivery: {c['delivery'][:80]}")
    if c.get("sponsored_link"):
        attrs.append("sponsored")
    if with_layout:
        # Only the title anchor (top-left) is used: OCR box extent depends on hover state (leak).
        x0, y0 = c["box_norm"][0], c["box_norm"][1]
        attrs.append(f"title starts at x={x0:.2f}, y={y0:.2f} of screen; result #{c['dom_rank'] + 1} on page")
    return s + " | " + "; ".join(attrs)


# ---------------- metrics ----------------

def sample_metrics(scores, target_idx, ks=(1, 5)):
    """Expected RR and Hit@k under uniformly random tie-breaking among tied scores."""
    scores = np.asarray(scores, dtype=float)
    t = scores[target_idx]
    higher = int((scores > t).sum())
    ties = int((scores == t).sum())  # includes target
    positions = higher + 1 + np.arange(ties)
    out = {"rr": float(np.mean(1.0 / positions)), "rank_exp": float(positions.mean())}
    for k in ks:
        out[f"hit{k}"] = float(np.mean(positions <= k))
    return out


def summarize(per, prefix, n_cands):
    return {
        "n": int(len(per)),
        "MRR": float(per[f"{prefix}rr"].mean()),
        "Hit@1": float(per[f"{prefix}hit1"].mean()),
        "Hit@5": float(per[f"{prefix}hit5"].mean()),
        "random_MRR": float(np.mean([np.mean(1.0 / np.arange(1, n + 1)) for n in n_cands])),
        "random_Hit@1": float(np.mean([1.0 / n for n in n_cands])),
    }


def user_bootstrap(df, value_cols, n_boot=2000, seed=0, level=0.95):
    """Cluster bootstrap over users: percentile interval (default 95%) of the mean, n_boot replicates.

    df has columns user_id and per-sample metric columns. Resamples users with replacement and recomputes the mean
    over all samples of the drawn users (each user weighted by its number of samples)."""
    rng = np.random.default_rng(seed)
    users = df.user_id.unique()
    groups = {u: df[df.user_id == u][value_cols].to_numpy() for u in users}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(users, size=len(users), replace=True)
        arr = np.concatenate([groups[u] for u in pick])
        stats.append(arr.mean(0))
    stats = np.array(stats)
    lo, hi = (2.5, 97.5) if level == 0.95 else (50 * (1 - level), 100 - 50 * (1 - level))
    return {c: (float(np.percentile(stats[:, i], lo)), float(np.percentile(stats[:, i], hi))) for i, c in enumerate(value_cols)}


def tokenize(text):
    import re

    return re.findall(r"[a-z0-9]+", (text or "").lower())
