"""Paper figures (written to figures/): fig1 examples, fig2 audit design, fig3 paired differences.

Colors: reference categorical slots 1-2 (#2a78d6 blue, #eb6834 orange), validated with the dataviz palette validator
(light surface: CVD dE 24.7, normal-vision dE 33.6). Identity is also carried by marker shape and a legend.
Example crops: OPeRA (CC BY 4.0) and AgentNet (MIT); no WebLINX screenshots (CC BY-NC-SA 4.0).
Figure 1 needs data/processed/ (OPeRA pipeline) and the AgentNet crops (scripts/34_agentnet_sample_and_crop.py).
Figure 3 reads its values from results/ (leak_probe_*.json, e2_*_metrics.json, e1b_e2b_metrics.json and, for panel c,
the per-decision results vlm_per_sample_holdout_users[_prehover].csv) and writes them to results/fig3_values.json.
Usage: python scripts/50_figures.py [fig1] [fig2] [fig3]   (default: all three)
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

sys.path.insert(0, "src")
from sightrec.paths import RESULTS, ROOT  # noqa: E402

OUT = ROOT / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---------------- Figure 1: examples ----------------
def fig1():
    sid = "opera_47415578-0162-4c35-a1b2-dd4ac98e7f9e"

    def get(path):
        return next(json.loads(l) for l in open(path) if json.loads(l)["sample_id"] == sid)

    crops = []
    for path in ["data/processed/opera_choice_valid.jsonl", "data/processed/opera_choice_prehover_valid.jsonl"]:
        s = get(path)
        x0, y0, x1, y1 = next(c["title_box"] for c in s["screen"]["candidates"] if c["slug"] == s["observed_choice"])
        im = Image.open(s["screenshot_path"]).convert("RGB")
        crops.append(im.crop((int(x0 - 140), int(y0 - 110), int(x1 + 340), int(y1 + 150))))
    d = "data/interim/agentnet_crops/winmac/"
    # AgentNet crops are 240x240 around the click point; show the central 120x120 enlarged so the cursor is visible
    crops += [Image.open(d + f).convert("RGB").crop((60, 60, 180, 180)) for f in ["41a38791.png", "10c04f98.png"]]
    titles = ["(a) OPeRA, action-time screenshot", "(b) OPeRA, earlier screenshot (same decision)",
              "(c) AgentNet (Windows), selected action frame", "(d) AgentNet, previous step's frame"]
    notes = ["clicked title in hover colour", "same title, no hover", "cursor on target; hover fill", "no cursor at click point"]
    fig = plt.figure(figsize=(7.0, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0], hspace=0.35, wspace=0.08)
    pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for k, (im, t, n) in enumerate(zip(crops, titles, notes)):
        r, c = pos[k] if k < 2 else (k - 2, 1)
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(im)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(t, fontsize=7.5, loc="left", color=INK)
        ax.text(0.0, -0.06, n, transform=ax.transAxes, fontsize=7, color=INK2, va="top")
        if k >= 2:  # mark the click point (crop centre)
            h, w = im.size[1], im.size[0]
            ax.add_patch(plt.Circle((w / 2, h / 2), 25, fill=False, ec=ORANGE, lw=1.4, ls="--"))
    save(fig, "fig1_examples")


# ---------------- Figure 2: audit design ----------------
def fig2():
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.set_xlim(0, 140), ax.set_ylim(0, 54), ax.axis("off")

    def box(x, y, w, h, text, ec=INK2, bold=False, fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", ec=ec, fc="#f4f3ef", lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal",
                linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.9,
                                     shrinkA=0, shrinkB=0))

    box(1, 20, 22, 16, "Logged action\n(target +\ncandidates)", bold=True)
    box(30, 33, 28, 13, "Action-time\nscreenshot", ec=ORANGE)
    box(30, 10, 28, 13, "Earlier screenshot,\nsame page and\ncandidates", ec=BLUE)
    arrow(23, 31, 30, 39), arrow(23, 25, 30, 16)
    box(66, 18, 34, 30, "Probe each screen\n\n• appearance + ring\n• geometry (control)\n• cursor check\n  (blinded crops)")
    arrow(58, 39, 66, 39), arrow(58, 16, 66, 27)
    box(108, 31, 31, 17, "Leak =\nprobe(action-time)\n− probe(earlier)", bold=True)
    arrow(100, 39, 108, 39)
    box(66, 1, 34, 12, "Same model, same inputs,\nonly the screen differs")
    arrow(44, 10, 66, 7)
    ax.add_patch(FancyArrowPatch((58, 36), (66, 10), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.9,
                                 connectionstyle="arc3,rad=0", shrinkA=0, shrinkB=0))
    box(108, 1, 31, 14, "Inflation =\nscore(action-time)\n− score(earlier)", bold=True)
    arrow(100, 7, 108, 7)
    ax.text(104, 24, "cluster bootstrap 95% CI", fontsize=6.5, color=INK2, ha="left")
    save(fig, "fig2_audit")


# ---------------- Figure 3: paired differences ----------------
def fig3_values():
    """(label, estimate, lo, hi, sample) per panel; sample: "orig" (pre-registered/initial) or "rep" (replication)."""
    import pandas as pd

    from sightrec.task import user_bootstrap

    load = lambda f: json.load(open(RESULTS / f))
    op = load("leak_probe_opera.json")["paired_diff_clicktime_minus_prehover"]
    wl = {"orig": load("leak_probe_weblinx.json")["all_candidates"]["paired_diff_action_minus_control"],
          "rep": load("leak_probe_weblinx_ext.json")["all_candidates"]["paired_diff_action_minus_control"]}
    row = lambda lab, v, smp, k="d_MRR": (lab, v[k], v[k + "_CI95"][0], v[k + "_CI95"][1], smp)
    A = [row("OPeRA, appearance", op["appearance"], "orig"), row("OPeRA, geometry (control)", op["geometry"], "orig")]
    for fam, lab in [("appearance", "WebLINX, appearance"), ("app+ring", "WebLINX, appearance + ring"),
                     ("geometry", "WebLINX, geometry (control)")]:
        A += [row(lab, wl["orig"][fam], "orig"), row(lab, wl["rep"][fam], "rep")]
    B = [row(lab, load(f)["E2"], smp, "d") for lab, f, smp in [
        ("Qwen3-VL-8B", "e2_full_metrics.json", "orig"), ("Qwen3-VL-8B", "e2_ext_qwen3vl8b_metrics.json", "rep"),
        ("Qwen2.5-VL-7B", "e1b_e2b_metrics.json", "orig"), ("Qwen2.5-VL-7B", "e2_ext_qwen25vl7b_metrics.json", "rep")]]

    def gain(f, ids=None):  # Text + screenshot minus Text (B3_raw - B1), held-out users, cluster bootstrap over users
        d = pd.read_csv(RESULTS / f).pivot_table(index=["sample_id", "user_id"], columns="condition", values="rr").reset_index()
        d = d if ids is None else d[d.sample_id.isin(ids)]
        x = d[["user_id"]].assign(d=d.B3_raw - d.B1).reset_index(drop=True)
        return float(x.d.mean()), *user_bootstrap(x, ["d"])["d"]

    pre_ids = set(pd.read_csv(RESULTS / "vlm_per_sample_holdout_users_prehover.csv").sample_id)
    C = [("click-time screens", *gain("vlm_per_sample_holdout_users.csv", pre_ids), "orig"),
         ("pre-action screens", *gain("vlm_per_sample_holdout_users_prehover.csv"), "orig")]
    did = load("robustness_analyses.json")["opera_reversal_did"]["difference_in_differences"]
    C += [("difference (click-time minus pre-action)", did["mean"], *did["CI95"], "orig")]
    return A, B, C


def fig3():
    A, B, C = fig3_values()
    keys = ["label", "estimate", "ci_low", "ci_high", "sample"]
    json.dump({p: [dict(zip(keys, r)) for r in rows] for p, rows in zip("abc", [A, B, C])}, open(RESULTS / "fig3_values.json", "w"), indent=1)
    panels = [(A, "(a) Leak probe, ΔMRR (action-time − earlier screen)"),
              (B, "(b) WebLINX next-click accuracy, Δ (action-time − earlier)"),
              (C, "(c) OPeRA, held-out users: screenshot gain over text (ΔMRR) and its difference")]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.2), gridspec_kw={"height_ratios": [len(A), len(B) + 0.6, len(C) + 0.6]})
    style = {"orig": (BLUE, "o", "initial sample"), "rep": (ORANGE, "s", "held-out replication sample")}
    for ax, (rows, title) in zip(axes, panels):
        labels, y = [], []
        prev = None
        yy = 0
        for lab, est, lo, hi, smp in rows:
            if lab != prev:
                yy += 1
                labels.append((yy, lab))
            prev = lab
            off = -0.17 if smp == "orig" and any(r[0] == lab and r[4] == "rep" for r in rows) else (0.17 if smp == "rep" else 0)
            col, mk, _ = style[smp]
            ax.plot([lo, hi], [yy + off] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(est, yy + off, mk, color=col, ms=6, mec="#fcfcfb", mew=1.2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks([p for p, _ in labels]), ax.set_yticklabels([l for _, l in labels])
        ax.set_ylim(yy + 0.7, 0.3)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=6, label=l) for c, m, l in style.values()]
    axes[0].legend(handles=handles, loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig3_paired_differences")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig1", "fig2", "fig3"]:
        globals()[name]()
    print("done")
