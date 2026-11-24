"""Paper figures (paper/figures/): fig1 examples, fig2 audit design, fig3 paired differences.

Colors: reference categorical slots 1-2 (#2a78d6 blue, #eb6834 orange), validated with the dataviz palette validator
(light surface: CVD dE 24.7, normal-vision dE 33.6). Identity is also carried by marker shape and a legend.
Example crops: OPeRA (CC BY 4.0) and AgentNet (MIT); no WebLINX screenshots (CC BY-NC-SA, see VERIFY_NOTES 2d).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

sys.path.insert(0, "src")

OUT = "paper/figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})


def save(fig, name):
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
    crops += [Image.open(d + "41a38791.png").convert("RGB"), Image.open(d + "10c04f98.png").convert("RGB")]
    titles = ["(a) OPeRA, click-time screenshot", "(b) OPeRA, earlier screenshot (same decision)",
              "(c) AgentNet (Windows), selected action frame", "(d) AgentNet, previous step's frame"]
    notes = ["clicked title in hover colour", "same title, no hover", "cursor on target; hover fill", "no cursor at click point"]
    fig = plt.figure(figsize=(7.0, 3.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1.0], hspace=0.35, wspace=0.08)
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
            ax.add_patch(plt.Circle((w / 2, h / 2), 26, fill=False, ec=ORANGE, lw=1.2, ls="--"))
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
def fig3():
    # (label, estimate, lo, hi, sample) ; sample: "orig" (pre-registered/initial) or "rep" (independent replication)
    A = [("OPeRA, appearance", 0.264, 0.181, 0.331, "orig"),
         ("WebLINX, appearance", 0.027, 0.009, 0.045, "orig"), ("WebLINX, appearance", 0.011, -0.003, 0.025, "rep"),
         ("WebLINX, appearance + ring", 0.038, 0.015, 0.063, "orig"), ("WebLINX, appearance + ring", 0.021, 0.008, 0.035, "rep"),
         ("OPeRA, geometry (control)", 0.039, -0.016, 0.088, "orig"),
         ("WebLINX, geometry (control)", -0.003, -0.011, 0.003, "orig"), ("WebLINX, geometry (control)", -0.001, -0.003, 0.002, "rep")]
    B = [("Qwen3-VL-8B", 0.076, 0.037, 0.118, "orig"), ("Qwen3-VL-8B", 0.095, 0.077, 0.113, "rep"),
         ("Qwen2.5-VL-7B", 0.058, 0.026, 0.092, "orig"), ("Qwen2.5-VL-7B", 0.057, 0.041, 0.074, "rep")]
    C = [("click-time screens", 0.114, 0.036, 0.185, "orig"), ("pre-action screens", 0.005, -0.065, 0.064, "orig")]
    panels = [(A, "(a) Leak probe, ΔMRR (action-time − earlier screen)"),
              (B, "(b) WebLINX next-click accuracy, Δ (action-time − earlier)"),
              (C, "(c) OPeRA: screenshot gain over text (ΔMRR), held-out")]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.2), gridspec_kw={"height_ratios": [len(A), len(B) + 0.6, len(C) + 0.6]})
    style = {"orig": (BLUE, "o", "initial / pre-registered sample"), "rep": (ORANGE, "s", "independent replication sample")}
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
    fig1(), fig2(), fig3()
    print("done")
