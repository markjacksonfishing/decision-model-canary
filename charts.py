#!/usr/bin/env python3
"""Draws the figures in figures/ from summary.json (run compare.py first). Needs matplotlib."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(HERE, "summary.json")))
MODELS = ["gpt-6-luna", "jev-1.14.0", "clef", "clef-flash"]
VENDOR = {"gpt-6-luna": "OpenAI", "jev-1.14.0": "TypeSafe", "clef": "Cloudflare", "clef-flash": "Cloudflare"}
FORMS = [("predicate", "Yes/no question", "#257de0"),
         ("four_way", "Four-way choice", "#f47230"),
         ("two_way", "Two-way choice", "#00b894")]
TEXT, TEXT2, GRID, FILL = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "savefig.facecolor": "white"})
N = S["common_bags"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


def bars():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.18)
    w, gap = 0.24, 0.02
    for k, (key, label, col) in enumerate(FORMS):
        for j, m in enumerate(MODELS):
            v = S["models"][m][key]["wrong_pct"]
            x = j + (k - 1) * (w + gap)
            ax.bar(x, v, w, color=col, label=label if j == 0 else None, zorder=3)
            ax.text(x, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color=TEXT)
    g = S["constant_25pct_guess"]["wrong_pct"]
    ax.axhline(g, color=TEXT2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{m}\n{VENDOR[m]}" for m in MODELS], fontsize=11, color=TEXT)
    ax.set_ylabel("Wrong decisions (%)", fontsize=10.5)
    ax.set_ylim(0, 25)
    ax.set_xlim(-0.5, 3.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    fig.text(0.08, 0.94, "The question form you can trust depends on the model", fontsize=16, fontweight="bold")
    fig.text(0.08, 0.885, f"Share of wrong threshold decisions on {N} bags with exactly known probabilities. Lower is better.",
             fontsize=10.5, color=TEXT2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=3, frameon=False, fontsize=10.5,
              handlelength=1.1, columnspacing=1.6)
    fig.text(0.08, 0.012, f"Dashed line: always answering 25% ({g:.1f}%). One run, Dec 9, 2026.\nA decision is wrong when the answer and the true "
             "probability fall on opposite sides of a threshold.", fontsize=8.5, color=TEXT2)
    save(fig, "bag_wrong_decisions.png")


def diagram():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    ax.text(4, 51.5, "The canary test: is the whole input read?", fontsize=16, fontweight="bold")
    ax.text(4, 47.6, "One known sentence hidden in filler text. Ask a yes/no question about it. Move it and repeat.",
            fontsize=10.5, color=TEXT2)
    x0, x1, wall = 22, 76, 40
    rows = [("Fact at start", 0.0, "yes", "yes"), ("Fact in the middle", 0.5, "yes", "no"),
            ("Fact at end", 1.0, "yes", "no"), ("No fact (control)", None, "no", "no")]
    ax.text(x1 + 2.5, 43.2, "Whole input\nread", fontsize=9.5, color=TEXT2, va="center", ha="left")
    ax.text(x1 + 13.5, 43.2, "Silently\ntruncated", fontsize=9.5, color=TEXT2, va="center", ha="left")
    for i, (label, depth, full, cut) in enumerate(rows):
        y = 35 - i * 7.6
        ax.text(x0 - 1.5, y + 2, label, ha="right", va="center", fontsize=11)
        ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 4, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=FILL, ec="none"))
        if depth is not None:
            cx = x0 + 0.6 + depth * (x1 - x0 - 4.2)
            ax.add_patch(FancyBboxPatch((cx, y), 3, 4, boxstyle="round,pad=0,rounding_size=0.8",
                                        fc="#257de0", ec="none"))
        ax.text(x1 + 2.5, y + 2, full, fontsize=11, va="center", fontweight="bold")
        ax.text(x1 + 13.5, y + 2, cut, fontsize=11, va="center", fontweight="bold")
    ytop, ybot = 40.2, 35 - 3 * 7.6 - 1.2
    ax.plot([wall, wall], [ybot, ytop], color=TEXT2, lw=1.2, ls=(0, (4, 3)))
    ax.add_patch(Rectangle((wall, ybot), x1 - wall, ytop - ybot, fc="white", ec="none", alpha=0.55, zorder=5))
    ax.text(wall + 0.8, ybot - 0.4, "where a hidden cut would fall: everything to the right is never seen",
            fontsize=9, color=TEXT2, va="top")
    ax.add_patch(FancyBboxPatch((x0, 5.2), 3, 2.2, boxstyle="round,pad=0,rounding_size=0.5", fc="#257de0", ec="none"))
    ax.text(x0 + 4.2, 6.3, "the known sentence", fontsize=9.5, color=TEXT2, va="center")
    ax.add_patch(FancyBboxPatch((x0 + 22, 5.2), 3, 2.2, boxstyle="round,pad=0,rounding_size=0.5", fc=FILL, ec="none"))
    ax.text(x0 + 26.2, 6.3, "filler text, 900 to 917,000 tokens", fontsize=9.5, color=TEXT2, va="center")
    ax.text(4, 1.6, "Found at the start but missed at the end means the input was cut, not that the model reads long text badly.",
            fontsize=9.5, color=TEXT)
    save(fig, "canary_method.png")


def table(name, title, subtitle, header, rows, widths, note=None):
    h = 1.55 + 0.52 * (len(rows) + 1) + (0.45 if note else 0)
    fig, ax = plt.subplots(figsize=(10, h))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100); ax.set_ylim(0, h); ax.axis("off")
    ax.text(3, h - 0.5, title, fontsize=15, fontweight="bold", va="center")
    ax.text(3, h - 0.98, subtitle, fontsize=10, color=TEXT2, va="center")
    xs, x = [], 3
    for w in widths:
        xs.append(x); x += w
    y = h - 1.62
    for j, c in enumerate(header):
        ax.text(xs[j] if j == 0 else xs[j] + widths[j] - 2, y, c, fontsize=9.5, color=TEXT2, va="center",
                ha="left" if j == 0 else "right", fontweight="bold", linespacing=1.15)
    ax.plot([3, 97], [y - 0.33, y - 0.33], color="#bdbdbd", lw=1)
    for i, r in enumerate(rows):
        yy = y - 0.52 * (i + 1) - 0.08
        for j, c in enumerate(r):
            ax.text(xs[j] if j == 0 else xs[j] + widths[j] - 2, yy, c, fontsize=10.5, va="center",
                    ha="left" if j == 0 else "right", color=TEXT)
        ax.plot([3, 97], [yy - 0.26, yy - 0.26], color=GRID, lw=0.8)
    if note:
        ax.text(3, 0.3, note, fontsize=8.5, color=TEXT2, va="center")
    save(fig, name)


def tables():
    c = S["canary"]
    over = {"gpt-6-luna": "HTTP 400", "jev-1.14.0": "HTTP 400", "clef": "HTTP 422", "clef-flash": "HTTP 413"}
    rows = [[m, f"{c[m]['largest_input_tokens_read_with_canary_at_end']:,}", f"{c[m]['canary_present_min']:.2f}",
             f"{c[m]['canary_absent_max']:.2f}", over[m]] for m in MODELS]
    table("canary_table.png", "Canary test: all four read the whole input",
          "Fact placed at the start, middle and end of filler text, plus a no-fact control.",
          ["Model", "Largest input read\nwith fact at end (tokens)", "Fact present:\nlowest answer",
           "Fact absent:\nhighest answer", "Past the limit"], rows, [22, 24, 17, 17, 14],
          "jev-1.14.0 with its long-context header (28,466 tokens read without it). One run, Dec 9, 2026.")
    M = S["models"]
    cell = lambda m, k: f"{M[m][k]['wrong_pct']:.1f}%  ({M[m][k]['mae']:.3f})"
    g = S["constant_25pct_guess"]
    rows = [["Yes/no question"] + [cell(m, "predicate") for m in MODELS],
            ["Four-way choice"] + [cell(m, "four_way") for m in MODELS],
            ["Two-way choice"] + [cell(m, "two_way") for m in MODELS],
            [f"Top pick correct (of {N})"] + [str(M[m]["top_pick_correct"]) for m in MODELS],
            ["Mean top probability (truth 0.50)"] + [f"{M[m]['mean_top_probability']:.2f}" for m in MODELS],
            ["First-listed option (truth 0.26)"] + [f"{M[m]['mean_answer_by_listed_position'][0]:.2f}" for m in MODELS],
            ["Last-listed option (truth 0.27)"] + [f"{M[m]['mean_answer_by_listed_position'][3]:.2f}" for m in MODELS]]
    table("bag_table.png", f"Bag test: {N} bags with exactly known probabilities",
          "Wrong threshold decisions, with mean absolute error in brackets. "
          f"Always answering 25% scores {g['wrong_pct']:.1f}% ({g['mae']:.3f}).",
          ["", "gpt-6-luna", "jev-1.14.0", "clef", "clef-flash"], rows, [34, 15, 15, 15, 15],
          "Top three rows: lower is better. One run, Dec 9, 2026.")


if __name__ == "__main__":
    bars(); diagram(); tables()
    print("wrote", sorted(os.listdir(OUT)))
