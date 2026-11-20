"""Part 2 figures: head importance heat map, greedy pruning curve, accuracy vs latency.
Reads results/head_importance.csv, results/head_pruning.csv and team/joaquin/part2/results.csv.
Run from the project folder: python team/joaquin/part2/plot_part2.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# 1. Normalized head importance, 6 blocks x 4 heads.
imp = np.zeros((6, 4))
for r in rows(ROOT / "results" / "head_importance.csv"):
    imp[int(r["block"]) - 1, int(r["head"])] = float(r["normalized_importance"])
fig, ax = plt.subplots(figsize=(4.5, 5))
im = ax.imshow(imp, cmap="viridis")
for l in range(6):
    for h in range(4):
        ax.text(h, l, f"{imp[l, h]:.2f}", ha="center", va="center",
                color="white" if imp[l, h] < imp.mean() else "black", fontsize=9)
ax.set_xticks(range(4), [f"head {h}" for h in range(4)])
ax.set_yticks(range(6), [f"block {l + 1}" for l in range(6)])
ax.set_title("Normalized head importance")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(HERE / "head_importance.png", dpi=200)

# 2. Greedy pruning curve.
curve = rows(ROOT / "results" / "head_pruning.csv")
x = [int(r["masked_heads"]) for r in curve]
y = [100 * float(r["test_acc"]) for r in curve]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(x, y, marker="o", ms=4)
ax.axhline(98.5, ls="--", lw=0.8, color="gray", label="98.5 % (Part 4 limit)")
ax.set_xlabel("heads removed (greedy, least important first)")
ax.set_ylabel("float test accuracy (%)")
ax.set_title("Accuracy as heads are removed")
ax.set_xticks(range(0, 25, 2))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "pruning_curve.png", dpi=200)

# 3. Accuracy vs latency for every measured mask, before and after fine-tuning.
# Colour = throughput (cycles_between_results), marker = fine-tuned or not.
# Left: full range. Right: zoom on the crowded top band, where the labels need room.
res = rows(HERE / "results.csv")
COLORS = {"719": "tab:blue", "566": "tab:orange", "413": "tab:green"}
MARKERS = {"no": "o", "yes": "s"}
ZOOM = (97.5, 99.9)


def name(r):
    return r["mask"] + (" (ft)" if r["finetuned"] == "yes" else "")


def draw(ax, label_fn):
    for r in res:
        if r["finetuned"] == "yes":
            b = next(b for b in res if b["mask"] == r["mask"] and b["finetuned"] == "no")
            a = ax.annotate("", xy=(int(r["latency_single_image"]), float(r["q412_acc"])),
                            xytext=(int(b["latency_single_image"]), float(b["q412_acc"])),
                            arrowprops=dict(arrowstyle="->", color="gray", lw=0.8, shrinkA=5, shrinkB=5))
            a.arrow_patch.set_clip_box(ax.bbox)  # don't draw past the axes in the zoom panel
            a.arrow_patch.set_clip_on(True)
    for r in res:
        px, py = int(r["latency_single_image"]), float(r["q412_acc"])
        ax.scatter(px, py, s=55, marker=MARKERS[r["finetuned"]], zorder=3,
                   color=COLORS[r["cycles_between_results"]], edgecolor="black", linewidth=0.5)
        label_fn(ax, r, px, py)
    ax.axhline(98.5, ls="--", lw=0.8, color="gray", zorder=1)
    ax.set_xlim(2250, 4550)
    ax.grid(alpha=0.3)
    ax.set_xlabel("latency_single_image (cycles)")


def label_full(ax, r, px, py):
    if py < ZOOM[0]:  # the top points are labelled in the zoom panel
        ax.annotate(name(r), (px, py), textcoords="offset points", xytext=(9, -3), fontsize=8)


def label_zoom(ax, r, px, py):
    if py >= ZOOM[0]:
        # Offsets in points: (dx, dy, align). Default is to the right of the point.
        dx, dy, ha = {("keep_all", "no"): (0, -15, "center"),
                      ("balanced6", "yes"): (-9, -3, "right")}.get((r["mask"], r["finetuned"]), (9, -3, "left"))
        ax.annotate(name(r), (px, py), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
draw(ax1, label_full)
ax1.axhspan(*ZOOM, color="gray", alpha=0.12, lw=0)
ax1.set_ylabel("Q4.12 test accuracy (%)")
ax1.set_title("All masks")
draw(ax2, label_zoom)
ax2.set_ylim(*ZOOM)
ax2.text(2300, 98.53, "98.5 % (Part 4 limit)", fontsize=7, color="gray", va="bottom")
ax2.set_title(f"Zoom on {ZOOM[0]}-{ZOOM[1]} % (shaded band on the left)")

handles = [Line2D([], [], ls="", marker="o", ms=8, color=c, markeredgecolor="black",
                  label=f"{k} cycles/image") for k, c in COLORS.items()]
handles += [Line2D([], [], ls="", marker=MARKERS["no"], ms=8, color="white",
                   markeredgecolor="black", label="no fine-tuning"),
            Line2D([], [], ls="", marker=MARKERS["yes"], ms=8, color="white",
                   markeredgecolor="black", label="fine-tuned (3 epochs)")]
ax1.legend(handles=handles, loc="lower right", fontsize=8,
           title="colour = throughput, shape = training", title_fontsize=8)
fig.suptitle("Accuracy vs latency (16-bit build)")
fig.tight_layout()
fig.savefig(HERE / "accuracy_vs_latency.png", dpi=200)
print("figures written to", HERE)
