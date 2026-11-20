"""Part 3 figures:
  cycle_breakdown.png   where the 719 / 497 cycles of one encoder block (4 heads) go
  int8_speedup.png      latency and cycles/image of every mask, 16-bit vs INT8
Reads team/joaquin/part3/results.csv. Run from the project folder:
    python team/joaquin/part3/plot_part3.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with open(HERE / "results.csv", newline="") as f:
    res = list(csv.DictReader(f))

# 1. Cycles of one encoder block with 4 heads, by state (Part 1 formula, matches the sims).
#    L = ceil(50 / LIN_UNITS) cycles per linear pass: 50 (16-bit, 1 unit), 13 (INT8, 4 units).
parts = [  # (label, 16-bit cycles, INT8 cycles, is a linear layer)
    ("Q,K,V projections (H1) x4", 4 * 50, 4 * 13, True),
    ("FC1 + FC2", 2 * 50, 2 * 13, True),
    ("Q·Kᵀ (H2) x4", 4 * 50, 4 * 50, False),
    ("P·V (H6) x4", 4 * 50, 4 * 50, False),
    ("softmax etc. (H3-H5) x4", 4 * 3, 4 * 3, False),
    ("LN, GELU, residual, control", 7, 7, False),
]
colors = ["#1f77b4", "#6baed6", "#d62728", "#ff9896", "#9467bd", "#bdbdbd"]
fig, ax = plt.subplots(figsize=(8, 3.2))
for col, build in enumerate(("16-bit", "INT8")):
    left = 0
    for (label, c16, c8, _), c in zip(parts, colors):
        w = c16 if col == 0 else c8
        ax.barh(col, w, left=left, color=c, edgecolor="white", label=label if col == 0 else None)
        if w >= 40:
            ax.text(left + w / 2, col, str(w), ha="center", va="center", fontsize=8, color="white")
        left += w
    ax.text(left + 8, col, f"{left} cycles", va="center", fontsize=9)
ax.set_yticks([0, 1], ["16-bit\n(1 linear unit)", "INT8\n(4 linear units)"])
ax.invert_yaxis()
ax.set_xlim(0, 820)
ax.set_xlabel("cycles per image in one encoder block (4 heads kept)")
ax.set_title("Only the linear layers (blue) get faster with INT8")
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
fig.tight_layout()
fig.savefig(HERE / "cycle_breakdown.png", dpi=200)

# 2. Latency and cycles/image per mask, 16-bit vs INT8 (original checkpoint).
masks = ["keep_all", "prune4", "prune6", "balanced6", "balanced12"]
get = lambda m, b, k: int(next(r for r in res if r["checkpoint"] == "original" and r["mask"] == m
                               and r["build"] == b and r["scales"] in ("-", "per_channel"))[k])
x = np.arange(len(masks))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, key, title in ((axes[0], "latency_single_image", "Latency of one image"),
                       (axes[1], "cycles_between_results", "Cycles between results (throughput)")):
    a = [get(m, "16bit", key) for m in masks]
    b = [get(m, "int8", key) for m in masks]
    ax.bar(x - 0.2, a, 0.4, label="16-bit", color="#1f77b4")
    ax.bar(x + 0.2, b, 0.4, label="INT8", color="#ff7f0e")
    for i in range(len(masks)):
        ax.text(x[i] + 0.2, b[i], f"{a[i] / b[i]:.2f}x", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, masks, fontsize=8)
    ax.set_ylabel("cycles")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(a) * 1.12)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("16-bit vs INT8 build per head mask (label = INT8 speed-up for that mask)", fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "int8_speedup.png", dpi=200)
print("figures written to", HERE)
