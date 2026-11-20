"""Figures for report section 2 (cycle counts and timing), written to report/figures/:
  timing-pipeline.png         when each image occupies each block (keep_all vs prune4, 16-bit)
  timing-cycle-breakdown.png  where the cycles of one block go, 16-bit vs INT8
The pipeline timing comes from the handshake rules of vit_top.sv; the script checks that it
reproduces the simulated latency and cycles_between_results before drawing anything.
Run from the project folder: python team/joaquin/report/plot_timing.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "report" / "figures"


def occupancy(heads, lin_units=1):
    L = math.ceil(50 / lin_units)
    return 7 + 2 * L + heads * (103 + L)


def schedule(heads_per_block, n_images, lin_units=1):
    """accept[i][k] = cycle in which block k accepts image i; k = 6 is the final stage.
    A block that accepts at t reaches DONE at t + occ - 1; the next stage accepts in that same
    cycle if it is idle (the -1), otherwise the image waits in DONE. A block can accept a new
    image one cycle after it handed off the previous one."""
    occ = [occupancy(h, lin_units) for h in heads_per_block] + [4]  # final stage: IDLE+ENC+MOD+CLS
    free = [0] * 7          # first cycle in which each stage can accept
    accept, done = [], []
    for _ in range(n_images):
        a, d, t = [], [], 0
        for k in range(7):
            t = max(t, free[k])
            a.append(t)
            ready = t + occ[k] - 1
            d.append(ready)
            t = ready
        # handoff k -> k+1 happens at accept of k+1; stage k is free one cycle later
        for k in range(6):
            free[k] = a[k + 1] + 1
        free[6] = d[6] + 1
        accept.append(a)
        done.append(d)
    return occ, accept, done


def measured(heads, lin_units=1):
    occ, accept, done = schedule(heads, 3, lin_units)
    latency = done[0][6] - accept[0][0]
    between = done[1][6] - done[0][6]
    return latency, between


# Check the model against the simulations (Parts 0-3).
CHECKS = [
    ([4] * 6, 1, 4311, 719), ([4, 2, 3, 4, 3, 4], 1, 3699, 719), ([3] * 6, 1, 3393, 566),
    ([2] * 6, 1, 2475, 413), ([4] * 6, 4, 2979, 497), ([2] * 6, 4, 1587, 265),
    ([4, 2, 3, 4, 2, 3], 4, 2283, 497),
]
for heads, units, lat, btw in CHECKS:
    got = measured(heads, units)
    assert got == (lat, btw), (heads, units, got, (lat, btw))
print("timing model reproduces all", len(CHECKS), "simulated configurations")

# 1. Pipeline chart: 3 images, keep_all vs prune4 (16-bit).
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
for ax, (name, heads) in zip(axes, (("keep_all (4 4 4 4 4 4)", [4] * 6),
                                    ("prune4 (4 2 3 4 3 4)", [4, 2, 3, 4, 3, 4]))):
    occ, accept, done = schedule(heads, 3)
    for i in range(3):
        for k in range(6):
            start = accept[i][k]
            work = done[i][k] - start + 1
            ax.barh(k, work, left=start, color=colors[i], edgecolor="white", height=0.7)
            ax.text(start + work / 2, k, f"img {i + 1}", ha="center", va="center",
                    fontsize=7, color="white")
            # never happens in these runs, but would show an image stuck behind a busy block
            assert accept[i][k + 1] == done[i][k], "image waited in DONE"
        ax.axvline(done[i][6], color=colors[i], lw=0.8, ls=":")
    ax.set_yticks(range(6), [f"block {k + 1}\n({occ[k]} cyc)" for k in range(6)], fontsize=7)
    ax.invert_yaxis()
    ax.set_title(f"{name}: latency {measured(heads)[0]}, one result every {measured(heads)[1]} cycles",
                 fontsize=9)
    ax.grid(axis="x", alpha=0.3)
axes[1].set_xlabel("clock cycle (16-bit build); dotted line = the image's result leaves the final stage")
axes[1].set_xlim(0, 6000)
fig.tight_layout()
fig.savefig(OUT / "timing-pipeline.png", dpi=200)

# 2. Cycle breakdown of one block with 4 heads, 16-bit vs INT8.
parts = [  # (label, 16-bit cycles, INT8 cycles)
    ("Q,K,V projections (H1) x4", 4 * 50, 4 * 13),
    ("FC1 + FC2", 2 * 50, 2 * 13),
    ("Q·Kᵀ (H2) x4", 4 * 50, 4 * 50),
    ("P·V (H6) x4", 4 * 50, 4 * 50),
    ("softmax steps (H3-H5) x4", 4 * 3, 4 * 3),
    ("LN, GELU, residual, control", 7, 7),
]
pc = ["#1f77b4", "#6baed6", "#d62728", "#ff9896", "#9467bd", "#bdbdbd"]
fig, ax = plt.subplots(figsize=(8, 3.0))
for row in range(2):
    left = 0
    for (label, c16, c8), c in zip(parts, pc):
        w = c16 if row == 0 else c8
        ax.barh(row, w, left=left, color=c, edgecolor="white", label=label if row == 0 else None)
        if w >= 40:
            ax.text(left + w / 2, row, str(w), ha="center", va="center", fontsize=8, color="white")
        left += w
    ax.text(left + 8, row, f"{left} cycles", va="center", fontsize=9)
ax.set_yticks([0, 1], ["16-bit\n(1 linear unit)", "INT8\n(4 linear units)"])
ax.invert_yaxis()
ax.set_xlim(0, 820)
ax.set_xlabel("cycles per image in one encoder block (4 heads kept)")
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "timing-cycle-breakdown.png", dpi=200, bbox_inches="tight")
print("figures written to", OUT)
