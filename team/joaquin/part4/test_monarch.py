"""Checks of monarch.py before trusting any accuracy number.
Run from the project folder: python team/joaquin/part4/test_monarch.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monarch import monarch_attention, monarch_matrix

torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 50, 16, dtype=torch.float64) for _ in range(3))
exact_matrix = torch.softmax(q @ k.transpose(-1, -2) / 4, dim=-1)
exact = exact_matrix @ v


def objective(a):
    """What softmax attention maximizes row by row: sum(A * score) + entropy(A)."""
    s = q @ k.transpose(-1, -2) / 4
    return ((a * s).sum(-1) - (a * torch.log(a.clamp_min(1e-300))).sum(-1)).mean().item()


# 1. One block of 50 tokens, or 50 blocks of one token: Monarch is exact attention.
for block in (50, 1):
    err = (monarch_attention(q, k, v, block) - exact).abs().max().item()
    assert err < 1e-9, (block, err)
    print(f"block {block:2d}: equals exact attention (max error {err:.1e})")

for block in (5, 10, 25, 2):
    prev = None
    for steps in (1, 2, 3):
        a = monarch_matrix(q, k, block, steps)
        # 2. Every row is a probability distribution.
        assert a.min() >= 0 and (a.sum(-1) - 1).abs().max() < 1e-9
        # 3. The N x N matrix agrees with the matrix-free result.
        assert ((a @ v) - monarch_attention(q, k, v, block, steps)).abs().max() < 1e-9
        # 4. More steps never lower the objective, and never beat exact attention.
        obj = objective(a)
        assert prev is None or obj >= prev - 1e-9, (block, steps, obj, prev)
        assert obj <= objective(exact_matrix) + 1e-9
        prev = obj
        print(f"block {block:2d} steps {steps}: objective {obj:.4f} (exact {objective(exact_matrix):.4f}), "
              f"mean |A - exact| {(a - exact_matrix).abs().mean().item():.4f}")
print("all checks passed")
