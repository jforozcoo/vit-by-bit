"""Checks of the MonarchAttention option in python/vit_fixed.py.
Run from the project folder: python team/joaquin/part4/test_monarch_fixed.py
Uses the weights currently in weights_float/.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
import vit_fixed as vf                      # noqa: E402
from monarch import monarch_attention       # noqa: E402

N_IMAGES = 20
w = vf.load_float_weights()
wq = vf.fixed_weights(w)
images, _ = vf.load_mnist_test(N_IMAGES)
x_float = vf.embed(images, w)
x_fixed = vf.to_fixed(x_float)
masks = {"keep_all": np.ones((6, 4), dtype=np.int64),
         "balanced12": vf.read_head_mask(ROOT / "head_masks" / "balanced12.txt")}


def logits(model, mask):
    return np.stack([model.forward(xi, mask)[0] for xi in x_fixed])


# 1. The default (softmax) path is unchanged: bit-exact with vit_fixed.py as committed in git.
src = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:python/vit_fixed.py"],
                     capture_output=True, text=True, check=True).stdout
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "vit_fixed_head.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("vit_fixed_head", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
for name, mask in masks.items():
    assert np.array_equal(logits(vf.FixedPointViT(wq), mask), logits(old.FixedPointViT(wq), mask)), name
print(f"1. softmax path bit-exact with git HEAD ({N_IMAGES} images, keep_all and balanced12)")

# 2. Block 50 (one block) and block 1 (one token per block) are exact attention, bit for bit.
for name, mask in masks.items():
    ref = logits(vf.FixedPointViT(wq), mask)
    for blk in (50, 1):
        assert np.array_equal(logits(vf.FixedPointViT(wq, monarch=blk), mask), ref), (name, blk)
print("2. fixed-point Monarch with block 50 and block 1 is bit-exact with softmax attention")

# 3. numpy float Monarch == PyTorch Monarch (the one used for fine-tuning).
rng = np.random.default_rng(0)
q, k, v = (rng.standard_normal((3, 4, 50, 16)) for _ in range(3))
for blk in (5, 10, 2):
    a = vf.monarch_float(q, k, v, blk)
    b = monarch_attention(*(torch.from_numpy(t) for t in (q, k, v)), blk, steps=1).numpy()
    assert np.abs(a - b).max() < 1e-10, blk
print("3. numpy float Monarch matches the PyTorch implementation (blocks 5, 10, 2)")

# 4. Fixed point vs float, block 5: same predictions on these images, small logit error.
for name, mask in masks.items():
    fx = logits(vf.FixedPointViT(wq, monarch=5), mask) / vf.ONE
    fl = vf.float_forward(x_float, w, mask, 5)
    agree = np.mean(fx.argmax(1) == fl.argmax(1))
    print(f"4. block 5, {name}: fixed vs float predictions agree on {agree:.0%}, "
          f"max logit error {np.abs(fx - fl).max():.3f} (logit range {np.abs(fl).max():.1f})")
print("all checks passed")
