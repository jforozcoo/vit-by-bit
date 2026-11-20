"""Scales of the INT8 attention operands (Part 4): max|q|, |k|, |v| / 127 per (block, head),
measured on 8 training batches with MonarchAttention in the model. Saved like the other scales
files, with the checkpoint id, for vit_fixed.quantize_att8.
Usage, from the project folder:
  python team/joaquin/part4/calibrate_att8.py --checkpoint ViT_model_monarch_b5_t1_balanced12.pt \
         --mask balanced12 --out att8_monarch_b5_t1_balanced12
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "python"))
sys.path.insert(0, str(HERE))
from data import get_loaders                                # noqa: E402
from vit_fixed import checkpoint_id, find_input, output_path  # noqa: E402
from int8_attention import calibrate, prepare               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--mask", required=True)
p.add_argument("--block", type=int, default=5)
p.add_argument("--out", required=True)
args = p.parse_args()

torch.manual_seed(0)
train_loader, _ = get_loaders(256, 0)
model, hooks = prepare(args.checkpoint, args.mask, "monarch", args.block, 255)
calibrate(model, hooks, train_loader)
scales = {f"encoder.{b}.att.{n}_scale": h.scales()[n].numpy().astype(np.float64)
          for b, h in enumerate(hooks) for n in "qkv"}
out = output_path(args.out, "quant", ".npz")
np.savez(out, checkpoint=np.array(checkpoint_id(find_input(args.checkpoint, "checkpoint", ".pt"))), **scales)
print(f"attention scales of {len(hooks)} blocks written to {out}")
