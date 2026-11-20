"""Float accuracy of the MNIST ViT with MonarchAttention in every encoder block.
  zero-shot : swap the attention, no retraining
  fine-tune : then train a few epochs with it (same recipe as python/finetune.py)
Results are appended to team/joaquin/part4/monarch_results.csv.

Run from the project folder, for example:
  python team/joaquin/part4/monarch_experiment.py zeroshot
  python team/joaquin/part4/monarch_experiment.py finetune --block 5 --steps 1 --mask balanced12 \
         --checkpoint ViT_model_ft_balanced12.pt
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
from data import evaluate, get_loaders          # noqa: E402
from model import build_mnist_vit               # noqa: E402
from vit_fixed import find_input, output_path, read_head_mask   # noqa: E402
from monarch import macs_per_head, use_monarch  # noqa: E402

RESULTS = HERE / "monarch_results.csv"
FIELDS = ["phase", "checkpoint", "mask", "block", "steps", "macs_vs_exact", "epochs", "float_acc"]
DEVICE = torch.device("cpu")


def load(checkpoint, mask):
    model = build_mnist_vit()
    model.load_state_dict(torch.load(find_input(checkpoint, "checkpoint", ".pt"), map_location="cpu"))
    model.set_head_mask(torch.tensor(read_head_mask(find_input(mask, "head_masks", ".txt")), dtype=torch.float32))
    return model


def record(**row):
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)


def ratio(block, steps):
    if block is None:
        return "1.00"
    monarch, exact = macs_per_head(50, 16, block, steps)
    return f"{monarch / exact:.2f}"


def zeroshot(args):
    _, test_loader = get_loaders(256, 0)
    for checkpoint, mask in (("ViT_model.pt", "keep_all"), ("ViT_model_ft_balanced12.pt", "balanced12")):
        model = load(checkpoint, mask)
        for block, steps in [(None, 0), (50, 1), (5, 1), (10, 1), (25, 1), (2, 1), (5, 2), (10, 2), (5, 3), (10, 3)]:
            use_monarch(model, block, steps)
            record(phase="zeroshot", checkpoint=checkpoint, mask=mask, block=block or "exact", steps=steps,
                   macs_vs_exact=ratio(block, steps), epochs=0,
                   float_acc=f"{100 * evaluate(model, test_loader, DEVICE):.2f}")


def finetune(args):
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders(256, 0)
    model = load(args.checkpoint, args.mask)
    use_monarch(model, args.block, args.steps)
    print(f"before fine-tuning: {evaluate(model, test_loader, DEVICE):.2%}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    for epoch in range(args.epochs):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if i % 50 == 0:
                print(f"epoch {epoch + 1}/{args.epochs} iter {i + 1}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        acc = evaluate(model, test_loader, DEVICE)
        record(phase="finetune", checkpoint=args.checkpoint, mask=args.mask, block=args.block, steps=args.steps,
               macs_vs_exact=ratio(args.block, args.steps), epochs=epoch + 1, float_acc=f"{100 * acc:.2f}")
    out = output_path(f"ViT_model_monarch_b{args.block}_t{args.steps}_{args.mask}.pt", "checkpoint", ".pt")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
    print(f"checkpoint written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["zeroshot", "finetune"])
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--mask", default="keep_all")
    p.add_argument("--checkpoint", default="ViT_model.pt")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    (zeroshot if a.phase == "zeroshot" else finetune)(a)
