"""Accuracy of INT8 attention products (Q*K^T and P*V, or the Monarch steps), simulated by
rounding in PyTorch ("fake quantization"). Float model otherwise; the INT8 linear layers of
Part 3 are not simulated here (they cost about 0.02 points, see Part 3).

Quantization points, the same places the hardware would round:
  Q, K, V             symmetric int8, one scale per (block, head): s = max|x| / 127,
                      calibrated on training images
  probabilities       unsigned 8 bit: p8 = round(255 p), so 0 .. 255 stands for 0 .. 1
  Monarch mean keys   al = R K stays inside the range of K: int8 with the scale of K
  Monarch y = R V     inside the range of V: int8 with the scale of V
The Monarch entropy term uses the 12-bit probabilities (its table is indexed by them).
Rounding uses a straight-through estimator, so the same code serves fine-tuning (QAT).

Run from the project folder:
  python team/joaquin/part4/int8_attention.py ptq
  python team/joaquin/part4/int8_attention.py qat --attention monarch --checkpoint ... --mask ...
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "python"))
from data import evaluate, get_loaders          # noqa: E402
from model import build_mnist_vit               # noqa: E402
from vit_fixed import find_input, output_path, read_head_mask   # noqa: E402

RESULTS = HERE / "int8_attention_results.csv"
FIELDS = ["phase", "attention", "checkpoint", "mask", "prob_levels", "epochs", "float_acc"]
QMAX = 127


def ste(x, xq):
    return x + (xq - x).detach()


def q_int8(x, s):
    """x: [B, H, N, d]; s: [H] scales. Symmetric int8 with straight-through gradient."""
    s = s.view(1, -1, 1, 1)
    return ste(x, torch.clamp(torch.round(x / s), -QMAX, QMAX) * s)


def q_prob(p, levels):
    return ste(p, torch.round(p * levels) / levels)


class Int8Attention:
    """Replaces SelfAttention.forward. mode: 'calibrate' records max|q|, |k|, |v| per head;
    'quant' rounds at the quantization points; 'float' does neither."""

    def __init__(self, att, attention, block, levels):
        self.att, self.attention, self.block, self.levels = att, attention, block, levels
        self.mode = "float"
        h = att.num_heads
        self.amax = {k: torch.zeros(h) for k in "qkv"}
        att.forward = self.forward

    def scales(self):
        return {k: (v / QMAX).clamp_min(1e-8) for k, v in self.amax.items()}

    def forward(self, x):
        att = self.att
        bsz, n, e = x.shape
        split = lambda t: t.view(bsz, n, att.num_heads, att.head_dim).transpose(1, 2)
        q, k, v = split(att.wq(x)), split(att.wk(x)), split(att.wv(x))
        if self.mode == "calibrate":
            for name, t in (("q", q), ("k", k), ("v", v)):
                self.amax[name] = torch.maximum(self.amax[name], t.detach().abs().amax(dim=(0, 2, 3)))
        quant = self.mode == "quant"
        if quant:
            s = self.scales()
            q, k, v = q_int8(q, s["q"]), q_int8(k, s["k"]), q_int8(v, s["v"])
        qp = (lambda p: q_prob(p, self.levels)) if quant else (lambda p: p)
        scale = 1.0 / math.sqrt(att.head_dim)

        if self.attention == "softmax":
            p = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)
            out = qp(p) @ v
        else:
            b = self.block
            m = n // b
            qb, kb, vb = (t.reshape(bsz, att.num_heads, m, b, -1) for t in (q, k, v))
            r = torch.softmax(torch.einsum("...kjv,...kiv->...kji", qb, kb) * scale, dim=-1)
            cl = (r * torch.log(r.clamp_min(1e-12))).sum(-1)              # 12-bit probs in HW
            rq = qp(r)
            al = torch.einsum("...kji,...kiv->...kjv", rq, kb)
            y = torch.einsum("...kji,...kiv->...kjv", rq, vb)
            if quant:
                sk, sv = s["k"].view(1, -1, 1, 1, 1), s["v"].view(1, -1, 1, 1, 1)
                al = ste(al, torch.clamp(torch.round(al / sk), -QMAX, QMAX) * sk)
                y = ste(y, torch.clamp(torch.round(y / sv), -QMAX, QMAX) * sv)
            ls = torch.einsum("...ljv,...kjv->...jlk", qb, al) * scale - cl.transpose(-1, -2).unsqueeze(-2)
            lq = qp(torch.softmax(ls, dim=-1))
            out = torch.einsum("...jlk,...kjv->...ljv", lq, y).reshape(bsz, att.num_heads, n, -1)

        if att.head_mask is not None:
            out = out * att.head_mask.to(dtype=out.dtype).view(1, att.num_heads, 1, 1)
        return out.transpose(1, 2).reshape(bsz, n, e)


def prepare(checkpoint, mask, attention, block, levels):
    model = build_mnist_vit()
    model.load_state_dict(torch.load(find_input(checkpoint, "checkpoint", ".pt"), map_location="cpu"))
    model.set_head_mask(torch.tensor(read_head_mask(find_input(mask, "head_masks", ".txt")), dtype=torch.float32))
    hooks = [Int8Attention(enc.attention, attention, block, levels) for enc in model.encoder[:-1]]
    return model, hooks


def calibrate(model, hooks, train_loader, batches=8):
    for h in hooks:
        h.mode = "calibrate"
        h.amax = {k: torch.zeros_like(v) for k, v in h.amax.items()}
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(train_loader):
            if i >= batches:
                break
            model(x)
    for h in hooks:
        h.mode = "quant"


def record(**row):
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)


CONFIGS = [  # (attention, checkpoint, mask)
    ("softmax", "ViT_model.pt", "keep_all"),
    ("softmax", "ViT_model_ft_balanced12.pt", "balanced12"),
    ("monarch", "ViT_model_monarch_b5_t1_keep_all.pt", "keep_all"),
    ("monarch", "ViT_model_monarch_b5_t1_balanced12.pt", "balanced12"),
]


def ptq(args):
    train_loader, test_loader = get_loaders(256, 0)
    for attention, checkpoint, mask in CONFIGS:
        for levels in (255, 127):
            torch.manual_seed(0)
            model, hooks = prepare(checkpoint, mask, attention, 5, levels)
            if levels == 255:
                record(phase="no_quant", attention=attention, checkpoint=checkpoint, mask=mask,
                       prob_levels="-", epochs=0, float_acc=f"{100 * evaluate(model, test_loader, 'cpu'):.2f}")
            calibrate(model, hooks, train_loader)
            record(phase="ptq", attention=attention, checkpoint=checkpoint, mask=mask, prob_levels=levels,
                   epochs=0, float_acc=f"{100 * evaluate(model, test_loader, 'cpu'):.2f}")


def qat(args):
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders(256, 0)
    model, hooks = prepare(args.checkpoint, args.mask, args.attention, 5, args.levels)
    calibrate(model, hooks, train_loader)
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
                print(f"epoch {epoch + 1} iter {i + 1}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        calibrate(model, hooks, train_loader)   # the weights moved: measure the ranges again
        record(phase="qat", attention=args.attention, checkpoint=args.checkpoint, mask=args.mask,
               prob_levels=args.levels, epochs=epoch + 1,
               float_acc=f"{100 * evaluate(model, test_loader, 'cpu'):.2f}")
    tag = f"int8att_{args.attention}_{args.mask}"
    out = output_path(f"ViT_model_{tag}.pt", "checkpoint", ".pt")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
    print(f"checkpoint written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["ptq", "qat"])
    p.add_argument("--attention", choices=["softmax", "monarch"], default="monarch")
    p.add_argument("--checkpoint", default="ViT_model_monarch_b5_t1_balanced12.pt")
    p.add_argument("--mask", default="balanced12")
    p.add_argument("--levels", type=int, default=255)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    (ptq if a.phase == "ptq" else qat)(a)
