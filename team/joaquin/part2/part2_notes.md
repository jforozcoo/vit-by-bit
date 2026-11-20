# Part 2: Attention-head pruning (notes and results)

Figures: [head_importance.png](head_importance.png), [pruning_curve.png](pruning_curve.png),
[accuracy_vs_latency.png](accuracy_vs_latency.png). Data: [results.csv](results.csv),
[head_importance.csv](head_importance.csv), [head_pruning.csv](head_pruning.csv). Raw logs in
`logs/<tag>/` (export, eval and sim output for every run).

Scripts: `run_masks.sh [tag] [mask ...]` (export + eval + sim per mask),
`run_finetune.sh [mask ...]` (fine-tune + measure, restores the original export at the end),
`plot_part2.py` (figures).

## 1. Method (the three TODOs in `python/head_pruning.py`)

Every head output is multiplied by a gate xi (all 1). Following Michel et al. (2019):

```python
loss = criterion(model(x.to(device)), y.to(device))                          # TODO 1
importance += torch.autograd.grad(loss, mask)[0].abs()                       #   |dL/dxi| per batch
normalized = importance / importance.norm(dim=1, keepdim=True).clamp_min(1e-12)   # TODO 2
ranking = sorted((float(normalized[l, h]), l, h)                             # TODO 3
                 for l in range(N_LAYERS) for h in range(N_HEADS))
```

- |dL/dxi| measures how much the loss reacts to turning a head down: large = the network relies
  on it, near 0 = it can be removed almost for free. Averaged over all training batches
  (random seed 0, so the ranking is reproducible).
- Each block's 4 scores are normalized to unit L2 norm so blocks with larger gradients don't
  dominate, then all 24 heads are ranked globally and removed least important first.

## 2. Head importance (normalized)

| | head 0 | head 1 | head 2 | head 3 |
|---|---|---|---|---|
| block 1 | 0.428 | 0.527 | 0.512 | 0.527 |
| block 2 | **0.762** | 0.331 | 0.456 | 0.319 |
| block 3 | 0.470 | 0.546 | 0.317 | 0.617 |
| block 4 | 0.518 | 0.435 | 0.488 | 0.552 |
| block 5 | 0.695 | **0.305** | 0.416 | 0.501 |
| block 6 | 0.432 | 0.467 | 0.428 | 0.642 |

Greedy removal order (first 8): B5h1, B3h2, B2h3, B2h1, B5h2, B6h2, B1h0, B6h0.
Float accuracy: 99.46 (0) -> 99.32 (1) -> 99.19 (2) -> 99.03 (3) -> 98.99 (4) -> 98.57 (5)
-> 97.99 (6) -> 95.68 (7) -> 92.53 (8) -> ... -> 9.58 % (24, chance level).

Block 1 is the most uniform (all heads 0.43-0.53): each of its heads matters about equally.
Removing B1h0 (step 7) is where the curve starts to fall fast.

## 3. Masks

| Mask | How it was made | Heads kept per block (B1..B6) |
|---|---|---|
| keep_all | baseline | 4 4 4 4 4 4 |
| prune4 | `head_pruning.py --prune 4` (greedy) | 4 2 3 4 3 4 |
| prune6 | first 6 of the same greedy ranking | 4 2 3 4 2 3 |
| balanced6 | by hand: least important head of each block | 3 3 3 3 3 3 |
| balanced12 | by hand: 2 least important heads of each block | 2 2 2 2 2 2 |

## 4. Results (16-bit build, all simulations `RESULT: PASS`)

| Mask | Heads removed | Acc. (Q4.12) | Acc. after fine-tuning | latency_single_image | cycles_between_results |
|---|---|---|---|---|---|
| keep_all | 0 | 99.46 % | - | 4311 | 719 |
| prune4 | 4 | 99.00 % | 99.38 % | 3699 | 719 |
| prune6 | 6 | 98.01 % | - | 3393 | 719 |
| balanced6 | 6 | 93.91 % | 99.28 % | 3393 | 566 |
| balanced12 | 12 | 72.45 % | **98.86 %** | **2475** | **413** |

Fine-tuning: `finetune.py`, 3 epochs, with the mask applied; one checkpoint per mask
(`checkpoint/ViT_model_ft_<mask>.pt`). Cycle counts don't change with fine-tuning (same schedule).

## 5. Why the cycle counts change the way they do

Per block (Part 1): `occupancy = 107 + 153 x kept_heads` (16-bit build). Every measured number
matches the formula exactly.

- **Latency** = sum over the 6 blocks of (occupancy - 1) + 3. It depends only on the **total**
  number of kept heads: each pruned head removes one pass of H1..H6 = 153 cycles, in whatever
  block it is. 4 heads -> 4311 - 612 = 3699; 6 heads -> 3393; 12 heads -> 2475.
- **Throughput** (`cycles_between_results`) = the **largest** block occupancy. The pipeline can
  only accept a new image as fast as its slowest block finishes one.

So latency and throughput improve differently:

- Greedy pruning ignores which block a head belongs to. `prune4` and `prune6` leave blocks 1 and 4
  with all 4 heads, so throughput stays at 719, even though latency drops by 14-21 %.
- `prune6` and `balanced6` remove the same number of heads and have the same latency (3393), but
  only `balanced6` lowers the slowest block, giving 566 cycles per image (1.27x throughput).
- `balanced12`: 2475 latency (1.74x) and 413 per image (1.74x). When the blocks are balanced,
  latency and throughput improve by the same factor.

Trade-off: the balanced masks have to remove heads the global ranking considers important (for
example B1h0), so before fine-tuning they lose much more accuracy than greedy masks of the same
size (balanced6 93.9 % vs prune6 98.0 %). A short fine-tuning lets the remaining heads compensate:
balanced6 recovers to 99.28 %, and balanced12 to 98.86 %, above the 98.5 % Part 4 limit at 1.74x
the speed.
