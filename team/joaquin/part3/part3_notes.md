# Part 3: INT8 quantization of the linear layers (notes and results)

Figures: [cycle_breakdown.png](cycle_breakdown.png), [int8_speedup.png](int8_speedup.png).
Data: [results.csv](results.csv). Raw logs in `logs/<tag>/` (export, eval and sim output for
every run; `logs/ptq_*.log` for the calibration runs).

Scripts: `run_int8.sh <tag> <scales> [mask ...]` (INT8 export + eval + sim per mask),
`run_part3.sh` (all of Part 3, and restores the original export at the end), `plot_part3.py`
(figures).

## 1. Method (the three TODOs in `python/quantize_ptq.py`)

The scheme is symmetric INT8 with zero point 0: `q = clip(round(r / s), -127, 127)`. It's applied
to the 30 linear layers (Q, K, V, FC1, FC2 of 6 blocks). Everything else stays 16-bit.

```python
w_max = w.amax(dim=1) if per_channel else w.max().expand(w.shape[0])     # TODO 1
return (w_max.clamp_min(1e-12) / QMAX).numpy()                           #   s_w per row
self.max_abs = max(self.max_abs, x.abs().max().item())                   # TODO 2
scales[name + ".x_scale"] = np.array(max(observers[name].max_abs, 1e-12) / QMAX)   # TODO 3
```

- **Weights, per channel:** each output row gets its own scale `s_w = max|W_row| / 127`, so its
  largest weight maps exactly to +-127. Per tensor: one `max|W|` for the whole matrix, repeated
  for every row (the hardware always takes one scale per row).
- **Activations:** a forward pre-hook on every quantized layer records the largest |input| over
  8 calibration batches of **training** images (2048 images, never test images). Then
  `s_x = max|x| / 127`. Calibration runs with every head kept, so one scales file serves every mask.
- **Fine-tuned models** are calibrated on their own checkpoint (`scales_ft_<mask>.npz`), as rule 3
  of the README requires: the weights change, so the ranges change.

## 2. Accuracy (10,000 test images, original checkpoint)

| Mask | Float | 16-bit Q4.12 | INT8 per channel | INT8 per tensor |
|---|---|---|---|---|
| keep_all | 99.46 % | 99.46 % | 99.45 % | 99.48 % |
| prune4 | 98.99 % | 99.00 % | 99.04 % | 98.96 % |
| prune6 | 97.99 % | 98.01 % | 98.05 % | 97.94 % |
| balanced6 | 93.97 % | 93.91 % | 93.93 % | 93.79 % |
| balanced12 | 72.56 % | 72.45 % | 72.33 % | 72.19 % |

Fine-tuned models (from Part 2), INT8 with scales calibrated on each checkpoint:

| Model | Float | 16-bit Q4.12 | INT8 per channel |
|---|---|---|---|
| prune4 (ft) | 99.36 % | 99.38 % | 99.35 % |
| balanced6 (ft) | 99.28 % | 99.28 % | 99.28 % |
| balanced12 (ft) | 98.84 % | 98.86 % | **98.84 %** |

- **INT8 costs almost nothing in accuracy:** at most 0.26 percentage points below 16-bit
  (balanced12 per tensor), and usually within +-0.05 (1 test image = 0.01 %). INT8 and float agree on 99.5-99.95 % of the images (lower only
  for the badly damaged balanced12 before fine-tuning, at 98.05 %).
- **Per channel vs per tensor:** per channel is slightly better on 4 of the 5 masks
  (prune4 +0.08, prune6 +0.11, balanced6 +0.14, balanced12 +0.14), but **per tensor is 0.03
  better on keep_all**: 3 images, which is noise. The reason the difference is so small: these
  layers have only 64 inputs and the trained weights of different rows have similar ranges, so a
  single scale wastes few of the 8 bits. Per channel matters more when some rows have much
  smaller weights than others; here they don't.
- Every simulation reports `RESULT: PASS`: the INT8 RTL matches the Python model bit-exactly.

## 3. Cycle counts (all measured, all equal to the Part 1 formula)

| Mask | Heads kept | 16-bit latency | INT8 latency | Speed-up | 16-bit cycles/img | INT8 cycles/img | Speed-up |
|---|---|---|---|---|---|---|---|
| keep_all | 24 | 4311 | 2979 | 1.45x | 719 | 497 | 1.45x |
| prune4 | 20 | 3699 | 2515 | 1.47x | 719 | 497 | 1.45x |
| prune6 | 18 | 3393 | 2283 | 1.49x | 719 | 497 | 1.45x |
| balanced6 | 18 | 3393 | 2283 | 1.49x | 566 | 381 | 1.49x |
| balanced12 | 12 | 2475 | 1587 | 1.56x | 413 | 265 | 1.56x |

Per-channel and per-tensor scales give identical cycle counts. The scales change only the
numbers inside the multipliers, not the schedule.

## 4. Where the INT8 speed-up comes from, and why it's 1.45x and not 4x

Per block: `occupancy = 7 + 2L + h x (103 + L)`, where `L = ceil(50 / LIN_UNITS)` is the cycles
of one linear pass over the 50 tokens: 50 with 1 unit (16-bit), **13** with 4 units (INT8).
So `107 + 153h` becomes `33 + 116h`.

For one block with 4 heads (see `cycle_breakdown.png`):

| Step | 16-bit | INT8 | Faster? |
|---|---|---|---|
| Q, K, V projections (H1), 4 heads | 200 | 52 | yes, linear |
| FC1 + FC2 | 100 | 26 | yes, linear |
| Q·Kᵀ (H2), 4 heads | 200 | 200 | no |
| P·V (H6), 4 heads | 200 | 200 | no |
| softmax / scale (H3-H5), 4 heads | 12 | 12 | no |
| LN, GELU, residual, control | 7 | 7 | no |
| **Total** | **719** | **497** | **1.45x** |

1. **The speed-up only applies to the linear layers.** The 4 linear units each take a quarter
   of the 50 token rows, so a linear pass drops from 50 to 13 cycles. But the two attention
   products Q·Kᵀ and P·V aren't linear layers with weights: they stay 16-bit and keep their
   50 cycles per head. They are 400 of the 719 cycles.
2. **Amdahl's law:** only 300 of 719 cycles (42 %) get faster. Even if the linear layers took
   no time at all, the block couldn't go below 419 cycles (1.72x). With 4 units it's 419 + 78 = 497.
3. **Rounding:** 50 rows over 4 units is 12.5, which takes 13 cycles (3.85x, not 4x).

**Why INT8 gains more with pruning (1.45x -> 1.56x):** pruning removes heads, and each head is
mostly attention products (153 -> 116 cycles per head, only 1.32x faster). The fixed part
(FC1/FC2 + control) is mostly linear (107 -> 33, 3.2x faster). With fewer heads the fixed part
is a bigger share of the block, so INT8 helps more.

## 5. Pruning + INT8 together

Best combination: **balanced12, fine-tuned, INT8**: 98.84 % accuracy (above the 98.5 % Part 4
limit), with latency 1587 cycles (**2.72x** faster than the 4311 baseline) and 265 cycles per
image (**2.71x** the throughput of 719). The two techniques multiply: 1.74x from pruning x
1.56x from INT8.

The bottleneck after both: Q·Kᵀ and P·V. In the INT8 balanced12 block (265 cycles), the 2 heads
spend 200 cycles in H2 and H6, and only 65 cycles in everything else. That's the place to attack
in Part 4.
