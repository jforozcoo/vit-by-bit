# Part 4: MonarchAttention feasibility (float experiment)

Question: can the exact softmax attention of the encoder blocks be replaced by
MonarchAttention (Yaras et al., arXiv 2505.18698) and still reach 98.5 %?

Files: `monarch.py` (our own implementation from the paper's equations, float PyTorch),
`test_monarch.py` (correctness checks), `monarch_experiment.py` (zero-shot and fine-tuning),
`monarch_results.csv`, `logs/`.

**Status:** float experiment, fixed-point golden model and RTL done. The INT8 Monarch build
passes the bit-exact simulation: **latency 783 cycles at 98.84 %** (section 6).

## 1. The method in short

The 50 tokens are split into M blocks of B consecutive tokens (50 = 10 x 5). The attention row
of the query at position j of block l is approximated as `L[j, k, l] * R[k, j, i]`: the query
first picks key blocks (L, a softmax over the M blocks), then keys inside each block (R, a
softmax over B keys). The 50 x 50 matrix is never built. T alternating steps refine L and R.

Multiply-accumulates per head: `(3 + 2(T-1)) N B D + (2 + 2(T-1)) N M D`, against `2 N^2 D`
= 80,000 for exact attention.

## 2. Checks of the implementation (`test_monarch.py`, all pass)

- One block of 50 tokens, or 50 blocks of 1 token, reproduces exact attention (error < 1e-9).
- Every row of the approximate matrix is a probability distribution.
- More steps never lower the objective, and never exceed exact attention's.

## 3. Accuracy (float, 10,000 test images)

Without retraining:

| Setting | MACs vs exact | keep_all | balanced12 (fine-tuned in Part 2) |
|---|---|---|---|
| exact attention | 1.00x | 99.46 % | 98.84 % |
| B = 5, T = 1 | 0.35x | 96.78 % | 83.85 % |
| B = 10, T = 1 | 0.40x | 87.13 % | 55.45 % |
| B = 2, T = 1 | 0.56x | 99.12 % | 97.42 % |
| B = 5, T = 2 | 0.65x | 99.01 % | 97.08 % |
| B = 10, T = 2 | 0.70x | 98.66 % | 93.21 % |
| B = 5, T = 3 | 0.95x | 99.10 % | 97.31 % |

After fine-tuning with MonarchAttention in the model (3 epochs, lr 1e-4, as in Part 2):

| Setting | Mask | Before | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|---|---|
| B = 5, T = 1 | balanced12 | 83.85 % | 98.42 % | 98.77 % | **98.85 %** |
| B = 5, T = 1 | keep_all | 96.78 % | 99.08 % | 99.27 % | **99.29 %** |
| B = 10, T = 1 | balanced12 | 55.45 % | 98.27 % | 98.64 % | **98.68 %** |

Checkpoints: `checkpoint/ViT_model_monarch_b<B>_t<T>_<mask>.pt`.

## 4. What this shows, and what it doesn't

- **Accuracy is not the obstacle.** With the cheapest setting (B = 5, T = 1, 35 % of the
  multiplications) and only 2 heads per block, fine-tuning reaches 98.85 %: the same as exact
  attention on that mask (98.84 %).
- **The margin is small:** 0.35 points above the 98.5 % limit, in float. The hardware version
  needs Q4.12 arithmetic, lookup tables for exp and log, and INT8 linear layers; each can cost
  a little. Not measured yet.
- **Speed is an estimate only.** With the existing multiplier arrays, steps H2-H6 of one head
  would go from 103 cycles to roughly 40. On the INT8 build with balanced12, that would be
  about 139 cycles per block instead of 265, so a latency near 830 instead of 1587.
- **Cost of building it:** two more softmaxes per head, a log lookup table, a new state machine
  for H2-H6, and a bit-exact fixed-point version in `vit_fixed.py`.

## 5. Fixed-point golden model (`python/vit_fixed.py`, option `monarch=<block>`)

One step (T = 1), in integers, reusing the pieces the hardware already has:

| Step | Computation | Format | New hardware? |
|---|---|---|---|
| R scores | `score(q[k, j], K[k, i])` within each block of B tokens | Q4.12 | no (same as H2, smaller) |
| R softmax | over the B keys of a block | Q0.12 | no (same exp table and divider) |
| mean key | `al = (r @ K) >> 12` | Q8.24 | multipliers, like H6 |
| entropy | `cl = sum_i xlogx_lut[r]` | Q4.12 | **one table, 4097 entries of p ln p** |
| L scores | `score(q[l, j], al[k, j]) - cl[k, j]` | Q4.12 | like H2 |
| L softmax | over the M = 50 / B blocks | Q0.12 | no |
| output | `y = (r @ V) >> 12`, `z = (l @ y) >> 12` | Q4.12 | like H6 |

With one step `cr = 1`, so the paper's extra division disappears. `eval_fixed.py --monarch B`
runs it; `calibrate_monarch.py` computes INT8 scales with MonarchAttention in the model.

Checks (`test_monarch_fixed.py`, all pass):

- the default softmax path is bit-exact with `vit_fixed.py` from git (Parts 0-3 unaffected);
- block 50 and block 1 give exactly the same bits as softmax attention;
- the numpy float version matches the PyTorch one used for fine-tuning (error < 1e-10).

Accuracy on the 10,000 test images (`logs/eval_fixed_*.log`):

| Model | Float | 16-bit (Q4.12) | INT8 linear layers |
|---|---|---|---|
| B = 5, balanced12 | 98.85 % | 98.86 % | **98.84 %** |
| B = 5, keep_all | 99.29 % | 99.30 % | 99.29 % |
| B = 10, balanced12 | 98.68 % | 98.67 % | 98.68 % |

Fixed point costs nothing: the hardware models agree with float on 99.9 % of the images or
more. The float column also matches the PyTorch results of section 3 exactly, which checks the
numpy float version on the full test set.

**Best candidate so far: B = 5, balanced12, INT8: 98.84 %**, the same accuracy as the Part 3
winner (balanced12 fine-tuned, INT8, exact attention, 98.84 %), but with 35 % of the attention
multiplications.

## 6. RTL (`+define+MONARCH_ATTN`, `./run_sim.sh --monarch`)

Changes:

- `rtl/transformer_block_head_serial.sv`: under `MONARCH_ATTN`, states H2-H6 are replaced by
  M1-M10 (same arithmetic as the golden model). Without the define the file builds the original
  design.
- `rtl/xlogx_lut.vh`: the p ln p table, written by `gen_xlogx_lut.py` from the same Python
  function the golden model uses.
- `rtl/fixed_params.vh`: the `MONARCH_ATTN` / `MON_B` switch.
- `python/export_rtl_data.py --monarch B`: golden outputs of the Monarch model; the block size
  is noted in `source.txt`.
- `run_sim.sh --monarch`: separate build with `+define+MONARCH_ATTN +define+MON_B=<B>` (B read
  from the export). It refuses a Monarch export without `--monarch` and the other way round.

Schedule per kept head (B = 5, M = 10): M1 R scores (B cycles), M2-M4 softmax (3), M5 mean
keys, y and entropy (B), M6 L scores (M), M7-M9 softmax (3), M10 context (M): **36 cycles**
instead of 103. Block occupancy: `7 + 2L + h (L + 36)`, so `33 + 49h` on INT8.

Simulations (`run_monarch_sims.sh`, logs `logs/sim_*.log`, 20 images each, all bit-exact):

| Build | Mask | Latency | Cycles / result | Result |
|---|---|---|---|---|
| INT8 + Monarch | balanced12 | **783** | **131** | PASS |
| INT8 + Monarch | keep_all | 1371 | 229 | PASS |
| 16-bit + Monarch | balanced12 | 1671 | 279 | PASS |
| 16-bit + Monarch | keep_all | 2703 | 451 | PASS |
| original 16-bit | keep_all | 4311 | 719 | PASS |
| original 16-bit | balanced12 | 2475 | 413 | PASS |
| original INT8 | keep_all | 2979 | 497 | PASS |
| original INT8 | balanced12 | 1587 | 265 | PASS |

Every number equals the formula. The keep_all Monarch runs use the balanced12-trained
checkpoint: they check the hardware, not accuracy. The last four rows are the regression
check: the original builds are unchanged.

### Result

| Design | Accuracy (10,000 images) | Latency | vs baseline | Cycles / result |
|---|---|---|---|---|
| Baseline (16-bit, all heads) | 99.46 % | 4311 | 1.00x | 719 |
| Part 3 best (balanced12 ft, INT8) | 98.84 % | 1587 | 2.72x | 265 |
| **Part 4: + MonarchAttention B = 5** | **98.84 %** | **783** | **5.51x** | **131** |

### Resources (attention engine of one block)

| | Original H2-H6 | Monarch M1-M10 |
|---|---|---|
| Multipliers, 64-bit operands | 800 (H2 unit) | 800 (array A: M1, M5 mean keys, M6) |
| Multipliers, 16-bit operands | 800 (H6 unit) | 800 (array B: M5 y, M10) |
| Softmax: subtract, exp lookups, dividers | 2500 each | 250 (R) + 500 (L) |
| p ln p table | - | 4097 x 16 bit, 50 reads per cycle |
| Score / probability registers | 50 x 50 entries | 250 + 500 entries |

Linear units are unchanged (4 INT8 units per layer, as in the provided INT8 build).

**The multiplier sharing is explicit in the RTL.** The Monarch section contains exactly two
data multiplications: `arr_a_p[p] = arr_a_x[p] * arr_a_y[p]` and the same for array B, over
800 lanes each. One `always_comb` selects the operands of every lane from the current state
(the lane layout is documented in the code), and each step only adds up its own lanes. So the
attention engine has the same 800 + 800 multipliers as the original H2 and H6 units, and
fewer softmax units. After this change all 8 simulations pass again with identical results.

## 7. All configurations: accuracy and speed

| Attention | Linear layers | Heads per block | Model (checkpoint) | Accuracy | Latency (cycles) | Speed-up | Cycles / result |
|---|---|---|---|---|---|---|---|
| softmax | 16-bit | 4 (keep_all) | ViT_model | 99.46 % | 4311 | 1.00x | 719 |
| softmax | INT8 | 4 (keep_all) | ViT_model | 99.45 % | 2979 | 1.45x | 497 |
| softmax | 16-bit | 2 (balanced12) | ViT_model_ft_balanced12 | 98.86 % | 2475 | 1.74x | 413 |
| softmax | INT8 | 2 (balanced12) | ViT_model_ft_balanced12 | 98.84 % | 1587 | 2.72x | 265 |
| Monarch B = 5 | 16-bit | 4 (keep_all) | ViT_model_monarch_b5_t1_keep_all | 99.30 % | 2703 | 1.59x | 451 |
| Monarch B = 5 | INT8 | 4 (keep_all) | ViT_model_monarch_b5_t1_keep_all | 99.29 % | 1371 | 3.14x | 229 |
| Monarch B = 5 | 16-bit | 2 (balanced12) | ViT_model_monarch_b5_t1_balanced12 | 98.86 % | 1671 | 2.58x | 279 |
| **Monarch B = 5** | **INT8** | **2 (balanced12)** | **ViT_model_monarch_b5_t1_balanced12** | **98.84 %** | **783** | **5.51x** | **131** |

- Accuracy: `eval_fixed.py` on the 10,000 test images, bit-exact model of that hardware build.
- Latency, cycles / result: `run_sim.sh`, every row `RESULT: PASS` with that model's weights
  (logs `logs/sim_*.log`, Part 2 and Part 3 logs for the softmax rows).
- Speed-up: 4311 / latency. Every row is at or above the 98.5 % limit.

## 8. INT8 attention products: accuracy (float simulation of the rounding)

Idea: quantize the operands of Q·Kᵀ and P·V (or Monarch's M1, M5, M6, M10) to 8 bits. Under
the course rule (an 8-bit multiplier = 1/4 of a 16-bit one), each 800-lane 16-bit array becomes
3200 8-bit lanes, so those steps get about 4x faster.

Scheme (`int8_attention.py`): Q, K, V symmetric int8, one scale per (block, head), calibrated on
8 training batches; probabilities unsigned 8 bit (0..255); Monarch's mean keys and y reuse
the scales of K and V; the entropy term keeps the 12-bit probabilities. Results in
`int8_attention_results.csv`, log `logs/int8att_ptq.log`.

| Attention | Model | No rounding | INT8, 8-bit probs | INT8, 7-bit probs |
|---|---|---|---|---|
| softmax | ViT_model, keep_all | 99.46 % | 99.45 % | 99.48 % |
| softmax | ft_balanced12 | 98.84 % | 98.82 % | 98.82 % |
| Monarch B = 5 | monarch keep_all | 99.29 % | 99.29 % | 99.29 % |
| Monarch B = 5 | monarch balanced12 | 98.85 % | **98.84 %** | 98.83 % |

INT8 attention costs at most 0.02 points, with no retraining. Sanity check that the rounding is
really applied (Monarch balanced12): 4-bit operands and 16-level probabilities give 97.99 %,
3-bit and 4 levels give 61.82 %.

Not yet included: the INT8 linear layers at the same time (about 0.01-0.02 points in Part 3),
and the exact integer rounding of the golden model. Both still to be confirmed bit-exact.

Estimated cycles (formula, not measured), INT8 linear layers, balanced12:

| Design | Attention cycles per head | Latency | Speed-up |
|---|---|---|---|
| Monarch, 16-bit attention (now) | 36 | 783 | 5.51x |
| softmax, INT8 attention | 13 + 13 + 3 = 29 | ~699 | ~6.2x |
| Monarch, INT8 attention | 2 + 2 + 3 + 3 + 6 = 16 | ~543 | ~7.9x |

## 9. INT8 attention products in the golden model and the RTL (`+define+ATT_INT8`)

Integer scheme (`vit_fixed.FixedPointViT.monarch_attention_int8`, the same rounding as the INT8
linear layers):

| Step | Integer computation |
|---|---|
| Q, K, V to int8 (in H1) | `clip((x * m + 2^23) >> 24, -127, 127)`, one multiplier per (block, head) |
| R and L scores (M1, M6) | `(sum q8 * k8 (or al8) * sqk + 2^23) >> 24`, Q4.12 |
| probabilities to 8 bit | `(p * 255 + 2048) >> 12`, 0..255 (x255 = shift and subtract) |
| mean keys, y (M5) | `clip((sum r8 * k8 (or v8) * 65793 + 2^23) >> 24)`; 65793 = 2^16 + 2^8 + 1 |
| context (M10) | `sat16((sum l8 * y8 * sv + 2^23) >> 24)` |

Files: `calibrate_att8.py` (per-head scales from 8 training batches, with Monarch in the model),
`quant/att8_*.npz`, `quant/blockN/att8_mult.txt` (20 multipliers per block, read by
`vit_quant_memory.sv` and passed to each block through `vit_top.sv`), `--att8` in
`export_rtl_data.py` and `eval_fixed.py`; `run_sim.sh --int8 --monarch` picks the ATT_INT8 build
when the export has it.

RTL: the two attention arrays become 3200 int8 lanes each (= 800 + 800 16-bit lanes under the
course rule); M1, M5, M6, M10 process 4 positions or query blocks per cycle. Per kept head:
M1 2 + M2-M4 3 + M5 2 + M6 3 + M7-M9 3 + M10 3 = **16 cycles** (36 before, 103 originally).
Block occupancy on INT8: `33 + 29h`.

One bug found on the way: a part-select is unsigned in SystemVerilog, so `>>>` on it was a
logical shift and turned negative Q/K values into +127 (all 20 images mismatched, cycle counts
already right). Fixed with `$signed(...)`; the simulation then passed bit-exactly.

Accuracy (10,000 test images, golden model of the ATT_INT8 build):

| Model | Float | 16-bit | INT8 linear + INT8 attention |
|---|---|---|---|
| Monarch B = 5, balanced12 | 98.85 % | 98.86 % | **98.85 %** |
| Monarch B = 5, keep_all | 99.29 % | 99.30 % | 99.26 % |

Simulations (`run_monarch_sims.sh`, every build with its own trained model, all `RESULT: PASS`):

| Build | balanced12 | keep_all |
|---|---|---|
| INT8 linear + Monarch + INT8 attention | **543 / 91** | 891 / 149 |
| INT8 linear + Monarch | 783 / 131 | 1371 / 229 |
| 16-bit + Monarch | 1671 / 279 | 2703 / 451 |
| original INT8 | 1587 / 265 | 2979 / 497 |
| original 16-bit | 2475 / 413 | 4311 / 719 |

(latency / cycles between results)

### Resources of the ATT_INT8 attention engine (per block)

| | Original H2-H6 | ATT_INT8 Monarch |
|---|---|---|
| Attention multipliers | 800 + 800 (16 bit) | 3200 + 3200 (8 bit) = 800 + 800 16-bit equivalent |
| Softmax: subtract, exp lookups, dividers | 2500 each | 250 + 500 |
| p ln p table | - | 4097 x 16 bit, up to 200 reads per cycle |
| Rescaling multipliers (32-bit x small) | - | Q/K/V to int8 in H1: 192; scores: 200 (M1, M6); context: 320 (M10). Never more than 320 in one cycle |

The rescaling multipliers play the same role as the `x_mult` / `y_mult` multipliers of the INT8
linear units, which the course leaves out of the comparison; we list them anyway. The /255
steps use shifts and adds only.

## 10. Final comparison

| Attention | Linear | Heads | Accuracy | Latency | Speed-up | Cycles / result |
|---|---|---|---|---|---|---|
| softmax | 16-bit | 4 | 99.46 % | 4311 | 1.00x | 719 |
| softmax | INT8 | 2 (balanced12) | 98.84 % | 1587 | 2.72x | 265 |
| Monarch | INT8 | 2 (balanced12) | 98.84 % | 783 | 5.51x | 131 |
| Monarch + INT8 attention | INT8 | 4 | 99.26 % | 891 | 4.84x | 149 |
| **Monarch + INT8 attention** | **INT8** | **2 (balanced12)** | **98.85 %** | **543** | **7.94x** | **91** |

## 11. Comparison of all builds and ablation

All ten simulated builds. Every row is `RESULT: PASS` (bit-exact against the Python model), and
speed-up = 4311 / latency. "Heads" is the number of heads kept per block (2 = balanced12).

| # | Attention | Linear | Heads | Accuracy | Latency | Speed-up | Cycles / result |
|---|---|---|---|---|---|---|---|
| 1 | softmax | 16-bit | 4 | 99.46 % | 4311 | 1.00x | 719 |
| 2 | softmax | INT8 | 4 | 99.45 % | 2979 | 1.45x | 497 |
| 3 | softmax | 16-bit | 2 | 98.86 % | 2475 | 1.74x | 413 |
| 4 | softmax | INT8 | 2 | 98.84 % | 1587 | 2.72x | 265 |
| 5 | Monarch B = 5 | 16-bit | 4 | 99.30 % | 2703 | 1.59x | 451 |
| 6 | Monarch B = 5 | INT8 | 4 | 99.29 % | 1371 | 3.14x | 229 |
| 7 | Monarch B = 5 | 16-bit | 2 | 98.86 % | 1671 | 2.58x | 279 |
| 8 | Monarch B = 5 | INT8 | 2 | 98.84 % | 783 | 5.51x | 131 |
| 9 | Monarch + INT8 attention | INT8 | 4 | 99.26 % | 891 | 4.84x | 149 |
| **10** | **Monarch + INT8 attention** | **INT8** | **2** | **98.85 %** | **543** | **7.94x** | **91** |

### Leave-one-out from the final design (#10)

| Technique removed | Build | Latency | Slowdown | Accuracy |
|---|---|---|---|---|
| none | #10 | 543 | - | 98.85 % |
| INT8 attention products | #8 | 783 | 1.44x | 98.84 % |
| head pruning | #9 | 891 | 1.64x | 99.26 % |
| MonarchAttention (and so INT8 attention) | #4 | 1587 | 2.92x | 98.84 % |
| INT8 linear layers (INT8 attention needs them) | #7 | 1671 | 3.08x | 98.86 % |

### Gain of each technique in every context

| Technique | Pairs compared | Speed-up | Accuracy cost |
|---|---|---|---|
| INT8 linear layers | 1->2, 3->4, 5->6, 7->8 | 1.45x, 1.56x, 1.97x, 2.13x | 0.00 - 0.02 pt |
| Head pruning 4 -> 2 | 1->3, 2->4, 5->7, 6->8, 9->10 | 1.74x, 1.88x, 1.62x, 1.75x, 1.64x | 0.41 - 0.61 pt |
| MonarchAttention | 1->5, 2->6, 3->7, 4->8 | 1.59x, 2.17x, 1.48x, 2.03x | 0.16 pt (4 heads), 0.00 pt (2 heads) |
| INT8 attention products | 6->9, 8->10 | 1.54x, 1.44x | 0.03 pt (4 heads), -0.01 pt (2 heads) |

The gains are not independent. Per block the occupancy is `7 + 2L + h(A + L)` (A = attention
cycles per head), so INT8 linear layers make attention a larger share of the time and Monarch
pays more on INT8 (2.0-2.2x) than on 16-bit (1.5-1.6x), and the other way round. Head pruning
is the only technique with a real accuracy cost; the others cost at most 0.16 pt after
fine-tuning.

### Ablations still to run

1. **Fine-tuning on / off per step.** Known: Monarch without fine-tuning gives 83.85 %
   (balanced12) and 96.78 % (keep_all), against 98.85 % and 99.29 % after it (section 3).
   Missing: head pruning alone without fine-tuning, and INT8 attention PTQ against QAT
   (`int8_attention.py` supports both).
2. **Monarch block size B in hardware.** `2(B+M)+6` cycles with B·M = 50: 36 for B = 5 and
   B = 10, 60 for B = 2. B = 10 is no faster and loses accuracy (98.68 %), B = 2 is slower,
   so B = 5 is the best point.
3. **INT8 attention without Monarch** (softmax with int8 QK and PV), to show whether the gain
   depends on Monarch. Python accuracy and a cycle estimate are enough.
4. **Attention bit width 8 / 6 / 4 / 3.** Known: 4 bits 97.99 %, 3 bits 61.82 % (section 8).
   Adding 6 bits completes the curve.
5. **Heads per block 4 / 3 / 2 / 1** as an accuracy-against-latency curve.
6. **Statistical margin.** 98.85 % is 0.35 pt above the limit; on 10 000 test images one
   standard error is about 0.1 pt. Two or three fine-tuning seeds would confirm the margin.
