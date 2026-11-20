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
