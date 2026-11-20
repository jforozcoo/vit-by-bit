# Part 1: Understanding the hardware (notes)

Diagrams: [top_level.svg](top_level.svg), [encoder_block.svg](encoder_block.svg).

## 1. Verilog in 6 ideas (examples from this project)

1. **`module` = a chip with pins.** Ports are its inputs and outputs. Using a module inside
   another is *instantiating* it. `vit_top.sv` instantiates 6 `transformer_block_head_serial`
   and 1 `final_stage`.
2. **`generate for` = copy the hardware N times** (not a loop in time). In `vit_top.sv` it
   builds 6 physical blocks and wires the output of block `bi` to the input of block `bi+1`.
3. **`always_comb` = pure logic, no memory.** The outputs follow the inputs at once. `for` loops
   inside are unrolled into parallel hardware: in `linear_row_unit.sv` the loops over `j`
   (outputs) and `d` (inputs) become 16 x 64 = 1024 multipliers working at the same time, so one
   token row takes one cycle.
4. **`always_ff @(posedge clk)` = registers.** They capture new values on each rising clock
   edge; `<=` means "update on the edge". Every `*_r` signal (`norm1_r`, `q_h_r`, `fc1_r`, ...)
   is a register holding an intermediate result between steps.
5. **State machine = `case (state)` inside `always_ff`.** One step per cycle, then on to the
   next state. Token-serial states loop with the counter `tok` until all 50 tokens are done.
6. **`` `define `` / `` `ifdef `` = compile-time options.** `fixed_params.vh` sets
   `LIN_UNITS = 4` when compiled with `LINEAR_INT8`, otherwise 1. It's chosen at build time.

Also:
- **Q4.12** = signed 16-bit number, value = integer / 4096 (4096 = 1.0), range [-8, 8).
- **`_flat` buses:** a whole matrix packed into one wide vector, row-major. A 50 x 64 matrix is
  51,200 bits. `` `ELEM(bus, i) `` selects one 16-bit element.
- **valid/ready handshake:** the sender raises `valid`, the receiver raises `ready`; data moves
  in the cycle when both are 1.

## 2. Top level (`rtl/vit_top.sv`)

- Chain: Block 1 -> ... -> Block 6 -> Final stage, connected with valid/ready.
- **Weights aren't streamed.** `vit_weight_memory` (16-bit, from `weights/`) and
  `vit_quant_memory` (INT8, from `quant/`) load files at the start of the simulation, so we
  draw them as ROMs. Each block gets its own slice (`wq_flat[bi]`, ...).
- **Head mask** is a configuration input: one 4-bit row per block (`head_mask[bi]`), sampled
  when the block accepts an image.
- **One image per stage.** `in_ready` is high only in `S_IDLE`; a block holds its result in
  `S_DONE` until the next stage takes it. Up to 7 images in flight: a pipeline.
- **Input:** the image already turned into 50 tokens x 64 values (49 patches + CLS token). The
  patch embedding is computed outside the hardware.
- **Final stage** (`final_stage.sv`): encoder LayerNorm -> model LayerNorm -> classifier on the
  CLS token (10 logits + argmax). 3 cycles.

## 3. Inside one encoder block (`rtl/transformer_block_head_serial.sv`)

Pre-norm block: `x = x + Attention(LN1(x))`, `out = x + FC2(GELU(FC1(LN2(x))))`. There is no
output projection after attention.

Register path:

```
x_r -> norm1_r -> [ q_h_r, k_h_r, v_h_r -> score_h_r -> centered_h_r
                    -> exp_h_r, sum_exp_h_r -> prob_h_r -> ctx_r (16 channels of head h) ]
    -> att_out_r -> norm2_r -> fc1_r -> gelu_r -> fc2_r -> y_r
```

| State | Computes | Unit | Cycles |
|---|---|---|---|
| IDLE | accept image, sample mask | - | 1 |
| LN1 | LayerNorm 1 (whole matrix) | `norm_stage_50x64` | 1 |
| H1 | Q_h, K_h, V_h (16 channels of head h) | 3 x `linear_row_unit` per LIN_UNIT | L |
| H2 | S_h = Q_h K_h^T / 4, one query row per cycle | 50 x 16 multipliers | 50 |
| H3 | subtract the row max | comparators | 1 |
| H4 | exp lookup + row sums | `exp_lut` | 1 |
| H5 | divide -> probabilities P_h | dividers | 1 |
| H6 | context_h = P_h V_h, one row per cycle | 16 x 50 multipliers | 50 |
| RES1 | x + context | `residual_add_50x64` | 1 |
| LN2 | LayerNorm 2 | `norm_stage_50x64` | 1 |
| FC1 | 64 -> 128 | `linear_row_unit` x LIN_UNITS | L |
| GELU | GELU lookup | `gelu_stage_50x128` | 1 |
| FC2 | 128 -> 64 | `linear_row_unit` x LIN_UNITS | L |
| RES2 | residual 2 | `residual_add_50x64` | 1 |
| DONE | hold y until the next stage takes it | - | 1 (or more) |

L = ceil(50 / LIN_UNITS) = 50 (16-bit build) or 13 (INT8 build). H1-H6 repeat once per kept
head.

### Compression hooks

- **Head mask:** `next_kept_head()` selects the next head with mask bit 1. A pruned head is never
  visited: 0 cycles, and its 16 channels in `ctx_r` stay 0 (`ctx_r` is cleared on accept). With
  all heads pruned, LN1 goes straight to RES1.
- **`LINEAR_INT8`:** changes only the linear layers (Q, K, V, FC1, FC2):
  - input converted to int8: `x_q = clip((x * x_mult + 2^23) >> 24, -127, 127)`;
  - 8 x 8-bit multiplies into an integer accumulator;
  - rescale with the per-channel `y_mult`, add the 16-bit bias, saturate back to Q4.12;
  - 4 copies of each unit, so L = 13.

  Q·K^T, P·V, LayerNorm, softmax, GELU and the classifier stay the same.
  16-bit build: Q4.12 x Q4.12 into a Q8.24 accumulator; Q and K keep the full Q8.24 sums for
  Q·K^T.

## 4. Answers

### Cycles per block and image

```
occupancy = 7 + 2L + kept_heads x (103 + L)
```

- **7** = the 7 single-cycle states IDLE, LN1, RES1, LN2, GELU, RES2, DONE
- **2L** = FC1 + FC2
- **103 + L** per kept head = H1 (L) + H2 (50) + H3 + H4 + H5 (3) + H6 (50)

| Build | L | Formula | 4 heads |
|---|---|---|---|
| 16-bit | 50 | 107 + 153 x kept_heads | 719 |
| INT8 | 13 | 33 + 116 x kept_heads | 497 |

### Latency of one image: 4311 cycles

```
latency = sum over the 6 blocks of (occupancy - 1) + 3 = 6 x (719 - 1) + 3 = 4311
```

- **-1:** the cycle where block k is in `DONE` (`out_valid = 1`) is the same cycle where block
  k+1, in `IDLE` (`in_ready = 1`), accepts the image. Both handshakes happen on the same clock
  edge, so the handoff cycle overlaps and each block adds only 718 cycles to an image's path.
- **+3:** the final stage needs ENC, MOD, CLS (3 cycles) before `out_valid` is high.

### Why a new image can enter before the previous one leaves, and what limits throughput

Each block holds only one image and goes back to `IDLE` as soon as it hands its image to the
next stage, so it can take the next image while the later blocks keep working on the earlier
ones (pipelining, up to 7 images in flight). A stage can't take a new image until it has handed
off the current one, so the **slowest block** sets the pace:

```
cycles_between_results = max over the blocks of occupancy = 719 (all blocks equal)
```

Measured in Part 0: `latency_single_image = 4311`, `cycles_between_results = 719.0`.

## 5. Predictions to check in Parts 2-3

- **Pruning (16-bit):** each pruned head saves 153 cycles of latency, wherever it is. Throughput
  improves only if the head removed belongs to the block with the most kept heads, so balanced
  masks matter. Example: one head pruned in every block -> occupancy 566, latency
  6 x 565 + 3 = 3393, throughput 566.
- **INT8:** occupancy 497, latency 6 x 496 + 3 = 2979 (1.45x, not 4x). Only H1, FC1 and FC2
  shrink (50 -> 13). H2 + H6 (100 cycles per head, 400 of the 719) aren't quantized and still
  use a single unit.
