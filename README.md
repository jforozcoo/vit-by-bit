<div align="center">

# ViT-by-Bit

### Accelerating a Vision Transformer in hardware

ELEC 515 course project, final report

[![Report](https://img.shields.io/badge/report-read_online-2547C9.svg)](https://jforozcoo.github.io/vit-by-bit/)
[![PDF](https://img.shields.io/badge/report-PDF-B83240.svg)](report/report.pdf)
[![Latency](https://img.shields.io/badge/latency-4%2C311_%E2%86%92_138_cycles-1E7B4F.svg)](#results)
[![Accuracy](https://img.shields.io/badge/MNIST-98.56%25-9CA3AD.svg)](#results)

**[Read the report](https://jforozcoo.github.io/vit-by-bit/)** &nbsp;•&nbsp;
**[PDF](report/report.pdf)** &nbsp;•&nbsp;
**[Results](#results)** &nbsp;•&nbsp;
**[What we did](#what-we-did)** &nbsp;•&nbsp;
**[Reproduce](#reproducing-the-results)** &nbsp;•&nbsp;
**[Build the report](#building-the-report)**

<img src="assets/latency-staircase.svg" alt="Clock cycles to classify one MNIST image: 4,311 for the provided design, 2,475 with two heads per block, 1,587 with INT8 linear layers, then 207, 183, 183, 165 and finally 138 cycles with the hardware redesign" width="100%" />

</div>

We started from a cycle-accurate SystemVerilog accelerator for a six-block Vision Transformer that
classifies MNIST digits, and studied how two compression techniques, **attention-head pruning**
and **INT8 quantization**, turn into clock cycles. We then redesigned the encoder datapath. The
final design classifies an image in **138 cycles instead of 4,311 (31.2× faster)** at **98.56 %**
test accuracy. It uses fewer multipliers than the provided design and matches its bit-exact golden
model on every simulated image.

## Results

| Design point | Accuracy | Latency (cycles) | Result interval (cycles) | Speed-up (latency) |
|:--|--:|--:|--:|--:|
| Provided 16-bit baseline | 99.46 % | 4,311 | 719 | 1.00× |
| `prune4`, fine-tuned (Part 2) | 99.38 % | 3,699 | 719 | 1.17× |
| INT8, per-channel scales (Part 3) | 99.45 % | 2,979 | 497 | 1.45× |
| INT8 + `balanced6`, fine-tuned (Part 3) | 99.28 % | 2,283 | 381 | 1.89× |
| **Final redesign (Part 4)** | **98.56 %** | **138** | **28** | **31.2×** |

Accuracy is measured with the bit-exact hardware model on all 10,000 MNIST test images. Cycle
counts come from RTL simulation, and every configuration passes it (`RESULT: PASS`). *Latency* is
the time from an image entering the empty accelerator to its result. The *result interval* is the
spacing of results when images arrive back to back.

## What we did

| Part | Topic | Main finding |
|:-:|:--|:--|
| [0](https://jforozcoo.github.io/vit-by-bit/#sec-part0) | Setup and baseline | Reproduced 99.46 %, a latency of 4,311 cycles and a result every 719 cycles. |
| [1](https://jforozcoo.github.io/vit-by-bit/#sec-part1) | The hardware | One encoder block takes $7 + 2L + h(L + 103)$ cycles (719 for the baseline). The six blocks and the final stage form a pipeline, so the slowest block sets the result interval. |
| [2](https://jforozcoo.github.io/vit-by-bit/#sec-part2) | Attention-head pruning | Each pruned head saves 153 cycles of latency wherever it is, but throughput only improves when the busiest block loses a head. Fine-tuned `balanced6` is 1.27× faster at 99.28 %. |
| [3](https://jforozcoo.github.io/vit-by-bit/#sec-part3) | INT8 quantization | INT8 linear layers cost no measurable accuracy but give only 1.45×, far below 4×, because 58 % of the cycles are spent outside the linear layers. With `balanced6`: 1.89×. |
| [4](https://jforozcoo.github.io/vit-by-bit/#sec-part4) | As fast as possible (bonus) | Seven steps, each removing the bottleneck left by the previous one (below). |

The Part 4 redesign, step by step (every block keeps two heads, `balanced12`):

| Step | Change | Latency | Result interval | Speed-up | Accuracy |
|:-:|:--|--:|--:|--:|--:|
| 0 | Provided 16-bit design, `keep_all` | 4,311 | 719 | 1.00× | 99.46 % |
| 1 | Balanced pruning (`balanced12`, fine-tuned) | 2,475 | 413 | 1.74× | 98.86 % |
| 2 | + INT8 linear layers (`LINEAR_INT8` build) | 1,587 | 265 | 2.72× | 98.84 % |
| 3 | + Shared multiplier pool | 207 | 35 | 20.8× | 98.84 % |
| 4 | + INT8 attention products | 183 | 31 | 23.6× | 98.82 % |
| 5 | + Power-of-two conversions (shifts) | 183 | 31 | 23.6× | 98.79 % |
| 6 | + Overlapping consecutive heads | 165 | 28 | 26.1× | 98.79 % |
| 7 | + Five encoder blocks (fine-tuned) | **138** | **28** | **31.2×** | **98.56 %** |

The largest gain, Step 3, comes from **utilization rather than more hardware**. In the provided
design every matrix product has its own multiplier array, and each array is busy only 5–38 % of
the time. We replaced them with one pool of 20,480 composable multiplier bricks that every state of
the encoder block shares. Details, the resource accounting and the alternative we explored
(MonarchAttention) are in [Part 4 of the report](https://jforozcoo.github.io/vit-by-bit/#sec-part4).

## Repository layout

```text
vit-by-bit/
├── report/                  final report (Quarto)
│   ├── report.qmd           source of the report
│   ├── report.pdf           rendered PDF
│   ├── report.html          rendered website (self-contained)
│   ├── figures/             figures, with draw.io sources
│   ├── theme.scss           website style
│   ├── preamble.tex         PDF style (with partials/ and filters/)
│   └── references.bib       bibliography (IEEE style, ieee.csl)
├── rtl/                     SystemVerilog accelerator (vit_top.sv, transformer_block_head_serial.sv, ...)
├── tb/                      testbench (tb_vit.sv)
├── python/                  model, bit-exact golden model, pruning, quantization, export, experiments
├── head_masks/              head masks (keep_all, pruneN, balanced6/12, concentrated6, 5-block masks)
├── checkpoint/              trained and fine-tuned models
├── docs/
│   ├── project-guide.md     the course's project guide: setup, tasks and command reference
│   └── drop_block/          the study that removes one encoder block (Step 7)
├── run_sim.sh               build and run the Verilator simulation
├── environment.yml          conda environment (vit-accel)
└── project_description.pdf  the project description
```

## Reproducing the results

Set up the conda environment and Verilator 5 as described in the
[project guide](docs/project-guide.md#part-0-setup-and-baseline-reproduction-10-):

```bash
conda env create -f environment.yml
conda activate vit-accel
```

`main` always builds the Part 4 multiplier pool, so its simulation reports the Part 4 cycle
counts. Parts 0–3 measure the provided serial RTL, kept as the tag `serial-design`; accuracy is
the same on both. Run Parts 0–3 in a second working copy:

```bash
git worktree add ../vit-by-bit-serial serial-design
cp head_masks/*.txt ../vit-by-bit-serial/head_masks/
rm ../vit-by-bit-serial/head_masks/b5_*.txt      # the 5-block masks belong to Part 4
cp checkpoint/*.pt ../vit-by-bit-serial/checkpoint/
cd ../vit-by-bit-serial

# Part 0: baseline (RESULT: PASS, latency_single_image = 4311 cycles)
python python/export_float_weights.py
python python/export_rtl_data.py --samples 20
python python/eval_fixed.py
./run_sim.sh

# Parts 2 and 3 through the experiment runner (logs and summary.csv in results/experiments/)
python python/experiment.py pruning --prune 4 --fine-tune
python python/experiment.py quantization --weights both
python python/experiment.py combined --mask prune4 --weights both
```

The final design (Part 4, Step 7: five blocks with two heads each) is rebuilt on `main`, from the
repository root. The fine-tuned checkpoints used in the report are in `checkpoint/`; skip the
`drop_block.py` line to reproduce the exact numbers (fine-tuning again gives slightly different
weights).

```bash
python python/drop_block.py ft --block 4 --config balanced12 --epochs 3   # run with VIT_BLOCKS unset
export VIT_BLOCKS=5
python python/export_float_weights.py --checkpoint ViT_model_drop4_balanced12.pt
python python/quantize_ptq.py --checkpoint ViT_model_drop4_balanced12.pt --out scales_b5_bal
python python/calibrate_att8.py --checkpoint ViT_model_drop4_balanced12.pt --mask b5_balanced12 --out att8_b5_bal
python python/export_rtl_data.py --samples 20 --int8 scales_b5_bal --att8 att8_b5_bal --shift-scales --cases b5_balanced12
./run_sim.sh --int8 --overlap b5_balanced12
python python/eval_fixed.py --case b5_balanced12 --int8 scales_b5_bal --att8 att8_b5_bal --shift-scales
```

Every command of the report, including Steps 3–6 of Part 4 (build options on `main`), is listed
in its [Appendix B](https://jforozcoo.github.io/vit-by-bit/#appendix-b-reproducing-the-results), and
[`docs/drop_block/`](docs/drop_block/README.md) has the block-removal study.

## Building the report

The report is written in [Quarto](https://quarto.org) (1.4 or later). The PDF needs XeLaTeX, for
example from TeX Live, which also provides the STIX Two and IBM Plex fonts it uses.

```bash
quarto render report/report.qmd             # website (report.html) and PDF
quarto render report/report.qmd --to pdf    # PDF only
```

The website is the official version of the report. On every push to `main` that changes
`report/` or `assets/`, the workflow
[`.github/workflows/publish-report.yml`](.github/workflows/publish-report.yml) renders
`report/report.qmd` with Quarto and publishes `report.html` (as `index.html`) and `report.pdf` to
GitHub Pages at <https://jforozcoo.github.io/vit-by-bit/>. Pull requests that change the report
are rendered too, without publishing.

## Team

Wanghley Soares Martins, Joaquin Orozco Orozco, Giovanni Sirtori, Shaharyar Ahmed Khan Tareen and
Wen-Yu Teng. The contribution of each member is listed in the
[report](https://jforozcoo.github.io/vit-by-bit/#contributions).
