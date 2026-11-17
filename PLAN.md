# Work Plan

Each of us completes **Parts 0–3** on our own, so everyone understands and can reproduce the whole project.
Each person also owns one section of the shared report.

## Report ownership

| Owner     | Section | Deliverables |
|-----------|---------|--------------|
| Sherry    | Intro, Part 0, assembly, conclusion | Introduction; Part 0 baseline summary and screenshots; final report assembly; conclusion |
| Wanghley  | Block diagrams | Top-level accelerator and encoder block diagrams, with captions on data flow and the pruning and INT8 hooks |
| Joaquin   | Part 1: timing | Cycle-count answers; timing analysis, including pipeline bottlenecks; how pruning affects latency and throughput; why INT8 is faster |
| Kevin     | Part 2: pruning | Methodology; head importance; custom balanced masks; accuracy curves; mask comparison tables; accuracy vs. latency plots; fine-tuning results (if included) |
| Giovanni  | Part 3: quantization | PTQ and calibration; per-channel vs. per-tensor accuracy; 16-bit vs. INT8 performance, with and without pruning |

## Everyone

- [ ] Complete Parts 0–3 on your own
- [ ] Push your results and logs to `results/<your-name>/`
- [ ] Write your report section directly in the shared Quanta document (suggested by Wanghley)
- [ ] Review the final assembled report

## Where things live

- **Report:** the shared Quanta document. All writing happens there, not in this repo.
- **Code, results, logs, figures:** this repo.

## How we work in this repo

- Work on your own branch (`git checkout -b <your-name>`) and open a Pull Request to `main`.
- Each owner has a GitHub Issue for their section. Use it to post progress and questions.
- Don't commit large generated files (`obj_dir/`, big checkpoints).
