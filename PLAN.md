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
- [ ] Push your logs, screenshots and figures to `team/<your-name>/` (note: `results/` is git-ignored, it's script output)
- [ ] Write your report section directly in the shared Quanta document (suggested by Wanghley)
- [ ] Review the final assembled report

## Where things live

- **Report:** the shared Quanta document. All writing happens there, not in this repo.
- **Code, results, logs, figures:** this repo.

## How we work in this repo

### Branches and Pull Requests

- Never push to `main`. Create a branch, push it, and open a Pull Request.
- Branch names: `<type>/<your-name>-<topic>`, e.g. `feat/kevin-balanced-masks`, `docs/sherry-part0-screenshots`.
- Every PR needs **one approval** from a teammate before it's merged. The author merges after approval.
- PRs are **squash-merged**, so the PR title becomes the commit on `main`. The PR title must follow Conventional Commits (below).
- Link the PR to your issue with `Closes #<n>` or `Refs #<n>` in the description.
- Keep PRs small and focused. Several small PRs are easier to review than one large one.
- Before pushing, pull the latest `main` into your branch (`git pull origin main`) and check that the simulation still runs.

### Conventional Commits

Format: `<type>(<optional scope>): <short summary in imperative mood>`

| Type       | Use for |
|------------|---------|
| `feat`     | New functionality (RTL, scripts, masks) |
| `fix`      | Bug fixes |
| `docs`     | Plan, README, notes |
| `test`     | Testbenches and test scripts |
| `refactor` | Code changes that don't change behaviour |
| `perf`     | Latency or throughput improvements |
| `chore`    | Housekeeping: `.gitignore`, environment, repo settings |
| `data`     | Logs, figures and results added under `team/` |

Suggested scopes: `rtl`, `tb`, `python`, `prune`, `quant`, `plan`.

Examples:
```
feat(prune): add custom balanced head mask
fix(rtl): correct softmax accumulator width
data(quant): add per-channel vs per-tensor accuracy logs
docs(plan): add Quanta link
```

### What not to commit

- Generated files: `obj_dir/`, `weights/`, `weights_float/`, `results/` (already in `.gitignore`).
- Large files (more than ~10 MB). Share them through the Quanta document or a drive link instead.
- Secrets and personal tokens.
