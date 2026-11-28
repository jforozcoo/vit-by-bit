#!/usr/bin/env python3
"""Run ELEC 415/515 ViT Part 2 and package results for review.

Put this file beside run_sim.sh. In the course conda environment, run:
    python run_part2.py
    python run_part2.py --finetune

Default: all 24 heads' importance and the complete PyTorch pruning curve;
Q4.12 + RTL tests for 0, 2, 4, 6, 8, 12 pruned heads and two custom masks.
Each Q4.12 evaluation uses 10,000 images; each RTL run uses 20 images.
No extra Python dependencies beyond the course environment are required.
The runner does not implement or replace the student's TODOs.
"""

import argparse
import ast
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime


VERSION = "1.0"
BLOCKS, HEADS = 6, 4
FIELDS = [
    "case", "phase", "checkpoint", "checkpoint_sha256", "mask_file", "pruned_heads",
    *["kept_heads_block_" + str(i) for i in range(1, 7)],
    "eval_samples", "float_accuracy_percent", "q4_12_accuracy_percent", "rtl_samples",
    "rtl_result", "golden_mismatch_count", "golden_logits_max_abs_diff", "duplicate_results",
    "latency_single_image_cycles", "cycles_between_results", "predicted_latency_cycles",
    "predicted_cycles_between_results", "cycle_formula_check", "latency_speedup",
    "throughput_speedup", "status", "error", "eval_log", "rtl_log",
]


class StepError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_mask(path):
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) != BLOCKS or any(len(row) != HEADS for row in rows):
        raise StepError("Mask must have exactly 6 rows x 4 columns: " + str(path))
    if any(value not in ("0", "1") for row in rows for value in row):
        raise StepError("Mask entries must be 0 or 1: " + str(path))
    return [[int(v) for v in row] for row in rows]


def write_mask(path, mask):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(" ".join(map(str, row)) + "\n" for row in mask), encoding="utf-8")


def read_ranking(importance_file, curve_file):
    with Path(importance_file).open(newline="", encoding="utf-8-sig") as f:
        importance = list(csv.DictReader(f))
    scores, raw = {}, {}
    for row in importance:
        key = (int(row["block"]) - 1, int(row["head"]))
        if key in scores:
            raise StepError("Duplicate head in head_importance.csv")
        scores[key], raw[key] = float(row["normalized_importance"]), float(row["raw_importance"])
    expected = {(b, h) for b in range(BLOCKS) for h in range(HEADS)}
    if set(scores) != expected:
        raise StepError("head_importance.csv must contain all 24 distinct heads")
    if any(not math.isfinite(x) or x < 0 for x in [*scores.values(), *raw.values()]):
        raise StepError("Importance scores must be finite and nonnegative; check TODO 1/2")
    for b in range(BLOCKS):
        norm = math.sqrt(sum(scores[b, h] ** 2 for h in range(HEADS)))
        zero_row = norm == 0 and all(raw[b, h] == 0 for h in range(HEADS))
        if not (abs(norm - 1.0) < 1e-4 or zero_row):
            raise StepError("Block %d is not L2-normalized; check TODO 2" % (b + 1))
    if not any(raw.values()):
        raise StepError("All raw importance scores are zero; check the gradient in TODO 1")
    with Path(curve_file).open(newline="", encoding="utf-8-sig") as f:
        curve = list(csv.DictReader(f))
    if len(curve) != 25 or [int(row["masked_heads"]) for row in curve] != list(range(25)):
        raise StepError("Expected the complete 0..24-head pruning curve")
    if any(not math.isfinite(float(row["test_acc"])) or not 0 <= float(row["test_acc"]) <= 1 for row in curve):
        raise StepError("Invalid test accuracy in head_pruning.csv")
    # Use the actual recorded pruning order. Re-sorting the rounded CSV scores can
    # change ties relative to the full-precision ranking used by head_pruning.py.
    ranking = [(int(row["block"]) - 1, int(row["head"])) for row in curve[1:]]
    if len(set(ranking)) != 24 or set(ranking) != expected:
        raise StepError("Pruning curve does not visit each head exactly once; check TODO 3")
    if any(scores[ranking[i]] > scores[ranking[i + 1]] + 2e-6 for i in range(23)):
        raise StepError("Heads are not ranked from least to most important; check TODO 3")
    return scores, ranking, curve


def required_number(text, pattern, name, kind=float):
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise StepError("Missing %s in output; inspect the corresponding log" % name)
    result = kind(match.group(1))
    if not math.isfinite(result):
        raise StepError("Non-finite " + name)
    return result


def parse_eval(text, expected_case, expected_samples, digest):
    if digest[:12] not in text:
        raise StepError("Accuracy log does not identify the expected checkpoint hash")
    match = re.search(r"^case=(\S+) samples=(\d+)\s*$", text, re.MULTILINE)
    if not match or match.group(1) != expected_case or int(match.group(2)) != expected_samples:
        raise StepError("Accuracy output identifies a different mask or sample count")
    values = {
        "float_accuracy_percent": required_number(text, r"^float accuracy\s*:\s*([\d.]+)%", "float accuracy"),
        "q4_12_accuracy_percent": required_number(text, r"^Q4\.12\s+accuracy\s*:\s*([\d.]+)%", "Q4.12 accuracy"),
    }
    if any(not 0 <= x <= 100 for x in values.values()):
        raise StepError("Accuracy percentage outside [0, 100]")
    return values


def parse_sim(text, expected_case, expected_samples, digest):
    if digest[:12] not in text:
        raise StepError("RTL log does not identify the expected checkpoint hash")
    case = re.search(r"^case\s*=\s*(\S+)\s+images\s*=\s*(\d+)", text, re.MULTILINE)
    if not case or case.group(1) != expected_case or int(case.group(2)) != expected_samples:
        raise StepError("RTL output identifies a different mask or sample count")
    received = re.search(r"^received_images\s*=\s*(\d+)\s*/\s*(\d+)", text, re.MULTILINE)
    if not received or tuple(map(int, received.groups())) != (expected_samples, expected_samples):
        raise StepError("RTL did not receive every exported image")
    values = {"rtl_result": "PASS" if re.search(r"^RESULT: PASS\b", text, re.MULTILINE) else "FAIL"}
    for key in ("golden_mismatch_count", "golden_logits_max_abs_diff", "duplicate_results"):
        values[key] = required_number(text, r"^" + key + r"\s*=\s*(\d+)", key, int)
    values["latency_single_image_cycles"] = required_number(
        text, r"^latency_single_image\s*=\s*(\d+)", "latency", int)
    values["cycles_between_results"] = required_number(
        text, r"^cycles_between_results\s*=\s*([\d.]+)", "result interval")
    if values["rtl_result"] != "PASS" or any(values[k] != 0 for k in
            ("golden_mismatch_count", "golden_logits_max_abs_diff", "duplicate_results")):
        raise StepError("RTL comparison failed; inspect the RTL log")
    if values["latency_single_image_cycles"] <= 0 or values["cycles_between_results"] <= 0:
        raise StepError("Invalid cycle count")
    return values


def plot_svg(path, title, xlabel, ylabel, points, connect=False):
    """A dependency-free, standalone SVG plot of measured data."""
    if not points:
        return
    width, height, left, top, pw, ph = 1160, 520, 85, 65, 650, 365
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    xmin, xmax = min(xs), max(xs)
    if xmin == xmax:
        xmin, xmax = xmin - 1, xmax + 1
    pad = (xmax - xmin) * 0.06
    xmin, xmax = xmin - pad, xmax + pad
    ymin, ymax = max(0, min(ys) - 1), min(100, max(ys) + 1)
    if ymax - ymin < 1:
        ymin, ymax = max(0, ymin - 1), min(100, ymax + 1)
    xy = lambda x, y: (left + (x - xmin) / (xmax - xmin) * pw, top + ph - (y - ymin) / (ymax - ymin) * ph)
    esc = html.escape
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Arial,sans-serif" fill="#172b4d">',
                f'<text x="{left}" y="30" font-size="20" font-weight="bold">{esc(title)}</text>']
    for i in range(6):
        x = left + pw * i / 5
        y = top + ph * i / 5
        elements += [f'<path d="M{x:.1f},{top} V{top + ph} M{left},{y:.1f} H{left + pw}" stroke="#e6eaf0"/>',
                     f'<text x="{x:.1f}" y="{top + ph + 23}" text-anchor="middle" font-size="12">{xmin + (xmax - xmin) * i / 5:.1f}</text>',
                     f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12">{ymax - (ymax - ymin) * i / 5:.2f}</text>']
    if connect:
        coords = " ".join("%.2f,%.2f" % xy(p[0], p[1]) for p in points)
        elements.append(f'<polyline points="{coords}" fill="none" stroke="#2463b5" stroke-width="2"/>')
    for i, (x, y, label, phase) in enumerate(points, 1):
        px, py = xy(x, y)
        color = "#d26920" if phase == "after_finetune" else "#2463b5"
        elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" fill="{color}"><title>{esc(label)}: {x}, {y}%</title></circle>')
        if not connect:
            elements.append(f'<text x="{px + 6:.2f}" y="{py - 6:.2f}" font-size="11">{i}</text>')
            elements.append(f'<text x="770" y="{75 + (i - 1) * 16}" font-size="12" fill="{color}">{i}. {esc(label)}</text>')
    elements += [f'<text x="{left + pw / 2}" y="485" text-anchor="middle" font-size="14">{esc(xlabel)}</text>',
                 f'<text transform="translate(22,{top + ph / 2}) rotate(-90)" text-anchor="middle" font-size="14">{esc(ylabel)}</text>',
                 '</g></svg>']
    # Allow the legend to grow for --all-masks without clipping any entries.
    full_height = max(height, 105 + len(points) * 16) if not connect else height
    elements[0] = elements[0].replace(f'height="{height}"', f'height="{full_height}"').replace(
        f'viewBox="0 0 {width} {height}"', f'viewBox="0 0 {width} {full_height}"')
    Path(path).write_text("\n".join(elements), encoding="utf-8")


def importance_svg(path, scores):
    esc = html.escape
    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="440" viewBox="0 0 740 440">',
             '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Arial,sans-serif" fill="#172b4d">',
             '<text x="30" y="32" font-size="20" font-weight="bold">Normalized head importance (L2 within each block)</text>']
    for h in range(4):
        items.append(f'<text x="{200 + h * 130}" y="75" text-anchor="middle">Head {h}</text>')
    for b in range(6):
        items.append(f'<text x="35" y="{116 + b * 48}">Block {b + 1}</text>')
        for h in range(4):
            value = scores[b, h]
            r, g, blue = int(245 - 200 * value), int(249 - 143 * value), int(255 - 85 * value)
            items.append(f'<rect x="{145 + h * 130}" y="{90 + b * 48}" width="120" height="42" rx="4" fill="rgb({r},{g},{blue})"/>')
            items.append(f'<text x="{205 + h * 130}" y="{116 + b * 48}" text-anchor="middle" fill="{"white" if value > .65 else "#172b4d"}">{esc(format(value, ".6f"))}</text>')
    items += ['<text x="30" y="410" font-size="13">Smaller score = pruned earlier by the global ranking.</text>', '</g></svg>']
    Path(path).write_text("\n".join(items), encoding="utf-8")


class Part2Runner:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.project).expanduser().resolve()
        self.tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.out = self.root / "results" / ("part2_batch_" + self.tag)
        self.out.mkdir(parents=True, exist_ok=False)
        for folder in ("logs", "masks", "plots", "source", "checkpoints", "export_notes", "previous_outputs"):
            (self.out / folder).mkdir()
        self.rows, self.commands, self.cases, self.warnings = [], [], [], []
        self.curve, self.scores = [], {}
        self.base_checkpoint, self.base_digest = None, None
        self.restore_needed = False
        self.state = {"runner_version": VERSION, "started_at": datetime.now().astimezone().isoformat(),
                      "status": "RUNNING", "project": str(self.root), "python": sys.executable,
                      "arguments": vars(args), "warnings": self.warnings}
        self.master = (self.out / "batch.log").open("w", encoding="utf-8", buffering=1)

    def say(self, message):
        print(message, flush=True)
        self.master.write(message + "\n")

    def command(self, label, argv):
        log_path = self.out / "logs" / (label + ".log")
        self.say("\n>>> " + shlex.join(map(str, argv)))
        self.say("Log: " + str(log_path))
        started = time.monotonic()
        record = {"step": label, "argv": list(map(str, argv)), "log": str(log_path.relative_to(self.out))}
        self.commands.append(record)
        chunks, messages = [], queue.Queue()
        proc = None
        try:
            with log_path.open("w", encoding="utf-8", buffering=1) as log:
                log.write("COMMAND: " + shlex.join(map(str, argv)) + "\n\n")
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(list(map(str, argv)), cwd=self.root, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1,
                                        start_new_session=(os.name == "posix"))

                def reader():
                    try:
                        for line in proc.stdout:
                            messages.put(line)
                    finally:
                        messages.put(None)

                threading.Thread(target=reader, daemon=True).start()
                heartbeat = time.monotonic()
                while True:
                    try:
                        line = messages.get(timeout=1)
                    except queue.Empty:
                        if time.monotonic() - heartbeat >= 30:
                            self.say("[still running: %s, %.0f seconds]" % (label, time.monotonic() - started))
                            heartbeat = time.monotonic()
                        continue
                    if line is None:
                        break
                    log.write(line)
                    self.master.write(line)
                    print(line, end="", flush=True)
                    chunks.append(line)
                record["returncode"] = proc.wait()
                if record["returncode"]:
                    raise StepError("%s failed (exit %d); see %s" % (label, record["returncode"], log_path.name))
        except BaseException:
            if proc is not None and proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()
            raise
        finally:
            record["seconds"] = round(time.monotonic() - started, 3)
            if proc is not None:
                record["returncode"] = proc.returncode
                if proc.stdout:
                    proc.stdout.close()
            write_json(self.out / "commands.json", self.commands)
        return "".join(chunks)

    def py(self, label, script, *arguments):
        return self.command(label, [sys.executable, "-u", "python/" + script, *map(str, arguments)])

    def preflight(self):
        if os.name != "posix":
            raise StepError("Run this script inside Ubuntu/WSL, after conda activate vit-accel")
        required = ["run_sim.sh", "python/head_pruning.py", "python/finetune.py", "python/model.py",
                    "python/export_float_weights.py", "python/export_rtl_data.py", "python/eval_fixed.py",
                    "rtl/vit_top.sv", "tb/tb_vit.sv"]
        for rel in required:
            if not (self.root / rel).is_file():
                raise StepError("Missing %s. Put run_part2.py beside run_sim.sh or use --project PATH" % rel)
        tree = ast.parse((self.root / "python/head_pruning.py").read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                if isinstance(node.exc.func, ast.Name) and node.exc.func.id == "NotImplementedError":
                    raise StepError("head_pruning.py still raises NotImplementedError at line %d; finish all 3 TODOs" % node.lineno)
        cp = Path(self.args.checkpoint).expanduser()
        candidates = [cp, cp.with_suffix(".pt")] if cp.is_absolute() else [
            self.root / "checkpoint" / cp, self.root / "checkpoint" / (str(cp) + ".pt"),
            self.root / cp, self.root / (str(cp) + ".pt")]
        self.base_checkpoint = next((p.resolve() for p in candidates if p.is_file()), None)
        if self.base_checkpoint is None:
            raise StepError("Checkpoint not found: " + self.args.checkpoint)
        self.base_digest = sha256(self.base_checkpoint)
        if not shutil.which("bash") or not shutil.which("verilator"):
            raise StepError("bash/verilator not found. Run: conda activate vit-accel")
        self.command("environment", [sys.executable, "-c",
            "import sys,torch,torchvision,numpy; "
            "print('Python:',sys.version); print('Executable:',sys.executable); "
            "print('PyTorch:',torch.__version__); print('torchvision:',torchvision.__version__); "
            "print('NumPy:',numpy.__version__); print('CUDA available:',torch.cuda.is_available())"])
        self.command("verilator_version", ["verilator", "--version"])
        self.state.update({"checkpoint": str(self.base_checkpoint), "checkpoint_sha256": self.base_digest,
                           "platform": platform.platform(), "full_10000_image_accuracy": self.args.eval_samples == 10000})

    def snapshot(self):
        for rel in ("python", "rtl", "tb"):
            for p in sorted((self.root / rel).iterdir()):
                if p.is_file() and p.suffix in (".py", ".sv", ".v", ".vh"):
                    dest = self.out / "source" / rel / p.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
        for name in ("run_sim.sh", "README.md", "environment.yml"):
            if (self.root / name).is_file():
                shutil.copy2(self.root / name, self.out / "source" / name)
        shutil.copy2(Path(__file__), self.out / "source" / "run_part2.py")
        shutil.copy2(self.base_checkpoint, self.out / "checkpoints" / "baseline.pt")
        for rel in ("results/head_importance.csv", "results/head_pruning.csv", "head_masks/prune4.txt"):
            if (self.root / rel).is_file():
                shutil.copy2(self.root / rel, self.out / "previous_outputs" / Path(rel).name)

    def add_case(self, label, mask, design):
        if any(c["label"] == label for c in self.cases):
            raise StepError("Duplicate case label: " + label)
        name = "p2_" + self.tag + "_" + label
        target = self.root / "head_masks" / (name + ".txt")
        write_mask(target, mask)
        shutil.copy2(target, self.out / "masks" / (label + ".txt"))
        self.cases.append({"label": label, "name": name, "mask": mask, "path": str(target),
                           "sha256": sha256(target), "design": design})

    def create_cases(self, ranking):
        counts = set(range(25)) if self.args.all_masks else set(self.args.prune_counts)
        counts.add(0)
        if self.args.finetune:
            for label in self.args.ft_cases:
                match = re.fullmatch(r"prune(\d+)", label)
                if match:
                    counts.add(int(match.group(1)))
        for n in sorted(counts):
            if not 0 <= n <= 24:
                raise StepError("Pruned-head counts must be between 0 and 24")
            mask = [[1] * HEADS for _ in range(BLOCKS)]
            for b, h in ranking[:n]:
                mask[b][h] = 0
            self.add_case("keep_all" if n == 0 else "prune%d" % n, mask, "First %d heads in the recorded global ranking" % n)
        balanced = [[1] * HEADS for _ in range(BLOCKS)]
        for b in range(BLOCKS):
            balanced[b][min(range(HEADS), key=lambda h: (self.scores[b, h], h))] = 0
        self.add_case("balanced6", balanced, "Custom rule: prune the lowest-scoring head in EACH block (one per block)")
        concentrated = [[1] * HEADS for _ in range(BLOCKS)]
        first = min(range(BLOCKS), key=lambda b: (sum(self.scores[b, h] for h in range(HEADS)), b))
        concentrated[first] = [0] * HEADS
        ordered = {b: sorted(range(HEADS), key=lambda h: (self.scores[b, h], h)) for b in range(BLOCKS)}
        second = min((b for b in range(BLOCKS) if b != first),
                     key=lambda b: (sum(self.scores[b, h] for h in ordered[b][:2]), b))
        for h in ordered[second][:2]:
            concentrated[second][h] = 0
        self.add_case("concentrated6", concentrated, "Custom rule: prune all 4 in the block with smallest score sum, then the lowest 2 in another block with smallest pair sum")
        for item in self.args.extra_masks:
            path = Path(item).expanduser()
            if not path.is_absolute():
                direct = self.root / path
                path = direct if direct.is_file() else self.root / "head_masks" / path.name
            if not path.is_file() and path.suffix != ".txt":
                path = path.with_name(path.name + ".txt")
            label = "custom_" + re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)
            self.add_case(label, read_mask(path), "User-provided mask: " + str(path))
        if self.args.finetune:
            known = {c["label"] for c in self.cases}
            missing = set(self.args.ft_cases) - known
            if missing:
                raise StepError("Unknown --ft-cases: " + ", ".join(sorted(missing)))
        write_json(self.out / "cases.json", self.cases)

    def export(self, checkpoint, cases, label):
        digest = sha256(checkpoint)
        self.py(label + "_export_weights", "export_float_weights.py", "--checkpoint", checkpoint)
        self.py(label + "_export_rtl", "export_rtl_data.py", "--samples", self.args.rtl_samples,
                "--cases", *[c["name"] for c in cases])
        for rel in ("weights_float/source.txt", "data/source.txt"):
            note = (self.root / rel).read_text(encoding="utf-8")
            if digest[:12] not in note:
                raise StepError("Export does not identify the selected checkpoint: " + rel)
            (self.out / "export_notes" / (label + "_" + rel.replace("/", "_"))).write_text(note, encoding="utf-8")
        return digest

    def save_summary(self):
        baseline = next((r for r in self.rows if r["case"] == "keep_all" and r["phase"] == "before_finetune"), {})
        for row in self.rows:
            for metric, field in (("latency_single_image_cycles", "latency_speedup"),
                                  ("cycles_between_results", "throughput_speedup")):
                if baseline.get(metric) and row.get(metric):
                    row[field] = round(baseline[metric] / row[metric], 6)
        write_csv(self.out / "summary.csv", self.rows, FIELDS)
        write_json(self.out / "summary.json", self.rows)

    def measure(self, case, phase, checkpoint, digest):
        if sha256(case["path"]) != case["sha256"]:
            raise StepError("Mask changed while batch was running: " + case["path"])
        kept = list(map(sum, case["mask"]))
        occupancy = [107 + 153 * h for h in kept]
        row = {"case": case["label"], "phase": phase, "checkpoint": str(checkpoint),
               "checkpoint_sha256": digest, "mask_file": "masks/" + case["label"] + ".txt",
               "pruned_heads": 24 - sum(kept), "eval_samples": self.args.eval_samples,
               "rtl_samples": self.args.rtl_samples, "status": "RUNNING", "error": "",
               "predicted_latency_cycles": sum(c - 1 for c in occupancy) + 3,
               "predicted_cycles_between_results": max(occupancy)}
        row.update({"kept_heads_block_%d" % (b + 1): h for b, h in enumerate(kept)})
        self.rows.append(row)
        self.save_summary()
        label = phase + "_" + case["label"]
        errors = []
        row["eval_log"], row["rtl_log"] = "logs/" + label + "_eval.log", "logs/" + label + "_rtl.log"
        try:
            text = self.py(label + "_eval", "eval_fixed.py", "--case", case["name"], "--samples", self.args.eval_samples)
            row.update(parse_eval(text, case["name"], self.args.eval_samples, digest))
        except Exception as exc:
            errors.append(str(exc))
            self.say("[accuracy ERROR] " + str(exc))
        self.save_summary()
        try:
            text = self.command(label + "_rtl", ["bash", str(self.root / "run_sim.sh"), case["name"]])
            row.update(parse_sim(text, case["name"], self.args.rtl_samples, digest))
            matches = (row["latency_single_image_cycles"] == row["predicted_latency_cycles"] and
                       abs(row["cycles_between_results"] - row["predicted_cycles_between_results"]) <= .11)
            row["cycle_formula_check"] = "MATCH" if matches else "DIFFERENT"
            if not matches:
                errors.append("Measured cycles differ from the provided unmodified 16-bit RTL formula")
        except Exception as exc:
            errors.append(str(exc))
            self.say("[RTL ERROR] " + str(exc))
        row["status"] = "ERROR" if errors else "OK"
        row["error"] = " | ".join(errors)
        self.save_summary()

    def execute(self):
        self.preflight()
        self.snapshot()
        self.say("Results directory: " + str(self.out))
        self.say("Importance + full PyTorch curve run once. Each Q4.12 run can take several minutes.")
        self.py("head_importance_and_pruning", "head_pruning.py", "--checkpoint", self.base_checkpoint,
                "--prune", 4, "--batch_size", self.args.batch_size)
        for name in ("head_importance.csv", "head_pruning.csv"):
            shutil.copy2(self.root / "results" / name, self.out / name)
        self.scores, ranking, self.curve = read_ranking(self.out / "head_importance.csv", self.out / "head_pruning.csv")
        self.create_cases(ranking)
        digest = self.export(self.base_checkpoint, self.cases, "baseline")
        for i, case in enumerate(self.cases, 1):
            self.say("\n=== BEFORE fine-tuning: %s (%d/%d) ===" % (case["label"], i, len(self.cases)))
            self.measure(case, "before_finetune", self.base_checkpoint, digest)
        if self.args.finetune:
            for label in self.args.ft_cases:
                case = next(c for c in self.cases if c["label"] == label)
                cp = self.root / "checkpoint" / ("part2_" + self.tag + "_" + label + ".pt")
                try:
                    self.py("finetune_" + label, "finetune.py", "--mask", case["name"],
                            "--checkpoint", self.base_checkpoint, "--out_checkpoint", cp,
                            "--epochs", self.args.epochs, "--batch_size", self.args.batch_size)
                    shutil.copy2(cp, self.out / "checkpoints" / ("finetuned_" + label + ".pt"))
                    self.restore_needed = True
                    ft_digest = self.export(cp, [case], "finetuned_" + label)
                    self.measure(case, "after_finetune", cp, ft_digest)
                except Exception as exc:
                    self.warnings.append("Fine-tuning/export failed for %s: %s" % (label, exc))
                    self.say("[fine-tuning ERROR] " + str(exc))
                    self.rows.append({"case": label, "phase": "after_finetune", "checkpoint": str(cp),
                                      "status": "ERROR", "error": str(exc)})
                    self.save_summary()

    def finish(self):
        if self.restore_needed:
            try:
                self.export(self.base_checkpoint, self.cases, "restore_baseline")
                self.state["baseline_export_restored"] = True
            except BaseException as exc:
                self.warnings.append("Could not restore baseline export: " + str(exc))
                self.state["baseline_export_restored"] = False
        for row in self.rows:
            if row.get("status") == "RUNNING":
                row["status"] = "INTERRUPTED"
                row["error"] = "Batch stopped before this measurement completed"
        self.save_summary()
        try:
            if self.scores:
                importance_svg(self.out / "plots/head_importance_heatmap.svg", self.scores)
            if self.curve:
                plot_svg(self.out / "plots/accuracy_vs_pruned_heads.svg", "PyTorch accuracy as heads are pruned",
                         "Pruned heads", "Test accuracy (%)", [(int(r["masked_heads"]), float(r["test_acc"]) * 100,
                         "pruned=" + r["masked_heads"], "before_finetune") for r in self.curve], connect=True)
            points = [(r["latency_single_image_cycles"], r["q4_12_accuracy_percent"],
                       r["case"] + (" (FT)" if r["phase"] == "after_finetune" else ""), r["phase"])
                      for r in self.rows if r.get("latency_single_image_cycles") and r.get("q4_12_accuracy_percent") is not None]
            plot_svg(self.out / "plots/accuracy_vs_latency.svg", "Q4.12 accuracy vs measured RTL latency",
                     "Single-image latency (cycles)", "Q4.12 test accuracy (%)", points)
        except Exception as exc:
            self.warnings.append("Plot generation failed: " + str(exc))
        if self.state["status"] == "RUNNING":
            self.state["status"] = "COMPLETED_WITH_ERRORS" if any(r.get("status") != "OK" for r in self.rows) or self.warnings else "COMPLETED"
        self.state["finished_at"] = datetime.now().astimezone().isoformat()
        self.state["measurement_rows"] = len(self.rows)
        write_json(self.out / "run_status.json", self.state)
        self.write_readme()
        # Capture simulator build diagnostics as well as its per-case output.
        candidates = [self.root / "obj_dir/build_16bit.log"]
        for record in self.commands:
            logfile = self.out / record["log"]
            if logfile.exists():
                text = logfile.read_text(encoding="utf-8", errors="replace")
                candidates += [Path(x) for x in re.findall(r"the full log is ([^\r\n]+)", text)]
        for i, p in enumerate(candidates):
            if not p.is_absolute():
                p = self.root / p
            if p.is_file():
                shutil.copy2(p, self.out / "logs" / ("verilator_build_%d.log" % i))
        self.say("\nStatus: " + self.state["status"])
        archive = self.out.with_suffix(".zip")
        self.say("Upload this ZIP for review: " + str(archive))
        self.master.close()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.out.rglob("*")):
                if p.is_file():
                    z.write(p, str(Path(self.out.name) / p.relative_to(self.out)))
        print("ZIP ready: " + str(archive), flush=True)
        return archive

    def write_readme(self):
        text = """# Part 2 結果包

請把整份 ZIP 傳回聊天。run_status.json 記錄是否完整成功；ERROR/INTERRUPTED 的紀錄也保留供除錯。

## 先看這些檔案
- summary.csv / summary.json：每個 mask 在微調前後的 Q4.12 accuracy、RTL latency、結果間隔與正確性。
- head_importance.csv：全部 24 個 heads 的 raw 與 normalized importance。
- head_pruning.csv：原課程腳本測得的完整 PyTorch 0~24-head accuracy 曲線，單位是 0~1。
- plots/：importance heat map、PyTorch accuracy 曲線、Q4.12 accuracy 對量測 latency 的 SVG 圖，可直接用瀏覽器開啟。
- masks/ 與 cases.json：實際使用的 6x4 masks、實驗設計規則、對應專案內檔名。
- logs/、batch.log、commands.json：原始命令、stdout/stderr、耗時與錯誤。
- source/：當次實際的 Python/RTL/testbench，用來檢查已完成的 TODO。
- checkpoints/：原始模型與本次產生的 fine-tuned checkpoints；沒有包含 MNIST 或編譯產物。

## 怎麼讀數字
- summary.csv 的 accuracy 欄位是百分比，例如 99.46；head_pruning.csv 的 test_acc 則是比例，例如 0.9946。
- Q4.12 accuracy 來自 eval_fixed.py（預設全 10,000 張），不是 RTL 小樣本的 label_accuracy。
- RTL 預設檢查 20 張影像。PASS 表示與該 mask、該 checkpoint 的 golden model 一致。
- predicted_* 欄位是原始 16-bit RTL 公式的預測；量測值在另外的欄位，兩者不會混用。
- latency_speedup 與 throughput_speedup 分別用 baseline latency 與 baseline 結果間隔計算。
- 若使用 --eval-samples 少於 10000，這只是縮小樣本的檢查，不能當成作業要求的全測試集 accuracy。

## 自訂 mask 的設計
balanced6：每個 block 各剪掉 normalized importance 最小的一個 head。
concentrated6：先把分數總和最小的一個 block 的四個 heads 剪掉，再在另一個 block 剪掉分數最小的兩個。
兩者都剪 6 個 heads。原始 RTL 預測 latency 都是 3393 cycles；結果間隔分別是 566 與 719 cycles。
這兩組是依上述明確規則設計的自訂實驗，請在報告中說明規則；也可以用 --extra-masks 加入自己手寫的 mask。

## 模型與輸出
每一列的 checkpoint_sha256 與 export_notes/ 用來確認量測對應的權重。
Fine-tuning 是選做，預設不執行；--finetune 會微調 prune4、prune8、balanced6，各 3 epochs。
每個微調案例都從指定的原始 checkpoint 開始；完成後嘗試恢復該原始模型的匯出。
一般的 weights_float/、weights/、data/ 會由課程匯出工具更新；head_pruning.py 更新的舊 CSV 與 prune4 mask 備份在 previous_outputs/。
本程式只量測 Part 2 的 16-bit build；該匯出工具會移除先前的 data/int8/，之後做 Part 3 要再以 --int8 匯出。
"""
        (self.out / "README_RESULTS.md").write_text(text, encoding="utf-8")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parent), help="folder containing run_sim.sh")
    parser.add_argument("--checkpoint", default="ViT_model.pt", help="baseline checkpoint name or path")
    parser.add_argument("--prune-counts", nargs="+", type=int, default=[0, 2, 4, 6, 8, 12])
    parser.add_argument("--all-masks", action="store_true", help="Q4.12 + RTL for every 0..24-head mask; substantially longer")
    parser.add_argument("--extra-masks", nargs="*", default=[], help="additional hand-written mask names or paths")
    parser.add_argument("--eval-samples", type=int, default=10000, help="keep 10000 for final report")
    parser.add_argument("--rtl-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--finetune", action="store_true", help="also fine-tune selected masks")
    parser.add_argument("--ft-cases", nargs="+", default=["prune4", "prune8", "balanced6"])
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args(argv)
    if not 1 <= args.eval_samples <= 10000:
        parser.error("--eval-samples must be in [1, 10000]")
    if not 2 <= args.rtl_samples <= 1000:
        parser.error("--rtl-samples must be in [2, 1000] so result spacing can be measured")
    if args.batch_size < 1 or args.batch_size > 60000 or args.epochs < 1:
        parser.error("--batch-size must be in [1, 60000] and --epochs must be positive")
    if any(n < 0 or n > 24 for n in args.prune_counts):
        parser.error("--prune-counts entries must be in [0, 24]")
    return args


def main(argv=None):
    runner = Part2Runner(arguments(argv))
    try:
        runner.execute()
    except KeyboardInterrupt:
        runner.state["status"] = "INTERRUPTED"
        runner.say("\nInterrupted. Packing all completed measurements and logs.")
    except Exception as exc:
        runner.state["status"] = "FAILED"
        runner.state["error"] = str(exc)
        runner.say("\nERROR: " + str(exc))
        (runner.out / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        runner.finish()
    return 0 if runner.state["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
