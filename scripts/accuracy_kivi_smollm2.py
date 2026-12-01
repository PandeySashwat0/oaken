#!/usr/bin/env python3
"""Run matched original/KIVI SmolLM2 evaluation stages without a full matrix by default."""

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "smollm2"
SIZE = "360m"
TASKS = ("piqa", "winogrande", "hellaswag")


def run_logged(command, env, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if logfile.exists():
        raise FileExistsError(f"Refusing to overwrite existing log: {logfile}")
    rendered_command = shlex.join([str(part) for part in command])
    print("Running:", rendered_command)
    print("Log:", logfile)
    with logfile.open("w", encoding="utf-8") as stream:
        stream.write("COMMAND: " + rendered_command + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("all", "baseline-ppl", "baseline-accuracy", "kivi-ppl", "kivi-accuracy"), default="all")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--gpu-ids", nargs="+", default=["0"], help="Physical GPU IDs visible to this process")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, dot, underscore, and hyphen")
    if not args.batch_sizes or any(size < 1 for size in args.batch_sizes):
        parser.error("batch sizes must be positive")

    run_dir = ROOT / "result" / "runs" / args.run_id
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpu_ids)
    # Keep KIVI on its isolated, pinned Transformers installation. The local
    # project fork is intentionally not placed on PYTHONPATH for this runner.
    python_paths = [str(ROOT / "lm-evaluation-harness"), str(ROOT)]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    common = ["-m", MODEL, "-s", SIZE, "--gpu-start-idx", "0", "--gpu-count", str(len(args.gpu_ids)), "--run-id", args.run_id]
    original = run_dir / "original"
    kivi = run_dir / "kivi"

    def ppl(method, folder):
        log = folder / f"{MODEL}-{SIZE}-wikitext-{method}-{args.run_id}.txt"
        cmd = [sys.executable, "eval_perplexity.py", *common, "-t", "wikitext", "--dataset-split", "test", "--max-length", "2048", "--stride", "2048", "--quant-method", method]
        run_logged(cmd, env, log)

    def accuracy(method, folder, task, batch):
        log = folder / f"{MODEL}-{SIZE}-{task}-{method}-{args.run_id}-batch{batch}.txt"
        cmd = [sys.executable, "eval_workload.py", *common, "-t", task, "-b", str(batch), "--quant-method", method]
        run_logged(cmd, env, log)

    stages = ("baseline-ppl", "baseline-accuracy", "kivi-ppl", "kivi-accuracy") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "baseline-ppl":
            ppl("original", original)
        elif stage == "kivi-ppl":
            ppl("kivi", kivi)
        elif stage.endswith("accuracy"):
            method, folder = ("original", original) if stage.startswith("baseline") else ("kivi", kivi)
            for task in args.tasks:
                for batch in args.batch_sizes:
                    accuracy(method, folder, task, batch)

    print(f"Completed stage(s) {stages} for run {args.run_id}; outputs: {run_dir}")


if __name__ == "__main__":
    main()
