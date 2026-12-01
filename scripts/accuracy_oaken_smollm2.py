"""Run reproducible SmolLM2-360M Oaken calibration and accuracy sweeps."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "transformers" / "src"))
sys.path.insert(0, str(ROOT))

from src.model import MODEL_STORAGE_PREFIX


MODEL = "smollm2"
SIZE = "360m"
MODEL_ID = "HuggingFaceTB/SmolLM2-360M"
DEFAULT_THRESHOLD = (0.04, 0.90, 0.06)
TASKS = ("piqa", "winogrande", "hellaswag")


def run_command(command, env, log_path, run_id, checkpoint_revision):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running: {' '.join(map(str, command))}")
    print(f"Log: {log_path}")
    with log_path.open("x", encoding="utf-8") as log_file:
        log_file.write(f"OAKEN_RUN_ID: {run_id}\n")
        log_file.write(f"OAKEN_MODEL_ID: {MODEL_ID}\n")
        log_file.write(f"OAKEN_MODEL_DIRECTORY: {Path(MODEL_STORAGE_PREFIX) / f'{MODEL}-{SIZE}'}\n")
        if checkpoint_revision != "not recorded":
            log_file.write(f"OAKEN_CHECKPOINT_REVISION: {checkpoint_revision}\n")
        log_file.flush()
        subprocess.run(command, cwd=ROOT, env=env, stdout=log_file,
                       stderr=subprocess.STDOUT, check=True)


def validate_quantizer(path: Path, expected_layers: int, expected_groups: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("n_quant_group") != expected_groups:
        raise ValueError(f"Expected {expected_groups} quantizer groups in {path}")
    for projection in ("key", "value"):
        lower = data[projection]["lower_threshold"]
        upper = data[projection]["upper_threshold"]
        if len(lower) != expected_layers or len(upper) != expected_layers:
            raise ValueError(f"{projection} thresholds must have {expected_layers} layers")
        for layer, (lower_row, upper_row) in enumerate(zip(lower, upper)):
            if len(lower_row) != expected_groups or len(upper_row) != expected_groups:
                raise ValueError(f"{projection} layer {layer} has the wrong group count")
            if not all(math.isfinite(float(value)) for value in (*lower_row, *upper_row)):
                raise ValueError(f"Non-finite {projection} thresholds at layer {layer}")
            # get_multigroup_threshold builds each mask from the first
            # expected_groups - 1 threshold pairs. The last stored pair is
            # unused by the mask construction (with fractions summing to 1,
            # it is the median quantile). Equal bounds are valid for tied or
            # constant activations, so interval checks must be non-strict.
            active_intervals = expected_groups - 1
            for group in range(active_intervals):
                if lower_row[group] > upper_row[group]:
                    raise ValueError(
                        f"Invalid {projection} interval at layer {layer}, group {group}"
                    )
            for group in range(active_intervals - 1):
                if not (
                    lower_row[group] <= lower_row[group + 1]
                    and upper_row[group + 1] <= upper_row[group]
                ):
                    raise ValueError(
                        f"Thresholds are not properly nested for {projection} layer {layer}"
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", default="0",
                        help="Comma-separated physical GPU IDs for CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--batch-sizes", default="1,2,4,8",
                        help="Comma-separated positive zero-shot batch sizes.")
    parser.add_argument("--threshold-fractions", nargs=3, type=float, default=DEFAULT_THRESHOLD,
                        metavar=("OUTER", "MIDDLE", "INNER"),
                        help="Positive group fractions summing to 1 (default: 0.04 0.90 0.06).")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS,
                        help="Zero-shot tasks to evaluate (default: all three).")
    parser.add_argument("--skip-zero-shot", action="store_true",
                        help="Skip PIQA/Winogrande/HellaSwag and run only calibration/PPL.")
    parser.add_argument("--skip-perplexity", action="store_true",
                        help="Skip WikiText PPL and run only calibration/selected zero-shot tasks.")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip unquantized references; use only if matching baselines already exist.")
    parser.add_argument("--calibration-split", default="train",
                        help="WikiText split used for calibration; do not use the PPL test split.")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"),
                        help="Unique identifier so logs and quantizers are never overwritten.")
    parser.add_argument("--offline", action="store_true",
                        help="Use only local Hugging Face Hub and Datasets caches.")
    args = parser.parse_args()

    gpu_ids = [item.strip() for item in args.gpu_ids.split(",") if item.strip()]
    if not gpu_ids:
        parser.error("--gpu-ids must contain at least one GPU ID")
    try:
        batch_sizes = [int(item) for item in args.batch_sizes.split(",")]
    except ValueError:
        parser.error("--batch-sizes must be comma-separated positive integers")
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        parser.error("--batch-sizes must contain positive integers")
    fractions = tuple(args.threshold_fractions)
    if any(value <= 0 for value in fractions) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-6):
        parser.error("--threshold-fractions must contain positive values that sum to 1.0")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, dot, underscore, and hyphen")
    if args.skip_zero_shot and args.skip_perplexity:
        parser.error("at least one of PPL or zero-shot evaluation must be enabled")
    if args.skip_zero_shot and args.tasks != list(TASKS):
        parser.error("--tasks cannot be combined with --skip-zero-shot")
    if args.calibration_split.lower() == "test":
        parser.error("calibration split cannot be 'test'; use train or a separate calibration split")

    model_dir = Path(MODEL_STORAGE_PREFIX) / f"{MODEL}-{SIZE}"
    threshold_values = tuple(f"{value:g}" for value in fractions)
    quantizer_path = ROOT / "quantizer" / "oaken" / f"{MODEL}-{SIZE}-{args.run_id}.json"
    run_results = ROOT / "result" / "runs" / args.run_id
    original_results = run_results / "original"
    oaken_results = run_results / "oaken"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    repo_pythonpath = os.pathsep.join((
        str(ROOT / "transformers" / "src"),
        str(ROOT / "lm-evaluation-harness"),
        str(ROOT),
    ))
    env["PYTHONPATH"] = repo_pythonpath + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    gpu_count = str(len(gpu_ids))
    common = ["-m", MODEL, "-s", SIZE, "--gpu-start-idx", "0", "--gpu-count", gpu_count]
    threshold_name = "_".join(threshold_values)

    print(f"Model: {MODEL_ID} ({MODEL}-{SIZE})")
    print(f"Local model directory: {model_dir}")
    print(f"Physical GPU IDs: {','.join(gpu_ids)}")
    print(f"Threshold fractions: {' / '.join(threshold_values)}")
    print(f"Calibration split: {args.calibration_split}; PPL test split: test")
    print(f"Batch sizes: {batch_sizes}; run ID: {args.run_id}")
    print(f"Quantizer: {quantizer_path}")
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory does not exist: {model_dir}. Install the pinned checkpoint there first."
        )

    from transformers import AutoConfig
    model_config = AutoConfig.from_pretrained(str(model_dir))
    checkpoint_revision = getattr(model_config, "_commit_hash", None) or "not recorded"

    python = sys.executable
    expected_baselines = []
    if not args.skip_perplexity:
        expected_baselines.append(
            original_results /
            f"{MODEL}-{SIZE}-wikitext-baseline-{args.run_id}.txt"
        )
    if not args.skip_zero_shot:
        expected_baselines.extend(
            original_results /
            f"{MODEL}-{SIZE}-{task}-baseline-{args.run_id}-batch{batch_size}.txt"
            for task in args.tasks for batch_size in batch_sizes
        )
    if args.skip_baseline:
        missing_baselines = [path for path in expected_baselines if not path.is_file()]
        if missing_baselines:
            missing_text = "\n".join(f"  {path}" for path in missing_baselines)
            raise FileNotFoundError(
                "--skip-baseline requires baseline logs for this exact run ID and batch sweep; missing:\n"
                + missing_text
            )
    if not args.skip_baseline and not args.skip_perplexity:
        run_command([python, "eval_perplexity.py", *common, "-t", "wikitext",
                     "--dataset-split", "test", "--quant-method", "original"], env,
                    original_results /
                    f"{MODEL}-{SIZE}-wikitext-baseline-{args.run_id}.txt", args.run_id,
                    checkpoint_revision)

    profile_log = original_results / f"{MODEL}-{SIZE}-wikitext-profile-{args.run_id}.txt"
    run_command([python, "oaken_preprocess_activation.py", *common,
                 "--list_fracs", *threshold_values, "-t", "wikitext", "-b", "1",
                 "--sample-rate", "1.0", "--dataset-split", args.calibration_split,
                 "-o", str(quantizer_path)], env, profile_log, args.run_id,
                checkpoint_revision)
    validate_quantizer(quantizer_path, model_config.num_hidden_layers, len(fractions))

    if not args.skip_perplexity:
        run_command([python, "eval_perplexity.py", *common, "-t", "wikitext",
                     "--dataset-split", "test", "-q", str(quantizer_path), "--quant-outlier",
                     "--quant-method", "oaken"], env,
                    oaken_results /
                    f"{MODEL}-{SIZE}-wikitext-{threshold_name}-{args.run_id}.txt", args.run_id,
                    checkpoint_revision)

    for task in (() if args.skip_zero_shot else args.tasks):
        for batch_size in batch_sizes:
            suffix = f"{args.run_id}-batch{batch_size}"
            if not args.skip_baseline:
                run_command([python, "eval_workload.py", *common, "-t", task,
                             "-b", str(batch_size), "--quant-method", "original"], env,
                            original_results /
                            f"{MODEL}-{SIZE}-{task}-baseline-{suffix}.txt", args.run_id,
                            checkpoint_revision)
            run_command([python, "eval_workload.py", *common, "-t", task,
                         "-b", str(batch_size), "-q", str(quantizer_path), "--quant-outlier",
                         "--quant-method", "oaken"], env,
                        oaken_results /
                        f"{MODEL}-{SIZE}-{task}-{threshold_name}-{suffix}.txt", args.run_id,
                        checkpoint_revision)


if __name__ == "__main__":
    main()
