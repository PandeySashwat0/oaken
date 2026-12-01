"""Validate SmolLM2 Oaken logs and render reproducible local analysis plots."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "result"
DEFAULT_OUTPUT = RESULT_ROOT / "analysis" / "smollm2-360m"
MODEL = "smollm2-360m"
TASKS = ("wikitext", "piqa", "winogrande", "hellaswag")
GROUPS = ("outer", "middle", "inner")
EXPECTED_LAYERS = 32

METRIC_RE = re.compile(r"'(?P<metric>acc(?:_norm)?,none)':\s*(?P<score>[-+\w.]+)")
STDERR_RE = re.compile(r"'(?P<metric>acc(?:_norm)?)_stderr,none':\s*(?P<stderr>[-+\w.]+)")
PPL_RE = re.compile(r"tensor\(\s*(?P<score>[-+\w.]+)", re.IGNORECASE)
SPARSITY_RE = re.compile(
    r"Decoder\s+(?P<layer>\d+)\s+Sparsity:\s*Key\s*-\s*(?P<key>\[[^]]+\]),\s*Value\s*-\s*(?P<value>\[[^]]+\])"
)
ELAPSED_RE = re.compile(r"Elapsed time:\s*(?P<seconds>[-+\d.eE]+)\s*seconds", re.IGNORECASE)
PPL_DATASET_RE = re.compile(r"^Dataset:\s*(?P<dataset>.+?)\s+split=(?P<split>\S+)\s+text_column=(?P<column>\S+)", re.IGNORECASE | re.MULTILINE)
PPL_TEXT_ROWS_RE = re.compile(r"Text rows:\s*(?P<text_rows>\d+)", re.IGNORECASE)
PPL_WINDOW_RE = re.compile(r"Target tokens:\s*(?P<target_tokens>\d+);\s*max_length=(?P<max_length>\d+);\s*stride=(?P<stride>\d+)", re.IGNORECASE)
BATCH_RE = re.compile(r"Batch size:\s*(?P<batch>\d+)", re.IGNORECASE)
QUANTIZER_RE = re.compile(r"Quantizer path:\s*(?P<path>.+?)\s*$", re.IGNORECASE | re.MULTILINE)
SPLIT_RE = re.compile(r"Calibration dataset split:\s*(?P<split>[^\r\n]+)", re.IGNORECASE)
PROFILE_DEVICE_RE = re.compile(r"^Device:\s*(?P<device>[^\r\n]+)", re.IGNORECASE | re.MULTILINE)
PROFILE_DATASET_RE = re.compile(r"Calibration text dataset:\s*(?P<dataset>[^\r\n]+)", re.IGNORECASE)
PROFILE_SAMPLE_RATE_RE = re.compile(r"Calibration sample rate:\s*(?P<sample_rate>[^\r\n]+)", re.IGNORECASE)
PROFILE_SEED_RE = re.compile(r"Calibration seed:\s*(?P<seed>[^\r\n]+)", re.IGNORECASE)
RUN_ID_RE = re.compile(r"^OAKEN_RUN_ID:\s*(?P<run_id>[^\r\n]+)", re.IGNORECASE | re.MULTILINE)
MODEL_ID_RE = re.compile(r"^OAKEN_MODEL_ID:\s*(?P<model_id>[^\r\n]+)", re.IGNORECASE | re.MULTILINE)
MODEL_DIR_RE = re.compile(r"^OAKEN_MODEL_DIRECTORY:\s*(?P<model_dir>[^\r\n]+)", re.IGNORECASE | re.MULTILINE)
CHECKPOINT_REVISION_RE = re.compile(r"^OAKEN_CHECKPOINT_REVISION:\s*(?P<revision>[^\r\n]+)", re.IGNORECASE | re.MULTILINE)


def parse_number(value: str) -> float:
    return float(value)


def classify_log(path: Path) -> tuple[str, str, str] | None:
    """Return (method, task, threshold), excluding calibration-only logs."""
    name = path.name
    if name == ".gitkeep" or not name.startswith(MODEL + "-"):
        return None
    stem = path.stem
    if re.match(rf"^{re.escape(MODEL)}-wikitext-profile(?:-|$)", stem):
        return "profile", "wikitext", ""
    if "-baseline" in stem:
        task = stem[len(MODEL) + 1 :].split("-baseline", 1)[0]
        return ("original", task, "") if task in TASKS or task.startswith("ppl_") else None
    match = re.match(
        rf"^{re.escape(MODEL)}-(wikitext|piqa|winogrande|hellaswag|ppl_[A-Za-z0-9_]+)-(.+)$", stem
    )
    if not match:
        return None
    task, suffix = match.groups()
    threshold_match = re.search(r"(\d+(?:\.\d+)?_\d+(?:\.\d+)?_\d+(?:\.\d+)?)", suffix)
    threshold = threshold_match.group(1).replace("_", " / ") if threshold_match else ""
    return "oaken", task, threshold


def log_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_log(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def is_finite(value: float) -> bool:
    return math.isfinite(value)


def parse_logs(result_root: Path):
    metric_rows: list[dict] = []
    sparsity_rows: list[dict] = []
    warnings: list[str] = []
    source_files: list[dict] = []
    profile_records: list[dict] = []

    paths = sorted(p for folder in ("original", "oaken") for p in (result_root / folder).glob(f"{MODEL}-*.txt"))
    for path in paths:
        classified = classify_log(path)
        if not classified:
            continue
        method, task, threshold = classified
        text = read_log(path)
        batch_match = BATCH_RE.search(text)
        batch_size = batch_match.group("batch") if batch_match else ""
        run_id_match = RUN_ID_RE.search(text)
        run_id = run_id_match.group("run_id").strip() if run_id_match else ""
        model_id_match = MODEL_ID_RE.search(text)
        model_id = model_id_match.group("model_id").strip() if model_id_match else ""
        model_dir_match = MODEL_DIR_RE.search(text)
        model_directory = model_dir_match.group("model_dir").strip() if model_dir_match else ""
        revision_match = CHECKPOINT_REVISION_RE.search(text)
        checkpoint_revision = revision_match.group("revision").strip() if revision_match else ""
        ppl_dataset_match = PPL_DATASET_RE.search(text)
        ppl_dataset = (
            {
                "dataset": ppl_dataset_match.group("dataset").strip(),
                "split": ppl_dataset_match.group("split").strip(),
                "text_column": ppl_dataset_match.group("column").strip(),
            }
            if ppl_dataset_match else {}
        )
        ppl_window_match = PPL_WINDOW_RE.search(text)
        ppl_window = (
            {
                "target_tokens": ppl_window_match.group("target_tokens"),
                "max_length": ppl_window_match.group("max_length"),
                "stride": ppl_window_match.group("stride"),
            }
            if ppl_window_match else {}
        )
        ppl_text_rows_match = PPL_TEXT_ROWS_RE.search(text)
        ppl_text_rows = ppl_text_rows_match.group("text_rows") if ppl_text_rows_match else ""
        try:
            relative_path = path.relative_to(ROOT).as_posix()
        except ValueError:
            relative_path = str(path.resolve())
        quantizer_match = QUANTIZER_RE.search(text)
        quantizer_path = quantizer_match.group("path").strip() if quantizer_match else ""
        source_files.append({"path": relative_path, "sha256": log_sha256(path), "bytes": path.stat().st_size})

        if method == "profile":
            elapsed = ELAPSED_RE.search(text)
            split_match = SPLIT_RE.search(text)
            device_match = PROFILE_DEVICE_RE.search(text)
            calibration_dataset_match = PROFILE_DATASET_RE.search(text)
            sample_rate_match = PROFILE_SAMPLE_RATE_RE.search(text)
            seed_match = PROFILE_SEED_RE.search(text)
            if elapsed:
                profile_records.append({
                    "source_log": relative_path,
                    "run_id": run_id,
                    "model_id": model_id,
                    "model_directory": model_directory,
                    "checkpoint_revision": checkpoint_revision,
                    "seconds": float(elapsed.group("seconds")),
                    "label": "single observed calibration run",
                    "device": device_match.group("device").strip() if device_match else "not recorded in log",
                    "calibration_dataset": calibration_dataset_match.group("dataset").strip() if calibration_dataset_match else "not recorded in log",
                    "sample_rate": sample_rate_match.group("sample_rate").strip() if sample_rate_match else "not recorded in log",
                    "seed": seed_match.group("seed").strip() if seed_match else "not recorded in log",
                    "calibration_split": split_match.group("split").strip() if split_match else "not recorded in log",
                })
            else:
                warnings.append(f"No elapsed-time value found in profile log: {relative_path}")
            continue

        found_metrics = 0
        if task == "wikitext" or task.startswith("ppl_"):
            task_matches = list(PPL_RE.finditer(text))
            if len(task_matches) > 1:
                warnings.append(f"Multiple PPL values in {relative_path}; each is preserved as a row")
            for match in task_matches:
                try:
                    score = parse_number(match.group("score"))
                except ValueError:
                    score = float("nan")
                    warnings.append(
                        f"Malformed PPL value {match.group('score')!r} in {relative_path}; excluded from plots"
                    )
                valid_score = is_finite(score) and score > 0
                if is_finite(score) and score <= 0:
                    warnings.append(f"Non-positive PPL in {relative_path}; excluded from comparison")
                metric_rows.append({
                    "model": MODEL,
                    "method": method,
                    "task": task,
                    "metric": "perplexity",
                    "dataset": ppl_dataset.get("dataset", ""),
                    "dataset_split": ppl_dataset.get("split", ""),
                    "text_column": ppl_dataset.get("text_column", ""),
                    "text_rows": ppl_text_rows,
                    "target_tokens": ppl_window.get("target_tokens", ""),
                    "ppl_max_length": ppl_window.get("max_length", ""),
                    "ppl_stride": ppl_window.get("stride", ""),
                    "score": score,
                    "stderr": "",
                    "threshold": threshold,
                    "batch_size": batch_size,
                    "source_log": relative_path,
                    "run_id": run_id,
                    "model_id": model_id,
                    "model_directory": model_directory,
                    "checkpoint_revision": checkpoint_revision,
                    "valid": valid_score,
                    "validation": "" if valid_score else "invalid PPL excluded from plots",
                    "quantizer_path": quantizer_path,
                })
                found_metrics += 1
        else:
            stderr_by_metric = {}
            for match in STDERR_RE.finditer(text):
                try:
                    stderr_by_metric[match.group("metric") + ",none"] = parse_number(match.group("stderr"))
                except ValueError:
                    stderr_by_metric[match.group("metric") + ",none"] = float("nan")
                    warnings.append(
                        f"Malformed standard error {match.group('stderr')!r} for {match.group('metric')} "
                        f"in {relative_path}; metric excluded from plots"
                    )
            task_matches = list(METRIC_RE.finditer(text))
            metric_counts: dict[str, int] = defaultdict(int)
            for match in task_matches:
                metric = match.group("metric")
                metric_counts[metric] += 1
                try:
                    score = parse_number(match.group("score"))
                except ValueError:
                    score = float("nan")
                    warnings.append(
                        f"Malformed {metric} value {match.group('score')!r} in {relative_path}; excluded from plots"
                    )
                stderr = stderr_by_metric.get(metric, "")
                valid = is_finite(score) and (stderr == "" or is_finite(stderr))
                if is_finite(score) and not 0.0 <= score <= 1.0:
                    valid = False
                    warnings.append(f"Accuracy score outside [0,1] in {relative_path}: {score}")
                metric_rows.append({
                    "model": MODEL,
                    "method": method,
                    "task": task,
                    "metric": metric,
                    "score": score,
                    "stderr": stderr,
                    "threshold": threshold,
                    "batch_size": batch_size,
                    "source_log": relative_path,
                    "run_id": run_id,
                    "model_id": model_id,
                    "model_directory": model_directory,
                    "checkpoint_revision": checkpoint_revision,
                    "valid": valid,
                    "validation": "" if valid else "non-finite score or standard error excluded",
                    "quantizer_path": quantizer_path,
                })
                found_metrics += 1
            for metric, count in metric_counts.items():
                if count > 1:
                    warnings.append(f"Duplicate {metric} values ({count}) in {relative_path}; each is preserved as a row")
        if found_metrics == 0:
            warnings.append(f"No task metric parsed from {relative_path}")

        if method == "oaken":
            seen_layers: set[int] = set()
            layer_counts: dict[int, int] = defaultdict(int)
            for match in SPARSITY_RE.finditer(text):
                layer = int(match.group("layer"))
                seen_layers.add(layer)
                layer_counts[layer] += 1
                for projection in ("key", "value"):
                    try:
                        values = ast.literal_eval(match.group(projection))
                        if not isinstance(values, (list, tuple)):
                            raise ValueError("expected a list or tuple")
                        finite = len(values) == 3 and all(
                            is_finite(float(x)) and 0.0 <= float(x) <= 1.0 for x in values
                        )
                    except (SyntaxError, ValueError, TypeError):
                        values = []
                        finite = False
                    total = sum(float(x) for x in values) if finite else float("nan")
                    valid = finite and abs(total - 1.0) <= 0.01
                    if not valid:
                        warnings.append(
                            f"Invalid {projection} sparsity vector in {relative_path}, layer {layer}: {values}"
                        )
                    for index, group in enumerate(GROUPS):
                        value = values[index] if index < len(values) else float("nan")
                        sparsity_rows.append({
                            "task": task,
                            "layer": layer,
                            "projection": projection,
                            "group": group,
                            "fraction": float(value),
                            "source_log": relative_path,
                            "run_id": run_id,
                            "batch_size": batch_size,
                            "threshold": threshold,
                            "quantizer_path": quantizer_path,
                            "valid": valid and is_finite(float(value)),
                        })
            if seen_layers and (len(seen_layers) != EXPECTED_LAYERS or seen_layers != set(range(EXPECTED_LAYERS))):
                warnings.append(
                    f"Expected layers 0-{EXPECTED_LAYERS - 1} in {relative_path}, "
                    f"found {sorted(seen_layers)}"
                )
            duplicate_layers = sorted(layer for layer, count in layer_counts.items() if count > 1)
            if duplicate_layers:
                warnings.append(f"Duplicate layer sparsity rows in {relative_path}: {duplicate_layers}")
            if not seen_layers:
                warnings.append(f"No per-layer sparsity rows parsed from {relative_path}")

    return metric_rows, sparsity_rows, warnings, source_files, profile_records


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def preferred_row(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    # Prefer a corrected post-fix log; otherwise choose the most informative,
    # newest filename deterministically.
    return sorted(
        rows,
        key=lambda row: (
            "batch8" in row["source_log"].lower(),
            "matched" in row["source_log"].lower(),
            "nanfix" in row["source_log"].lower() or "postfix" in row["source_log"].lower(),
            "-final" in row["source_log"].lower(),
            row["source_log"],
        ),
        reverse=True,
    )[0]


def make_pairs(metric_rows: list[dict]) -> list[dict]:
    """Pair only logs emitted by the same standalone-run invocation."""
    indexed: dict[tuple[str, str, str, str, str], list[dict]] = defaultdict(list)
    for row in metric_rows:
        if row["valid"] and row.get("run_id"):
            key = (row["method"], row["task"], row["metric"], row["batch_size"], row["run_id"])
            indexed[key].append(row)

    original_keys = {key[1:] for key in indexed if key[0] == "original"}
    oaken_keys = {key[1:] for key in indexed if key[0] == "oaken"}
    pairs = []
    for task, metric, batch_size, run_id in sorted(original_keys & oaken_keys):
        original = preferred_row(indexed[("original", task, metric, batch_size, run_id)])
        oaken = preferred_row(indexed[("oaken", task, metric, batch_size, run_id)])
        if original is None or oaken is None:
            continue
        original_model = original.get("model_id", "")
        oaken_model = oaken.get("model_id", "")
        identity_mismatch = any(
            original.get(field) and oaken.get(field) and original[field] != oaken[field]
            for field in (
                "model_id", "model_directory", "checkpoint_revision", "dataset",
                "dataset_split", "text_column", "text_rows", "target_tokens", "ppl_max_length", "ppl_stride",
            )
        )
        if identity_mismatch:
            continue
        pairing = {
            "task": task,
            "metric": metric,
            "batch_size": batch_size,
            "run_id": run_id,
            "pairing_basis": "same run ID, task, metric, and batch size",
            "original_model_id": original_model,
            "oaken_model_id": oaken_model,
            "original_model_directory": original.get("model_directory", ""),
            "oaken_model_directory": oaken.get("model_directory", ""),
            "original_checkpoint_revision": original.get("checkpoint_revision", ""),
            "oaken_checkpoint_revision": oaken.get("checkpoint_revision", ""),
            "original_dataset": original.get("dataset", ""),
            "oaken_dataset": oaken.get("dataset", ""),
            "original_dataset_split": original.get("dataset_split", ""),
            "oaken_dataset_split": oaken.get("dataset_split", ""),
            "original_text_column": original.get("text_column", ""),
            "oaken_text_column": oaken.get("text_column", ""),
            "original_text_rows": original.get("text_rows", ""),
            "oaken_text_rows": oaken.get("text_rows", ""),
            "original_target_tokens": original.get("target_tokens", ""),
            "oaken_target_tokens": oaken.get("target_tokens", ""),
            "original_ppl_max_length": original.get("ppl_max_length", ""),
            "oaken_ppl_max_length": oaken.get("ppl_max_length", ""),
            "original_ppl_stride": original.get("ppl_stride", ""),
            "oaken_ppl_stride": oaken.get("ppl_stride", ""),
            "original_log": original["source_log"],
            "oaken_log": oaken["source_log"],
            "original_quantizer_path": original.get("quantizer_path", ""),
            "oaken_quantizer_path": oaken.get("quantizer_path", ""),
            "threshold": oaken.get("threshold", ""),
        }
        if metric == "perplexity":
            diff = float(oaken["score"]) - float(original["score"])
            rel = diff / float(original["score"]) * 100 if original["score"] else float("nan")
            pairing.update({
                "original": original["score"],
                "oaken": oaken["score"],
                "absolute_change": diff,
                "relative_change_percent": rel,
            })
        else:
            pairing.update({
                "original": original["score"],
                "oaken": oaken["score"],
                "original_stderr": original["stderr"],
                "oaken_stderr": oaken["stderr"],
                "delta_percentage_points": (float(oaken["score"]) - float(original["score"])) * 100,
            })
        pairs.append(pairing)
    return pairs


def pairing_warnings(metric_rows: list[dict]) -> list[str]:
    warnings = []
    candidates = {
        (row["task"], row["metric"])
        for row in metric_rows
        if row["valid"] and row["method"] in ("original", "oaken")
    }
    for task, metric in sorted(candidates):
        rows = [row for row in metric_rows if row["task"] == task and row["metric"] == metric and row["valid"]]
        original_ids = {row.get("run_id") for row in rows if row["method"] == "original" and row.get("run_id")}
        oaken_ids = {row.get("run_id") for row in rows if row["method"] == "oaken" and row.get("run_id")}
        if not original_ids or not oaken_ids:
            warnings.append(
                f"No verified {task}/{metric} pair: logs lack a shared OAKEN_RUN_ID; task/batch-only matches are not treated as paired"
            )
        elif not (original_ids & oaken_ids):
            warnings.append(
                f"No verified {task}/{metric} pair: original and Oaken logs have different run IDs"
            )
        else:
            shared = original_ids & oaken_ids
            original_keys = {
                (row.get("run_id"), row.get("batch_size")) for row in rows
                if row["method"] == "original" and row.get("run_id") in shared
            }
            oaken_keys = {
                (row.get("run_id"), row.get("batch_size")) for row in rows
                if row["method"] == "oaken" and row.get("run_id") in shared
            }
            if not original_keys.intersection(oaken_keys):
                warnings.append(
                    f"No verified {task}/{metric} pair: shared run IDs have no matching batch-size setting"
                )
            else:
                for run_id, batch_size in original_keys.intersection(oaken_keys):
                    original_row = next(
                        row for row in rows
                        if row["method"] == "original" and row.get("run_id") == run_id
                        and row.get("batch_size", "") == batch_size
                    )
                    oaken_row = next(
                        row for row in rows
                        if row["method"] == "oaken" and row.get("run_id") == run_id
                        and row.get("batch_size", "") == batch_size
                    )
                    mismatched = [
                        field for field in (
                            "model_id", "model_directory", "checkpoint_revision", "dataset",
                            "dataset_split", "text_column", "text_rows", "target_tokens", "ppl_max_length", "ppl_stride",
                        )
                        if original_row.get(field) and oaken_row.get(field)
                        and original_row[field] != oaken_row[field]
                    ]
                    if mismatched:
                        warnings.append(
                            f"Skipping {task}/{metric} pair for run {run_id}: settings differ for {', '.join(mismatched)}"
                        )
    return warnings


def choose_run_id(pairs: list[dict]) -> str:
    accuracy_pairs = [row for row in pairs if row["task"] in ("piqa", "winogrande", "hellaswag")]
    if not accuracy_pairs:
        return ""
    coverage = Counter(row["run_id"] for row in accuracy_pairs if row.get("run_id"))
    return max(coverage, key=lambda run_id: (coverage[run_id], run_id))


def primary_accuracy_pairs(pairs: list[dict]) -> list[dict]:
    run_id = choose_run_id(pairs)
    selected = [
        row for row in pairs
        if row["run_id"] == run_id and row["task"] in ("piqa", "winogrande", "hellaswag")
    ]
    by_metric_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in selected:
        by_metric_task[(row["task"], row["metric"])].append(row)
    result = []
    for rows in by_metric_task.values():
        result.append(max(rows, key=lambda row: int(row["batch_size"] or 0)))
    return result


def plot_accuracy(metric_rows: list[dict], pairs: list[dict], output: Path) -> list[str]:
    paths = []
    accuracy_pairs = primary_accuracy_pairs(pairs)
    if not accuracy_pairs:
        return paths
    tasks = ("piqa", "winogrande", "hellaswag")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric, title in zip(axes, ("acc,none", "acc_norm,none"), ("Raw accuracy", "Normalized accuracy")):
        rows = [row for row in accuracy_pairs if row["metric"] == metric]
        positions = np.arange(len(tasks))
        width = 0.36
        orig_values, oaken_values, orig_err, oaken_err = [], [], [], []
        for task in tasks:
            row = next((item for item in rows if item["task"] == task), None)
            if row is None:
                orig_values.append(np.nan); oaken_values.append(np.nan)
                orig_err.append(0.0); oaken_err.append(0.0)
            else:
                orig_values.append(float(row["original"]) * 100)
                oaken_values.append(float(row["oaken"]) * 100)
                orig_err.append(float(row.get("original_stderr") or 0) * 100)
                oaken_err.append(float(row.get("oaken_stderr") or 0) * 100)
        orig_bars = ax.bar(positions - width / 2, orig_values, width, yerr=orig_err, capsize=3, label="Original")
        oaken_bars = ax.bar(positions + width / 2, oaken_values, width, yerr=oaken_err, capsize=3, label="Oaken")
        for bars, values, errors in ((orig_bars, orig_values, orig_err), (oaken_bars, oaken_values, oaken_err)):
            for bar, value, error in zip(bars, values, errors):
                if np.isfinite(value):
                    ax.annotate(
                        f"{value:.2f}%", (bar.get_x() + bar.get_width() / 2, value + error),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        rotation=0, clip_on=False,
                    )
        ax.set_title(title)
        ax.set_xticks(positions, tasks)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
        if metric == "acc_norm,none":
            if not any(row["task"] == "winogrande" for row in rows):
                ax.text(1, 3.0, "N/A", ha="center", va="bottom", fontsize=9, color="dimgray")
    axes[0].legend()
    fig.suptitle("SmolLM2-360M zero-shot accuracy (harness standard errors)")
    fig.tight_layout()
    path = output / "zero_shot_accuracy.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)

    delta_pairs = [row for row in accuracy_pairs if "delta_percentage_points" in row]
    finite_deltas = [abs(row["delta_percentage_points"]) for row in delta_pairs if is_finite(row["delta_percentage_points"])]
    delta_limit = max(1.25, math.ceil(max(finite_deltas, default=0.0) * 1.2 * 10) / 10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric, title in zip(axes, ("acc,none", "acc_norm,none"), ("Raw accuracy", "Normalized accuracy")):
        rows = [row for row in delta_pairs if row["metric"] == metric]
        values = [next((row["delta_percentage_points"] for row in rows if row["task"] == task), np.nan) for task in tasks]
        bars = ax.bar(np.arange(len(tasks)), values)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.annotate(
                    f"{value:+.3f} pp", (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, -14 if value < 0 else 5), textcoords="offset points",
                    ha="center", va="top" if value < 0 else "bottom", fontsize=9,
                )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(tasks)), tasks)
        ax.set_ylabel("Oaken - original (percentage points)")
        ax.set_ylim(-delta_limit, delta_limit)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("SmolLM2-360M zero-shot accuracy deltas")
    fig.tight_layout()
    path = output / "zero_shot_accuracy_delta.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)
    return paths


def plot_batch_size_sweep(pairs: list[dict], output: Path) -> list[str]:
    run_id = choose_run_id(pairs)
    selected = [
        row for row in pairs
        if row.get("run_id") == run_id
        and row["task"] in ("piqa", "winogrande", "hellaswag")
        and row.get("batch_size")
    ]
    if not selected:
        return []

    tasks = ("piqa", "winogrande", "hellaswag")
    metrics = ("acc,none", "acc_norm,none")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="row", constrained_layout=True)
    for row_index, metric in enumerate(metrics):
        for column, task in enumerate(tasks):
            ax = axes[row_index, column]
            task_rows = sorted(
                (item for item in selected if item["task"] == task and item["metric"] == metric),
                key=lambda item: int(item["batch_size"]),
            )
            if not task_rows:
                ax.text(0.5, 0.5, "Metric unavailable", transform=ax.transAxes,
                        ha="center", va="center", color="dimgray")
            else:
                batches = [int(item["batch_size"]) for item in task_rows]
                for method, label, color, stderr_field in (
                    ("original", "Original", "tab:blue", "original_stderr"),
                    ("oaken", "Oaken", "tab:orange", "oaken_stderr"),
                ):
                    scores = [float(item[method]) * 100 for item in task_rows]
                    errors = [float(item.get(stderr_field) or 0) * 100 for item in task_rows]
                    ax.errorbar(batches, scores, yerr=errors, marker="o", capsize=3,
                                label=label, color=color, linewidth=1.5)
            ax.set_title(f"{task} — {metric.removesuffix(',none')}")
            ax.set_xlabel("Evaluation batch size")
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.25)
            if row_index == 0 and column == 0:
                ax.legend()
    fig.suptitle(f"SmolLM2-360M accuracy by evaluation batch size (run {run_id})")
    path = output / "zero_shot_accuracy_by_batch_size.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
    colors = {"piqa": "tab:blue", "winogrande": "tab:green", "hellaswag": "tab:orange"}
    for ax, metric, title in zip(axes, metrics, ("Raw accuracy delta", "Normalized accuracy delta")):
        for task in tasks:
            task_rows = sorted(
                (item for item in selected if item["task"] == task and item["metric"] == metric),
                key=lambda item: int(item["batch_size"]),
            )
            if task_rows:
                batches = [int(item["batch_size"]) for item in task_rows]
                deltas = [float(item["delta_percentage_points"]) for item in task_rows]
                ax.plot(batches, deltas, marker="o", label=task, color=colors[task])
                for batch, delta in zip(batches, deltas):
                    ax.annotate(f"{delta:+.2f}", (batch, delta), xytext=(0, 5),
                                textcoords="offset points", ha="center", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Evaluation batch size")
        ax.set_ylabel("Oaken − original (percentage points)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Accuracy sensitivity to evaluation batch size (run {run_id})")
    delta_path = output / "zero_shot_accuracy_delta_by_batch_size.png"
    fig.savefig(delta_path, dpi=160)
    plt.close(fig)
    return [path.name, delta_path.name]


def plot_sparsity(rows: list[dict], output: Path, preferred_run_id: str = "") -> list[str]:
    valid_rows = [row for row in rows if row["valid"]]
    if not valid_rows:
        return []
    tasks = ("wikitext", "piqa", "winogrande", "hellaswag")
    selected_sources = selected_sparsity_sources(valid_rows, preferred_run_id)
    valid_rows = [row for row in valid_rows if selected_sources.get(row["task"]) == row["source_log"]]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    colors = {"outer": "tab:blue", "middle": "tab:orange", "inner": "tab:green"}
    for ax, task in zip(axes.flat, tasks):
        task_rows = [row for row in valid_rows if row["task"] == task]
        for projection in ("key", "value"):
            for group in GROUPS:
                selected = sorted(
                    (row for row in task_rows if row["projection"] == projection and row["group"] == group),
                    key=lambda row: row["layer"],
                )
                if selected:
                    ax.plot(
                        [row["layer"] for row in selected],
                        [row["fraction"] for row in selected],
                        label=f"{projection} {group}",
                        color=colors[group],
                        linestyle="-" if projection == "key" else "--",
                        linewidth=1.3,
                    )
        ax.set_title(task)
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("Group fraction")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6)
    fig.suptitle("Observed Oaken K/V group fractions by decoder layer")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path = output / "sparsity_by_layer.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=True, constrained_layout=True)
    for ax, task in zip(axes.flat, tasks):
        matrix = np.full((EXPECTED_LAYERS, 6), np.nan)
        for row in valid_rows:
            if row["task"] == task:
                column = (0 if row["projection"] == "key" else 3) + GROUPS.index(row["group"])
                if 0 <= row["layer"] < EXPECTED_LAYERS:
                    matrix[row["layer"], column] = row["fraction"]
        image = ax.imshow(matrix, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
        ax.set_title(task, pad=12)
        ax.set_xlabel("Projection / group")
        ax.set_ylabel("Decoder layer")
        ax.set_xticks(range(6), ["K out", "K mid", "K in", "V out", "V mid", "V in"], rotation=30)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Observed group fraction", shrink=0.8, pad=0.03)
    fig.suptitle("Oaken sparsity heatmap by workload and layer", fontsize=15)
    fig.savefig(output / "sparsity_heatmap.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    detail_groups = ("outer", "inner")
    for ax, task in zip(axes.flat, tasks):
        task_rows = [row for row in valid_rows if row["task"] == task and row["group"] in detail_groups]
        for projection in ("key", "value"):
            for group in detail_groups:
                selected = sorted(
                    (row for row in task_rows if row["projection"] == projection and row["group"] == group),
                    key=lambda row: row["layer"],
                )
                if selected:
                    ax.plot(
                        [row["layer"] for row in selected], [row["fraction"] for row in selected],
                        label=f"{projection} {group}", color=colors[group],
                        linestyle="-" if projection == "key" else "--", linewidth=1.4,
                    )
        ax.set_title(task)
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("Outer / inner group fraction")
        ax.set_ylim(0, 0.12)
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.suptitle("Oaken outer/inner group fractions by layer (zoomed 0–0.12)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(output / "sparsity_by_layer_detail.png", dpi=160)
    plt.close(fig)

    return ["sparsity_by_layer.png", "sparsity_by_layer_detail.png", "sparsity_heatmap.png"]


def plot_sparsity_by_batch_size(rows: list[dict], output: Path, run_id: str) -> list[str]:
    """Show how observed layer group fractions vary with evaluation batch size."""
    rows = [
        row for row in rows
        if row["valid"] and row.get("run_id") == run_id
        and row["task"] in ("piqa", "winogrande", "hellaswag")
        and row.get("batch_size")
    ]
    batches = sorted({int(row["batch_size"]) for row in rows})
    if not rows or len(batches) < 2:
        return []

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True, sharey=True)
    colors = {"outer": "tab:blue", "middle": "tab:orange", "inner": "tab:green"}
    for row_index, task in enumerate(("piqa", "winogrande", "hellaswag")):
        for column, projection in enumerate(("key", "value")):
            ax = axes[row_index, column]
            task_projection = [
                row for row in rows
                if row["task"] == task and row["projection"] == projection
            ]
            for group in GROUPS:
                means, stds = [], []
                for batch in batches:
                    values = [
                        row["fraction"] for row in task_projection
                        if row["group"] == group and int(row["batch_size"]) == batch
                    ]
                    means.append(float(np.mean(values)) if values else np.nan)
                    stds.append(float(np.std(values)) if values else np.nan)
                ax.errorbar(
                    batches, means, yerr=stds, marker="o", capsize=2,
                    label=group, color=colors[group], linewidth=1.4,
                )
            ax.set_title(f"{task}: {projection}")
            ax.set_ylabel("Mean fraction across layers")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            if row_index == 2:
                ax.set_xlabel("Evaluation batch size")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3)
    fig.suptitle(
        "Observed Oaken group fractions by evaluation batch size\n"
        "Whiskers show layer-to-layer standard deviation, not run uncertainty",
        y=0.995,
    )
    for ax in axes[-1]:
        ax.set_xticks(batches)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output / "sparsity_by_batch_size.png", dpi=160)
    plt.close(fig)
    return ["sparsity_by_batch_size.png"]


def selected_sparsity_sources(rows: list[dict], preferred_run_id: str = "") -> dict[str, str]:
    expected = {
        (layer, projection, group)
        for layer in range(EXPECTED_LAYERS)
        for projection in ("key", "value")
        for group in GROUPS
    }
    complete: dict[str, dict[str, dict]] = defaultdict(dict)
    for task in TASKS:
        sources = {row["source_log"] for row in rows if row["task"] == task and row["valid"]}
        for source in sources:
            source_rows = [
                row for row in rows
                if row["task"] == task and row["source_log"] == source and row["valid"]
            ]
            cells = [
                (row["layer"], row["projection"], row["group"])
                for row in source_rows
            ]
            if set(cells) == expected and len(cells) == len(expected):
                complete[task][source] = source_rows[0]

    all_sources = [meta for by_source in complete.values() for meta in by_source.values()]
    run_ids = {meta.get("run_id", "") for meta in all_sources if meta.get("run_id")}
    context_field = "run_id"
    context_value = preferred_run_id
    if not context_value and run_ids:
        coverage = {
            run_id: sum(
                any(meta.get("run_id") == run_id for meta in complete[task].values())
                for task in TASKS
            )
            for run_id in run_ids
        }
        context_value = max(coverage, key=lambda run_id: (coverage[run_id], run_id))
    elif not context_value:
        quantizer_paths = {meta.get("quantizer_path", "") for meta in all_sources if meta.get("quantizer_path")}
        if not quantizer_paths:
            return {}
        context_field = "quantizer_path"
        coverage = {
            quantizer_path: sum(
                any(meta.get("quantizer_path") == quantizer_path for meta in complete[task].values())
                for task in TASKS
            )
            for quantizer_path in quantizer_paths
        }
        context_value = max(coverage, key=lambda quantizer_path: (coverage[quantizer_path], quantizer_path))

    selected = {}
    for task in TASKS:
        candidates = [
            (source, meta) for source, meta in complete[task].items()
            if meta.get(context_field, "") == context_value
        ]
        if candidates:
            source, _ = max(
                candidates,
                key=lambda item: (
                    int(item[1].get("batch_size") or 0),
                    item[1].get("run_id", ""),
                    item[0],
                ),
            )
            selected[task] = source
    return selected


def choose_sparsity_run_id(rows: list[dict]) -> str:
    complete_sources = selected_sparsity_sources(rows)
    if not complete_sources:
        return ""
    candidate_ids = {
        row.get("run_id", "") for row in rows
        if row.get("source_log") in complete_sources.values() and row.get("run_id")
    }
    if not candidate_ids:
        return ""
    coverage = {
        run_id: sum(
            source in complete_sources.values()
            for task, source in complete_sources.items()
            if any(row["task"] == task and row["source_log"] == source and row.get("run_id") == run_id for row in rows)
        )
        for run_id in candidate_ids
    }
    return max(coverage, key=lambda run_id: (coverage[run_id], run_id))


def plot_perplexity(pairs: list[dict], output: Path) -> list[str]:
    tasks = sorted({item["task"] for item in pairs if item["metric"] == "perplexity"})
    plots = []
    for task in tasks:
        candidates = [
            item for item in pairs
            if item["task"] == task and item["metric"] == "perplexity"
        ]
        row = max(candidates, key=lambda item: item.get("run_id", ""))
        dataset_label = row.get("dataset") or task
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Original", "Oaken"], [row["original"], row["oaken"]], color=["tab:blue", "tab:orange"])
        for index, value in enumerate((row["original"], row["oaken"])):
            ax.annotate(f"{value:.4f}", (index, value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)
        metric_label = "WikiText-2 test" if task == "wikitext" else f"{dataset_label} {row.get('dataset_split', '')}".strip()
        ax.set_ylabel(f"{metric_label} perplexity (lower is better)")
        ax.set_title(f"SmolLM2-360M {metric_label} perplexity")
        ax.set_ylim(0, max(row["original"], row["oaken"]) * 1.16)
        ax.text(
            0.02, 0.96,
            f"Oaken change: {row['absolute_change']:+.4f} PPL\n({row['relative_change_percent']:+.2f}%)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
        )
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        filename = "wikitext_perplexity.png" if task == "wikitext" else f"perplexity_{task}.png"
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
        plots.append(filename)
    return plots


def runtime_manifest() -> dict:
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "packages": {},
        "package_paths": {},
        "device": "unknown",
        "cuda": "unknown",
        "nvidia_driver": "unknown",
    }
    for package in ("torch", "transformers", "datasets", "lm_eval", "pandas", "matplotlib"):
        try:
            module = __import__(package)
            manifest["packages"][package] = getattr(module, "__version__", "unknown")
            manifest["package_paths"][package] = getattr(module, "__file__", "unknown")
            if package == "torch":
                manifest["cuda"] = module.version.cuda
                if module.cuda.is_available():
                    manifest["device"] = module.cuda.get_device_name(0)
        except Exception as exc:  # metadata is supplementary to parsing
            manifest["packages"][package] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        manifest["nvidia_driver"] = result.stdout.strip().splitlines()[0]
    except Exception as exc:
        manifest["nvidia_driver"] = f"unavailable: {type(exc).__name__}: {exc}"
    return manifest


def checkpoint_metadata() -> tuple[str, str, str]:
    checkpoint_id = "HuggingFaceTB/SmolLM2-360M"
    model_dirs = (
        Path("C:/data/models/smollm2-360m"),
        Path("/data/models/smollm2-360m"),
        Path.home() / ".cache" / "huggingface" / "hub" / "models--HuggingFaceTB--SmolLM2-360M",
    )
    model_dir = next((candidate for candidate in model_dirs if candidate.exists()), model_dirs[0])
    metadata_candidates = (
        model_dir / "model.safetensors.metadata",
        model_dir / ".cache" / "huggingface" / "download" / "model.safetensors.metadata",
    )
    metadata = next((candidate for candidate in metadata_candidates if candidate.exists()), metadata_candidates[0])
    revision, weights_sha256 = "unknown", "unknown"
    if metadata.exists():
        metadata_lines = metadata.read_text(encoding="utf-8", errors="replace").splitlines()
        if metadata_lines:
            revision = metadata_lines[0].strip()
        if len(metadata_lines) > 1:
            weights_sha256 = metadata_lines[1].strip()
    return checkpoint_id, revision, weights_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--profile-device", default="not recorded")
    parser.add_argument("--profile-sample-rate", default="not recorded")
    args = parser.parse_args()
    result_root = args.result_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    metric_rows, sparsity_rows, warnings, source_files, profile_records = parse_logs(result_root)
    checkpoint_id, checkpoint_revision, checkpoint_blob_sha256 = checkpoint_metadata()
    for row in metric_rows:
        row["checkpoint_id"] = checkpoint_id
        row["checkpoint_revision"] = checkpoint_revision
        row["checkpoint_weights_sha256"] = checkpoint_blob_sha256
    for record in profile_records:
        if record["device"] == "not recorded in log":
            record["device"] = args.profile_device
        if record["sample_rate"] == "not recorded in log":
            record["sample_rate"] = args.profile_sample_rate
    pairs = make_pairs(metric_rows)
    warnings.extend(pairing_warnings(metric_rows))

    write_csv(output / "metrics.csv", metric_rows, [
        "model", "checkpoint_id", "checkpoint_revision", "checkpoint_weights_sha256",
        "method", "task", "metric", "score", "stderr", "threshold", "batch_size", "run_id",
        "dataset", "dataset_split", "text_column", "text_rows", "target_tokens", "ppl_max_length", "ppl_stride",
        "model_id", "model_directory", "checkpoint_revision",
        "quantizer_path", "source_log", "valid", "validation"
    ])
    write_csv(output / "sparsity.csv", sparsity_rows, [
        "task", "layer", "projection", "group", "fraction", "source_log", "run_id", "batch_size",
        "threshold", "quantizer_path", "valid"
    ])
    write_csv(output / "metric_pairs.csv", pairs, sorted({key for row in pairs for key in row}))

    plots = []
    selected_run_id = choose_run_id(pairs)
    sparsity_run_id = selected_run_id or choose_sparsity_run_id(sparsity_rows)
    plots.extend(plot_accuracy(metric_rows, pairs, output))
    plots.extend(plot_batch_size_sweep(pairs, output))
    plots.extend(plot_sparsity(sparsity_rows, output, sparsity_run_id))
    plots.extend(plot_sparsity_by_batch_size(sparsity_rows, output, selected_run_id))
    plots.extend(plot_perplexity(pairs, output))
    accuracy_pair_rows = primary_accuracy_pairs(pairs)
    accuracy_sources = sorted({
        source
        for row in accuracy_pair_rows
        for source in (row["original_log"], row["oaken_log"])
    })
    plot_sources = {
        "zero_shot_accuracy.png": accuracy_sources,
        "zero_shot_accuracy_delta.png": accuracy_sources,
        "zero_shot_accuracy_by_batch_size.png": sorted({
            source for row in pairs if row.get("run_id") == choose_run_id(pairs)
            and row["task"] in ("piqa", "winogrande", "hellaswag")
            for source in (row["original_log"], row["oaken_log"])
        }),
        "zero_shot_accuracy_delta_by_batch_size.png": sorted({
            source for row in pairs if row.get("run_id") == choose_run_id(pairs)
            and row["task"] in ("piqa", "winogrande", "hellaswag")
            for source in (row["original_log"], row["oaken_log"])
        }),
        "sparsity_by_layer.png": selected_sparsity_sources(sparsity_rows, sparsity_run_id),
        "sparsity_by_layer_detail.png": selected_sparsity_sources(sparsity_rows, sparsity_run_id),
        "sparsity_heatmap.png": selected_sparsity_sources(sparsity_rows, sparsity_run_id),
        "sparsity_by_batch_size.png": sorted({
            row["source_log"] for row in sparsity_rows
            if row["valid"] and row.get("run_id") == selected_run_id
            and row["task"] in ("piqa", "winogrande", "hellaswag")
            and row.get("batch_size")
        }),
    }
    ppl_tasks = sorted({row["task"] for row in pairs if row["metric"] == "perplexity"})
    for task in ppl_tasks:
        ppl_candidates = [row for row in pairs if row["task"] == task and row["metric"] == "perplexity"]
        ppl_pair = max(ppl_candidates, key=lambda row: row.get("run_id", ""))
        plot_name = "wikitext_perplexity.png" if task == "wikitext" else f"perplexity_{task}.png"
        plot_sources[plot_name] = [ppl_pair["original_log"], ppl_pair["oaken_log"]]

    profile_lines = ["Offline calibration timing (single run; not a distribution):"]
    for profile in profile_records:
        profile_lines.append(
            f"{profile['seconds']} seconds; device={profile['device']}; sample_rate={profile['sample_rate']}; "
            f"seed={profile.get('seed', 'not recorded')}; dataset={profile.get('calibration_dataset', 'not recorded')}; "
            f"split={profile.get('calibration_split', 'not recorded')}; "
            f"source={profile['source_log']}"
        )
    if not profile_records:
        profile_lines.append("No profiling duration found.")
    (output / "profile_timing.txt").write_text("\n".join(profile_lines) + "\n", encoding="utf-8")

    quantizers_used = sorted({
        row.get("oaken_quantizer_path", "") for row in pairs
        if row.get("oaken_quantizer_path", "")
    })
    manifest = {
        "model": MODEL,
        "checkpoint_id": checkpoint_id,
        "checkpoint_revision_from_local_hub_metadata": checkpoint_revision,
        "checkpoint_model_safetensors_sha256_from_local_hub_metadata": checkpoint_blob_sha256,
        "quantizers_used_by_selected_pairs": quantizers_used,
        "expected_decoder_layers": EXPECTED_LAYERS,
        "threshold": "0.04 / 0.90 / 0.06 (outer / middle / inner) for existing quantizer",
        "runtime_at_analysis_time": runtime_manifest(),
        "source_logs": source_files,
        "profile_timing": profile_records,
        "calibration_run": {
            "command_template": "python oaken_preprocess_activation.py -m smollm2 -s 360m -t wikitext -f <outer> <middle> <inner> -b 1 --sample-rate <rate> --seed <seed> --dataset-split <calibration-split> --gpu-count 1 -o quantizer/oaken/<run-id>.json",
            "device": args.profile_device,
            "sample_rate": args.profile_sample_rate,
            "calibration_split": "read from profile log when available; historical logs may not record it",
            "thresholds_in_paired_results": sorted({row.get("threshold", "") for row in pairs if row.get("threshold")}),
            "batch_size": 1,
        },
        "plots": plots,
        "plot_sources": plot_sources,
        "warnings": warnings,
        "notes": [
            "Current runtime metadata describes analysis time, not necessarily the runtime that produced older logs.",
            "Only baseline/Oaken logs carrying the same standalone OAKEN_RUN_ID are paired; legacy task/batch-only matches are left unpaired.",
            "PPL uses token-weighted window losses and counts labels actually scored after causal shifting; rerun both baseline and Oaken for comparable values after this change.",
            "Harness standard errors are not repeated-run uncertainty.",
            "Sparsity aggregates are unweighted per-layer averages and are not memory savings or effective bitwidth.",
            "Serving throughput and latency are not measured by these accuracy logs.",
        ],
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"Parsed {len(metric_rows)} metric rows and {len(sparsity_rows)} sparsity rows.")
    print(f"Wrote analysis artifacts to {output}")
    print(f"Plots: {', '.join(plots) if plots else 'none (no validated paired data)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
