"""Plot per-layer K/V ranges and token-by-channel activation samples."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def named_paths(values, option):
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} must be NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError(f"{option} must be NAME=PATH, got {value!r}")
        if name in parsed:
            raise ValueError(f"Duplicate {option} name: {name}")
        parsed[name] = Path(path)
    return parsed


def read_observation(path: Path, requested_layer: int):
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "key_min", "key_max", "value_min", "value_max", "sample_layer",
            "sample_key", "sample_value",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {', '.join(sorted(missing))}")
        data = {key: np.asarray(archive[key]) for key in required}
    layer = int(data["sample_layer"])
    if layer != requested_layer:
        raise ValueError(
            f"{path} contains sample layer {layer}, but --layer={requested_layer}; "
            "rerun preprocessing with --observation-layer set to the requested layer"
        )
    layer_count = len(data["key_min"])
    for name in ("key_max", "value_min", "value_max"):
        if data[name].ndim != 1 or len(data[name]) != layer_count:
            raise ValueError(f"{path}: {name} must be a vector with {layer_count} layers")
    if not 0 <= requested_layer < layer_count:
        raise ValueError(f"--layer={requested_layer} is outside the {layer_count}-layer model")
    for name in ("key_min", "key_max", "value_min", "value_max"):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"{path}: {name} contains non-finite values")
    for name in ("key", "value"):
        matrix = data[f"sample_{name}"]
        if matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).all():
            raise ValueError(f"{path}: sample_{name} must be a non-empty finite token/channel matrix")
    return data


def read_quantizer(path: Path, layer: int):
    data = json.loads(path.read_text(encoding="utf-8"))
    thresholds = {}
    for projection in ("key", "value"):
        lower = data[projection]["lower_threshold"]
        upper = data[projection]["upper_threshold"]
        if layer >= len(lower) or layer >= len(upper) or not lower[layer] or not upper[layer]:
            raise ValueError(f"{path}: missing {projection} thresholds for layer {layer}")
        lower_value, upper_value = float(lower[layer][0]), float(upper[layer][0])
        if not np.isfinite([lower_value, upper_value]).all() or lower_value >= upper_value:
            raise ValueError(f"{path}: invalid {projection} outer thresholds for layer {layer}")
        thresholds[projection] = (lower_value, upper_value)
    return thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observation", action="append", required=True,
        help="Named observation archive as NAME=FILE.npz; repeat to compare workloads.",
    )
    parser.add_argument(
        "--quantizer", action="append", default=[],
        help="Matching thresholds as NAME=FILE.json; repeat to overlay group boundaries.",
    )
    parser.add_argument("--layer", type=int, default=0,
                        help="Layer used for token/channel activation maps (default: 0).")
    parser.add_argument("--output", type=Path, default=Path("smollm2_activation_observations.png"))
    args = parser.parse_args()

    try:
        observations = named_paths(args.observation, "--observation")
        quantizer_paths = named_paths(args.quantizer, "--quantizer")
        for name, path in observations.items():
            if not path.is_file():
                raise FileNotFoundError(f"observation file for {name!r} does not exist: {path}")
        for name, path in quantizer_paths.items():
            if name not in observations or not path.is_file():
                raise FileNotFoundError(f"quantizer {name!r} must match an observation and exist: {path}")
        data_by_name = {
            name: read_observation(path, args.layer) for name, path in observations.items()
        }
        thresholds_by_name = {
            name: read_quantizer(path, args.layer) for name, path in quantizer_paths.items()
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))

    layer_counts = {len(data["key_min"]) for data in data_by_name.values()}
    if len(layer_counts) != 1:
        parser.error(f"observation files have inconsistent decoder-layer counts: {sorted(layer_counts)}")

    fig, axes = plt.subplots(
        1 + len(observations), 2,
        figsize=(15, 3.4 * (1 + len(observations))),
        squeeze=False,
        constrained_layout=True,
    )
    colors = plt.get_cmap("tab10")
    for index, (name, data) in enumerate(data_by_name.items()):
        layers = np.arange(len(data["key_min"]))
        color = colors(index % 10)
        axes[0, 0].plot(layers, data["key_max"], color=color, label=f"{name} max")
        axes[0, 0].plot(layers, data["key_min"], color=color, linestyle="--", label=f"{name} min")
        axes[0, 1].plot(layers, data["value_max"], color=color, label=f"{name} max")
        axes[0, 1].plot(layers, data["value_min"], color=color, linestyle="--", label=f"{name} min")
    for ax, title in zip(axes[0], ("Key projection activation extrema", "Value projection activation extrema")):
        ax.set_title(title)
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("Activation value")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2)

    for row, (name, data) in enumerate(data_by_name.items(), start=1):
        for column, projection in enumerate(("key", "value")):
            ax = axes[row, column]
            matrix = data[f"sample_{projection}"]
            limit = max(float(np.quantile(np.abs(matrix), 0.99)), 1e-8)
            image = ax.imshow(
                matrix, aspect="auto", origin="lower", cmap="coolwarm",
                vmin=-limit, vmax=limit, interpolation="nearest",
            )
            ax.set_title(f"{name} {projection.upper()} activation sample, layer {args.layer}")
            ax.set_xlabel("Channel index")
            ax.set_ylabel("Sample token index")
            thresholds = thresholds_by_name.get(name)
            if thresholds is not None:
                lower, upper = thresholds[projection]
                outside = (matrix <= lower) | (matrix >= upper)
                if outside.any() and (~outside).any():
                    ax.contour(outside.astype(float), levels=[0.5], colors=["black"], linewidths=0.4)
            fig.colorbar(image, ax=ax, label="Activation value", shrink=0.8)

    fig.suptitle(
        "SmolLM2 K/V activation observations by workload "
        "(ranges and samples; not a serving benchmark)"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
    print(f"Wrote {args.output}; workloads={', '.join(observations)}; sample layer={args.layer}")


if __name__ == "__main__":
    main()
