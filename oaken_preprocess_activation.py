import torch
import numpy as np
import argparse
from functools import partial
import json
from statistics import median
import time
from pathlib import Path

from src.model import get_model
from src.tokenizer import get_tokenizer
from eval_perplexity import eval_perplexity
from eval_workload import run_model

def common_main(args):
    print("= Run Configuration ===================")
    print(f"Model name: {args.model}")
    print(f"Model size: {args.model_size}")
    print(f"Activation outlier list: {args.list_fracs}")
    print(f"Task: {args.task}")
    print(f"Batch size: {args.batch_size}")
    print(f"Calibration text dataset: {args.dataset_path}/{args.dataset_config}")
    print(f"Calibration dataset split: {getattr(args, 'dataset_split', 'train')}")
    print(f"Calibration sample rate: {args.sample_rate}")
    print(f"Calibration seed: {args.seed}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Output: {args.output_file}")
    print("=======================================")

    torch_device = "cuda"
    tokenizer = get_tokenizer(args.model, args.model_size)
    model = get_model(torch_device, tokenizer, args.model, args.model_size, args.gpu_count, args.gpu_start_idx)
    return torch_device, tokenizer, model


def validate_args(args):
    if len(args.list_fracs) < 2:
        raise ValueError("At least two group fractions are required")
    if any(frac <= 0 for frac in args.list_fracs) or abs(sum(args.list_fracs) - 1.0) >= 1e-6:
        raise ValueError("Group fractions must all be positive and sum to 1.0")
    if not 0 < args.sample_rate <= 1:
        raise ValueError("sample_rate must be in the interval (0, 1]")
    if args.max_length < 2 or args.stride < 1 or args.stride > args.max_length:
        raise ValueError("Require max_length >= 2 and 1 <= stride <= max_length")
    if args.limit_sequences is not None and args.limit_sequences < 1:
        raise ValueError("limit_sequences must be positive when provided")
    if args.limit_texts is not None and args.limit_texts < 1:
        raise ValueError("limit_texts must be positive when provided")
    if args.limit_sequences is not None and args.task != "wikitext":
        raise ValueError("--limit-sequences applies only to WikiText perplexity calibration")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided")


def multi_key_value_tokenwise_main(args, runner):
    print("Called multi_key_value_tokenwise_main")
    torch_device, tokenizer, model = common_main(args)
    n_layer = len(model.get_decoder().layers)
    n_quant_group: int = len(args.list_fracs)

    start_time = time.monotonic()

    stat = {
        "key": [{
            "upper_threshold": [0.0 for _ in range(n_quant_group)],
            "lower_threshold": [0.0 for _ in range(n_quant_group)],
            "counter": 0,
        } for _ in range(n_layer)],
        "value": [{
            "upper_threshold": [0.0 for _ in range(n_quant_group)],
            "lower_threshold": [0.0 for _ in range(n_quant_group)],
            "counter": 0,
        } for _ in range(n_layer)],
    }

    sample_rate = args.sample_rate
    observations = None
    if args.observation_output:
        if not 0 <= args.observation_layer < n_layer:
            raise ValueError(f"observation layer must be between 0 and {n_layer - 1}")
        if args.observation_tokens < 1:
            raise ValueError("observation token count must be positive")
        observations = {
            projection: {
                "minimum": [float("inf")] * n_layer,
                "maximum": [float("-inf")] * n_layer,
                "sample": None,
            }
            for projection in ("key", "value")
        }

    def observe_activation(projection, layer, output):
        if observations is None:
            return
        values = output.detach().float()
        record = observations[projection]
        record["minimum"][layer] = min(record["minimum"][layer], values.min().item())
        record["maximum"][layer] = max(record["maximum"][layer], values.max().item())
        if layer == args.observation_layer and record["sample"] is None:
            record["sample"] = values[0, :args.observation_tokens, :].cpu().numpy()

    def get_value_activation_stat_hook(i, module, input, output):
        observe_activation("value", i, output)
        if sample_rate != 1.0:
            sample_count = max(1, int(sample_rate * output.size(1)))
            sampled_indices = torch.randperm(output.size(1))[:sample_count]
            output_float32 = output[:,sampled_indices,:].float()
        else:
            output_float32 = output.float()
        accumulated_frac = 0.0
        for idx, frac in enumerate(args.list_fracs):
            accumulated_frac += frac
            stat["value"][i]["upper_threshold"][idx] += \
                torch.quantile(output_float32, 1 - accumulated_frac / 2.0, dim=None, interpolation="higher").half().cpu().item()
            stat["value"][i]["lower_threshold"][idx] += \
                torch.quantile(output_float32, accumulated_frac / 2.0, dim=None, interpolation="lower").half().cpu().item()
        stat["value"][i]["counter"] += 1
        return output
        
    def get_key_activation_stat_hook(i, module, input, output):
        # return output
        observe_activation("key", i, output)
        if sample_rate != 1.0:
            sample_count = max(1, int(sample_rate * output.size(1)))
            sampled_indices = torch.randperm(output.size(1))[:sample_count]
            output_float32 = output[:,sampled_indices,:].float()
        else:
            output_float32 = output.float()
        accumulated_frac = 0.0
        for idx, frac in enumerate(args.list_fracs):
            accumulated_frac += frac
            stat["key"][i]["upper_threshold"][idx] += \
                torch.quantile(output_float32, 1 - accumulated_frac / 2.0, dim=None, interpolation="higher").half().cpu().item()
            stat["key"][i]["lower_threshold"][idx] += \
                torch.quantile(output_float32, accumulated_frac / 2.0, dim=None, interpolation="lower").half().cpu().item()
        stat["key"][i]["counter"] += 1
        return output

    # Register forward hooks to KV results
    for i, decoder in enumerate(model.get_decoder().layers):
        decoder.self_attn.k_proj.register_forward_hook(partial(get_key_activation_stat_hook, i))
        decoder.self_attn.v_proj.register_forward_hook(partial(get_value_activation_stat_hook, i))
    
    # Seed calibration subsampling so repeated runs with the same inputs are
    # reproducible. lm-eval also initializes its own benchmark seeds.
    torch.manual_seed(args.seed)

    # Run inference
    runner(args, model, tokenizer, torch_device)

    # Post-Processing
    quantizer_stat = {
        "n_quant_group": n_quant_group,
        "key": {
            "upper_threshold": [[0.0 for j in range(n_quant_group)] for i in range(n_layer)],
            "lower_threshold": [[0.0 for j in range(n_quant_group)] for i in range(n_layer)],
        },
        "value": {
            "upper_threshold": [[0.0 for j in range(n_quant_group)] for i in range(n_layer)],
            "lower_threshold": [[0.0 for j in range(n_quant_group)] for i in range(n_layer)],
        }
    }
    for i in range(n_layer):
        if stat["key"][i]["counter"] == 0 or stat["value"][i]["counter"] == 0:
            raise RuntimeError(f"No K/V activations were collected for decoder layer {i}")
        for j in range(n_quant_group):
            quantizer_stat["key"]["upper_threshold"][i][j] = \
                (stat["key"][i]["upper_threshold"][j] / stat["key"][i]["counter"])
            quantizer_stat["key"]["lower_threshold"][i][j] = \
                (stat["key"][i]["lower_threshold"][j] / stat["key"][i]["counter"])
            quantizer_stat["value"]["upper_threshold"][i][j] = \
                (stat["value"][i]["upper_threshold"][j] / stat["value"][i]["counter"])
            quantizer_stat["value"]["lower_threshold"][i][j] = \
                (stat["value"][i]["lower_threshold"][j] / stat["value"][i]["counter"])
            
    end_time = time.monotonic()
    print(f"Elapsed time: {end_time - start_time} seconds")

    # Write result to json file
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode="w", encoding="utf-8") as f:
        json.dump(quantizer_stat, f, indent=2)
    if observations is not None:
        observation_path = Path(args.observation_output)
        if observations["key"]["sample"] is None or observations["value"]["sample"] is None:
            raise RuntimeError("Observation hooks did not capture the requested K/V sample")
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            observation_path,
            key_min=np.asarray(observations["key"]["minimum"], dtype=np.float64),
            key_max=np.asarray(observations["key"]["maximum"], dtype=np.float64),
            value_min=np.asarray(observations["value"]["minimum"], dtype=np.float64),
            value_max=np.asarray(observations["value"]["maximum"], dtype=np.float64),
            sample_layer=np.asarray(args.observation_layer),
            sample_key=observations["key"]["sample"],
            sample_value=observations["value"]["sample"],
        )
        print(f"Activation observations written to {observation_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the profiling of the model")
    parser.add_argument("-t", "--task",
                      type=str, required=True, dest="task", help="The task to evaluate the model on.")
    parser.add_argument("-m", "--model",
                      type=str, required=True, dest="model", help="The model to evaluate.")
    parser.add_argument("-s", "--size",
                      type=str, required=True, dest="model_size", help="The size of the model to evaluate.")
    parser.add_argument("-o", "--output",
                      type=str, required=True, dest="output_file", help="Output file path for activation stats.")
    parser.add_argument("-f", "--list_fracs", nargs='+',
                      type=float, required=True, dest="list_fracs", help="List of activation outlier percentage.")
    parser.add_argument("-b", "--batch-size", default=1,
                      type=int, required=False, dest="batch_size", help="The batch size to use for the evaluation.")
    parser.add_argument("--sample-rate", default=1.0,
                        type=float, required=False, dest="sample_rate", help="Sampling rate of torch.quantile.")
    parser.add_argument("--dataset-split", default="train",
                        type=str, dest="dataset_split",
                        help="Text calibration split (default: train).")
    parser.add_argument("--dataset-path", default="wikitext",
                        help="Hugging Face text dataset path for WikiText-style calibration.")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1",
                        help="Dataset config; pass an empty string to omit it.")
    parser.add_argument("--text-column", default="text",
                        help="Text column used by perplexity calibration.")
    parser.add_argument("--max-length", default=2048, type=int,
                        help="WikiText calibration context window in tokens (default: 2048).")
    parser.add_argument("--stride", default=2048, type=int,
                        help="WikiText calibration window stride (default: 2048).")
    parser.add_argument("--limit-sequences", default=None, type=int,
                        help="Optional number of WikiText windows for short diagnostic capture.")
    parser.add_argument("--limit-texts", default=None, type=int,
                        help="Optional number of text rows loaded before calibration tokenization.")
    parser.add_argument("--observation-output", default="", type=str,
                        help="Optional .npz path for per-layer K/V extrema and a sample activation map.")
    parser.add_argument("--observation-layer", default=0, type=int,
                        help="Decoder layer used for the token/channel sample map.")
    parser.add_argument("--observation-tokens", default=512, type=int,
                        help="Maximum rows retained in the sample activation map.")
    parser.add_argument("--limit", default=None, type=float,
                        help="Optional lm-eval task limit for short non-WikiText observation runs.")
    parser.add_argument("--seed", default=1234, type=int,
                        help="Seed for random calibration token subsampling (default: 1234).")
    
    # Arguments for GPU configuration
    parser.add_argument("--gpu-start-idx", default=0,
                        type=int, dest="gpu_start_idx", help="The index of the first GPU to use.")
    parser.add_argument("--gpu-count", default=1,
                        type=int, dest="gpu_count", help="The number of GPUs to use.")
    
    args = parser.parse_args()

    validate_args(args)
    if args.task == "wikitext":
        multi_key_value_tokenwise_main(args, eval_perplexity)
    else:
        multi_key_value_tokenwise_main(args, run_model)
