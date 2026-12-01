import torch
import argparse
import json
from functools import partial
from tqdm import tqdm
from datasets import load_dataset

from src.model import get_model, get_model_path
from src.tokenizer import get_tokenizer

def main(args):
    print("= Run Configuration ===================")
    print(f"Model name: {args.model}")
    print(f"Model size: {args.model_size}")
    print(f"Task: {args.task}")
    print(f"Single run: {args.single_run}")
    print(f"Quantization method: {args.quant_method}")
    print(f"Quantizer path: {args.quantizer_path}")
    print(f"OAKEN_MODEL_ID: {args.model}-{args.model_size}")
    try:
        model_directory = get_model_path(args.model, args.model_size)
    except ValueError:
        model_directory = "loader-defined"
    print(f"OAKEN_MODEL_DIRECTORY: {model_directory}")
    if args.run_id:
        print(f"OAKEN_RUN_ID: {args.run_id}")
    print(f"Used GPUs: {args.gpu_start_idx} - {args.gpu_start_idx + args.gpu_count - 1}")
    print("=======================================")

    torch_device = "cuda"
    tokenizer = get_tokenizer(args.model, args.model_size)

    if args.quant_method == "kivi":
        from kivi_main import get_kivi_eval_model
        model = get_kivi_eval_model(torch_device, tokenizer, args.model, args.model_size, args.gpu_count, args.gpu_start_idx, do_eval=True)
    elif args.quant_method == "tender":
        from tender_main import get_tender_model
        model = get_tender_model(torch_device, tokenizer, args.model, args.model_size, args.gpu_count, args.gpu_start_idx)
    else:
        model = get_model(torch_device, tokenizer, args.model, args.model_size, args.gpu_count, args.gpu_start_idx)
    model_config = getattr(model, "config", None)
    checkpoint_revision = getattr(model_config, "_commit_hash", "not recorded") or "not recorded"
    print(f"OAKEN_CHECKPOINT_REVISION: {checkpoint_revision}")

    match args.quant_method:
        case "oaken":
            from oaken_main import multi_group_oaken_main
            print("Running oaken")
            multi_group_oaken_main(args, model, tokenizer, torch_device, eval_perplexity)
        case "kvquant":
            from kvquant_main import kvquant_main
            print("Running KVQuant")
            kvquant_main(args, model, tokenizer, torch_device, eval_perplexity)
        case "qserve":
            from qserve_main import qserve_main
            print("Running QServe")
            qserve_main(args, model, tokenizer, torch_device, eval_perplexity)
        case "kivi":
            from kivi_main import kivi_main
            print("Running KIVI")
            kivi_main(args, model, tokenizer, torch_device, eval_perplexity)
        case "tender":
            from tender_main import tender_main
            print("Running Tender")
            tender_main(args, model, tokenizer, torch_device, eval_perplexity)
        case _:
            print("Running Original Model")
            eval_perplexity(args, model, tokenizer, torch_device)

def eval_perplexity(args, model, tokenizer, device):
    if hasattr(args, "single_run") and args.single_run:
        input_prompt = input("Enter the input prompt: ")
        assert(input_prompt != "")
        input_tensor = tokenizer.encode(input_prompt, return_tensors="pt").to(device)
        output = model.generate(input_tensor, max_length=100)
        print(f"Model output: {tokenizer.decode(output[0], skip_special_tokens=True)}")
        return

    # Code from huggingface: https://huggingface.co/docs/transformers/ko/perplexity
    dataset_path = getattr(args, "dataset_path", "wikitext")
    dataset_config = getattr(args, "dataset_config", "wikitext-2-raw-v1")
    dataset_split = getattr(args, "dataset_split", "test")
    text_column = getattr(args, "text_column", "text")
    if dataset_config:
        dataset = load_dataset(dataset_path, dataset_config, split=dataset_split)
    else:
        dataset = load_dataset(dataset_path, split=dataset_split)
    if text_column not in dataset.column_names:
        raise ValueError(
            f"Text column {text_column!r} is absent from {dataset_path}/{dataset_config} "
            f"split={dataset_split}; available columns: {dataset.column_names}"
        )
    limit_texts = getattr(args, "limit_texts", None)
    if limit_texts is not None:
        if limit_texts < 1:
            raise ValueError("limit_texts must be positive when provided")
        selected_dataset = dataset.select(range(min(limit_texts, len(dataset))))
    else:
        selected_dataset = dataset
    texts = [
        row[text_column]
        for row in selected_dataset
        if isinstance(row.get(text_column), str) and row[text_column].strip()
    ]
    if not texts:
        raise ValueError(f"No non-empty text found in {dataset_path}/{dataset_config} split={dataset_split}")
    encodings = tokenizer("\n\n".join(texts), return_tensors="pt")

    max_length = getattr(args, "max_length", 2048)
    stride = getattr(args, "stride", 2048)
    if max_length < 2 or stride < 1 or stride > max_length:
        raise ValueError(f"Require 2 <= max_length and 1 <= stride <= max_length; received stride={stride}, max_length={max_length}")
    seq_len = encodings.input_ids.size(1)

    total_nll = torch.zeros((), dtype=torch.float64, device=device)
    total_target_tokens = 0
    prev_end_loc = 0
    window_starts = range(0, seq_len, stride)
    limit_sequences = getattr(args, "limit_sequences", None)
    if limit_sequences is not None:
        if limit_sequences < 1:
            raise ValueError("limit_sequences must be positive when provided")
        window_starts = range(0, min(seq_len, stride * limit_sequences), stride)
    for begin_loc in tqdm(window_starts):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss

        # Causal-LM loss shifts labels by one position internally. Count the
        # labels that are actually scored (not the nominal window span), then
        # weight each mean loss by that count for token-weighted corpus PPL.
        scored_tokens = int(target_ids[:, 1:].ne(-100).sum().item())
        if scored_tokens == 0:
            raise ValueError(
                f"PPL window at token {begin_loc} contains no scored target tokens; "
                "use a larger max_length or a different stride"
            )
        total_nll += neg_log_likelihood.double() * scored_tokens
        total_target_tokens += scored_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    if total_target_tokens == 0:
        raise ValueError("Perplexity evaluation produced no target tokens")
    ppl = torch.exp(total_nll / total_target_tokens)
    print(f"Dataset: {dataset_path}/{dataset_config} split={dataset_split} text_column={text_column}")
    print(f"Text rows: {len(texts)}")
    print(f"Target tokens: {total_target_tokens}; max_length={max_length}; stride={stride}")
    print(ppl)
    return ppl

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the evaluation of a model on a set of tasks.")
    parser.add_argument("-t", "--task",
                      type=str, required=False, dest="task", help="The task to evaluate the model on.")
    parser.add_argument("--single-run",
                      action="store_true", dest="single_run", help="Whether to run the inference only once.")
    parser.add_argument("-m", "--model", default="gpt2",
                      type=str, required=False, dest="model", help="The model to evaluate.")
    parser.add_argument("-s", "--size",
                      type=str, required=False, dest="model_size", help="The size of the model to evaluate.")
    parser.add_argument("--dataset-path", default="wikitext", help="Hugging Face dataset path for text PPL.")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1", help="Dataset config; empty string omits it.")
    parser.add_argument("--dataset-split", default="test", help="Dataset split used for PPL (default: test).")
    parser.add_argument("--text-column", default="text", help="Text column to concatenate for PPL.")
    parser.add_argument("--run-id", default="", help="Optional ID for pairing separate baseline/Oaken log files.")
    parser.add_argument("--max-length", type=int, default=2048, help="PPL context window in tokens.")
    parser.add_argument("--stride", type=int, default=2048, help="PPL window stride in tokens.")
    parser.add_argument("--limit-sequences", type=int, default=None,
                        help="Optional number of PPL windows for a short diagnostic run.")
    parser.add_argument("--limit-texts", type=int, default=None,
                        help="Optional number of dataset text rows to load before tokenization.")
    
    parser.add_argument("-q", "--quantizer",
                        type=str, required=False, dest="quantizer_path", help="channel-wise quantization information.")
    parser.add_argument("--quant-method",
                      type=str, required=True, dest="quant_method", help="Output file path for activation stats.")
    
    # Arguments for Oaken
    parser.add_argument("-f", "--outlier_frac", default=0.01,
                        type=float, required=False, dest="outlier_frac", help="activation outlier percentage.")
    parser.add_argument("--quant-outlier",
                        action="store_true", dest="quant_outlier", help="Whehter to quantize outliers.")
    
    # Arguments for GPU configuration
    parser.add_argument("--gpu-start-idx", default=0,
                        type=int, dest="gpu_start_idx", help="The index of the first GPU to use.")
    parser.add_argument("--gpu-count", default=1,
                        type=int, dest="gpu_count", help="The number of GPUs to use.")
    
    args = parser.parse_args()

    main(args)
