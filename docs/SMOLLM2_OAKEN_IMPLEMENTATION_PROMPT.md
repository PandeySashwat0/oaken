# Implementation prompt: isolated SmolLM2 support for Oaken evaluation

This document is a ready-to-use work order for a coding AI. It was prepared from a read-through of the current Oaken evaluation path. Implement only the scoped SmolLM2 addition; do not broaden support for other model families.

## Goal

Add an isolated path for running the existing Oaken offline KV activation profiling, Oaken quantization evaluation, and comparable original-model evaluation with **HuggingFaceTB/SmolLM2-360M** on one local CUDA GPU (target machine: RTX 4050). Keep every current model configuration, existing all-model test list, and existing model result unchanged.

Use the base checkpoint `HuggingFaceTB/SmolLM2-360M` as the initial target, not the Instruct checkpoint. The base model is the cleaner choice for language-model perplexity evaluation. Confirm the downloaded checkpoint’s `config.json` and the installed repository Transformers fork before deciding the exact loader. Its published config identifies `model_type: llama` and `architectures: [LlamaForCausalLM]`, but this alone does not prove compatibility with this repository’s older/pinned Transformers code or every Oaken assumption.

## Repository findings to honor

- Root `README.md` describes this codebase as an evaluation implementation. The root `scripts/accuracy_oaken.py` establishes the Oaken evaluation convention: calibrate on WikiText with `THRESHOLD = "0.04 0.9 0.06"`, `SAMPLING_RATE = 1.0`, and batch size 1; then evaluate Oaken WikiText perplexity and, for the Llama2 branch, PIQA, Winogrande, and HellaSwag. That script does not run a separate unquantized accuracy baseline; the `result/original/` log is the profiling run, not an original-model benchmark result.
- Do **not** add SmolLM2 to `MODEL_LIST`, `SIZE_LIST`, or `N_GPUS` in `scripts/accuracy_oaken.py`. That shared list and its behavior must remain byte-for-byte unchanged. Add a standalone entry point for SmolLM2 so the new run is opt-in and cannot alter other tests.
- Model path resolution is centralized in `src/model.py` (`MODEL_STORAGE_PREFIX`, `get_model_path`, `get_model`). Current local names follow `{family}-{size}`. `src/tokenizer.py` selects tokenizers by model key. `src/util.py:get_model_device_map` partitions modules by explicit model-family cases.
- Oaken preprocessing in `oaken_preprocess_activation.py` obtains `model.get_decoder().layers`, then hooks each layer’s `self_attn.k_proj` and `self_attn.v_proj`. It accumulates thresholds using the supplied calibration runner and writes the established JSON quantizer schema.
- Oaken evaluation in `oaken_main.py:multi_group_oaken_main` hooks the same key/value projections, applies `MultiThresholdTokenwiseQuantizer`, and reports per-layer and aggregate sparsity. It also expects `model.get_decoder().layers` and the existing quantizer JSON shape.
- `eval_perplexity.py` evaluates `wikitext-2-raw-v1` test split with a 2048-token window/stride. `eval_workload.py` delegates zero-shot metrics through `src/evaluate.py` and the bundled lm-evaluation-harness. Preserve these runners and their task names, metrics, and dataset semantics.
- Current Oaken accuracy runner sends zero-shot tasks only when `model == "llama2"`; a separate SmolLM2 runner must explicitly execute the equivalent task list. Do not change the existing conditional.
- The evaluation scripts do not benchmark end-to-end hardware throughput/latency. Oaken output includes accuracy and sparsity; preprocessing reports elapsed calibration time. Do not describe these results as measured RTX 4050 serving speedups. Any optional timing must be clearly labeled supplemental and must not replace the established accuracy path.
- Do not modify KIVI, KVQuant, QServe, Tender, Atom, `LLMServingSim/`, or vendored `transformers/` / lm-evaluation-harness code for this task.

## Required integration

1. **Choose an isolated external model key.** Use a clear key such as `smollm2` and size `360m`. Its default local directory should be distinct, e.g. `${MODEL_STORAGE_PREFIX}/smollm2-360m`. Do not route it through the existing `llama2` key or `llama2-*` directory; do not repurpose `MODEL_STORAGE_PREFIX`, shared model entries, quantizer files, or results belonging to another model.
2. **Inspect before coding.** Read the exact local checkpoint config after download and inspect the installed repo’s `LlamaConfig`, `LlamaForCausalLM`, model state-dict key names, `get_decoder()` behavior, layer list, and `self_attn.k_proj`/`v_proj` output shapes. Establish that the repository’s pinned Transformers can load the checkpoint. If compatibility fails, make the smallest isolated compatibility change inside the new model branch; do not upgrade dependencies or patch the shared Llama implementation without evidence and a regression check.
3. **Add model path, tokenizer, loader, and device-map handling.** Add one case for `smollm2` in `src/model.py`, `src/tokenizer.py`, and `src/util.py`, following existing style. Load using the compatible Llama causal LM implementation and the existing FP16/cache/device-map conventions if confirmed compatible. Use `AutoTokenizer` from the SmolLM2 local path with the same slow-tokenizer setting as existing families unless checkpoint validation demonstrates that the pinned tokenizer requires a different setting. Verify the actual named modules fit the device map. One GPU is the primary supported path; do not make multi-GPU claims without validating it.
4. **Add a download option without changing current defaults.** Add a disabled-by-default `DOWNLOAD_SMOLLM2_360M` switch and a snapshot download entry using the exact official repo ID and the separate `smollm2-360m` local directory. Do not put credentials in source or change the values/behavior of existing download flags.
5. **Keep Oaken quantization semantics unchanged.** Reuse the existing preprocessing runner, threshold calculation, sampling, JSON schema, quantizer, and Oaken hooks. Do not fork or alter quantizer arithmetic for this model. Confirm the calibration yields non-empty, finite thresholds for every decoder layer and key/value projection, and that the produced file has one row per actual model layer and the expected group count.
6. **Add an isolated Oaken run script.** Create a dedicated script (suggested name `scripts/accuracy_oaken_smollm2.py`) that only runs `smollm2-360m`, defaults to one GPU and batch size 1, uses the existing threshold and sample-rate defaults, and preserves the established sequence:
   - Oaken offline profiling on WikiText;
   - Oaken WikiText perplexity evaluation with the generated quantizer JSON;
   - Oaken zero-shot runs for PIQA, Winogrande, and HellaSwag using the same harness, batch size, and task names as the existing Oaken Llama2 methodology.
   A separate unquantized baseline on the same tasks is recommended for interpreting accuracy deltas, but label it clearly as an additive reference run, because it is not performed by the current `accuracy_oaken.py`. Keep its logs distinct from profiling logs and Oaken logs. Use unique names under `quantizer/oaken/`, `result/original/`, and `result/oaken/`, for example `smollm2-360m.json` and `smollm2-360m-{task}.txt`; if saving baseline results, use clearly marked `*-baseline-*` filenames and do not mislabel profiling logs as baseline metrics. Fail fast on a failed subprocess and do not silently treat missing output as success. Match the repo’s Linux/CUDA execution convention, while constructing subprocess arguments safely rather than relying on shell string concatenation. Support a GPU selection override without editing the script and clearly print the resolved model path, model ID, GPU selection, threshold, and output locations.
7. **Document setup and invocation.** Add a short section to root `README.md` for the opt-in model download, local path, and standalone command. Clearly state that this addition does not alter existing accuracy scripts. Document the official checkpoint ID, base (non-Instruct) selection, datasets/tasks, threshold, and the meaning/limits of the reported metrics.

## Scope guardrails

- Preserve existing model aliases, download flag defaults, configs, scripts, quantizer files, result files, and baseline methodology.
- Do not change shared evaluation code just to make the new runner work unless a demonstrated SmolLM2 incompatibility requires it. If shared code must change, isolate it behind the new model key and verify all existing model branches remain behaviorally identical.
- Do not label SmolLM2 results as comparable to the paper’s larger-model results. This is a small-model pipeline validation and a model-specific accuracy result.
- Do not claim hardware acceleration, serving throughput, latency, or RTX 4050 performance improvement from the accuracy runner. No such benchmark is currently implemented in this Oaken path.
- Preserve output locations and schemas used by existing consumers; add only SmolLM2-specific names.

## Verification required from the implementing AI

Do not stop after editing. Report the exact files changed and complete the following checks, recording commands and outcomes:

1. Static/syntax checks for changed Python files and inspect the diff to confirm existing model lists, model flags, thresholds, and paths are unchanged.
2. A CPU-only loader smoke check, if the environment allows, proving local config/tokenizer/model resolve and layer/module names match; otherwise report why it could not run.
3. On a CUDA device, run original WikiText perplexity, Oaken profiling, then Oaken WikiText perplexity with the generated quantizer, checking finite values and expected layer/group counts.
4. Run Oaken PIQA, Winogrande, and HellaSwag once each with the same batch size and harness settings as the established script. If an unquantized baseline is included, run it on the same tasks and label it as a supplemental reference. Report metric names and outputs without inventing aggregate metrics.
5. Confirm a command using an existing model key still resolves to its pre-existing local path and branch; inspect only or run a lightweight existing-model smoke test if the environment supports it. Do not launch the full expensive model matrix.
6. Confirm failure behavior for missing checkpoint/quantizer and nonzero child-process exit is clear and nonzero.
7. Provide a concise result table with baseline/Oaken values per task, GPU and software versions, model revision, threshold, and any deviations. Do not commit downloaded checkpoints or generated result/quantizer artifacts unless explicitly requested.

If the checkpoint cannot be loaded by the pinned Transformers version or its module layout is incompatible with Oaken’s hook location, stop and report the concrete mismatch and minimal options. Do not silently switch to a different model, alter another model’s config, upgrade dependencies, or claim support without a successful end-to-end Oaken run.

## Completion criteria

The addition is complete only when the isolated script can run baseline and Oaken evaluation with the official SmolLM2-360M base checkpoint, the Oaken quantizer JSON is generated and consumed successfully, the requested accuracy tasks finish, existing model configs/scripts remain unchanged, and the final report distinguishes measured accuracy/sparsity from unmeasured hardware performance.
