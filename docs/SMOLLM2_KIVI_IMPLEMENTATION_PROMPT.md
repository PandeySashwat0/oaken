# AI implementation prompt: evaluate standard KIVI on SmolLM2-360M

## Assignment

Inspect this repository and implement a reproducible KIVI-versus-original evaluation for the local `HuggingFaceTB/SmolLM2-360M` checkpoint. Preserve KIVI's quantization algorithm. Complete code, environment guidance, tests/smoke checks, result organization, and documentation first. **Do not launch a full WikiText or zero-shot evaluation matrix, nor any multi-hour run.** End with exact staged commands for the user to run after reviewing the implementation.

The user requires a standard-algorithm comparison. Keep KIVI's algorithm implementation unchanged. Model-name routing, checkpoint loading, Transformers compatibility adapters, argument propagation, log organization, and benchmark harness integration are allowed only when they do not change KIVI's quantization math or cache semantics. If a required fix would change the algorithm, stop before that fix and explain the issue and options.

## Goal and comparison design

The existing Oaken run compares **Oaken against the original unquantized FP16 model**, not against KIVI. Add a separate KIVI evaluation that can be paired against an original SmolLM2 baseline using:

- the same local checkpoint and revision;
- the same SmolLM2 tokenizer;
- WikiText-2 raw test split and the same 2048-token context/window and stride for PPL;
- PIQA, Winogrande, and HellaSwag zero-shot tasks, retaining `acc` and `acc_norm` separately where the harness supports them;
- matching batch sizes, preferably 1, 2, 4, and 8 if the GPU supports them;
- a new KIVI run ID and result directory, without overwriting Oaken or historical results.

The final comparison should support three methods in the same analysis: original FP16, Oaken, and KIVI. Do not describe a KIVI integration test or an RTX 4050 software simulation as a serving throughput or hardware-memory result.

## Repository facts established during inspection

Use these as starting evidence, but verify against the checked-out code before implementation:

- `src/model.py:get_model_path` already recognizes `smollm2` and resolves its local directory. `src/model.py:get_model` loads SmolLM2 through the local Llama model class. `src/tokenizer.py` already loads the SmolLM2 tokenizer.
- `kivi_main.py:get_kivi_eval_model` currently dispatches only `llama`/`llama2`, `opt`, `mistral`, and `mixtral`. It has separate regular and `_eval` Llama model classes behind `do_eval`; however, the current callers in `eval_perplexity.py` and `eval_workload.py` do not pass `do_eval`, so they select the regular class by default. Verify which class is correct for each runner and test the exact path rather than assuming the function name means the eval class is used.
- The KIVI model implementation explicitly reads `num_attention_heads`, `num_key_value_heads`, and repeats KV heads for GQA. This is promising for SmolLM2, but does not by itself prove compatibility.
- The local SmolLM2 config currently reports `model_type="llama"`, `hidden_size=960`, `num_attention_heads=15`, `num_key_value_heads=5`, `num_hidden_layers=32`, and thus `head_dim=64`.
- `get_kivi_eval_model` currently sets `k_bits=4`, `v_bits=4`, `group_size=128`, and `residual_length=128`. The KIVI value-cache packer asserts that `head_dim % group_size == 0`; for SmolLM2, 64 is not divisible by 128. The stock wrapper configuration therefore appears incompatible. Also inspect K-cache sequence grouping, residual-length constraints, Triton/CUDA kernel support, and packing alignment before selecting a configuration.
- KIVI's Llama implementation imports the Transformers Llama classes directly. `KIVI/requirements.txt` and `KIVI/pyproject.toml` pin `torch==2.1.2` and `transformers==4.36.2`, while this project currently runs PyTorch 2.6.0+cu124 with a local Transformers fork around 4.47.0. Treat this as an environment/API compatibility risk. Do not downgrade or replace the active Oaken environment to make KIVI import.
- `scripts/accuracy_kivi.py` hard-codes the paper's larger model matrix and batch size 1 and uses shell redirection; it is not a safe SmolLM2 run driver. `eval_perplexity.py` and `eval_workload.py` already have KIVI dispatch paths but pass the model identifier into `get_kivi_eval_model`, which currently rejects `smollm2`. They also use the loader's default `do_eval=False`; decide and validate the appropriate model class for PPL and harness scoring.
- The current KIVI driver has no SmolLM2-specific result naming, run-ID pairing, or validation. The new run must not pollute `result/kivi/` with ambiguous names.

## Non-negotiable algorithm and scientific-integrity rules

1. Do not edit KIVI's quantization equations, cache layouts, quantize/dequantize kernels, online cache update logic, key/value asymmetry, residual-cache semantics, or attention math to force compatibility.
2. Do not silently change K/V bit widths, group size, residual length, calibration procedure, quantization axes, or cache layout. First identify KIVI's documented/reference defaults and supported parameter values in this checkout and its included upstream documentation.
3. The `group_size=128` versus SmolLM2 `head_dim=64` conflict is a decision point. Investigate whether KIVI officially supports group size 64 (including all relevant CUDA/Triton kernels and packing constraints). If it does, decide whether selecting 64 is a documented KIVI configuration choice or a deviation from the reference configuration; explain and record it prominently. Keep other defaults unchanged unless evidence requires otherwise. If the only valid option changes KIVI's method or cannot be justified as a standard supported setting, do not proceed silently: document the blocker and present options for user review.
4. A compatibility adapter may route `smollm2` to KIVI's Llama implementation while loading weights/tokenizer from the SmolLM2 directory. Do not rename the model in metadata or accidentally load a Llama-2 checkpoint. Keep the true checkpoint ID, revision, and path in every run record.
5. Keep the project Transformers fork and KIVI's required Transformers implementation isolated. Prefer a dedicated KIVI environment/worktree or a compatible isolated dependency set. Do not alter the Oaken environment's Torch, CUDA, Transformers, or harness versions as a side effect.
6. Keep original model inference as the baseline. Do not compare KIVI only with Oaken or use mismatched checkpoints/tokenizers/tasks/scoring rules.
7. Do not infer memory footprint, effective bitwidth, throughput, latency, or serving speedup from KIVI accuracy/PPL alone.
8. Do not launch the full benchmark during implementation. The user will decide when to run the staged commands.

## Work plan

### Phase 1: verify KIVI and SmolLM2 compatibility

1. Read `kivi_main.py`, `KIVI/models/llama_kivi.py`, `KIVI/models/llama_kivi_eval.py`, `KIVI/quant/`, `KIVI/requirements.txt`, `KIVI/pyproject.toml`, `scripts/accuracy_kivi.py`, `eval_perplexity.py`, `eval_workload.py`, `src/model.py`, `src/tokenizer.py`, and the current SmolLM2 evaluation/run scripts.
2. Read KIVI's included documentation and examples to establish its reference bits, group size, residual length, supported devices, and intended use of K/V cache. Distinguish official/reference defaults from this repository's wrapper constants.
3. Confirm SmolLM2's actual local `config.json`; do not hard-code architecture values if the config can supply them. Check GQA head repetition, RoPE behavior, attention implementation choice, cache tuple structure, and KIVI's model-forward API against the local Transformers version.
4. Trace the group-size conflict through K-cache grouping, V-cache grouping, residual boundary, packing factors, and every compiled kernel. Do not infer support just because Python accepts a numeric argument.
5. Inspect KIVI dependency/build requirements. Check whether its CUDA/Triton extensions can be built on the user's Windows RTX 4050 environment and the intended Linux supercomputer. If Windows support is unsuitable, prepare Linux environment instructions without modifying KIVI's algorithm.
6. Produce a short compatibility decision table in the final report: verified compatible, compatible with adapter, incompatible without algorithm change, or unresolved. State the evidence for each.

### Phase 2: implement model/harness adapters only

1. Add SmolLM2 routing to KIVI model loading using the actual SmolLM2 local path and KIVI's Llama-family implementation if Phase 1 verifies that is valid. Keep the model metadata as `HuggingFaceTB/SmolLM2-360M`.
2. Keep changes narrow. Prefer an explicit architecture mapping/helper over scattering `smollm2` aliases across KIVI internals. Do not edit upstream KIVI quantizer/kernels to disguise unsupported shapes.
3. Add a dedicated KIVI SmolLM2 evaluation driver (or a narrowly scoped extension to the existing driver) that:
   - runs matched original and KIVI baseline/reference pairs;
   - uses explicit batch-size and run-ID options;
   - writes to `result/runs/<run-id>/{original,kivi}`;
   - logs model ID/path, checkpoint revision, actual KIVI bit/group/residual settings, tokenizer, dataset/split, PPL context/stride, batch size, GPU, Python/Torch/CUDA/Transformers versions, and command;
   - fails before evaluation if the KIVI settings do not satisfy all shape/kernel constraints;
   - preserves existing legacy scripts and output files.
4. Reuse current `eval_perplexity.py` and `eval_workload.py` only if their API and scoring behavior are compatible with KIVI's cache model. Otherwise add a KIVI-specific adapter at the model-loading boundary, not a second PPL/accuracy implementation with different semantics.
5. Preserve the currently checked-out KIVI algorithm code. Any required upstream code modification must be proposed as a compatibility fix and proven not to change quantization math/cache behavior; if that proof is not possible, stop and report it.
6. Add an analysis path for KIVI results that pairs original/KIVI only on exact run ID, model/checkpoint, task, metric, batch size, and evaluation settings. Do not mix historical Oaken logs into the KIVI run.

### Phase 3: tests and limited smoke checks

Do not run the full dataset. Add narrowly scoped tests/smoke checks for:

- model routing sends `smollm2` to the local SmolLM2 checkpoint, not the Llama-2 path;
- configuration validation catches the 64-dimensional V-head/group-size incompatibility clearly;
- selected group size, residual length, K/V bits, and pack divisibility match verified KIVI constraints;
- model loads with the KIVI Llama class and exposes the expected decoder/attention/cache structure;
- one short prefill and one decode step with `use_cache=True`, confirming cache shapes, finite logits, and correct GQA head counts;
- one short PPL slice and one tiny harness task limit if compatible, with the same runner/scoring as original;
- run-ID logs and metrics pair correctly, with errors or missing metrics never converted to zero.

Run CPU-only unit tests where possible. GPU smoke tests are allowed only if short, explicitly limited, and separately labeled from full evaluation; do not run the full benchmark. If KIVI's extension is missing, attempt installation/build only in the dedicated KIVI environment. Explain compiler/CUDA errors and offer Linux build steps rather than altering KIVI's method or the main environment.

## Environment and failure recovery

- Inspect Python executable/version, `torch.__version__`, `torch.version.cuda`, GPU visibility, `transformers.__file__`, KIVI import paths, Triton, compiler availability, and CUDA extension import before installs.
- The current Oaken environment is not KIVI's pinned environment. Create a separate KIVI environment or Linux environment and install only the required pinned KIVI dependencies there. Do not reinstall the full broad `requirements.txt` blindly; identify minimal runtime/build dependencies and justify each one.
- For missing Python packages, install with that environment's `python -m pip`. For missing CUDA extensions, inspect `KIVI/quant/setup.py`, CUDA toolkit/compiler versions, architecture flags for RTX 4050 (compute capability 8.9) and the supercomputer, and whether prebuilt kernels support that target. Preserve exact build logs.
- If current Transformers APIs conflict, prefer the KIVI-pinned Transformers version in the isolated environment. Do not patch KIVI's algorithm to mimic a newer cache API. If a small wrapper/adapter is needed, isolate it and validate cache outputs against KIVI's expected tuple contract.
- If Windows cannot compile/run KIVI's CUDA extensions, document that the intended standard run must happen in Linux/WSL or on the supercomputer. Do not report CPU-only results as equivalent to the GPU algorithm path unless KIVI explicitly implements a reference fallback and that fallback is being used only for correctness checks.
- Do not print credentials. Do not download a different model revision to work around loading problems.

## Deliverables

1. Code changes for SmolLM2 KIVI routing/evaluation without changes to KIVI quantization math.
2. A focused test/smoke-check suite and exact results; no full run.
3. A compatibility report documenting the group-size/head-dimension issue, verified GQA/RoPE/cache behavior, dependency/environment constraints, chosen supported settings, and every deviation from KIVI's documented/reference configuration.
4. A reproducible staged PowerShell and/or Linux command sequence for: baseline PPL, baseline zero-shot; KIVI PPL, KIVI zero-shot; and analysis. Commands must use a fresh run ID and the same batch-size/task settings for both methods.
5. A KIVI results analysis output with PPL and accuracy deltas, raw and normalized metrics separately, standard errors, source logs, and explicit warnings for unsupported/unmatched results.
6. Update `CHANGELOG.md` with implementation decisions, compatibility fixes, tests, and any measured smoke-check results. Do not claim full evaluation results until the user runs the full commands.

## Final response format

Report:

1. Whether SmolLM2 KIVI can run while retaining KIVI's algorithm.
2. Which adapter changes were made and confirmation that KIVI algorithm files/math were not changed.
3. The group-size/residual/bits configuration decision and its status as reference/default versus supported adaptation.
4. Dependency/build environment required for Windows RTX 4050 and Linux/supercomputer.
5. Tests and limited smoke checks performed, with exact commands and outcomes.
6. Exact commands for the user to run the complete matched comparison.
7. Any remaining uncertainty that affects whether the result can be called a standard KIVI comparison.
