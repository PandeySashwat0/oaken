# AI implementation prompt: next Oaken evaluation revision

## Assignment

You are the implementation agent for the next revision of this repository. Complete the code and documentation work in the shared workspace. Do not start a full model run or regenerate the full analysis unless the user explicitly asks; finish the implementation first, then provide exact commands for the user to run. Static syntax checks are appropriate. Keep progressing through independent work if one step is blocked; report a blocker only with the exact evidence and remaining options.

Use [`docs/evaluation methods.md`](docs/evaluation%20methods.md) as the detailed evaluation reference. Use [`docs/SMOLLM2_OAKEN_IMPLEMENTATION_PROMPT.md`](docs/SMOLLM2_OAKEN_IMPLEMENTATION_PROMPT.md) for the original model-integration constraints.

## Previous implementation execution record (historical snapshot)

The measurements below were produced before the latest PPL target-token weighting correction, Winogrande `acc_norm` change, run-ID pairing requirement, and observation/batch-sweep updates. Preserve them as historical evidence, but do not treat them as the final output of the current evaluator. Recompute matched baseline/Oaken PPL and rerun Winogrande to collect `acc_norm` before publishing updated plots.

This handoff began as an implementation prompt and now records work already completed in the current revision. Continue from this state; do not repeat completed full-dataset evaluations unless a validation failure requires it.

- The WikiText-2 NaN was traced to two quantizer edge cases: zero-width ranges and FP16 reciprocal-scale overflow on small nonzero ranges. The full finite-check run localized the first non-finite output to the value projection at decoder layer 1 (320 of 655,360 values). The fix preserves the old calculation for ordinary ranges and uses exact-value handling for degenerate rows plus an FP32 fallback only for affected FP16 rows.
- Nine CPU quantizer tests and one parser robustness test pass with `python -m unittest discover -s tests -v`. Syntax compilation and `git diff --check` also pass.
- The regenerated `0.04 / 0.90 / 0.06` quantizer passed finite/ordered threshold validation. On the RTX 4050, matched WikiText-2 baseline/Oaken PPL is 11.4764 / 11.8197 (absolute change +0.3433; relative change +2.9914%). The designated analysis run used the cached raw WikiText-2 test split and 2048-token window/stride. A separate successful run reported 11.8184; preserve both logs and do not average them.
- Matched batch-8 baseline/Oaken zero-shot runs are complete. Raw accuracy pairs are PIQA 72.03% → 71.11%, Winogrande 58.96% → 58.72%, and HellaSwag 43.16% → 42.25%. Normalized accuracy is available for PIQA (71.93% → 71.71%) and HellaSwag (56.28% → 55.65%); the harness output has no Winogrande normalized metric. These are single runs; harness standard errors are not repeated-run variance.
- Final CSV/PNG artifacts are under `result/analysis/smollm2-360m/`. The analyzer includes checkpoint ID/revision/weights hash in `metrics.csv`, pairs matching batch sizes, and warns on malformed/non-finite values. `metric_pairs.csv` selects the `-nanfix-final` PPL log and batch-8 zero-shot logs. The manifest revision path was corrected after the first pass; regenerate and verify it before closing this revision.
- The checkpoint is `HuggingFaceTB/SmolLM2-360M`, revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`, weights SHA-256 `7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f`. Runtime: Python 3.12.10, PyTorch 2.6.0+cu124, CUDA 12.4, local Transformers fork 4.47.0, datasets 3.3.2, NVIDIA GeForce RTX 4050 Laptop GPU, driver 551.76. Matplotlib 3.11.2 was installed in the active Python because it was missing; no core ML package was upgraded.
- A group-ratio/effective-bitwidth sweep has not been run. It is optional in this revision; skip it if it would delay final validation. No serving throughput, online latency, cache memory, or accelerator-capacity measurement has been made.

## Latest follow-up status

- Corrected PPL aggregation to weight window mean loss by the number of labels actually scored after causal shifting. A limited PPL run can use `--limit-sequences`; this does not alter the default full-corpus behavior.
- PPL evaluation and calibration accept dataset path/config/split/text-column options; `--limit-texts` can reduce rows loaded for a labeled diagnostic subset. The analyzer recognizes generic PPL logs named with a `ppl_<slug>` task segment and checks dataset, split, text column, row/token counts, window length, and stride before pairing.
- Added calibration input validation, deterministic calibration subsampling via `--seed`, bounded diagnostic sampling for WikiText and harness tasks, and K/V extrema plus selected-layer token/channel observation capture. Calibration defaults to WikiText `train` to avoid evaluating thresholds on the WikiText test set.
- Added a plot for activation extrema and per-workload K/V token/channel samples. This is an exploratory activation diagnostic, not a paper-prescribed result or serving measurement.
- Added `acc_norm` to the local Winogrande task configuration. Old logs do not contain it; run both methods again to collect a matched score. Keep raw `acc` as the primary paper-aligned number and report normalized accuracy separately.
- The SmolLM2 runner accepts batch-size and threshold-fraction sweeps and writes a run ID into logs. The analyzer now pairs only exact shared run IDs with matching task/metric/batch size, and can chart score/delta versus batch size. Legacy logs without IDs are retained as individual measurements but not called matched pairs.
- The sparsity analyzer requires a complete 32-layer × K/V × three-group source and chooses a single shared run ID (or, for legacy logs, one shared quantizer path) across workloads, avoiding an accidental mix of calibration profiles.
- Targeted runner flags `--skip-zero-shot`, `--skip-perplexity`, and `--tasks` allow refreshing only the corrected PPL or only Winogrande, without rerunning the full matrix.
- **No model evaluation or full analysis was started for this follow-up.** Run the new commands only after reviewing the code changes. The prior PPL numbers must be recomputed with the new weighting convention; do not silently overwrite older logs.

### Final verification completed

- Reran the analyzer with `$env:PYTHONPATH="$PWD\transformers\src;$PWD"; python scripts/analyze_oaken_results.py --profile-device "NVIDIA GeForce RTX 4050 Laptop GPU" --profile-sample-rate 1.0`. It parsed 29 metric rows and 1,728 sparsity rows and generated five plots. The metric table retains the old `NaN` PPL as invalid; no invalid PPL enters the pair or chart. `metric_pairs.csv` selects all three zero-shot pairs at batch size 8 and WikiText-2 from `-nanfix-final`.
- Verified the corrected checkpoint revision and weight hash in `run_manifest.json` and `metrics.csv`. The per-layer plots select corrected 32-layer logs for WikiText-2, PIQA, Winogrande, and HellaSwag. The heatmap layout was visually inspected and adjusted to avoid overlapping labels.
- The analyzer reports warnings for incomplete historical attempts, a legacy WikiText sparsity log whose vectors do not sum to one, and duplicate HellaSwag harness summary lines in the baseline log. These original files were preserved; invalid vectors are marked invalid and excluded from plots, and the duplicate summary values agree.
- Final checks: `python -m unittest discover -s tests -v` passes all 10 tests; `python -m py_compile src\oaken\quantize.py oaken_main.py scripts\analyze_oaken_results.py tests\test_oaken_quantize.py tests\test_analyze_oaken_results.py` passes; `git diff --check` passes.
- The optional ratio/effective-bitwidth sweep remains unrun. No serving throughput, latency, cache-memory, or accelerator-capacity measurements were made. Keep the detailed instructions below for future evaluation revisions.

## Goal and boundaries

Make the existing SmolLM2-360M Oaken accuracy results valid and reproducible, and produce the analyses that these runs support. The target is the local RTX 4050 with the base checkpoint `HuggingFaceTB/SmolLM2-360M`.

This revision includes:

1. Diagnose and fix the WikiText-2 Oaken perplexity `NaN` without changing valid-case quantization behavior.
2. Add focused quantizer correctness tests and run the SmolLM2 accuracy evaluations again.
3. Parse the baseline/Oaken logs into validated CSV data and generate plots for the available zero-shot scores and per-layer sparsity.
4. If time and GPU memory allow after correctness is established, run a documented SmolLM2 group-ratio/effective-bitwidth sweep.

Do not claim that this work reproduces the paper's accelerator throughput, hardware latency, or capacity results. The repository's root accuracy path hooks K/V projections and does not implement an end-to-end autoregressive serving KV cache. Treat a new RTX 4050 timing experiment as optional, separate software-prototype work only after a correct serving path exists.

## Existing repository and results: inspect before editing

- The isolated `smollm2-360m` model path, tokenizer, loader/device-map support, download option, standalone runner, and README section already exist. Preserve the shared Oaken model list, existing model behavior, and existing download defaults.
- The working tree contains user changes. Preserve unrelated modifications and the untracked `LLMServingSim/` directory. Do not reset, clean, or overwrite unrelated files.
- Results are under `result/` (singular), in `result/original/` and `result/oaken/`.
- The current original WikiText-2 log reports PPL `11.4764`; the current Oaken WikiText-2 log reports `NaN`. Oaken zero-shot logs exist for PIQA, Winogrande, and HellaSwag, with corresponding original baselines. The WikiText calibration log reports `58.5 seconds` elapsed.
- Preserve all current logs and the current quantizer JSON. Give corrected runs and sweep points new, unambiguous filenames. Never silently replace the pre-fix evidence.
- Earlier structural inspection found a 32-layer Llama-compatible module layout, but model revision/hash and full run metadata are not yet recorded adequately. Capture the actual checkpoint revision/hash and environment used for new runs.

## Operating instructions and dependency recovery

1. Start by reading this prompt, both linked documents, the applicable model/evaluation code, current result logs, and `git status`. Make a short task checklist, then execute it in order.
2. Inspect the actual runtime before installing anything: Python executable/version, `torch`, CUDA availability and device name, Transformers import path/version, datasets/lm-evaluation-harness, pandas, and matplotlib. Use the same Python executable for inspection, package installation, tests, and evaluation commands.
3. If plotting or parsing packages are absent, install only what is needed (for example `pandas` and `matplotlib`) into the active project/environment using that interpreter, such as `python -m pip install pandas matplotlib`. The user has authorized installation of libraries needed for analysis. Do not install into an unrelated global Python, and do not upgrade/downgrade PyTorch, CUDA, Transformers, or the evaluation harness as a first response to a problem.
4. If installation fails, record the exact command/error, check whether the active environment or package index/network is the issue, retry using the project's documented environment, and continue with independent tasks. If pandas is unavailable, use Python's standard `csv` module. If matplotlib remains unavailable, produce the validated CSV and either make a simple SVG plot with standard-library code or report exactly which plots could not be rendered.
5. If imports resolve to the wrong Transformers tree, inspect `sys.executable`, `transformers.__file__`, and the repository's documented install/PYTHONPATH setup. Correct the active invocation or editable install; do not modify vendored Transformers or casually swap package versions.
6. If CUDA is unavailable or the RTX 4050 is not visible, do not claim a GPU evaluation passed. Run CPU-feasible unit tests and log parsing/plotting; preserve GPU evaluations as pending with the exact CUDA/device error. Do not make results by switching to a different checkpoint or model.
7. If the checkpoint is absent, first inspect the configured local model path and Hugging Face cache. Resume/download the official base checkpoint to the configured model directory only if needed, using the user's existing Hugging Face login/token mechanism; never print, commit, or put credentials in source. If access is denied or network transfer fails, preserve partial data outside Git, record the exact failure, and finish all work that does not need the checkpoint.
8. Use Windows PowerShell-safe paths/commands in this workspace. Quote paths containing spaces. Avoid shell commands that delete or reset data.

## Phase 1: locate the first non-finite value and repair the quantizer

The current Oaken PPL is invalid and must not be graphed or compared until a finite replacement exists.

1. Validate the current quantizer JSON before running the model: expected group count, expected number of layer rows, finite thresholds, and sensible lower/upper ordering for every key/value layer.
2. Inspect `src/oaken/quantize.py`, especially `uniform_quantization_threshold`. It divides by `maxval - minval`. The inner-group route calculates per-row min/max, so an all-zero or constant row can have zero range. This is a plausible cause, not a confirmed diagnosis.
3. Create a minimal reproducible tensor-level check for all-zero, constant, mixed zero/nonzero, and ordinary finite values. Add temporary or permanent finite-value guards to identify the earliest failing stage in the full run: K/V projection output, grouped tensor, quantizer output, logits, or per-window loss. Report the first failing layer/projection/window and the relevant thresholds.
4. Implement a mathematically explicit finite behavior for degenerate ranges. Preserve the current calculation for non-degenerate ranges and the existing quantization semantics as far as possible. Do not hide NaNs only at the loss/output stage. Add focused tests (standard-library `unittest` is sufficient; use the repository's existing test framework if present) for shape, finite output, expected constant behavior, and unchanged ordinary-case output within an appropriate tolerance.
5. Run the focused tests on CPU so they do not require the GPU. Run any existing relevant test suite if it is available and reasonably scoped. Record exact commands and results.
6. Run one short Oaken WikiText batch with finite checks, then the full WikiText-2 test split. Only proceed to the accuracy reruns if PPL is finite and there are no non-finite activations/logits/losses. Save corrected logs under new names that include a clear marker such as `postfix` or `nanfix`; do not overwrite baseline or pre-fix logs.
7. Rerun original and Oaken PIQA, Winogrande, and HellaSwag if the fix affects shared quantizer behavior. Keep runs matched in checkpoint/revision, tokenizer, task/harness settings, quantizer, and model configuration; store baseline and Oaken logs separately.
8. Confirm baseline WikiText semantics match: WikiText-2 raw test split, same tokenizer/model revision, and 2048-token window and stride. Include exact command, checkpoint revision/hash, GPU/device, driver/CUDA/PyTorch/Transformers/harness versions, threshold, batch/sample settings, and run date in a machine-readable or clearly formatted run manifest.

If the zero-range hypothesis is disproven, continue tracing the first non-finite value through calibration thresholds, K/V projections, masks/group-shift arithmetic, quantization, logits, and loss. Fix the demonstrated source and update the diagnosis in this file. Do not stop at the first plausible explanation.

## Phase 2: parse and validate the existing and corrected data

Implement a small reusable analysis script under `scripts/` (for example `scripts/analyze_oaken_results.py`) rather than manually transcribing log content. Support both current and newly named corrected logs.

Write analysis outputs to a new directory such as `result/analysis/smollm2-360m/`. Check existing ignore rules before adding generated artifacts; do not alter ignore policy without documenting the reason. Include:

- A tidy metric CSV with model/checkpoint, method, workload, task, metric name, score, standard error, threshold, source log, and available run metadata.
- A sparsity CSV keyed by workload, decoder layer, key/value projection, and outer/middle/inner group.
- A run manifest listing source files, parsed values, checkpoint/revision if known, device, environment, threshold, and known omissions.
- Plots in PNG (or SVG if PNG plotting libraries are unavailable) with axis units, clear legends, and source/method labels.

Parser/analysis requirements:

- Handle absent metrics, malformed lines, missing files, duplicate task metrics, NaN/Inf, and progress-bar noise explicitly. Fail clearly or emit a visible validation warning; never turn missing/invalid data into a zero score.
- Pair baseline and Oaken only when model/task/metric/evaluation settings match. Keep `acc,none` and `acc_norm,none` separate. Convert differences to percentage points (`100 * (Oaken - baseline)`), and retain standard errors as harness uncertainty rather than repeated-run variance.
- Include WikiText PPL only when finite. Report absolute and relative PPL change only when both paired values are finite.
- Confirm the expected decoder layer count and that each sparsity vector has three finite entries whose sum is approximately one. State that aggregate sparsity printed by the code is an unweighted mean over layers, not byte savings or effective bitwidth.
- Keep every plot traceable to source log rows and reject invalid points with an explicit message.

Generate:

1. Paired baseline/Oaken zero-shot score bars by task, with standard-error bars where available. If both `acc,none` and `acc_norm,none` exist, use separate panels.
2. A zero-shot percentage-point delta plot with a zero reference line.
3. Per-layer sparsity plots showing key/value and outer/middle/inner groups; also create a heatmap or compact small-multiple comparison across WikiText-2, PIQA, Winogrande, and HellaSwag.
4. A paired WikiText-2 PPL comparison only after the Oaken value is finite.
5. A concise calibration-duration report for the existing `58.5 seconds`, clearly labeled as one run, not a timing distribution. Include device/sample-rate context only if verified; mark unknown metadata as unknown rather than guessing.

## Phase 3: optional local threshold/effective-bitwidth experiment

After Phase 1 and Phase 2 are sound, run this if the RTX 4050 and available time permit. It is feasible sequentially at batch size 1 for SmolLM2-360M; it does not reproduce the paper's Llama2-7B curve.

1. Define a small documented group-ratio matrix around the current outer/middle/inner `4 / 90 / 6` point. Each triplet must sum to 100% and be accepted by the current profiling implementation.
2. Use a unique quantizer and log path for each point. Record calibration time, sample rate, evaluation settings, and threshold ratio.
3. Evaluate WikiText-2 PPL for each setting and exclude any non-finite result with a clear failure record. Do not make repeated, unnecessary baseline runs for every ratio.
4. Calculate effective bitwidth from the actual dense/sparse encoding, including index/group and alignment overhead as described in the paper and Table 3. If the encoding formula cannot be validated from the checked-in code/paper, document the derivation and uncertainty; do not substitute a naive weighted average of group fractions.
5. Produce PPL versus effective-bitwidth scatter plot, mark `4 / 90 / 6`, and identify the Pareto frontier. Label it as a SmolLM2 result.

If a full sweep cannot fit the time/memory budget, finish a smaller valid subset or report the concrete failure. Do not leave the already-required Phase 1/2 work undone because the optional sweep is blocked.

## Performance work explicitly outside this revision's required scope

The current root evaluation code is not a serving benchmark. Do not report its projection-hook timings or sparsity as serving speed, online quantization cost, memory savings, or accelerator capacity.

- A separate RTX 4050 software performance experiment is only valid after implementing and validating autoregressive KV-cache quantize/dequantize integration. Then compare identical prompts, output lengths, batch sizes, warmup, and repetitions; synchronize GPU timing; report prefill/decode latency, tokens/second, and peak memory separately; label results `RTX 4050 software prototype`.
- Paper Figures 11-14 need an Oaken LPU simulator/design or corresponding hardware, matched serving baselines, instrumentation, and synthetic or Conversation/BurstGPT workloads. A research server or simulation host may suffice; a supercomputer is not inherently required. Access to the matching implementation and configuration is the gating requirement.
- If such a simulator/hardware path is found locally, do not silently expand this revision. First finish the required accuracy/analysis work, then document the available path and propose a separate benchmark scope in the final handoff.

## Completion criteria

The revision is complete when:

1. The NaN source has been localized and fixed, with focused tensor-level tests passing and ordinary quantization behavior checked.
2. A short run and full Oaken WikiText-2 test evaluation produce finite outputs, with post-fix logs separate from original logs.
3. Matched baseline/Oaken zero-shot results are validated and the requested local CSVs/plots are produced, or a specific environment/access blocker is documented after all independent work is complete.
4. The analysis script validates malformed/missing/non-finite inputs and is rerunnable from documented commands.
5. Environment, checkpoint, commands, outcomes, deviations, and artifact paths are recorded. Update `CHANGELOG.md` with measured facts only.
6. Existing shared model lists/defaults, unrelated user edits, prior experiment logs, and quantizer artifacts remain intact.

## Final response required from the implementing AI

Report changed files, exact commands and pass/fail outcomes, the confirmed NaN cause and fix, baseline/Oaken metric table, generated CSV/plot paths, checkpoint and environment metadata, and unresolved limitations. Separate measured accuracy/sparsity from any modeled or measured serving performance. If blocked, quote the relevant error and say which requested items were still completed. Do not report planned work as completed work.

## Historical notes

An earlier implementation session recorded Python syntax checks and `git diff --check` as passing. Its structural smoke check used the repository Transformers fork and confirmed a 32-layer Llama-compatible layout. An older handoff said checkpoint download had stalled; the experiment logs now present show later evaluation runs were produced, but their exact checkpoint revision/hash and complete runtime metadata still need to be captured. Treat these historical checks as context, not proof that the next revision's tests or full run have passed.
