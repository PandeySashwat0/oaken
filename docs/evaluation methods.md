# Evaluation methods for the collected Oaken runs

This note maps the Oaken2025 evaluation to the runs currently in this workspace and lists the plots and analyses that can be produced from them.

## Sources and current scope

- Paper: [2025-isca-oaken.pdf](2025-isca-oaken.pdf), especially Section 6 and Figures 11-14 and Table 2.
- The upstream artifact repository describes its accuracy workflow as producing the Table 2 metrics and points to `explore_oaken.py` for the Figure 12(a) group-ratio exploration: [casys-kaist/oaken](https://github.com/casys-kaist/oaken).
- The checked-out workspace stores outputs under `result/` (singular), in `result/original/` and `result/oaken/`.
- Existing runs are for HuggingFaceTB/SmolLM2-360M: WikiText-2, PIQA, Winogrande, and HellaSwag, with Oaken group fractions `0.04 / 0.90 / 0.06` (outer / middle / inner).

The paper evaluates multiple larger models and additionally measures accelerator serving performance. These local SmolLM2 runs are useful for validating model-specific accuracy and quantization behavior; they do not reproduce the paper's model matrix or its hardware evaluation.

## Current code and interpretation updates

- Winogrande's local lm-evaluation-harness configuration now requests both `acc` and `acc_norm`. The checked-out task config previously requested only `acc`; that is why the harness omitted normalized accuracy, not a methodological decision that Winogrande could not use it. The older logs predate the change and contain raw accuracy only; rerun a matched original/Oaken pair to collect normalized accuracy. Keep `acc` as the paper-aligned primary metric and report `acc_norm` as an additional length-normalized score.
- The PPL evaluator now accepts an arbitrary Hugging Face dataset/config/split/text column. It weights window losses by the number of labels actually scored after causal shifting. Existing PPL logs were produced before this correction, so rerun both baseline and Oaken PPL under the same settings before treating their values as final.
- Oaken calibration defaults to WikiText's `train` split. Do not calibrate thresholds on the test split whose PPL or accuracy is being reported. Older profiles calibrated and evaluated on the same WikiText test data; treat their close-to-target group fractions as potentially optimistic and regenerate calibration before drawing workload-generalization conclusions.
- The analysis code now pairs baseline/Oaken logs only when both contain the same `OAKEN_RUN_ID`, task, metric, and batch size. Legacy logs without a shared run ID remain in the metrics CSV but are not treated as proven pairs.
- No model run or full analysis was started for these code changes. The commands in this note are for the user to run after reviewing the implementation.

## Paper-aligned accuracy evaluation

The paper's Table 2 reports WikiText-2 perplexity (lower is better), zero-shot accuracy on PIQA, Winogrande, and HellaSwag (higher is better), and effective KV-cache bitwidth. For accuracy comparisons, use the unquantized `original` run and Oaken run for the **same model, dataset, tokenizer, harness/task version, and evaluation settings**.

Recommended summary table (and grouped bar chart for the three accuracy datasets):

| Dataset | Metric | Baseline | Oaken | Difference to report |
|---|---|---|---|---|
| WikiText-2 test | Perplexity | `result/original/*wikitext-baseline.txt` | `result/oaken/*wikitext-0.04_0.9_0.06.txt` | Absolute and relative PPL change; lower is better |
| PIQA | `acc,none` and, separately, `acc_norm,none` where present | `result/original/*piqa-baseline.txt` | `result/oaken/*piqa-0.04_0.9_0.06.txt` | Percentage-point change for each metric |
| Winogrande | `acc,none` (primary) and `acc_norm,none` (supplemental) | `result/original/*winogrande-baseline*.txt` | `result/oaken/*winogrande-*.txt` | Percentage-point change per metric |
| HellaSwag | `acc,none` and, separately, `acc_norm,none` where present | `result/original/*hellaswag-baseline.txt` | `result/oaken/*hellaswag-0.04_0.9_0.06.txt` | Percentage-point change for each metric |

Preserve `acc,none` and `acc_norm,none` as separate harness metrics for all tasks, including Winogrande after the task-config change. Include the reported standard errors as error bars or in the table; these are harness uncertainty estimates, not repeated-run variation. Do not average task accuracies unless the aggregation rule is stated. A useful compact plot is a paired baseline/Oaken bar chart by dataset, with separate panels for raw and normalized accuracy.

### Data check required before treating this as a complete accuracy result

The preserved historical logs include a pre-fix Oaken `NaN` and later finite PPL values. Those finite values use the previous window-weighting convention. The current evaluator counts the target labels actually scored by the causal LM and computes token-weighted PPL. Rerun original and Oaken with identical dataset, split, tokenizer, context length, stride, and code before updating the final comparison. Keep the old NaN row marked invalid.

The historical zero-shot logs contain scores for all three tasks, but most predate run-ID metadata. Keep them in the data table; do not claim an exact baseline/Oaken pairing from task and batch size alone. New paired logs produced by one invocation carry a shared run ID.

### Why WikiText is the usual PPL dataset

Perplexity measures next-token prediction on a continuous text corpus. WikiText-2 is the corpus used by the paper's Table 2, so it is the primary reproduction metric. PIQA, Winogrande, and HellaSwag are multiple-choice reasoning tasks: evaluate them with candidate log-likelihood accuracy (`acc` and optionally `acc_norm`). Concatenating their prompts, answers, and labels into one text stream would create an artificial corpus and a PPL number that is hard to interpret or compare.

The current `eval_perplexity.py` accepts other Hugging Face text datasets through `--dataset-path`, `--dataset-config`, `--dataset-split`, and `--text-column`. `oaken_preprocess_activation.py` accepts the same dataset options for calibration, so thresholds can be profiled on that corpus's `train` split and evaluated on its held-out split. Such PPL results are useful as additional domain checks when the corpus has a meaningful continuous-text field. Use the same dataset version, split, text column, tokenizer, context window, stride, and scored-token convention for original and Oaken. Report each corpus separately rather than averaging unlike PPL values.

For the analyzer to recognize another PPL pair, name its logs with a `ppl_<slug>` task segment and give both runs the same `--run-id`, for example `smollm2-360m-ppl_domain-baseline-domaincheck.txt` and `smollm2-360m-ppl_domain-0.04_0.9_0.06-domaincheck.txt`. The normal analyzer then writes a separate dataset PPL plot and pair row. Use `--limit-texts N` only for a clearly labeled diagnostic subset; the full PPL claim requires the complete declared split. `--limit-sequences` limits model windows after tokenization, while `--limit-texts` limits rows loaded before tokenization.

For a new text corpus, use `-t wikitext` to select the repository's text-PPL path while overriding the dataset fields. Pass the same run ID and dataset arguments on baseline and Oaken, and use a training split for profiling followed by a held-out split for PPL:

```sh
python oaken_preprocess_activation.py -m smollm2 -s 360m -t wikitext -f 0.04 0.9 0.06 --dataset-path DATASET_PATH --dataset-config DATASET_CONFIG --dataset-split train --text-column TEXT_COLUMN -o quantizer/oaken/domaincheck.json
python eval_perplexity.py -m smollm2 -s 360m -t wikitext --dataset-path DATASET_PATH --dataset-config DATASET_CONFIG --dataset-split test --text-column TEXT_COLUMN --run-id domaincheck --quant-method original
python eval_perplexity.py -m smollm2 -s 360m -t wikitext --dataset-path DATASET_PATH --dataset-config DATASET_CONFIG --dataset-split test --text-column TEXT_COLUMN --run-id domaincheck -q quantizer/oaken/domaincheck.json --quant-outlier --quant-method oaken
```

## Plots available directly from the present logs

### 1. Per-layer key/value group sparsity

`oaken_main.py` prints a three-element sparsity vector for key and value projections per decoder layer, followed by an aggregate. Plot decoder layer index on the x-axis and group sparsity on the y-axis, using separate lines for key/value and outer/middle/inner groups (or small multiples by group). Create one figure for each workload or compare workloads in small multiples.

The logs currently available are the Oaken WikiText, PIQA, Winogrande, and HellaSwag run files in `result/oaken/`. This plot shows observed group composition under those evaluation inputs. It is not a direct measurement of bytes saved, effective bitwidth, latency, or throughput. The printed `Total Sparsity` is an unweighted mean over layers, so label it as such; do not interpret it as a tensor-size-weighted global fraction.

The WikiText profile should not be expected to be perfectly flat after calibrating on `train` and measuring on `test`. Earlier test-calibrated thresholds used the same distribution for calibration and evaluation, which can make group fractions sit unusually close to their configured ratios. A flat profile can indicate calibration/data leakage rather than a plotting bug. Inspect the selected source log and validate that every plotted layer/group came from a complete, valid vector.

### 2. Per-layer K/V activation observations (new diagnostic plot)

The paper does not prescribe the attached min/max and token-by-channel activation figure as a headline result, but it is a useful model-behavior diagnostic. `oaken_preprocess_activation.py` can save per-layer minimum/maximum values from key/value projection outputs plus one token-by-channel sample matrix at a selected layer. `scripts/plot_smollm2_observations.py` compares the min/max curves across workloads and displays a K and V activation map for each workload. Matching quantizer JSON files add black contours for the outer-group threshold boundary.

These example commands profile short samples only; they do not run the full evaluation:

```sh
python oaken_preprocess_activation.py -m smollm2 -s 360m -t wikitext -f 0.04 0.9 0.06 --dataset-split train --limit-texts 512 --limit-sequences 16 --observation-output result/observations/wikitext-train.npz --observation-layer 0 -o quantizer/oaken/observe-wikitext.json --gpu-count 1
python oaken_preprocess_activation.py -m smollm2 -s 360m -t piqa -f 0.04 0.9 0.06 --limit 64 --observation-output result/observations/piqa-sample.npz --observation-layer 0 -o quantizer/oaken/observe-piqa.json --gpu-count 1
python scripts/plot_smollm2_observations.py --observation WikiText=result/observations/wikitext-train.npz --observation PIQA=result/observations/piqa-sample.npz --quantizer WikiText=quantizer/oaken/observe-wikitext.json --quantizer PIQA=quantizer/oaken/observe-piqa.json --layer 0 --output result/analysis/smollm2-360m/activation_observations.png
```

Repeat the second command with Winogrande and HellaSwag and add those files to the plot command to compare all four workloads. Task-specific diagnostic profiles use validation examples; never use their task-specific thresholds for reported accuracy. The map is the first captured sequence/batch from one selected layer, so it is an example rather than a dataset-wide average. These are projected K/V activations, not attention maps, measured cache bytes, or serving-performance results.

### 3. Baseline versus Oaken zero-shot accuracy

Use the paired metrics above as grouped bars, or plot per-task percentage-point delta (`Oaken - baseline`) with zero as a reference line. Add standard-error bars where the harness reports them. Use `acc,none` consistently for the primary comparison, and show normalized accuracy in a separate panel where provided.

### 4. Offline profiling duration

The WikiText profiling log reports elapsed time (`58.5 seconds` in the current file). A single run can be reported as a number, not a meaningful distribution plot. If profiling is repeated across models, thresholds, or repeated trials, show a bar/point plot of elapsed seconds and state the calibration sample rate and device. The paper reports profiling overhead and describes it as a one-time preprocessing step.

## Batch size and other useful behavior sweeps

The accuracy methodology is not intrinsically restricted to batch size 8. Batch size is an execution/memory setting for the local harness, not an accuracy metric. The previous local result used 8 as its chosen harness setting. For a matched accuracy table, use the same batch size for baseline and Oaken and disclose it. To check whether padding, kernels, or numerical behavior changes scores, `scripts/accuracy_oaken_smollm2.py` now defaults to batch sizes `1, 2, 4, 8`; the analyzer produces score and Oaken-minus-original plots against batch size. Larger values can be tried only if device memory allows. Scores should be stable across batch sizes; any change needs investigation.

`eval_workload.py` batch size does not measure tokens/second or latency. Paper-style serving plots need prompt/output lengths, warmup, repeated synchronized timing, and a real serving path. Perplexity uses sequential context windows rather than the zero-shot batch-size option; vary `--max-length` and `--stride` only as a separately labeled context-length sensitivity study and keep them fixed for the primary baseline/Oaken comparison.

Other useful controlled variations are:

- **Group fractions:** pass `--threshold-fractions OUTER MIDDLE INNER` to the SmolLM2 runner. Use positive fractions summing to 1, calibrate each point on training/calibration data, preserve each quantizer/run ID, and calculate effective bitwidth including storage/index overhead before plotting a quality/compression curve.
- **Calibration sample rate and seed:** profile several `--sample-rate` and fixed `--seed` values to measure threshold stability and preprocessing cost. The current profile aggregates quantiles computed per forward call; it is not one exact pooled-corpus quantile, so windowing and calibration batch structure must be reported and held fixed when comparing settings. Do not use the test split to tune thresholds.
- **Calibration/evaluation workload:** use WikiText train calibration for the primary result, then compare activation ranges on WikiText and task validation samples as diagnostics. Cross-workload threshold transfer is a separate generalization experiment.
- **Repeated seeds:** repeat selected accuracy runs with documented task seeds if measuring sample/run variability. A single harness standard error is not a substitute for repeated-run uncertainty.
- **Serving context:** sweep batch and prompt/output length only in a validated autoregressive serving benchmark; record throughput, prefill/decode latency, and peak memory separately.

Change one factor at a time and keep checkpoint, tokenizer, task version, split, and baseline/Oaken settings matched. Otherwise the cause of a score change is ambiguous.

Targeted refresh commands avoid rerunning unrelated tasks:

```sh
# Recompute WikiText-2 PPL under the corrected target-token accounting.
python scripts/accuracy_oaken_smollm2.py --skip-zero-shot --run-id ppl-weighted-20261130

# Rerun only Winogrande at batch 8 to obtain matched acc and acc_norm.
python scripts/accuracy_oaken_smollm2.py --skip-perplexity --tasks winogrande --batch-sizes 8 --run-id winogrande-normalized-20261130

# Optional broader accuracy behavior sweep across all three tasks.
python scripts/accuracy_oaken_smollm2.py --batch-sizes 1,2,4,8 --run-id batch-sweep-20261130
```

Each command creates a fresh calibration and unique logs. Run the analyzer only after the selected evaluation logs are complete.

## Paper-prescribed sweeps that require new runs or added measurements

### 5. Accuracy versus effective KV-cache bitwidth (paper Figure 12(a))

Sweep Oaken group ratios, profile a quantizer for each setting, and evaluate WikiText-2 perplexity for each setting. Plot perplexity on the x-axis and effective bitwidth on the y-axis; lower perplexity and lower bitwidth are preferable. Mark the chosen `4 / 90 / 6` configuration and identify the Pareto frontier. The upstream `explore_oaken.py` is the repository's starting point for this sweep; adapt its model/configuration for SmolLM2 and collect one finite perplexity value per setting.

The current results contain only one ratio, so they provide one candidate point at most—and the prior finite PPL values must be recomputed with the corrected target-token weighting. A sweep is needed for a meaningful curve. Compute effective bitwidth using Oaken's encoding and group/index overhead (see the paper's Table 3 and discussion), not by equating the group fractions with an average number of bits. The paper interprets this as an accuracy/compression trade-off and, indirectly, a performance trade-off; do not present it as measured speed.

### 6. End-to-end throughput versus batch size (paper Figure 11)

For supported serving systems, sweep batch size and plot generated tokens/second by system and model. The paper uses batch sizes 16–256 and a 1K:1K input/output sequence-length setting. To reproduce this, collect serving benchmark results for the target system(s), model, sequence lengths, device/hardware, and baselines. Current `eval_perplexity.py` and `eval_workload.py` are accuracy scripts and do not collect throughput; none of the current result logs supports this plot.

### 7. Latency breakdown versus batch size (paper Figure 12(b))

Measure end-to-end latency and separate non-attention, attention, quantization, and dequantization time across batch sizes. Plot stacked bars or stacked areas with a clear latency unit. The paper also reports Oaken's quantization algorithm on GPU as a separate comparison. This requires instrumentation or a serving simulator/hardware evaluation; offline calibration elapsed time is not a substitute for online quantization/dequantization latency.

### 8. Throughput versus total sequence length (paper Figure 13)

Sweep total input-plus-output sequence length (paper: 1K–32K, batch size 16, equal input/output lengths), then plot throughput by system. Record OOM/unsupported points explicitly rather than silently omitting them. This needs new serving measurements and cannot be derived from the fixed WikiText perplexity and harness accuracy logs.

### 9. Real-trace serving throughput (paper Figure 14)

Replay representative request traces (the paper uses Conversation and BurstGPT), synthesize batches from prompt/output lengths, and compare generation throughput as batch size or trace changes. Report trace, sampling method, and request-length distributions. No request-trace or serving results are present in the current `result/original/` or `result/oaken/` runs.

## Additional useful analyses from collected data

- **Metric delta table:** show absolute and relative WikiText PPL change after both sides use the corrected scoring, plus percentage-point accuracy changes per task.
- **Layer heatmap:** rows are decoder layers, columns are key/value × outer/middle/inner sparsity. This makes layer outliers easy to spot and uses the same per-layer values as the line plots.
- **Workload sensitivity:** compare sparsity profiles across WikiText-2, PIQA, Winogrande, and HellaSwag. Keep model and quantizer fixed; describe this as activation/group-composition sensitivity, not as accuracy change.
- **Calibration versus evaluation consistency:** compare the calibration profile with evaluation-time group sparsity. This can show whether the profiled thresholds induce stable observed group ratios across tasks. Threshold cutoffs are stored in `quantizer/oaken/smollm2-360m.json`; include them only after confirming the JSON schema and layer alignment.
- **Benchmark uncertainty:** show harness standard errors for the zero-shot metrics. For stronger claims about run-to-run stability or speed, repeat runs and summarize their variation separately from harness standard error.

## Recommended order of work

1. Parse the baseline and Oaken logs into a tidy table keyed by model, task, method, metric, and threshold; preserve raw metric names and standard errors.
2. Rerun original and Oaken WikiText-2 PPL with the same test semantics and corrected token-weighted scoring; preserve the historical NaN and old finite values as prior evidence.
3. Produce the Table 2-style accuracy table and zero-shot comparison plots, then the per-layer sparsity figures and calibration-time note.
4. Run a threshold/group-ratio sweep for Figure 12(a), recording effective bitwidth and finite WikiText perplexity for every point.
5. Treat Figures 11–14 as a separate serving evaluation requiring benchmark code/data and performance instrumentation. Do not infer throughput, latency, memory capacity, or hardware speedup from accuracy or sparsity results.

## Feasibility on the RTX 4050 versus larger compute

“Large-scale” below means access to a serving simulator or accelerator platform and enough memory/compute for the paper's model, batch, and trace matrix. It does not automatically mean a supercomputer. The local repository is an accuracy-evaluation artifact; it does not include the paper's Oaken LPU serving simulator or a serving implementation that exercises the custom Oaken hardware.

| Evaluation | RTX 4050 with SmolLM2-360M | What is needed for paper-scale claims |
|---|---|---|
| Recompute comparable WikiText-2 PPL with corrected target-token weighting | Yes. Run matched baseline/Oaken on the full test split after code review. | No cluster required for this model-specific accuracy result. |
| PIQA, Winogrande, HellaSwag accuracy and deltas | Yes. Legacy scores exist, but the analyzer requires shared run IDs for verified pairs; run a matched sweep locally. | More models and baselines are needed to match the paper's broad matrix, not necessarily a supercomputer for one model. |
| Per-layer sparsity plots and heatmaps | Yes; parse the already collected Oaken logs. | None for SmolLM2. Multi-model trends require those additional model runs. |
| Calibration duration | Yes; report the current 58.5-second run and, if useful, repeat it locally. | None for a one-model measurement. |
| Accuracy versus effective bitwidth sweep (Figure 12(a)) | Yes, for SmolLM2. Run several group-ratio configurations, profile each one, calculate each configuration's encoding-aware effective bitwidth, and rerun WikiText-2 PPL. This is a modest sequential sweep, although it takes longer than one run. | A larger model sweep would need more GPU memory and time, but the SmolLM2 curve itself does not require a supercomputer. |
| Generic GPU model latency/throughput characterization | A limited, explicitly local software benchmark may be possible after adding a correct autoregressive KV-cache path. The current projection-hook accuracy path is not a valid Oaken serving benchmark. | To compare with Figure 11/12/13, use matched serving systems and disclosed hardware/configuration; access to the paper's simulator or a suitable accelerator platform is needed. Multiple GPUs or a GPU server may be useful, but a supercomputer is not inherently required. |
| Oaken hardware end-to-end throughput, operation latency breakdown, sequence-length capacity, and real-trace evaluation (Figures 11-14) | No, not from the current RTX 4050 accuracy scripts or output logs. The GPU can host model accuracy checks but does not implement the paper's LPU, LPDDR/HBM memory system, DMA quantization engines, or Oaken MMU. | Requires the Oaken LPU simulator/design or corresponding hardware plus baseline implementations, trace/synthetic workloads, and instrumentation. A research lab server or simulator host may suffice; larger scale is needed to reproduce the paper's six-model, multi-batch/multi-sequence study. |

Thus, the quantizer repair, short activation observations, accuracy reruns, sparsity plots, profiling timing, and a SmolLM2 threshold/bitwidth sweep are local RTX 4050 tasks. These code edits do not constitute new measurements. A supercomputer is not the defining requirement for the performance figures: access to the matching simulator/hardware/software stack is. Without that stack, report only any added RTX 4050 software timing as a separate exploratory benchmark, never as reproduction of Oaken hardware speedup.

## 1. Methods to correct the current result issues

### A. Historical Oaken WikiText-2 NaN and current PPL comparability

The earlier NaN was traced to zero-width quantization ranges and FP16 scale overflow on very small nonzero ranges. The affected degenerate rows now preserve exact constants, and affected FP16 rows use a finite FP32 fallback. The old NaN log remains preserved and invalid. The current issue is that the older finite PPL summaries used nominal window lengths when weighting mean loss. `eval_perplexity.py` now counts labels actually scored after the causal shift. Recompute original and Oaken with the same WikiText-2 raw test split, model/tokenizer, 2048-token window, stride, and updated code before publishing a new PPL delta.

Calibration now defaults to WikiText `train`; do not profile thresholds on the test split. Retain finite checks on projection output, quantized output, logits, and per-window loss when investigating any future non-finite result. The former failure was first observed at the value projection in decoder layer 1; the degenerate-range and FP16 cases are covered by the focused quantizer checks recorded in the handoff.

### B. Make the current accuracy comparison publication-ready

Parse the text logs into a tidy CSV with columns for model, checkpoint/revision, method, threshold, task, metric name, score, standard error, and run/device metadata. Convert accuracy deltas to percentage points, retain `acc,none` and `acc_norm,none` as separate metrics, and include only finite PPL values. Plot paired scores and deltas after verifying matching baseline/Oaken settings. The current harness standard errors can be shown as error bars; repeat evaluations separately if run-to-run variation is of interest.

### C. Make sparsity/profile comparisons precise

Parse each `Decoder N Sparsity` record into a structured table keyed by workload, decoder, key/value projection, and outer/middle/inner group. Validate each vector sums approximately to 1, accounting for floating-point rounding, and that every expected layer is present. Plot layer lines or a heatmap. Label aggregate values as the code's unweighted per-layer average. For profile time, report device, sample rate, calibration workload, and repetitions; show a distribution only after collecting repeated timings.

## 2. Implementation plan for remaining evaluations

### RTX 4050: tests and evaluations that are practical now

1. **Quantizer correctness:** implement the degenerate-range fix and the tensor-level cases above; check finite outputs and regression behavior on non-degenerate inputs.
2. **End-to-end accuracy validation:** rerun the Oaken WikiText-2 perplexity and zero-shot PIQA/Winogrande/HellaSwag for SmolLM2-360M using the same quantizer and task settings as baseline. Save new logs separately so the pre-fix NaN remains auditable.
3. **Local analysis artifacts:** write a log parser that produces the metric CSV, layer-sparsity CSV, and plots. Check layer counts, missing metrics, finite values, ratio sums, and baseline/Oaken pairing before rendering.
4. **Threshold sweep:** select a documented set of outer/middle/inner fractions around the current `4 / 90 / 6` choice. For each point, generate a distinct quantizer, measure finite WikiText-2 PPL, calculate effective bitwidth from the actual Oaken storage/index encoding, and log calibration time and evaluation settings. Plot the Pareto frontier. Keep one GPU, batch size 1, and sequential runs to fit the 4050's memory; this produces a SmolLM2 result, not the paper's Llama2-7B result.
5. **Optional RTX 4050 software benchmark:** only after implementing a correct autoregressive KV-cache quantization/dequantization path, benchmark full-precision and quantized software on the same GPU, prompt/output lengths, batch sizes, warmup, and repetitions. Record peak memory, tokens/second, and prefill/decode latency separately, synchronize GPU timing, and report confidence/variation. Label it `RTX 4050 software prototype`; it cannot stand in for Oaken LPU or its hardware modules.

### Simulator/server/hardware: work needed for paper-style serving figures

1. Obtain or implement the Oaken LPU simulator/hardware path and a serving-level Oaken integration. Confirm it models the quantization/dequantization engines, MMU, memory capacity/bandwidth, and scheduling described by the paper. The current root artifact evaluates accuracy and is insufficient by itself.
2. Establish matched baseline implementations (paper's vLLM/GPU and applicable quantized systems), model/checkpoint versions, precision, hardware resources, memory settings, and warmup/repetition protocol.
3. Reproduce **Figure 11** by sweeping batch sizes 16-256 at 1K input + 1K output tokens and recording end-to-end generated tokens/second by model and system. Record unsupported/OOM settings explicitly.
4. Reproduce **Figure 12(b)** by instrumenting total, non-attention, attention, quantization, and dequantization latency for batch sizes 16, 32, and 64. Record overlap semantics so component durations are not incorrectly summed if execution overlaps.
5. Reproduce **Figure 13** by sweeping total sequence lengths 1K-32K at batch size 16 with the paper's 1:1 input/output ratio. Record throughput and capacity failures for each platform.
6. Reproduce **Figure 14** by replaying the specified Conversation and BurstGPT traces, documenting request sampling, prompt/output length distributions, batching, and throughput aggregation.
7. Validate simulator outputs against its functional tests and known baselines before comparing with paper values. Report measured results, modeled results, and unavailable configurations distinctly.

These performance experiments need a suitable simulator or serving hardware and are substantially broader than the accuracy runs. They may require a multi-GPU server or a long-running simulation environment, but whether a supercomputer is necessary depends on the chosen simulator and research setup; it is not a prerequisite for the local SmolLM2 accuracy and trade-off evaluations.
