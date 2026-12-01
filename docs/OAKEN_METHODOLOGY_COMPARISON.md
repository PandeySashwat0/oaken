# Oaken paper methodology versus this SmolLM2 evaluation

## Scope and conclusion

This is a comparison of the Oaken paper, the checked-out Oaken code, and run `smollm2-full-20261130-01`. The run is an **algorithm-level software evaluation inspired by Oaken**, not an exact reproduction of the paper's end-to-end method or serving results. The three group ratios and the broad offline-threshold / online-quantize flow match. Several important details differ, especially calibration coverage and the absence of compressed KV-cache storage and Oaken hardware execution.

## What the two Oaken entry points do

### `oaken_preprocess_activation.py`: offline calibration

The script loads the model and tokenizer, hooks each decoder layer's `k_proj` and `v_proj`, runs the selected workload, calculates lower/upper quantiles for each configured cumulative group fraction, averages those thresholds across hook invocations, and writes the per-layer K/V thresholds to JSON. In this run it used WikiText-2 training data, all available calibration windows, batch size 1, sample rate 1.0, and fractions 0.04 / 0.90 / 0.06. Its profile log records 23,767 text rows, 1,254 windows, and 2,565,700 target tokens.

This corresponds broadly to the paper's offline profiling stage: collect per-layer K/V distribution statistics using WikiText-2 and average threshold boundaries. The paper describes roughly one hundred sample-prompt inferences and top-K-derived boundaries; the checked-out repository already used per-forward `torch.quantile` with `higher`/`lower` interpolation and averaged the resulting thresholds. That estimator is inherited from the repository, not introduced for this revision. Our revision changed the calibration split to WikiText-2 `train` (the old local path used the PPL evaluator's `test` default) and ran all windows in that split rather than limiting calibration to about one hundred prompts. Full-split profiling is materially more data and took 368.6 seconds in this run. Thus the revision avoids calibrating on the held-out PPL split, but neither the inherited estimator nor our full-split sample count exactly reproduces the paper's described protocol.

### `oaken_main.py`: evaluation-time quantization simulation

The script loads the JSON thresholds, hooks K/V projection outputs, partitions each output into outer/middle/inner groups, applies group shifts and uniform quantization through `MultiThresholdTokenwiseQuantizer`, returns the dequantized result to the ordinary Transformers model, and reports observed group fractions. The full run uses the one WikiText-calibrated quantizer for PPL and all three zero-shot workloads.

The group partition and group-shift / uniform-quantization logic follow the software algorithm's intent. The model receives a dequantized FP16 tensor immediately. This code does not store a packed low-bit KV cache, encode sparse indices/group metadata, run Oaken's fused dense/sparse representation, or execute on the paper's custom accelerator. Therefore it measures quality changes from simulated quantize/dequantize perturbations; it does not demonstrate the paper's effective cache bitwidth, memory footprint, throughput, latency, or hardware speedup.

## Confirmed deviations and adaptations

| Area | Paper / reference method | This run / local implementation | Reporting treatment |
|---|---|---|---|
| Calibration sample volume / split | About 100 sample-prompt inferences; collect top-K thresholds and average by layer. | Full WikiText-2 train split: 1,254 windows / 2.566M target tokens. Per-window quantile averaging is inherited from the checked-out repo; train-vs-test split and full-split use were selected in our revision. | State explicitly. Full-split profiling takes longer and equally averaging window quantiles is not identical to a global activation-token quantile. Using train for calibration and test for PPL avoids held-out-test calibration. |
| Threshold fractions | 4% outer / 90% middle / 6% inner. | Same fractions in the full run. | Paper-aligned setting. |
| Calibration corpus | WikiText-2; the paper says profiling is dataset-insensitive and uses WikiText-2 across models. | WikiText-2 train split; PPL measured on test. | Broadly aligned, with split/windowing details specific to our implementation. |
| K projection hook location | Paper describes quantizing cached K/V values in the online path. | The checked-out repo's hooks attach to `k_proj` outputs. In Llama-style forward, K is rotary-position transformed after `k_proj`; the hook therefore quantizes pre-RoPE K. V has no corresponding RoPE transform. | This is inherited from the checked-out implementation, not added by our evaluation revision. It is an important implementation-level difference to verify against the authors' reference code before claiming equivalence to cached-key quantization. |
| Quantized representation | Paper uses low-bit values plus fused dense/sparse data, indices, and group metadata; effective bitwidth includes that overhead. | The local function quantizes then dequantizes into FP16 and passes that tensor onward. No packed cache or index stream is produced. | Do not report local sparsity fractions as memory savings or effective bitwidth. |
| Runtime platform and outcomes | Custom Oaken hardware / simulator plus GPU serving baselines; paper reports serving throughput, capacity, and latency. | SmolLM2-360M accuracy/PPL and activation-group fractions on RTX 4050 through ordinary Transformers/lm-eval. | Accuracy and profiling results only. Not a serving-performance reproduction. |
| Model matrix | Multiple Llama, OPT, Mistral, and Mixtral models at much larger sizes. | SmolLM2-360M only. | Limit conclusions to this checkpoint. |
| Evaluation batch sizes | The paper's accuracy table is not a serving batch-size sweep; serving figures use their stated serving setups. | Original and Oaken zero-shot evaluations at batch 1, 2, 4, and 8. | Additional software evaluation. Do not interpret it as serving throughput. |
| Winogrande metric | Paper reports zero-shot accuracy. | Both `acc` and extra `acc_norm` are requested locally. | `acc_norm` is supplemental and not a paper-aligned primary result. |
| PPL scoring implementation | Paper reports WikiText-2 PPL, but this local harness/evaluator is not established as the identical paper evaluation stack. | Current evaluator weights loss by target tokens actually scored after causal shifting. | Describe the scorer/version and do not claim exact numerical comparability without matching the paper's tokenizer, context-window, and scoring implementation. |
| Numerical edge handling | The paper's ideal uniform quantizer formula assumes a usable finite range. | Our revision adds zero-range handling and FP32 fallback for FP16 scale overflow to prevent NaN/Inf; ordinary finite-range formula is retained. | Disclose as our numerical-stability adaptation. It changes behavior only for degenerate or overflowing ranges, but it is still a code adaptation. |
| Perplexity scorer | Paper reports WikiText-2 PPL. | Our revision uses token-weighted loss over labels actually scored after causal shifting, rather than the repository's prior unweighted mean of window losses. | Disclose the scoring rule and keep prior measurements separate; this changes the PPL estimator and is why the corrected baseline and Oaken values were rerun together. |
| Observation figure | Paper Fig. 6 studies layerwise ranges and top-4% channel/token patterns for larger models. | Local plot shows min/max across limited workload runs and token-by-channel samples at layer 0 for SmolLM2-360M. | Inspired diagnostic, not a direct reproduction of Fig. 6(c)'s top-4% distribution plot. |

## Key code paths to cite

- Calibration hooks, quantile interpolation, and averaging: `oaken_preprocess_activation.py`.
- Group masks, bit settings, group shifts, and dequantized return tensor: `src/oaken/quantize.py`.
- K/V projection hooks and runtime sparsity accounting: `oaken_main.py`.
- Full-run dataset split, fractions, batch sizes, matched baseline/Oaken order: `scripts/accuracy_oaken_smollm2.py` and `scripts/run_smollm2_full.ps1`.
- Run-specific outputs and plots: `result/runs/smollm2-full-20261130-01/` and `result/analysis/smollm2-360m/smollm2-full-20261130-01/`.

## Paper sections consulted

- Sections 4.1–4.4: KV distribution observations, three groups, offline profiling/top-K averaging, uniform quantization, and group-shift quantization.
- Section 6.1 and the threshold paragraph following it: models/datasets, accuracy/PPL reporting, 4/90/6 group ratios, and WikiText-2 profiling.
- Figures 6–7 and 11–14: activation observations, quantizer representation, and serving/memory/performance evaluations.

## Questions to resolve before final claims

1. Confirm whether the authors' released implementation also hooks K before rotary embedding or instead quantizes the post-RoPE cached key.
2. Decide whether to rerun calibration with a paper-like ~100-prompt sampling regime and compare thresholds/quality against the full-split calibration.
3. Keep software accuracy results separate from claims about packed KV memory or serving acceleration unless a compatible cache implementation and benchmark are added.
