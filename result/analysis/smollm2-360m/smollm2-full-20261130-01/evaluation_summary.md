# SmolLM2-360M full evaluation

Run ID: `smollm2-full-20261130-01`  
Hardware: RTX 4050 Laptop GPU  
Source: 14 original logs, 13 Oaken logs, and four observation archives under `result/runs/smollm2-full-20261130-01/`.

## Run completeness and analysis checks

- The run contains baseline WikiText-2 PPL, one WikiText calibration/profile, Oaken WikiText-2 PPL, and matched original/Oaken logs for PIQA, Winogrande, and HellaSwag at batch sizes 1, 2, 4, and 8.
- All three zero-shot tasks report both `acc,none` and `acc_norm,none`, including Winogrande.
- The analyzer parsed 50 metric rows, formed 25 matched pairs, and parsed 2,496 valid per-layer sparsity rows. It reported zero warnings.
- The plotted results come only from this run ID. Legacy batch-8 runs are not mixed into the run-specific figures.

## Main results

| Metric | Original | Oaken | Change |
|---|---:|---:|---:|
| WikiText-2 perplexity | 11.3614 | 11.6945 | +0.3331 (+2.93%; higher is worse) |

Zero-shot deltas (Oaken minus original, percentage points) across batch sizes:

| Task / metric | Range across batch sizes 1, 2, 4, 8 |
|---|---:|
| PIQA raw accuracy | -1.741 to -0.544 |
| PIQA normalized accuracy | -0.925 to -0.163 |
| Winogrande raw accuracy | -2.289 to -0.789 |
| Winogrande normalized accuracy | -2.052 to +0.237 |
| HellaSwag raw accuracy | -0.777 to -0.677 |
| HellaSwag normalized accuracy | -1.155 to -0.916 |

## Interpretation and follow-up

- HellaSwag deltas are relatively stable across batch sizes. PIQA and Winogrande have noticeably larger Oaken drops at batch size 2 than at batch sizes 1, 4, and 8; the baseline scores themselves are comparatively stable. Batch size should not ordinarily change deterministic task accuracy materially, so treat this as a batch-sensitivity signal, not as proof of a plotting error. A targeted repeat of batch size 2 and comparison of item-level predictions/logits is warranted before making a batch-invariance claim.
- WikiText perplexity degradation is finite and modest, but it is a real measured increase. It should be compared only with runs using the same corrected token-weighted evaluator and matched checkpoint/data settings.
- Sparsity profiles are expected to be similar across workloads because calibration thresholds target fixed group fractions (4% / 90% / 6%). The observed group fractions are therefore not independent evidence of memory savings or effective bitwidth. The new batch-size sparsity plot checks whether evaluation batching changes those observed fractions; whiskers describe layer-to-layer spread, not run uncertainty.
- Activation-observation maps show layer-0 samples and per-layer extrema from limited observations. They are descriptive diagnostics, not a serving benchmark or full-distribution estimate.

## Figures

- `zero_shot_accuracy.png` and `zero_shot_accuracy_delta.png`: matched scores/deltas at the selected largest batch.
- `zero_shot_accuracy_by_batch_size.png` and `zero_shot_accuracy_delta_by_batch_size.png`: all four batch sizes and both accuracy metrics.
- `wikitext_perplexity.png`: matched WikiText-2 PPL.
- `sparsity_by_layer.png`, `sparsity_by_layer_detail.png`, and `sparsity_heatmap.png`: per-layer group fractions.
- `sparsity_by_batch_size.png`: layer-mean fractions by evaluation batch size.
- `activation_observations.png`: limited K/V activation extrema and sample maps.
