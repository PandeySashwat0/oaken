# SmolLM2-360M and KIVI compatibility notes

## Findings

| Area | Status | Evidence / decision |
|---|---|---|
| Model routing | Adapter required | SmolLM2 uses the Llama architecture and local SmolLM2 path, but `kivi_main.py` did not include the `smollm2` key. It now routes to KIVI's Llama-family implementation without changing checkpoint metadata. |
| GQA | Promising; smoke test required | SmolLM2 config has 15 query heads and 5 KV heads. The KIVI eval attention path repeats KV heads, but end-to-end cache and harness behavior still needs a short Linux/CUDA smoke run. |
| Value head/group shape | Supported setting selected | SmolLM2 head dimension is 64. `quant_and_pack_vcache` requires `head_dim % group_size == 0`; wrapper default 128 fails. KIVI's included code has group-64 support, and `KIVI/example.py` uses group size 32. SmolLM2 therefore uses group 64, an explicit configuration adaptation from this repository's wrapper default, without changing KIVI math or cache layout. |
| Other KIVI settings | Retained | K/V are 4-bit and residual length is 128. Residual length is divisible by group size 64. Existing model keys retain group size 128. |
| Attention implementation | Requires runtime validation | Evaluation selects KIVI's `_eval` Llama model. Its non-flash attention path should be checked by prefill/decode smoke tests with finite logits and expected GQA cache dimensions. |
| Software environment | Isolated Linux environment recommended | KIVI pins PyTorch 2.1.2 and Transformers 4.36.2, while the Oaken workspace uses newer/forked dependencies. `KIVI/quant/setup.py` has Unix compiler flags and builds a CUDA extension; do not replace the active Oaken stack. |
| Full benchmark | Not run | The runner below deliberately executes only when explicitly launched. No long PPL or harness runs were started during implementation. |

## Code changes

- `kivi_main.py` configures SmolLM2 group size 64 and validates value-head and residual packing divisibility before loading KIVI. Existing model keys keep the 128 default.
- `eval_perplexity.py` and `eval_workload.py` now request KIVI's evaluation-specific model class for KIVI evaluations.
- `scripts/accuracy_kivi_smollm2.py` provides matched original/KIVI PPL and zero-shot stages. It writes logs under `result/runs/<run-id>/{original,kivi}` and refuses to overwrite an individual log.
- The KIVI quantization, packing, attention, and CUDA source files are unchanged.

## Linux environment and staged commands

Create a dedicated Python environment for KIVI. Install the pinned dependencies from `KIVI/requirements.txt` in that environment, then build its CUDA extension from `KIVI/quant` using a Linux CUDA toolkit/compiler compatible with the target GPU. Confirm `python -c "import torch, transformers, triton, kivi_gemv; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"` before evaluation. Do not install into or downgrade the Oaken environment. On Windows, the extension build flags are not portable; prefer the Linux supercomputer environment.

Run one stage at a time, reusing a unique run ID:

```bash
python scripts/accuracy_kivi_smollm2.py --stage baseline-ppl --run-id smollm2-kivi-20261201 --gpu-ids 0
python scripts/accuracy_kivi_smollm2.py --stage baseline-accuracy --run-id smollm2-kivi-20261201 --gpu-ids 0 --batch-sizes 1 2 4 8
python scripts/accuracy_kivi_smollm2.py --stage kivi-ppl --run-id smollm2-kivi-20261201 --gpu-ids 0
python scripts/accuracy_kivi_smollm2.py --stage kivi-accuracy --run-id smollm2-kivi-20261201 --gpu-ids 0 --batch-sizes 1 2 4 8
```

These are full evaluation stages and are intentionally not launched automatically. Test `--help`, imports, config validation, and a tiny explicit smoke workload first. The KIVI integration and model accuracy/PPL do not establish serving latency, throughput, or realized memory savings. The existing analysis script currently analyzes Oaken runs; a KIVI-aware three-method comparison remains to be implemented before producing an Original/Oaken/KIVI combined report.
