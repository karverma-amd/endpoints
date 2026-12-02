# Kimi-K3.1-Pro Benchmark (vLLM / MI355X)

Agentic-inference and SWE-bench Verified accuracy for
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) on
vLLM ROCm (MI355X, TP8), following the InferenceX
`kimik3.1/vllm/mi355x-fp4-mtp` recipe (DCP8 + SimpleCPU DRAM offload, MXFP4 FP4
indexer, KDA, DSA, DSpark MTP). Accuracy is measured across several
concurrencies so the results line up with the NVIDIA reference points.

| Setting              | Value                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------------- |
| Weights              | HF snapshot `…/Kimi-K3.1-Pro/snapshots/80aff651e9b2d2f5b9f70f92a0a7a77054418e16` (MXFP4, ~1.56 TB) |
| Served / OpenAI name | `moonshotai/Kimi-K3.1-Pro`                                                                         |
| Image                | `vllm/vllm-openai-rocm:kimi-k31-278c367-serve` (kimi-k31 nightly, `vllm serve` entrypoint)         |
| GPUs / TP            | `0..7` / `8`                                                                                       |
| API                  | `/v1/chat/completions` (`api_type: openai`), streaming on                                          |
| Chat template kwargs | `thinking: true`, `preserve_thinking: true`                                                        |
| DSpark               | `Inferact/Kimi-K3.1-Pro-DSpark`, real block rejection (accuracy / SWE-bench)                       |

## Layout

```text
examples/13_KimiK3.1_Example/
├── start_vllm_server.sh
├── start_swebench_service.sh
├── docker_common.sh
├── vllm_kimi_k3.1_swebench_c16.yaml   # MAX_NUM_SEQS=8
├── vllm_kimi_k3.1_swebench_c32.yaml   # MAX_NUM_SEQS=20
├── vllm_kimi_k3.1_swebench_c48.yaml   # MAX_NUM_SEQS=48
└── README.md
```

## Launch server

`MAX_NUM_SEQS` selects the throughput point (8 ≈ C16, 20 ≈ C32, 48 ≈ C48); the
rest of the recipe is fixed. Serve all 8 MI355X:

```bash
export MODEL_PATH=/data/workloads-inference/hf_hub_cache/models--moonshotai--Kimi-K3.1-Pro/snapshots/80aff651e9b2d2f5b9f70f92a0a7a77054418e16
export HF_CACHE_ROOT=/data/workloads-inference/hf_hub_cache
export MAX_NUM_SEQS=8   # 8=C16, 20=C32, 48=C48
./examples/13_KimiK3.1_Example/start_vllm_server.sh
```

First load is long (weights + AITER JIT + graph capture; `VLLM_ENGINE_READY_TIMEOUT_S=7200`). Verify:

```bash
curl -sf http://127.0.0.1:8000/v1/models
```

## Agentic replay (inline accuracy + per-turn OSL)

`--mode perf` issues the 613 `agentic_combined_v6` traces and scores inline
accuracy. Pick the YAML for the concurrency you served:

```bash
uv run inference-endpoint benchmark from-config \
  -c examples/13_KimiK3.1_Example/vllm_kimi_k3.1_swebench_c16.yaml --mode perf
```

Inline score lands in `results/kimi_k3.1_agentic_swebench_c16/scores.json`.

## SWE-bench Verified

Start the service (owns Docker, `mini-swe-agent`, and the `swebench` harness):

```bash
export SWEBENCH_SERVICE_AUTH_TOKEN=kimik3.1-swebench-local
./examples/13_KimiK3.1_Example/start_swebench_service.sh
```

`--mode acc` runs SWE-bench only; `--mode both` runs the agentic replay then
SWE-bench on the same server. `num_instances` defaults to 200 (override with
`SWEBENCH_NUM_INSTANCES`; use a small value for a pipeline smoke test first):

```bash
SWEBENCH_SERVICE_AUTH_TOKEN=kimik3.1-swebench-local \
uv run inference-endpoint benchmark from-config \
  -c examples/13_KimiK3.1_Example/vllm_kimi_k3.1_swebench_c16.yaml --mode acc
```

SWE-bench result lands under the config's `report_dir`
(`accuracy/accuracy_results.json`, key `swe_bench`).

## Multi-concurrency accuracy sweep

Re-serve with the matching `MAX_NUM_SEQS` and run the matching YAML for each
point, so every concurrency keeps its tuned server recipe:

| Point | `MAX_NUM_SEQS` | Config                             |
| ----- | -------------- | ---------------------------------- |
| C16   | 8              | `vllm_kimi_k3.1_swebench_c16.yaml` |
| C32   | 20             | `vllm_kimi_k3.1_swebench_c32.yaml` |
| C48   | 48             | `vllm_kimi_k3.1_swebench_c48.yaml` |

Inline accuracy and SWE-bench pass@1 are the accuracy axes compared against the
NVIDIA reference; the agentic performance window gives the throughput axis.
