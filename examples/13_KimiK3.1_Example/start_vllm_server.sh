#!/usr/bin/env bash
# Launch vLLM (ROCm / MI355X) for Kimi-K3.1-Pro.
# Flags follow the InferenceX kimik3.1/vllm/mi355x-fp4-mtp recipe (DCP8 +
# SimpleCPU DRAM offload, mxfp4 FP4 indexer, KDA, DSA, DSpark MTP). The image
# is a kimi-k31 nightly of vllm-openai-rocm with the `vllm serve` entrypoint
# restored (the stock kimi-k31 tag ships ENTRYPOINT ["vllm"]).
#
# MAX_NUM_SEQS selects the throughput point (8=C16, 13=C24, 20=C32, 48=C48).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENDPOINTS_DIR="${ENDPOINTS_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck source=docker_common.sh
source "${SCRIPT_DIR}/docker_common.sh"

MODEL="${MODEL:-${MODEL_PATH:-/data/workloads-inference/hf_hub_cache/models--moonshotai--Kimi-K3.1-Pro/snapshots/80aff651e9b2d2f5b9f70f92a0a7a77054418e16}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-moonshotai/Kimi-K3.1-Pro}"
PORT="${HTTP_PORT:-${VLLM_PORT:-8000}}"
TP="${TP:-8}"
ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES}}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-4}"
DRAFT_MODEL="${DRAFT_MODEL:-Inferact/Kimi-K3.1-Pro-DSpark}"
DRAFT_REVISION="${DRAFT_REVISION:-e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai-rocm:kimi-k31-278c367-serve}"
HF_CACHE_ROOT="${HF_CACHE_ROOT:-/data/workloads-inference/hf_hub_cache}"
# 224.875 GB/rank CPU KV offload pool (1799 GB across 8 TP ranks).
CPU_OFFLOAD_BYTES_PER_RANK="${CPU_OFFLOAD_BYTES_PER_RANK:-224875000000}"
DOCKER_NAME="${DOCKER_NAME:-kimik31-vllm}"

if [[ ! -f "${MODEL}/config.json" ]]; then
  echo "ERROR: model snapshot not found at MODEL=${MODEL}" >&2
  echo "  Download first: hf download moonshotai/Kimi-K3.1-Pro --cache-dir ${HF_CACHE_ROOT}" >&2
  exit 1
fi
if [[ ! -d "${HF_CACHE_ROOT}" ]]; then
  echo "ERROR: HF_CACHE_ROOT=${HF_CACHE_ROOT} does not exist" >&2
  exit 1
fi

ensure_docker_log_dir "vllm_kimik31"
SERVER_LOG="${SERVER_LOG:-${LOG_DIR}/server.log}"

# DSpark MTP with real block rejection (accuracy / SWE-bench; no synthetic AL).
SPEC_CONFIG="{\"method\":\"dspark\",\"model\":\"${DRAFT_MODEL}\",\"revision\":\"${DRAFT_REVISION}\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS},\"attention_backend\":\"TRITON_ATTN\",\"kv_cache_dtype\":\"fp8\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}"
KV_TRANSFER_CONFIG="{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use_per_rank\":${CPU_OFFLOAD_BYTES_PER_RANK},\"lazy_offload\":false}}"
COMPILATION_CONFIG="{\"mode\":3,\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"max_cudagraph_capture_size\":16384,\"custom_ops\":[\"+fused_rms_norm_gated\"],\"cudagraph_capture_sizes\":[5,10,15,20,25,30,35,40,45,50,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,640,768,896,1024,1280,1536,1792,2048,2560,3072,3584,4096,4608,5120,6144,6400,7168,8192,8704,10240,12288,14336,16384]}"

echo "vLLM image: ${VLLM_IMAGE}"
echo "Model path: ${MODEL}"
echo "Served name: ${SERVED_MODEL_NAME}"
echo "TP=${TP} GPUs=${ROCR_VISIBLE_DEVICES} port=${PORT} max_num_seqs=${MAX_NUM_SEQS} spec_k=${NUM_SPEC_TOKENS}"
echo "Server log: ${SERVER_LOG}"

docker rm -f "${DOCKER_NAME}" 2>/dev/null || true

docker run -d --name "${DOCKER_NAME}" \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
  --shm-size 64G \
  --workdir /tmp \
  --entrypoint /bin/bash \
  -v "${HF_CACHE_ROOT}:${HF_CACHE_ROOT}:ro" \
  -v "${LOG_DIR}:/workspace:rw" \
  -e ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}" \
  -e HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}" \
  -e HF_HUB_CACHE="${HF_CACHE_ROOT}" \
  -e HF_HOME="${HF_CACHE_ROOT}" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}" \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_ROCM_USE_AITER_MOE_SITUV2=1 \
  -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_FASTSAFETENSORS_QUEUE_SIZE=-1 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e VLLM_ROCM_AITER_MLA_ASM_PADDING=asm \
  -e VLLM_ROCM_AITER_MLA_DCP_VERIFY=asm \
  -e VLLM_ROCM_DCP_AITER_ALLGATHER=1 \
  -e VLLM_ROCM_DCP_VUP_RS=1 \
  -e VLLM_ROCM_DSA_MULTISTREAM=1 \
  -e VLLM_ROCM_MEM_HEADROOM_GIB=8 \
  -e VLLM_K3_SP_PREFILL=1 \
  -e VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1 \
  -e AITER_FLYDSL_SPARSE_MLA=1 \
  -e VLLM_ROCM_DSA_DCP_GLOBAL_KEY_PREFILL=1 \
  -e VLLM_ROCM_DSA_DCP_ROWSHARD_PREFILL=1 \
  -e VLLM_USE_DIRECT_DCP_A2A=0 \
  -e VLLM_USE_DIRECT_DCP_Q_GATHER=0 \
  -e VLLM_USE_DIRECT_DCP_KV_GATHER=0 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  -e AITER_FLYDSL_STAGE2_FP8=0 \
  -e AITER_BF16_FP8_MOE_BOUND=0 \
  -e HSA_NO_SCRATCH_RECLAIM=1 \
  -e THP_MEM_ALLOC_ENABLE=1 \
  -e VLLM_PREFILL_CADENCE_NO_ESCAPE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e PYTHONNOUSERSITE=1 \
  -e PYTHONHASHSEED=42 \
  -e OMP_NUM_THREADS=1 \
  -e PYTHONUNBUFFERED=1 \
  -e MODEL="${MODEL}" \
  -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
  -e PORT="${PORT}" \
  -e TP="${TP}" \
  -e GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
  -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
  -e SPEC_CONFIG="${SPEC_CONFIG}" \
  -e KV_TRANSFER_CONFIG="${KV_TRANSFER_CONFIG}" \
  -e COMPILATION_CONFIG="${COMPILATION_CONFIG}" \
  "${VLLM_IMAGE}" \
  -lc 'exec vllm serve "${MODEL}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --tensor-parallel-size "${TP}" \
    --trust-remote-code \
    --language-model-only \
    --load-format fastsafetensors \
    --tool-call-parser kimi_k3 \
    --enable-auto-tool-choice \
    --reasoning-parser kimi_k3 \
    --moe-backend auto \
    --seed 7 \
    --max-model-len "${MAX_MODEL_LEN}" \
    --enable-prefix-caching \
    --prefix-match-unit 1152 \
    --kv-cache-dtype fp8 \
    --mamba-ssm-cache-dtype float32 \
    --attention-config "{\"indexer_kv_dtype\":\"mxfp4\"}" \
    --additional-config "{\"kda_prefill_backend\":\"fused\"}" \
    --decode-context-parallel-size 8 \
    --dcp-comm-backend a2a \
    --cp-kv-cache-interleave-size 1 \
    --prefill-schedule-interval 32 \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --stream-interval 10 \
    --compilation-config "${COMPILATION_CONFIG}" \
    --speculative-config "${SPEC_CONFIG}" \
    --kv-transfer-config "${KV_TRANSFER_CONFIG}" \
    --disable-uvicorn-access-log'

echo "Container ${DOCKER_NAME} started."
echo "  docker logs -f ${DOCKER_NAME}"
echo "  curl -sf http://127.0.0.1:${PORT}/v1/models"
