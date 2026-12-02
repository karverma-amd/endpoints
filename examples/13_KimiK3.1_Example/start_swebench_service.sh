#!/usr/bin/env bash
# Start the native SWE-bench service (mini-swe-agent + harness) on this host.
# The benchmark client talks to this service; the service talks to vLLM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENDPOINTS_DIR="${ENDPOINTS_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PORT="${SWEBENCH_SERVICE_PORT:-18080}"
AUTH_TOKEN="${SWEBENCH_SERVICE_AUTH_TOKEN:-kimik3.1-swebench-local}"
ARTIFACT_ROOT="${SWEBENCH_ARTIFACT_ROOT:-${ENDPOINTS_DIR}/results/swebench_service_artifacts}"
LOG_DIR="${SWEBENCH_LOG_DIR:-${ENDPOINTS_DIR}/results/docker_logs/swebench_service}"

mkdir -p "${ARTIFACT_ROOT}" "${LOG_DIR}"
cd "${ENDPOINTS_DIR}"

export HF_HOME="${HF_HOME:-${ENDPOINTS_DIR}/results/hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}"

if curl --output /dev/null --silent --fail "http://127.0.0.1:${PORT}/health" 2>/dev/null; then
  echo "SWE-bench service already responding on port ${PORT}"
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not reachable. The SWE-bench service host needs Docker."
  exit 1
fi

echo "Starting SWE-bench service on 0.0.0.0:${PORT}"
echo "Artifacts: ${ARTIFACT_ROOT}"
echo "Log: ${LOG_DIR}/service.log"

export PATH="${HOME}/.local/bin:${PATH}"
nohup uv run --project src/inference_endpoint/evaluation/swebench_service \
  python -m swebench_service \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --auth-token "${AUTH_TOKEN}" \
  --artifact-root "${ARTIFACT_ROOT}" \
  >"${LOG_DIR}/service.log" 2>&1 &
echo $! >"${LOG_DIR}/service.pid"

for _ in $(seq 1 60); do
  if curl --output /dev/null --silent --fail "http://127.0.0.1:${PORT}/health"; then
    echo "SWE-bench service is ready at http://127.0.0.1:${PORT}/health"
    echo "Auth token must match accuracy_config.extras.swebench_service_auth_token"
    exit 0
  fi
  sleep 2
done

echo "ERROR: SWE-bench service did not become ready. Check ${LOG_DIR}/service.log"
exit 1
