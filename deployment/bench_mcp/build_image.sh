#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME="${BENCH_MCP_CONTAINER_RUNTIME:-docker}"
IMAGE="${BENCH_MCP_IMAGE:-toolathlon-bench-mcp:local}"
BASE_IMAGE="${TOOLATHLON_BASE_IMAGE:-lockon0927/toolathlon-task-image:1016beta}"

"${RUNTIME}" build \
  --build-arg "TOOLATHLON_BASE_IMAGE=${BASE_IMAGE}" \
  -f "${ROOT_DIR}/deployment/bench_mcp/Dockerfile" \
  -t "${IMAGE}" \
  "${ROOT_DIR}"

echo "Built ${IMAGE}"
