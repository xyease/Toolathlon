#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
mkdir -p "${THIRD_PARTY_DIR}"

sync_repo() {
  local name="$1" url="$2" revision="$3" repo_dir="${THIRD_PARTY_DIR}/${name}"
  if [[ ! -d "${repo_dir}/.git" ]]; then
    git clone --filter=blob:none "${url}" "${repo_dir}"
  fi
  git -C "${repo_dir}" fetch --depth 1 origin "${revision}"
  git -C "${repo_dir}" checkout --detach FETCH_HEAD
}

# Deliberately pinned: upstream benchmark server versions/configs can change.
sync_repo mcp-bench https://github.com/Accenture/mcp-bench.git 7a8eaeae83a842a2949080acc5473f65e1569daf
sync_repo mcp-atlas https://github.com/scaleapi/mcp-atlas.git f24ba3fb0bfa484c86acb28431fad6d7282455f9
sync_repo mcpmark https://github.com/eval-sys/mcpmark.git cd45b7f57923b9b3985467f5139927575f83141c

python3 "${ROOT_DIR}/scripts/bench_mcp/build_registry.py"
