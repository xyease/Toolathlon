#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# These repositories are committed as pinned gitlinks. Using `git clone` here is
# incorrect because an uninitialised submodule already has a worktree directory,
# while an initialised submodule normally has a `.git` *file*, not a directory.
git -C "${ROOT_DIR}" submodule sync -- \
  third_party/mcp-bench third_party/mcp-atlas third_party/mcpmark
git -C "${ROOT_DIR}" submodule update --init --depth 1 --jobs 3 -- \
  third_party/mcp-bench third_party/mcp-atlas third_party/mcpmark

# The scripts require Python 3.10+ (the Toolathlon project itself pins 3.12).
if [[ -n "${BENCH_MCP_PYTHON:-}" ]]; then
  PYTHON_CMD=("${BENCH_MCP_PYTHON}")
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON_CMD=(python3.12)
elif python3 -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' 2>/dev/null; then
  PYTHON_CMD=(python3)
elif command -v uv >/dev/null 2>&1; then
  PYTHON_CMD=(uv run --no-project --python 3.12 python)
else
  echo "Python 3.10+ is required (set BENCH_MCP_PYTHON or install uv)." >&2
  exit 1
fi

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/bench_mcp/build_registry.py"
