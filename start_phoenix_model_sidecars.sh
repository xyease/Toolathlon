#!/usr/bin/env bash
set -euo pipefail

# This launcher lives in the repository root alongside sidecars/.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# A single launcher should be self-contained: load the same repository config
# used by evaluation runs instead of requiring every value to be exported first.
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

LOG_DIR="${PHOENIX_SIDECAR_LOG_DIR:-$ROOT_DIR/logs/phoenix_sidecars}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

COMPAT_PORT="${PHOENIX_COMPAT_PORT:-19600}"          # Gemini + DashScope
GPT_PORT="${PHOENIX_GPT_PORT:-19700}"                # GPT-5.x Responses
CLAUDE_PORT="${PHOENIX_CLAUDE_PORT:-21000}"          # Claude on Vertex
SGLANG_PORT="${SGLANG_PROXY_PORT:-22000}"             # SGLang OpenAI API
SGLANG_EMPTY_DUMP_DIR="${SGLANG_EMPTY_RESPONSE_DUMP_DIR:-$LOG_DIR/phoenix_sglang_empty_responses}"

GATEWAY_HOST="${PHOENIX_EVAL_GATEWAY_HOST:-http://phoenix-gw-eval.alibaba.com/eval}"
SGLANG_GATEWAY_URL="${PHOENIX_EVAL_GATEWAY_URL:-https://phoenix-gw-eval.alibaba.com/eval}"
DOMAIN_PROXY="${PHOENIX_EVAL_DOMAIN_PROXY:-https://iai.alibaba-inc.com}"
EVAL_TIMEOUT="${PHOENIX_EVAL_TIMEOUT:-300}"
DEFAULT_MAX_TOKENS="${IAI_DEFAULT_MAX_TOKENS:-65536}"
IAI_TAG_VALUE="${IAI_TAG:-toolathlon}"
IAI_EMP_ID_VALUE="${IAI_EMP_ID:-374895}"

ACTION="${1:-start}"

require_token() {
  if [[ -z "${PHOENIX_EVAL_TOKEN:-${X_EVAL_TOKEN:-}}" ]]; then
    echo "ERROR: set PHOENIX_EVAL_TOKEN or X_EVAL_TOKEN first." >&2
    exit 2
  fi
}

pid_file() {
  echo "$LOG_DIR/$1.pid"
}

is_running() {
  local file="$1"
  local pid cwd cmdline port
  [[ -f "$file" ]] || return 1
  pid="$(cat "$file" 2>/dev/null)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1

  # A stale PID file can point at an unrelated process after PID reuse. Only
  # accept a process launched from this repository and running a sidecar.
  cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  cmdline="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
  [[ "$cwd" == "$ROOT_DIR" && "$cmdline" == *"sidecars/"* ]] || return 1

  case "$(basename "$file")" in
    phoenix_compat_gemini_dashscope.pid) port="$COMPAT_PORT" ;;
    phoenix_gpt_responses.pid) port="$GPT_PORT" ;;
    phoenix_claude.pid) port="$CLAUDE_PORT" ;;
    phoenix_sglang*.pid) port="$SGLANG_PORT" ;;
    *) return 1 ;;
  esac
  ss -ltnp "sport = :$port" 2>/dev/null | grep -q "pid=$pid,"
}

start_one() {
  local name="$1"
  local cmd="$2"
  local pid
  mkdir -p "$LOG_DIR"
  local pf
  pf="$(pid_file "$name")"
  if is_running "$pf"; then
    echo "$name already running pid=$(cat "$pf")"
    return
  fi
  echo "starting $name ..."
  nohup bash -lc "$cmd" >"$LOG_DIR/$name.log" 2>&1 &
  pid="$!"
  echo "$pid" >"$pf"
  sleep 0.5
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "ERROR: $name failed to start; see $LOG_DIR/$name.log" >&2
    rm -f "$pf"
    exit 1
  fi
  echo "$name pid=$pid log=$LOG_DIR/$name.log"
}

stop_one() {
  local name="$1"
  local pf
  pf="$(pid_file "$name")"
  if is_running "$pf"; then
    echo "stopping $name pid=$(cat "$pf")"
    kill "$(cat "$pf")" 2>/dev/null || true
  else
    echo "$name not running"
  fi
  rm -f "$pf"
}

stop_all_sglang() {
  local pf name found=0
  for pf in "$LOG_DIR"/phoenix_sglang*.pid; do
    [[ -f "$pf" ]] || continue
    found=1
    name="$(basename "$pf" .pid)"
    stop_one "$name"
  done
  if [[ "$found" -eq 0 ]]; then
    echo "phoenix_sglang not running"
  fi
}

status_one() {
  local name="$1"
  local pf
  pf="$(pid_file "$name")"
  if is_running "$pf"; then
    echo "$name running pid=$(cat "$pf")"
  else
    echo "$name stopped"
  fi
}

compat_routes_json() {
  cat <<'JSON'
[
  {"match":"gemini-3-flash-preview","route":"/google","bearer":"phoenix-agent","publisher":"google","token_param":"max_tokens","cache_thought_signatures":true},
  {"match":"gemini-3.5-flash","route":"/google","bearer":"phoenix-agent","publisher":"google","token_param":"max_tokens","cache_thought_signatures":true},
  {"match":"gemini-3.1-pro-preview","route":"/google","bearer":"phoenix-agent","publisher":"google","token_param":"max_tokens","cache_thought_signatures":true},
  {"match":"gemini-3.1-flash-image-preview","route":"/google","bearer":"phoenix-agent","publisher":"google","token_param":"max_tokens","cache_thought_signatures":true},

  {"match":"qwen3.6-max-preview","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"qwen3.6-plus","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"qwen3.7-max","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"qwen3.5-397b-a17b","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"deepseek-v4-pro","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"deepseek-v4-flash","route":"/deepseek","bearer":"icbu-buyer-agent-algo","publisher":"","token_param":"max_tokens","cache_thought_signatures":false,"request_defaults":{"thinking":{"type":"enabled"},"reasoning_effort":"low"}},
  {"match":"deepseek-v3.2","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"glm-5.1","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"glm-5.2","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false,"request_defaults":{"enable_thinking":true,"reasoning_effort":"max"}},
  {"match":"glm-5.4","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"kimi/kimi-k3","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false,"request_defaults":{"reasoning_effort":"max"}},
  {"match":"kimi-k2.6","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"MiniMax-M2.5","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false},
  {"match":"mimo-v2.5-pro","route":"/dashscope","bearer":"phoenix-agent","publisher":"","token_param":"max_tokens","cache_thought_signatures":false}

]
JSON
}

start_core() {
  require_token
  mkdir -p "$LOG_DIR"

  local routes
  routes="$(compat_routes_json | tr -d '\n')"

  start_one "phoenix_compat_gemini_dashscope" \
    "cd '$ROOT_DIR' && env IAI_PROXY_PORT='$COMPAT_PORT' IAI_PROXY_BIND_HOST='${IAI_PROXY_BIND_HOST:-0.0.0.0}' IAI_USE_PHOENIX_GW=1 PHOENIX_EVAL_TOKEN='${PHOENIX_EVAL_TOKEN:-${X_EVAL_TOKEN:-}}' PHOENIX_EVAL_GATEWAY_HOST='$GATEWAY_HOST' PHOENIX_EVAL_DOMAIN_PROXY='$DOMAIN_PROXY' PHOENIX_EVAL_TIMEOUT='$EVAL_TIMEOUT' IAI_DEFAULT_MAX_TOKENS='$DEFAULT_MAX_TOKENS' IAI_EMP_ID='$IAI_EMP_ID_VALUE' IAI_TAG='$IAI_TAG_VALUE' IAI_MODEL_ROUTING_JSON='$routes' '$PYTHON_BIN' sidecars/iai_openai_passthrough.py"

  start_one "phoenix_gpt_responses" \
    "cd '$ROOT_DIR' && env AZURE_RESPONSES_PROXY_PORT='$GPT_PORT' PHOENIX_EVAL_TOKEN='${PHOENIX_EVAL_TOKEN:-${X_EVAL_TOKEN:-}}' PHOENIX_EVAL_GATEWAY_HOST='$GATEWAY_HOST' PHOENIX_EVAL_DOMAIN_PROXY='$DOMAIN_PROXY' PHOENIX_EVAL_TIMEOUT='$EVAL_TIMEOUT' IAI_EMP_ID='$IAI_EMP_ID_VALUE' IAI_TAG='$IAI_TAG_VALUE' '$PYTHON_BIN' sidecars/openai_to_phoenix_azure_responses.py --host 0.0.0.0"

  start_one "phoenix_claude" \
    "cd '$ROOT_DIR' && env IAI_USE_PHOENIX_GW=1 PHOENIX_EVAL_TOKEN='${PHOENIX_EVAL_TOKEN:-${X_EVAL_TOKEN:-}}' PHOENIX_EVAL_GATEWAY_HOST='$GATEWAY_HOST' PHOENIX_EVAL_DOMAIN_PROXY='$DOMAIN_PROXY' PHOENIX_EVAL_TIMEOUT='$EVAL_TIMEOUT' IAI_TENANT=phoenix-agent IAI_EMP_ID='$IAI_EMP_ID_VALUE' IAI_TAG='$IAI_TAG_VALUE' '$PYTHON_BIN' sidecars/openai_to_iai_anthropic.py --port '$CLAUDE_PORT'"
}

start_sglang() {
  require_token
  mkdir -p "$LOG_DIR"
  local sglang_origin="${SGLANG_UPSTREAM_ORIGIN:-${SGLANG_INTERNAL_ORIGIN:-${SGLANG_ORIGIN:-}}}"
  if [[ -z "$sglang_origin" ]]; then
    echo "ERROR: set SGLANG_UPSTREAM_ORIGIN to start SGLang." >&2
    exit 2
  fi
  if [[ -z "${SANDBOX_TRAJECTORY_ID:-}" ]]; then
    echo "ERROR: set SANDBOX_TRAJECTORY_ID to an rl-router-approved trajectory ID." >&2
    exit 2
  fi

  start_one "phoenix_sglang" \
    "cd '$ROOT_DIR' && env PHOENIX_EVAL_TOKEN='${PHOENIX_EVAL_TOKEN:-${X_EVAL_TOKEN:-}}' PHOENIX_EVAL_GATEWAY_URL='$SGLANG_GATEWAY_URL' PHOENIX_EVAL_TIMEOUT='$EVAL_TIMEOUT' SANDBOX_TRAJECTORY_ID='$SANDBOX_TRAJECTORY_ID' SGLANG_UPSTREAM_ORIGIN='$sglang_origin' SGLANG_EMPTY_RESPONSE_DUMP_DIR='$SGLANG_EMPTY_DUMP_DIR' '$PYTHON_BIN' sidecars/openai_to_phoenix_sglang.py --host 0.0.0.0 --port '$SGLANG_PORT'"

  echo "SGLang: http://127.0.0.1:$SGLANG_PORT/v1"
}

start_all() {
  start_core

  local sglang_origin="${SGLANG_UPSTREAM_ORIGIN:-${SGLANG_INTERNAL_ORIGIN:-${SGLANG_ORIGIN:-}}}"
  if [[ -n "$sglang_origin" ]]; then
    start_sglang
  else
    echo "skipping phoenix_sglang (set SGLANG_UPSTREAM_ORIGIN to enable)"
  fi

  cat <<EOF

Phoenix sidecars started.

Gemini + DashScope:
  base_url: http://127.0.0.1:$COMPAT_PORT/v1
  models: gemini-3-flash-preview, gemini-3.5-flash, gemini-3.1-pro-preview,
          gemini-3.1-flash-image-preview,
          qwen3.6-max-preview, qwen3.6-plus, qwen3.7-max,
          qwen3.5-397b-a17b,
          deepseek-v4-pro, deepseek-v4-flash, deepseek-v3.2,
          glm-5.1, glm-5.2, glm-5.4, kimi/kimi-k3, kimi-k2.6,
          MiniMax-M2.5, mimo-v2.5-pro

GPT Azure Responses:
  base_url: http://127.0.0.1:$GPT_PORT/v1
  models: gpt-5.5, gpt-5.4

Claude:
  base_url: http://127.0.0.1:$CLAUDE_PORT/v1
  models: claude-sonnet-4-6, claude-opus-4-7, claude-opus-4-8

SGLang (when SGLANG_UPSTREAM_ORIGIN is set):
  base_url: http://127.0.0.1:$SGLANG_PORT/v1

Logs: $LOG_DIR
EOF
}

probe_one() {
  local base_url="$1"
  local model="$2"
  curl -sS "$base_url/chat/completions" \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer dummy' \
    -d "{\"model\":\"$model\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":32,\"temperature\":0}" \
    | "$PYTHON_BIN" -m json.tool
}

case "$ACTION" in
  start)
    start_all
    ;;
  start-core)
    start_core
    ;;
  stop)
    stop_one "phoenix_compat_gemini_dashscope"
    stop_one "phoenix_gpt_responses"
    stop_one "phoenix_claude"
    # Also clean up PID files created by the former multi-instance launcher.
    stop_all_sglang
    ;;
  restart)
    bash "$0" stop
    bash "$0" start
    ;;
  status)
    status_one "phoenix_compat_gemini_dashscope"
    status_one "phoenix_gpt_responses"
    status_one "phoenix_claude"
    status_one "phoenix_sglang"
    ;;
  probe)
    require_token
    echo "== qwen3.6-plus =="
    probe_one "http://127.0.0.1:$COMPAT_PORT/v1" "qwen3.6-plus"
    echo "== gpt-5.5 =="
    probe_one "http://127.0.0.1:$GPT_PORT/v1" "gpt-5.5"
    echo "== claude-opus-4-7 =="
    probe_one "http://127.0.0.1:$CLAUDE_PORT/v1" "claude-opus-4-7"
    ;;
  *)
    echo "Usage: $0 {start|start-core|stop|restart|status|probe}" >&2
    exit 2
    ;;
esac
