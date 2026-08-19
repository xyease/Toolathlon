"""Host-side sidecar: OpenAI Chat Completions API -> IAI Anthropic-on-Vertex.

Listens on 127.0.0.1:<port>. Translates inbound OpenAI ``/v1/chat/completions``
requests into Vertex Anthropic Messages payloads and forwards to either direct
IAI or the Phoenix eval gateway:

* Direct IAI:
  ``https://iai.alibaba-inc.com/google/anthropic/<model>:rawPredict``
* Phoenix eval gateway, for hosts that cannot reach the internal IAI network:
  ``http://phoenix-gw-eval.alibaba.com/eval/google/anthropic/<model>:rawPredict``

Used by claw-eval's user_agent simulator (which speaks OpenAI SDK) when we want
the simulated user backed by Claude on IAI.

Run:
  nohup python3 scripts/mlflow/openai_to_iai_anthropic.py --port 21000 \\
    > /tmp/openai_to_iai_anthropic.log 2>&1 < /dev/null &

Run via Phoenix eval gateway from an external ECS:

  PHOENIX_EVAL_TOKEN=<eval-token> \\
  nohup python3 sidecars/openai_to_iai_anthropic.py --port 21000 \\
    > logs/iai_sidecar.log 2>&1 < /dev/null &

Then point claw-eval at it:
  agent.kwargs.user_agent_base_url:  http://127.0.0.1:21000/v1
  agent.kwargs.user_agent_api_key:   EMPTY
  agent.kwargs.user_agent_model_id:  claude-opus-4-6
  # (2026-06-25: switched tenant to icbu-accio-bench; both opus-4-6 and
  # opus-4-7 verified 200 OK under this tenant via direct curl probe.
  # The earlier opus-4-6 -> HTTP 500 outage on icbu-buyer-agent-algo has
  # also been resolved upstream, but we stay on icbu-accio-bench for
  # accio_bench cost/audit isolation.)
  # (2026-06-30: extended thinking is force-disabled by default for the
  # claw-eval judge/user_agent calls — caller can opt back in by sending
  # body.thinking = {"type": "enabled", "budget_tokens": N}.)
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIRECT_IAI_HOST = "https://iai.alibaba-inc.com"
PHOENIX_EVAL_GATEWAY_HOST = os.environ.get(
    "PHOENIX_EVAL_GATEWAY_HOST", "http://phoenix-gw-eval.alibaba.com/eval"
).rstrip("/")
PHOENIX_EVAL_TOKEN = os.environ.get("PHOENIX_EVAL_TOKEN") or os.environ.get(
    "X_EVAL_TOKEN"
)
PHOENIX_EVAL_DOMAIN_PROXY = os.environ.get(
    "PHOENIX_EVAL_DOMAIN_PROXY", DIRECT_IAI_HOST
)
PHOENIX_EVAL_TIMEOUT = os.environ.get("PHOENIX_EVAL_TIMEOUT", "60")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_configured_iai_host = os.environ.get("IAI_HOST")
USE_PHOENIX_GATEWAY = _env_bool(
    "IAI_USE_PHOENIX_GW",
    default=bool(PHOENIX_EVAL_TOKEN)
    or bool(_configured_iai_host and "phoenix-gw-eval" in _configured_iai_host),
)
IAI_HOST = (
    _configured_iai_host
    or (PHOENIX_EVAL_GATEWAY_HOST if USE_PHOENIX_GATEWAY else DIRECT_IAI_HOST)
).rstrip("/")
# 2026-06-25: switched from `icbu-buyer-agent-algo` to `icbu-accio-bench`.
# The accio-bench tenant has access to both claude-opus-4-6 and
# claude-opus-4-7 on /google/anthropic/<model>:rawPredict (verified via
# direct curl: both 200 OK, ~1.5-3s latency).
IAI_TENANT = (
    os.environ.get("IAI_ANTHROPIC_TENANT")
    or os.environ.get("IAI_TENANT")
    or ("phoenix-agent" if USE_PHOENIX_GATEWAY else "icbu-accio-bench")
)
IAI_EMP_ID = (
    os.environ.get("IAI_ANTHROPIC_EMP_ID")
    or os.environ.get("IAI_EMP_ID")
    or ("pre" if USE_PHOENIX_GATEWAY else "465640")
)
IAI_TAG = (
    os.environ.get("IAI_ANTHROPIC_TAG")
    or os.environ.get("IAI_TAG")
    or ("accio-bench-test" if USE_PHOENIX_GATEWAY else "accio-bench-claw-eval")
)
ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16"
UPSTREAM_TIMEOUT_SEC = 600
_SSL_CTX = ssl.create_default_context()


def _strip_provider_prefix(model: str) -> str:
    # claw / OpenAI SDK may send "openai/claude-opus-4-6" or
    # "anthropic/claude-opus-4-6"; IAI's rawPredict path needs the bare id.
    return model.split("/", 1)[1] if "/" in model else model


def _oai_messages_to_anthropic(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Returns (system_prompt_or_None, anthropic_messages).

    OpenAI ``system`` messages are extracted out; Anthropic puts them in a
    top-level ``system`` field, not in the messages array. OpenAI
    ``tool`` role becomes an Anthropic ``user`` message with a
    ``tool_result`` content block. ``assistant.tool_calls`` becomes
    ``tool_use`` content blocks.
    """
    system_parts: list[str] = []
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        system_parts.append(c.get("text", ""))
        elif role == "tool":
            # OpenAI tool result -> Anthropic user[tool_result]
            text = (
                content
                if isinstance(content, str)
                else json.dumps(content, ensure_ascii=False)
            )
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id") or "",
                            "content": text,
                        }
                    ],
                }
            )
        elif role == "assistant":
            blocks: list[dict] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    if c.get("type") == "text":
                        blocks.append({"type": "text", "text": c.get("text", "")})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args_raw = fn.get("arguments")
                if isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw) if args_raw else {}
                    except json.JSONDecodeError:
                        args = {"_raw": args_raw}
                elif isinstance(args_raw, dict):
                    args = args_raw
                else:
                    args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name") or "",
                        "input": args,
                    }
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        elif role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
            elif isinstance(content, list):
                # Pass through; assume already in block form.
                out.append({"role": "user", "content": content})
        # silently ignore other roles
    sys_prompt = "\n\n".join(p for p in system_parts if p) or None
    return sys_prompt, out


def _oai_tools_to_anthropic(tools: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in tools:
        if not isinstance(t, dict) or t.get("type") != "function":
            continue
        fn = t.get("function") or {}
        out.append(
            {
                "name": fn.get("name") or "",
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )
    return out


_STOP_REASON_MAP = {
    "end_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "stop_sequence": "stop",
}


def _anthropic_to_oai_response(anth: dict, requested_model: str) -> dict:
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    for b in anth.get("content") or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            text_parts.append(b.get("text", ""))
        elif b.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": b.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": b.get("name") or "",
                        "arguments": json.dumps(
                            b.get("input") or {}, ensure_ascii=False
                        ),
                    },
                }
            )
    msg: dict = {
        "role": "assistant",
        "content": ("".join(text_parts) if text_parts else None),
    }
    if tool_calls:
        msg["tool_calls"] = tool_calls
    usage = anth.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    return {
        "id": anth.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": _STOP_REASON_MAP.get(
                    anth.get("stop_reason") or "", "stop"
                ),
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # type: ignore[override]
        sys.stderr.write(f"[sidecar] {format % args}\n")

    def _send(self, status: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/health") or self.path.startswith("/healthz"):
            self._send(
                200,
                {
                    "ok": True,
                    "tenant": IAI_TENANT,
                    "empId": IAI_EMP_ID,
                    "iai_tag": IAI_TAG,
                    "upstream": IAI_HOST,
                    "phoenix_gateway": USE_PHOENIX_GATEWAY,
                },
            )
            return
        if self.path.startswith("/v1/models"):
            # 2026-06-25: opus-4-6 restored under icbu-accio-bench (verified
            # 200 OK). Older 4-6 -> 500 behaviour was tenant- and
            # transient-outage-specific.
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "claude-opus-4-6", "object": "model"},
                        {"id": "claude-opus-4-7", "object": "model"},
                        {"id": "claude-opus-4-8", "object": "model"},
                        {"id": "claude-sonnet-4-6", "object": "model"},
                    ],
                },
            )
            return
        self._send(
            404, {"error": {"message": f"not found: {self.path}", "type": "not_found"}}
        )

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/v1/chat/completions"):
            self._send(
                404,
                {
                    "error": {
                        "message": "only /v1/chat/completions is supported",
                        "type": "not_found",
                    }
                },
            )
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except Exception as e:
            self._send(
                400,
                {
                    "error": {
                        "message": f"invalid request body: {e}",
                        "type": "invalid_request",
                    }
                },
            )
            return

        # Default falls back to opus-4-6 (the model called out by upstream
        # WildClawBench / claw-eval for both grader and user_agent in
        # multi-turn tasks). Override per-request via body.model.
        requested_model = body.get("model") or "claude-opus-4-6"
        model_for_url = _strip_provider_prefix(str(requested_model))
        if body.get("stream"):
            # claw user_agent doesn't stream; refuse explicitly so we surface
            # if anyone wires this incorrectly.
            self._send(
                400,
                {
                    "error": {
                        "message": "streaming not supported by this sidecar",
                        "type": "invalid_request",
                    }
                },
            )
            return

        system, anth_msgs = _oai_messages_to_anthropic(body.get("messages") or [])
        anth_body: dict = {
            "anthropic_version": ANTHROPIC_VERTEX_VERSION,
            "max_tokens": int(body.get("max_tokens") or 4096),
            "messages": anth_msgs,
        }
        if system:
            anth_body["system"] = system
        # claude-opus-4-7 / 4-8 deprecated `temperature` / `top_p` on
        # the Vertex Anthropic raw endpoint — sending either yields HTTP 400
        # "`temperature` is deprecated for this model." (probed 2026-06-23).
        # Older models (sonnet-4-6, opus-4-6 once it returns) still accept
        # them, so gate by model name rather than dropping unconditionally.
        _uses_new_opus_sampling = any(
            marker in model_for_url for marker in ("opus-4-7", "opus-4-8")
        )
        if "temperature" in body and not _uses_new_opus_sampling:
            anth_body["temperature"] = body["temperature"]
        if "top_p" in body and not _uses_new_opus_sampling:
            anth_body["top_p"] = body["top_p"]
        # Thinking control. 2026-06-30: claude-opus-4-6 on IAI/Vertex behaves
        # like Anthropic "adaptive thinking" — without an explicit `thinking`
        # field, the model can still spend budget on extended reasoning, which
        # inflates latency/cost for the claw-eval judge + user_agent calls
        # (these don't benefit from CoT). Force-disable by default, but let
        # the caller override with body.thinking = {type: enabled, ...}.
        client_thinking = body.get("thinking")
        if isinstance(client_thinking, dict):
            anth_body["thinking"] = client_thinking
        else:
            anth_body["thinking"] = {"type": "disabled"}
        if "stop" in body:
            stops = body["stop"]
            anth_body["stop_sequences"] = stops if isinstance(stops, list) else [stops]
        tools = body.get("tools") or []
        if tools:
            anth_body["tools"] = _oai_tools_to_anthropic(tools)
            # Forward tool_choice if specified
            tc = body.get("tool_choice")
            if tc == "auto":
                anth_body["tool_choice"] = {"type": "auto"}
            elif tc == "any" or tc == "required":
                anth_body["tool_choice"] = {"type": "any"}
            elif isinstance(tc, dict) and tc.get("type") == "function":
                anth_body["tool_choice"] = {
                    "type": "tool",
                    "name": (tc.get("function") or {}).get("name", ""),
                }

        url = f"{IAI_HOST}/google/anthropic/{model_for_url}:rawPredict"
        headers = {
            "Content-Type": "application/json",
            "tenant": IAI_TENANT,
            "empId": IAI_EMP_ID,
            "iai-tag": IAI_TAG,
            "requestId": f"sidecar:{IAI_EMP_ID}#{uuid.uuid4().hex[:12]}",
        }
        if USE_PHOENIX_GATEWAY:
            if not PHOENIX_EVAL_TOKEN:
                self._send(
                    500,
                    {
                        "error": {
                            "message": (
                                "PHOENIX_EVAL_TOKEN is required when "
                                "IAI_USE_PHOENIX_GW is enabled"
                            ),
                            "type": "configuration_error",
                        }
                    },
                )
                return
            headers.update(
                {
                    "x-eval-token": PHOENIX_EVAL_TOKEN,
                    "x-eval-domain-proxy": PHOENIX_EVAL_DOMAIN_PROXY,
                    "x-eval-timeout": PHOENIX_EVAL_TIMEOUT,
                }
            )
        else:
            headers["Authorization"] = f"Bearer {IAI_TENANT}"
        req = urllib.request.Request(
            url,
            data=json.dumps(anth_body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=UPSTREAM_TIMEOUT_SEC, context=_SSL_CTX
            ) as resp:
                raw = resp.read()
                try:
                    anth_resp = json.loads(raw or b"{}")
                except json.JSONDecodeError as e:
                    sys.stderr.write(
                        "[sidecar] upstream non-json "
                        f"status={resp.status} "
                        f"content-type={resp.headers.get('Content-Type')} "
                        f"raw={raw[:500]!r}\n"
                    )
                    self._send(
                        502,
                        {
                            "error": {
                                "message": (
                                    "upstream returned non-JSON body: "
                                    f"{raw[:500].decode('utf-8', errors='replace')}"
                                ),
                                "type": "upstream_error",
                            }
                        },
                    )
                    return
                if isinstance(anth_resp, str):
                    try:
                        anth_resp = json.loads(anth_resp)
                    except json.JSONDecodeError:
                        pass
        except urllib.error.HTTPError as e:
            err_payload = e.read().decode("utf-8", errors="replace") if e.fp else ""
            sys.stderr.write(f"[sidecar] upstream HTTP {e.code}: {err_payload[:500]}\n")
            self._send(
                502,
                {
                    "error": {
                        "message": f"upstream IAI HTTP {e.code}: {err_payload[:500]}",
                        "type": "upstream_error",
                    }
                },
            )
            return
        except Exception as e:
            sys.stderr.write(f"[sidecar] upstream exception: {e}\n")
            self._send(
                502,
                {
                    "error": {
                        "message": f"upstream exception: {e}",
                        "type": "upstream_error",
                    }
                },
            )
            return

        if isinstance(anth_resp, dict) and anth_resp.get("success") is False:
            sys.stderr.write(f"[sidecar] upstream IAI envelope error: {anth_resp}\n")
            self._send(
                502,
                {
                    "error": {
                        "message": anth_resp.get("message") or str(anth_resp),
                        "type": "upstream_error",
                        "iai_request_id": anth_resp.get("iai_request_id"),
                    }
                },
            )
            return
        if not isinstance(anth_resp, dict):
            self._send(
                502,
                {
                    "error": {
                        "message": f"upstream returned unexpected body: {anth_resp!r}",
                        "type": "upstream_error",
                    }
                },
            )
            return

        self._send(200, _anthropic_to_oai_response(anth_resp, requested_model))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=21000)
    args = p.parse_args()
    sys.stderr.write(
        f"[sidecar] starting on {args.host}:{args.port}, "
        f"upstream {IAI_HOST}/google/anthropic/<model>:rawPredict "
        f"(tenant={IAI_TENANT}, empId={IAI_EMP_ID}, "
        f"phoenix_gateway={USE_PHOENIX_GATEWAY})\n"
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()

