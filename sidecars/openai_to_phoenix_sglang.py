"""OpenAI-compatible local sidecar -> Phoenix eval gateway -> SGLang.

This is for external ECS hosts that cannot directly reach an internal SGLang
server, but can reach Phoenix eval gateway. Point OpenAI-compatible clients at:

    http://127.0.0.1:<port>/v1

and set:

    PHOENIX_EVAL_TOKEN=<token>
    SGLANG_UPSTREAM_ORIGIN=http://<internal-host>:30000

The sidecar forwards /v1/* to:

    https://phoenix-gw-eval.alibaba.com/eval/v1/*

with x-eval-token / x-eval-domain-proxy / x-eval-timeout injected.
It uses only the Python standard library.
"""

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


GATEWAY_BASE = os.environ.get(
    "BBS_GATEWAY_URL",
    os.environ.get("PHOENIX_EVAL_GATEWAY_URL", "https://phoenix-gw-eval.alibaba.com/eval"),
).rstrip("/")
GATEWAY_TOKEN = os.environ.get("BBS_GATEWAY_TOKEN") or os.environ.get(
    "PHOENIX_EVAL_TOKEN"
)
UPSTREAM_ORIGIN = (
    os.environ.get("SGLANG_UPSTREAM_ORIGIN")
    or os.environ.get("SGLANG_INTERNAL_ORIGIN")
    or os.environ.get("SGLANG_ORIGIN")
)
GATEWAY_TIMEOUT = os.environ.get("BBS_GATEWAY_TIMEOUT") or os.environ.get(
    "PHOENIX_EVAL_TIMEOUT", "60"
)
UPSTREAM_TIMEOUT_SEC = int(os.environ.get("SGLANG_PROXY_TIMEOUT_SEC", "600"))
EMPTY_RESPONSE_LOG_PREVIEW_BYTES = max(
    0, int(os.environ.get("SGLANG_EMPTY_RESPONSE_LOG_PREVIEW_BYTES", "0"))
)
EMPTY_RESPONSE_DUMP_DIR = Path(
    os.environ.get("SGLANG_EMPTY_RESPONSE_DUMP_DIR", "").strip()
    or "logs/sglang_empty_responses"
).expanduser()
_SSL_CTX = ssl.create_default_context()
TrajectoryID = os.environ.get("SANDBOX_TRAJECTORY_ID", "fake_aliyun_sandbox")


def _log_event(event, **fields):
    record = {"event": event, **fields}
    sys.stderr.write(
        "[sglang-gw] " + json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    )
    sys.stderr.flush()


def _has_payload(value):
    """Return whether an OpenAI response field carries a non-empty value."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (bytes, bytearray)):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_has_payload(item) for item in value)
    if isinstance(value, dict):
        # A content part such as {"type": "text", "text": ""} is empty;
        # structural metadata alone must not suppress empty-response logging.
        return any(
            _has_payload(item)
            for key, item in value.items()
            if key not in {"type", "index"}
        )
    return bool(value)


def _message_has_reasoning(message):
    if not isinstance(message, dict):
        return False
    return any(
        _has_payload(message.get(key))
        for key in (
            "reasoning_content",
            "reasoning",
            "reasoning_details",
            "analysis",
        )
    )


def _message_has_auxiliary_output(message):
    if not isinstance(message, dict):
        return False
    return any(
        _has_payload(message.get(key))
        for key in ("refusal", "audio", "parsed")
    )


def _choice_message_field_has_payload(choice, key):
    if not isinstance(choice, dict):
        return False
    return any(
        isinstance(message, dict) and _has_payload(message.get(key))
        for message in (choice.get("message"), choice.get("delta"))
    )


def _message_has_output(message):
    """Return whether OpenClaw receives actionable or user-visible output.

    Reasoning-only and auxiliary-field-only completions are intentionally empty
    here. OpenClaw can drop provider-specific fields and persist the result as
    ``content: []``; those responses must be logged as effectively empty.
    """
    if not isinstance(message, dict):
        return False
    if _has_payload(message.get("content")):
        return True
    if _has_payload(message.get("tool_calls")):
        return True
    if _has_payload(message.get("function_call")):
        return True
    return False


def _choice_has_output(choice):
    if not isinstance(choice, dict):
        return False
    if _has_payload(choice.get("text")):
        return True
    return _message_has_output(choice.get("message")) or _message_has_output(
        choice.get("delta")
    )


def _inspect_json_chat_response(payload):
    if not isinstance(payload, dict) or payload.get("error"):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    finish_reasons = [
        choice.get("finish_reason")
        for choice in choices
        if isinstance(choice, dict) and choice.get("finish_reason") is not None
    ]
    has_output = any(_choice_has_output(choice) for choice in choices)
    has_reasoning = any(
        isinstance(choice, dict)
        and (
            _message_has_reasoning(choice.get("message"))
            or _message_has_reasoning(choice.get("delta"))
        )
        for choice in choices
    )
    has_auxiliary_output = any(
        isinstance(choice, dict)
        and (
            _message_has_auxiliary_output(choice.get("message"))
            or _message_has_auxiliary_output(choice.get("delta"))
        )
        for choice in choices
    )
    has_refusal = any(
        _choice_message_field_has_payload(choice, "refusal") for choice in choices
    )
    has_audio = any(
        _choice_message_field_has_payload(choice, "audio") for choice in choices
    )
    has_parsed = any(
        _choice_message_field_has_payload(choice, "parsed") for choice in choices
    )
    return {
        "empty": not has_output,
        "empty_reason": (
            "no_choices"
            if not choices
            else "non_openclaw_fields_only"
            if (has_reasoning or has_auxiliary_output) and not has_output
            else "empty_choices"
        ),
        "format": "json",
        "choice_count": len(choices),
        "has_reasoning": has_reasoning,
        "has_auxiliary_output": has_auxiliary_output,
        "has_refusal": has_refusal,
        "has_audio": has_audio,
        "has_parsed": has_parsed,
        "finish_reasons": finish_reasons,
        "upstream_response_id": payload.get("id"),
        "upstream_model": payload.get("model"),
        "usage": payload.get("usage") if isinstance(payload.get("usage"), dict) else None,
    }


def _inspect_sse_chat_response(data):
    choice_count = 0
    has_output = False
    has_reasoning = False
    has_auxiliary_output = False
    has_refusal = False
    has_audio = False
    has_parsed = False
    finish_reasons = []
    upstream_response_id = None
    upstream_model = None
    usage = None
    parsed_event = False
    saw_sse_data = False

    for raw_line in data.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        saw_sse_data = True
        event_data = line[5:].strip()
        if not event_data or event_data == "[DONE]":
            continue
        try:
            event = json.loads(event_data)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("error"):
            continue
        choices = event.get("choices")
        if not isinstance(choices, list):
            continue
        parsed_event = True
        choice_count += len(choices)
        upstream_response_id = upstream_response_id or event.get("id")
        upstream_model = upstream_model or event.get("model")
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in choices:
            has_output = has_output or _choice_has_output(choice)
            if isinstance(choice, dict):
                has_reasoning = has_reasoning or _message_has_reasoning(
                    choice.get("message")
                ) or _message_has_reasoning(choice.get("delta"))
                has_auxiliary_output = (
                    has_auxiliary_output
                    or _message_has_auxiliary_output(choice.get("message"))
                    or _message_has_auxiliary_output(choice.get("delta"))
                )
                has_refusal = has_refusal or _choice_message_field_has_payload(
                    choice, "refusal"
                )
                has_audio = has_audio or _choice_message_field_has_payload(
                    choice, "audio"
                )
                has_parsed = has_parsed or _choice_message_field_has_payload(
                    choice, "parsed"
                )
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                finish_reasons.append(choice["finish_reason"])

    if not parsed_event and not saw_sse_data:
        return None
    return {
        "empty": not has_output,
        "empty_reason": (
            "non_openclaw_fields_only"
            if (has_reasoning or has_auxiliary_output) and not has_output
            else "empty_stream"
        ),
        "format": "sse",
        "choice_count": choice_count,
        "has_reasoning": has_reasoning,
        "has_auxiliary_output": has_auxiliary_output,
        "has_refusal": has_refusal,
        "has_audio": has_audio,
        "has_parsed": has_parsed,
        "finish_reasons": finish_reasons,
        "upstream_response_id": upstream_response_id,
        "upstream_model": upstream_model,
        "usage": usage,
    }


def _inspect_chat_response(data, content_type):
    """Inspect buffered JSON or SSE without changing the upstream response."""
    if not data.strip():
        return {
            "empty": True,
            "empty_reason": "empty_response_body",
            "format": "empty",
            "choice_count": 0,
            "finish_reasons": [],
            "upstream_response_id": None,
            "upstream_model": None,
        }
    if "text/event-stream" in (content_type or "").lower() or any(
        line.lstrip().startswith(b"data:") for line in data.splitlines()
    ):
        return _inspect_sse_chat_response(data)
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return _inspect_json_chat_response(payload)


def _request_context(body):
    context = {
        "model": None,
        "stream": None,
        "message_count": None,
        "last_message_role": None,
        "tool_count": None,
        "max_tokens": None,
        "max_completion_tokens": None,
    }
    if not body:
        return context
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return context
    if not isinstance(payload, dict):
        return context
    messages = payload.get("messages")
    tools = payload.get("tools")
    context.update(
        {
            "model": payload.get("model"),
            "stream": bool(payload.get("stream", False)),
            "message_count": len(messages) if isinstance(messages, list) else None,
            "last_message_role": (
                messages[-1].get("role")
                if isinstance(messages, list)
                and messages
                and isinstance(messages[-1], dict)
                else None
            ),
            "tool_count": len(tools) if isinstance(tools, list) else None,
            "max_tokens": payload.get("max_tokens"),
            "max_completion_tokens": payload.get("max_completion_tokens"),
        }
    )
    return context


def _response_preview(data):
    if EMPTY_RESPONSE_LOG_PREVIEW_BYTES <= 0:
        return None
    return data[:EMPTY_RESPONSE_LOG_PREVIEW_BYTES].decode("utf-8", errors="replace")


def _sanitized_headers(headers):
    sensitive = {
        "authorization",
        "cookie",
        "proxy-authorization",
        "set-cookie",
        "x-eval-token",
    }
    return {
        str(key): "<redacted>" if str(key).lower() in sensitive else str(value)
        for key, value in headers
    }


def _write_private_bytes(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _dump_empty_exchange(
    *,
    request_id,
    method,
    path,
    gateway_url,
    request_headers,
    forwarded_headers,
    request_body,
    response_status,
    response_headers,
    response_body,
    inspection,
    request_context,
):
    """Persist exact request/response bodies and sanitized metadata."""
    EMPTY_RESPONSE_DUMP_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        EMPTY_RESPONSE_DUMP_DIR.chmod(0o700)
    except OSError:
        pass
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    event_dir = EMPTY_RESPONSE_DUMP_DIR / f"{stamp}-{uuid.uuid4().hex[:12]}"
    event_dir.mkdir(mode=0o700)

    request_path = event_dir / "request.body"
    response_path = event_dir / "response.body"
    metadata_path = event_dir / "metadata.json"
    _write_private_bytes(request_path, request_body or b"")
    _write_private_bytes(response_path, response_body)

    metadata = {
        "schema_version": 1,
        "event": "empty_response_detected",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "trajectory_id": TrajectoryID,
        "upstream_origin": _strip_v1(UPSTREAM_ORIGIN),
        "request": {
            "method": method,
            "path": path,
            "gateway_url": gateway_url,
            "headers": _sanitized_headers(request_headers),
            "forwarded_headers": _sanitized_headers(forwarded_headers.items()),
            "body_path": str(request_path.resolve()),
            "body_bytes": len(request_body or b""),
            "context": request_context,
        },
        "response": {
            "status": response_status,
            "headers": _sanitized_headers(response_headers),
            "body_path": str(response_path.resolve()),
            "body_bytes": len(response_body),
            "inspection": inspection,
        },
    }
    _write_private_bytes(
        metadata_path,
        json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
    )
    return {
        "dump_dir": str(event_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "request_body_path": str(request_path.resolve()),
        "response_body_path": str(response_path.resolve()),
    }


def _send_json(handler, status, obj):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _strip_v1(origin):
    if origin and origin.rstrip("/").endswith("/v1"):
        return origin.rstrip("/")[:-3].rstrip("/")
    return origin.rstrip("/") if origin else origin


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: N802
        sys.stderr.write("[sglang-gw] " + (fmt % args) + "\n")

    def _config_error(self):
        missing = []
        if not GATEWAY_TOKEN:
            missing.append("BBS_GATEWAY_TOKEN or PHOENIX_EVAL_TOKEN")
        if not UPSTREAM_ORIGIN:
            missing.append("SGLANG_UPSTREAM_ORIGIN")
        if missing:
            _send_json(
                self,
                500,
                {
                    "error": {
                        "message": "missing env: " + ", ".join(missing),
                        "type": "configuration_error",
                    }
                },
            )
            return True
        return False

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/health") or self.path.startswith("/v1/health"):
            _send_json(
                self,
                200,
                {
                    "ok": True,
                    "gateway": GATEWAY_BASE,
                    "upstream_origin": _strip_v1(UPSTREAM_ORIGIN),
                },
            )
            return
        self._forward()

    def do_POST(self):  # noqa: N802
        self._forward()

    def _forward(self):
        if self._config_error():
            return

        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None

        path = self.path
        if not path.startswith("/"):
            path = "/" + path
        url = GATEWAY_BASE + path
        is_chat_completions = (
            self.command == "POST"
            and path.split("?", 1)[0].rstrip("/").endswith("/chat/completions")
        )
        request_id = (
            self.headers.get("X-Request-ID")
            or self.headers.get("X-OpenAI-Request-ID")
            or "sglang-proxy-" + uuid.uuid4().hex[:12]
        )[:128]
        request_context = _request_context(body)

        headers = {
            "x-eval-token": GATEWAY_TOKEN,
            "x-eval-domain-proxy": _strip_v1(UPSTREAM_ORIGIN),
            "x-eval-timeout": GATEWAY_TIMEOUT,
            "X-Backend-TrajectoryID": TrajectoryID,
            "X-SGLang-Proxy-Request-ID": request_id,
        }
        content_type = self.headers.get("Content-Type")
        if content_type:
            headers["Content-Type"] = content_type
        auth = self.headers.get("Authorization")
        if auth:
            headers["Authorization"] = auth
        req = urllib.request.Request(url, data=body, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(
                req, timeout=UPSTREAM_TIMEOUT_SEC, context=_SSL_CTX
            ) as resp:
                data = resp.read()
                status = resp.status
                response_headers = list(resp.headers.items())
                response_content_type = resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            data = exc.read()
            self.send_response(exc.code)
            self.send_header(
                "Content-Type", exc.headers.get("Content-Type", "text/plain")
            )
            self.send_header("X-SGLang-Proxy-Request-ID", request_id)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        except Exception as exc:
            _send_json(
                self,
                502,
                {
                    "error": {
                        "message": "gateway forwarding failed: " + str(exc),
                        "type": "upstream_error",
                    }
                },
            )
            return

        inspection = (
            _inspect_chat_response(data, response_content_type)
            if is_chat_completions
            else None
        )
        is_empty = bool(inspection and inspection["empty"])
        if is_empty:
            dump_fields = {}
            try:
                dump_fields = _dump_empty_exchange(
                    request_id=request_id,
                    method=self.command,
                    path=path,
                    gateway_url=url,
                    request_headers=self.headers.items(),
                    forwarded_headers=headers,
                    request_body=body,
                    response_status=status,
                    response_headers=response_headers,
                    response_body=data,
                    inspection=inspection,
                    request_context=request_context,
                )
            except Exception as exc:
                dump_fields = {"dump_error": repr(exc)}
            _log_event(
                "empty_response_detected",
                request_id=request_id,
                trajectory_id=TrajectoryID,
                upstream_origin=_strip_v1(UPSTREAM_ORIGIN),
                path=path,
                action="logged_and_forwarded",
                response_status=status,
                response_content_type=response_content_type,
                response_bytes=len(data),
                response_preview=_response_preview(data),
                **request_context,
                **{key: value for key, value in inspection.items() if key != "empty"},
                **dump_fields,
            )

        self.send_response(status)
        for k, v in response_headers:
            kl = k.lower()
            if kl in ("connection", "transfer-encoding", "content-encoding"):
                continue
            if kl in (
                "content-length",
                "x-sglang-proxy-request-id",
                "x-sglang-empty-response",
            ):
                continue
            self.send_header(k, v)
        self.send_header("X-SGLang-Proxy-Request-ID", request_id)
        self.send_header("X-SGLang-Empty-Response", "1" if is_empty else "0")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22000)
    args = parser.parse_args()
    sys.stderr.write(
        "[sglang-gw] starting on %s:%s gateway=%s upstream=%s "
        "empty_response_action=log_and_dump dump_dir=%s\n"
        % (
            args.host,
            args.port,
            GATEWAY_BASE,
            _strip_v1(UPSTREAM_ORIGIN),
            EMPTY_RESPONSE_DUMP_DIR,
        )
    )
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
