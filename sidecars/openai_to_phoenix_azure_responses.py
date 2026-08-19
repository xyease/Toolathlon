"""OpenAI Chat Completions -> Phoenix eval Azure Responses sidecar.

This exposes a local OpenAI-compatible ``/v1/chat/completions`` endpoint and
forwards requests to Phoenix eval's Azure Responses route:

    http://phoenix-gw-eval.alibaba.com/eval/azure/responses

It is intentionally small: enough for model probing and text/tool-call style
claw-eval traffic. The endpoint remains a bridge, not a full Responses API
implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


PHOENIX_GATEWAY_HOST = os.environ.get(
    "PHOENIX_EVAL_GATEWAY_HOST", "http://phoenix-gw-eval.alibaba.com/eval"
).rstrip("/")
PHOENIX_EVAL_TOKEN = os.environ.get("PHOENIX_EVAL_TOKEN") or os.environ.get(
    "X_EVAL_TOKEN"
)
PHOENIX_DOMAIN_PROXY = os.environ.get(
    "PHOENIX_EVAL_DOMAIN_PROXY", "https://iai.alibaba-inc.com"
)
PHOENIX_TIMEOUT = os.environ.get("PHOENIX_EVAL_TIMEOUT", "60")
AZURE_TENANT = os.environ.get("AZURE_RESPONSES_TENANT", "phoenix-agent")
EMP_ID = os.environ.get("IAI_EMP_ID", "pre")
IAI_TAG = os.environ.get("IAI_TAG", "accio-bench-test")
UPSTREAM_TIMEOUT_SEC = float(os.environ.get("AZURE_RESPONSES_TIMEOUT_SEC", "600"))


app = FastAPI(title="openai-to-phoenix-azure-responses")


def _require_token() -> None:
    if not PHOENIX_EVAL_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="PHOENIX_EVAL_TOKEN or X_EVAL_TOKEN is required",
        )


def _headers() -> dict[str, str]:
    _require_token()
    return {
        "x-eval-token": PHOENIX_EVAL_TOKEN or "",
        "x-eval-domain-proxy": PHOENIX_DOMAIN_PROXY,
        "x-eval-timeout": PHOENIX_TIMEOUT,
        "iai-tag": IAI_TAG,
        "empId": EMP_ID,
        "tenant": AZURE_TENANT,
        "Content-Type": "application/json",
    }


def _text_from_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in (None, "text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    parts.append("[image omitted]")
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def _messages_to_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role") or "user"
        if role == "tool":
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or msg.get("id") or "",
                    "output": _text_from_content(msg.get("content")),
                }
            )
            continue
        if role == "assistant" and msg.get("tool_calls"):
            text = _text_from_content(msg.get("content"))
            if text:
                converted.append({"role": "assistant", "content": text})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    }
                )
            continue
        if role not in {"system", "developer", "user", "assistant"}:
            role = "user"
        converted.append({"role": role, "content": _text_from_content(msg.get("content"))})
    return converted


def _tools_to_responses(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        out.append(
            {
                "type": "function",
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return out


def _chat_to_responses_body(body: dict[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {
        "model": body.get("model"),
        "stream": bool(body.get("stream")),
        "input": _messages_to_responses_input(body.get("messages") or []),
    }
    max_tokens = body.get("max_output_tokens") or body.get("max_completion_tokens") or body.get("max_tokens")
    if max_tokens is not None:
        converted["max_output_tokens"] = max_tokens
    if "temperature" in body:
        converted["temperature"] = body["temperature"]
    if "top_p" in body:
        converted["top_p"] = body["top_p"]
    if body.get("tools"):
        converted["tools"] = _tools_to_responses(body.get("tools") or [])
    if body.get("tool_choice"):
        converted["tool_choice"] = body["tool_choice"]
    if body.get("reasoning"):
        converted["reasoning"] = body["reasoning"]
    return converted


def _unwrap_iai(payload: Any) -> Any:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return payload
    if isinstance(payload, dict) and payload.get("success") is False:
        raise HTTPException(
            status_code=502,
            detail=payload.get("message") or str(payload),
        )
    return payload


def _extract_text_and_tools(resp: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in resp.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    text_parts.append(str(part.get("text", "")))
        elif item.get("type") == "function_call":
            call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
            )
    return "".join(text_parts), tool_calls


def _responses_to_chat(resp: dict[str, Any], model: str) -> dict[str, Any]:
    text, tool_calls = _extract_text_and_tools(resp)
    message: dict[str, Any] = {
        "role": "assistant",
        "content": None if tool_calls and not text else text,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    usage = resp.get("usage") or {}
    return {
        "id": resp.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": resp.get("model") or model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


def _chat_chunk(model: str, delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


@app.get("/v1/health")
@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "upstream": f"{PHOENIX_GATEWAY_HOST}/azure/responses",
        "phoenix_gateway": True,
        "tenant": AZURE_TENANT,
        "empId": EMP_ID,
        "iai_tag": IAI_TAG,
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": "gpt-5.5", "object": "model", "owned_by": "phoenix-azure-responses"},
            {"id": "gpt-5.4", "object": "model", "owned_by": "phoenix-azure-responses"},
        ],
    }


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid json body: {exc}") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")

    model = str(body.get("model") or "gpt-5.5")
    upstream_body = _chat_to_responses_body(body)
    upstream_url = f"{PHOENIX_GATEWAY_HOST}/azure/responses"

    if not upstream_body.get("stream"):
        async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_SEC) as client:
            response = await client.post(upstream_url, headers=_headers(), json=upstream_body)
        try:
            payload = _unwrap_iai(response.json())
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=response.text[:500]) from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=502, detail=f"unexpected upstream body: {payload!r}")
        return JSONResponse(_responses_to_chat(payload, model), status_code=response.status_code)

    async def _stream():
        async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_SEC) as client:
            async with client.stream("POST", upstream_url, headers=_headers(), json=upstream_body) as response:
                buf = b""
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            event = _unwrap_iai(json.loads(data))
                        except Exception as exc:
                            yield _chat_chunk(model, {"content": f"[upstream error: {exc}]"}, "stop")
                            yield b"data: [DONE]\n\n"
                            return
                        if not isinstance(event, dict):
                            continue
                        typ = event.get("type")
                        if typ == "response.output_text.delta" and event.get("delta"):
                            yield _chat_chunk(model, {"content": event["delta"]})
                        elif typ == "response.output_item.done":
                            item = event.get("item") or {}
                            if item.get("type") == "function_call":
                                call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                                yield _chat_chunk(
                                    model,
                                    {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": call_id,
                                                "type": "function",
                                                "function": {
                                                    "name": item.get("name", ""),
                                                    "arguments": item.get("arguments", "{}"),
                                                },
                                            }
                                        ]
                                    },
                                )
                        elif typ == "response.completed":
                            yield _chat_chunk(model, {}, "stop")
                            yield b"data: [DONE]\n\n"
                            return
                yield _chat_chunk(model, {}, "stop")
                yield b"data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("AZURE_RESPONSES_PROXY_PORT", "19700")))
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
