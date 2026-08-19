"""OpenRouter sampling-policy proxy for reproducible benchmark runs.

Logs parameter summaries only; messages and credentials are never logged.
"""
import json
import os
import sys
from typing import AsyncIterator
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UPSTREAM = os.environ.get("OPENROUTER_UPSTREAM", "https://openrouter.ai/api/v1").rstrip("/")
TEMPERATURE = float(os.environ.get("SAMPLING_TEMPERATURE", "0"))
TOP_P = float(os.environ.get("SAMPLING_TOP_P", "1"))
MAX_TOKENS = int(os.environ.get("SAMPLING_MAX_TOKENS", "32768"))
ENABLE_DEBUG = os.environ.get("OPENROUTER_ECHO_UPSTREAM", "1").lower() in {"1", "true", "yes"}
PORT = int(os.environ.get("OPENROUTER_PROXY_PORT", "19500"))
DROP_HEADERS = {"host", "content-length", "connection", "transfer-encoding"}
app = FastAPI(title="OpenRouter sampling audit proxy")

def log(event: str, data: dict) -> None:
    print(f"[openrouter-audit] {event} {json.dumps(data, sort_keys=True, separators=(',', ':'))}", file=sys.stderr, flush=True)

def sample(body: dict) -> dict:
    return {k: body.get(k) for k in ("model", "temperature", "top_p", "max_tokens", "max_completion_tokens", "seed")}

def forward_headers(request: Request) -> dict[str, str]:
    return {k: v for k, v in request.headers.items() if k.lower() not in DROP_HEADERS}

@app.get("/health")
@app.get("/v1/health")
async def health():
    return {"ok": True, "upstream": UPSTREAM, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS}

@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    url = f"{UPSTREAM}/{path}"
    if request.method == "GET":
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.get(url, headers=forward_headers(request), params=request.query_params)
        return Response(response.content, status_code=response.status_code, media_type=response.headers.get("content-type"))
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "invalid JSON") from exc
    supplied = {k: k in body for k in ("temperature", "top_p", "max_tokens", "max_completion_tokens", "seed")}
    body.setdefault("temperature", TEMPERATURE)
    body.setdefault("top_p", TOP_P)
    if "max_tokens" not in body and "max_completion_tokens" not in body:
        body["max_tokens"] = MAX_TOKENS
    streaming = bool(body.get("stream"))
    if ENABLE_DEBUG and streaming and path == "chat/completions":
        body["debug"] = {"echo_upstream_body": True}
    log("request", {"supplied_by_openclaw": supplied, **sample(body)})
    client = httpx.AsyncClient(timeout=None)
    upstream = await client.send(client.build_request("POST", url, headers=forward_headers(request), json=body), stream=True)
    if not streaming:
        raw = await upstream.aread()
        await upstream.aclose(); await client.aclose()
        return Response(raw, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))
    async def events() -> AsyncIterator[bytes]:
        try:
            async for line in upstream.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data != "[DONE]":
                        try:
                            item = json.loads(data)
                            echoed = (item.get("debug") or {}).get("echo_upstream_body")
                            if isinstance(echoed, dict):
                                log("openrouter_upstream", sample(echoed))
                                continue
                        except Exception:
                            pass
                yield (line + "\n").encode()
        finally:
            await upstream.aclose(); await client.aclose()
    return StreamingResponse(events(), status_code=upstream.status_code, media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("OPENROUTER_PROXY_BIND_HOST", "0.0.0.0"), port=PORT)
