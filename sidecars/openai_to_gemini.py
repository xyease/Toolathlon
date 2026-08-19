"""OpenAI-compatible -> IAI Gemini sidecar proxy for claw-eval.

This script is baked into the runner image at
``/opt/accio_proxy/openai_to_gemini.py`` (see
``adapters/claw_eval/agent_image/build.sh``). ``ClawEvalAgent`` starts
it per-trial inside the Accio Podman container; claw-eval's upstream
``LLMJudge`` uses ``openai.OpenAI(base_url=...)`` against this proxy,
which translates each request to Gemini ``generateContent`` and calls
Alibaba's IAI gateway via the shared ``GeminiClient`` (which handles
primary->fallback tenant routing).

For external ECS hosts that cannot reach internal IAI, set
``PHOENIX_EVAL_TOKEN`` and the shared client will route via
``http://phoenix-gw-eval.alibaba.com/eval/google`` with the required
``x-eval-*`` headers.

Env vars (read at startup):

* ``CLAW_PROXY_PORT`` (required): TCP port to bind on 127.0.0.1.
* ``CLAW_JUDGE_MODEL`` (optional, default ``gemini-3-flash-preview``):
  Gemini model id to forward to.
* ``CLAW_JUDGE_IAI_TAG`` (optional, default ``accio-bench-claw-eval``):
  ``iai-tag`` HTTP header value for IAI quota attribution.
* ``PHOENIX_EVAL_TOKEN`` (optional): when set, use the Phoenix eval
  gateway instead of direct internal IAI. In this mode the Gemini tenant is
  ``phoenix-agent`` / ``empId: pre`` and model names are passed through
  one-to-one.

The CLAW_PROXY_PORT also lands in ``os.environ`` (and therefore in
``/proc/<pid>/environ``), which is what the agent's
``pkill -f 'CLAW_PROXY_PORT=<port>'`` cleanup matches against. We also
write the PID to ``/tmp/claw_proxy_<port>.pid`` so the cleanup has a
deterministic fallback even if argv was mangled.
"""

# fastapi / uvicorn / google-genai are pip-installed inside the runner image
# by adapters/claw_eval/agent_image/Dockerfile. Some are also present in the
# host venv (transitively pulled by other accio deps), so ty/pyright on the
# host typically resolves them. The exception is ``iai_gemini`` (see import
# below), which is a runner-image-only sibling module.
from __future__ import annotations

import os
import sys
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

# Sibling module baked at /opt/accio_proxy/iai_gemini.py by build.sh.
from iai_gemini import (  # type: ignore[import-not-found]
    IAI_BASE_URL,
    USE_PHOENIX_GATEWAY,
    GeminiClient,
)

# -- Config ------------------------------------------------------------------

PORT_ENV = "CLAW_PROXY_PORT"
DEFAULT_MODEL = os.environ.get("CLAW_JUDGE_MODEL", "gemini-3-flash-preview")
DEFAULT_IAI_TAG = os.environ.get(
    "CLAW_JUDGE_IAI_TAG",
    "accio-bench-test" if USE_PHOENIX_GATEWAY else "accio-bench-claw-eval",
)


def _log(msg: str, *, level: str = "info") -> None:
    """Emit a single-line log to stderr so it ends up in trial.log."""
    print(f"[claw-proxy {level}] {msg}", file=sys.stderr, flush=True)


# Module-level singleton client. Constructor lazy-imports google.genai, so
# build it once on first use to keep import-time cheap (and to surface
# missing google-genai deps as a request-time 500 rather than a startup crash
# that the agent's health probe would interpret as "still booting").
_client: GeminiClient | None = None


def _get_client() -> GeminiClient:
    global _client
    if _client is None:
        _client = GeminiClient(
            model=DEFAULT_MODEL,
            iai_tag=DEFAULT_IAI_TAG,
        )
    return _client


# -- Translation -------------------------------------------------------------


def _messages_to_gemini_contents(messages: list[dict[str, Any]]) -> list[Any]:
    """Translate OpenAI ``messages`` to Gemini ``contents``.

    Rules:

    * ``user`` -> Content(role="user", parts=[text]).
    * ``assistant`` -> Content(role="model", parts=[text]).
    * ``system`` -> prepended to the FIRST user message as plain text,
      because Gemini does not have a system role. Multiple system
      messages are joined with blank lines.
    * ``tool`` / ``function`` / other roles are coerced to user text
      (claw-eval's judge only uses user/assistant/system in practice).
    """
    from google.genai import types

    system_chunks: list[str] = []
    contents: list[Any] = []

    for msg in messages:
        role = (msg.get("role") or "user").lower()
        raw = msg.get("content")
        # OpenAI permits content to be a list of typed parts (vision / tool
        # results); claw's judge sends plain strings, but be defensive.
        if isinstance(raw, list):
            text_parts = [
                str(part.get("text", ""))
                for part in raw
                if isinstance(part, dict) and part.get("type", "text") == "text"
            ]
            text = "\n".join(p for p in text_parts if p)
        else:
            text = "" if raw is None else str(raw)

        if role == "system":
            if text:
                system_chunks.append(text)
            continue
        if role == "assistant":
            contents.append(
                types.Content(role="model", parts=[types.Part.from_text(text=text)])
            )
            continue
        # Treat user/tool/function/etc. as user-side text.
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=text)])
        )

    # Prepend the accumulated system prompt to the first user content. If
    # there are no user messages at all (degenerate), inject one.
    if system_chunks:
        system_text = "\n\n".join(system_chunks)
        first_user_idx = next(
            (i for i, c in enumerate(contents) if getattr(c, "role", None) == "user"),
            None,
        )
        if first_user_idx is None:
            contents.insert(
                0,
                types.Content(
                    role="user", parts=[types.Part.from_text(text=system_text)]
                ),
            )
        else:
            existing = contents[first_user_idx]
            existing_text = ""
            if getattr(existing, "parts", None):
                existing_text = getattr(existing.parts[0], "text", "") or ""
            merged = f"{system_text}\n\n{existing_text}".rstrip()
            contents[first_user_idx] = types.Content(
                role="user", parts=[types.Part.from_text(text=merged)]
            )

    return contents


# -- App ---------------------------------------------------------------------

app = FastAPI(title="claw-eval openai->gemini proxy")


@app.get("/v1/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": DEFAULT_MODEL,
        "iai_tag": DEFAULT_IAI_TAG,
        "upstream": IAI_BASE_URL,
        "phoenix_gateway": USE_PHOENIX_GATEWAY,
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    """Minimal OpenAI-shaped models list.

    The OpenAI Python SDK's ``OpenAI(...)`` constructor does not hit this
    endpoint, but some defensive client code paths do. Return the active
    model id so callers that filter on it succeed.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_MODEL,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "iai-gemini-proxy",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as exc:  # pragma: no cover - malformed JSON
        _log(f"bad json body: {exc}", level="error")
        raise HTTPException(status_code=400, detail="invalid json body") from exc

    model_id = str(body.get("model") or DEFAULT_MODEL)
    messages = body.get("messages") or []
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="'messages' must be a list")

    # OpenAI -> Gemini config keys. Read everything defensively; ignore
    # unknown keys instead of raising (some clients send seed / top_p /
    # presence_penalty etc., none of which Gemini supports natively).
    max_tokens = body.get("max_tokens")
    temperature = body.get("temperature")
    # response_format is a hint claw sometimes sets to {"type": "json_object"}.
    # Gemini supports JSON mode via response_mime_type — wire it through.
    response_format = body.get("response_format")

    config_kwargs: dict[str, Any] = {}
    if isinstance(max_tokens, int) and max_tokens > 0:
        config_kwargs["max_output_tokens"] = max_tokens
    if isinstance(temperature, (int, float)):
        config_kwargs["temperature"] = float(temperature)
    if isinstance(response_format, dict) and response_format.get("type") in (
        "json_object",
        "json_schema",
    ):
        config_kwargs["response_mime_type"] = "application/json"

    try:
        contents = _messages_to_gemini_contents(messages)
    except Exception as exc:  # pragma: no cover - defensive
        _log(f"message translation failed: {exc}", level="error")
        raise HTTPException(
            status_code=400, detail=f"message translation failed: {exc}"
        ) from exc

    try:
        text = _get_client().complete(contents, **config_kwargs)
    except Exception as exc:
        _log(f"gemini call failed: {exc}", level="error")
        # Mirror OpenAI's error shape so claw's openai client surfaces the
        # message verbatim rather than crashing on missing fields.
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": f"upstream gemini failure: {exc}",
                    "type": "upstream_error",
                }
            },
        )

    completion = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        # claw-eval ignores usage for scoring; surface zeros to keep the
        # OpenAI response shape valid.
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
    return JSONResponse(content=completion)


# -- Entrypoint --------------------------------------------------------------


def main() -> None:
    port_str = os.environ.get(PORT_ENV)
    if not port_str:
        _log(f"{PORT_ENV} env var is required", level="error")
        sys.exit(2)
    try:
        port = int(port_str)
    except ValueError:
        _log(f"{PORT_ENV} must be an integer, got: {port_str!r}", level="error")
        sys.exit(2)

    # Write a deterministic PID file so the agent's cleanup has a kill path
    # even if pkill -f cannot match the CLAW_PROXY_PORT=N substring.
    pid_path = f"/tmp/claw_proxy_{port}.pid"
    try:
        with open(pid_path, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    except OSError as exc:  # pragma: no cover - /tmp must exist in the image
        _log(f"could not write {pid_path}: {exc}", level="warn")

    _log(
        f"starting on 127.0.0.1:{port} (model={DEFAULT_MODEL}, "
        f"iai_tag={DEFAULT_IAI_TAG}, upstream={IAI_BASE_URL}, "
        f"phoenix_gateway={USE_PHOENIX_GATEWAY}, pid={os.getpid()})"
    )

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()


