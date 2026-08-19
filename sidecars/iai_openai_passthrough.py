"""OpenAI-compatible -> IAI multi-route header-injection passthrough.

Used by the agent-under-test in claw-type benchmarks (clawbench /
claw-eval / wildclawbench) when the YAML config asks for
``iai_passthrough: true``. The agent class allocates a port, starts this
script in the background inside the runner container, and points
``OPENAI_BASE_URL`` at ``http://127.0.0.1:<port>/v1`` so any harness that
uses the OpenAI SDK (openclaw, claw-eval CLI, wildclawbench grader path,
etc.) is transparently routed to one of Alibaba's IAI gateway routes at
``https://iai.alibaba-inc.com/<route>``.

Why this exists rather than letting the harness call IAI directly:

* IAI requires two non-standard HTTP headers (``empId`` + ``iai-tag``)
  that must accompany every request for quota attribution. Most agent
  harnesses (openclaw, mini-swe-agent, etc.) only expose
  ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` and do not let YAML configure
  arbitrary default headers — so we cannot just point them at IAI.
* IAI's ``/google`` route requires the model name to be in
  ``<publisher>/<model>`` form (e.g. ``google/gemini-3.1-pro-preview``).
  Sidecar auto-prefixes the publisher per route, so YAML stays clean.

The sidecar supports **multi-route** dispatch: different models can be
hosted on different IAI routes (``/google``, ``/azure``, ``/dashscope``),
each with its own tenant Bearer, publisher prefix, OpenAI ``max_tokens``
spelling, and thought-signature handling. See ``IAI_MODEL_ROUTING_JSON``
below.

Env knobs (set by the agent before launching the proxy):

* ``IAI_PROXY_PORT`` (required) - TCP port to bind on 127.0.0.1.
* ``IAI_MODEL_ROUTING_JSON`` (optional) - JSON list of routing entries.
  When set, drives per-request dispatch. Each entry is an object with::

      {
        "match": "google/gemini-3.1-pro-preview",  # exact model name; "*" matches anything
        "route": "/google",                         # appended to IAI_HOST
        "bearer": "icbu-buyer-agent-algo",          # tenant Bearer key
        "publisher": "google",                      # auto-prepended to bare model names; "" disables
        "token_param": "max_tokens",                # OpenAI key for the cap; Azure needs "max_completion_tokens"
        "cache_thought_signatures": true            # Gemini-only; false for gpt-5.5 / deepseek
      }

  Example covering all 3 supported routes::

      [
        {"match": "google/gemini-3.1-pro-preview", "route": "/google",
         "bearer": "icbu-buyer-agent-algo", "publisher": "google",
         "token_param": "max_tokens", "cache_thought_signatures": true},
        {"match": "gpt-5.5", "route": "/azure",
         "bearer": "icbu-azure-buyer-agent-algo", "publisher": "",
         "token_param": "max_completion_tokens", "cache_thought_signatures": false},
        {"match": "deepseek-v4-pro", "route": "/dashscope",
         "bearer": "icbu-dashscope-buyer-agent-algo", "publisher": "",
         "token_param": "max_tokens", "cache_thought_signatures": false}
      ]

  Entries are matched in order; first hit wins. ``"match": "*"`` matches
  any model and should typically be the LAST entry as a catch-all.
* ``IAI_HOST`` (optional) - upstream host; default
  ``https://iai.alibaba-inc.com``. The per-route ``route`` field is
  appended verbatim, so ``IAI_HOST=https://iai.alibaba-inc.com`` +
  ``route="/google"`` -> ``https://iai.alibaba-inc.com/google``.
* ``PHOENIX_EVAL_TOKEN`` (optional) - when set, route through
  ``http://phoenix-gw-eval.alibaba.com/eval`` instead of direct IAI and
  inject the required ``x-eval-*`` headers. This is intended for external
  hosts that cannot reach ``iai.alibaba-inc.com`` directly. Set
  ``IAI_USE_PHOENIX_GW=1`` to force this mode even when the token is supplied
  through another env alias.

Legacy single-route envs (back-compat; used only when
``IAI_MODEL_ROUTING_JSON`` is unset):

* ``IAI_API_KEY`` (required in legacy mode) - IAI tenant key
  (e.g. ``icbu-buyer-agent-algo``).
* ``IAI_EMP_ID`` (required) - IAI ``empId`` header value (e.g. ``496177``).
* ``IAI_TAG`` (required) - IAI ``iai-tag`` header value (per-bench slug).
* ``IAI_BASE_URL`` (optional) - upstream base; default
  ``https://iai.alibaba-inc.com/google``.
* ``IAI_DEFAULT_PUBLISHER`` (optional) - publisher prefix to auto-prepend
  if the request's model lacks one; default ``google``.

``IAI_EMP_ID`` and ``IAI_TAG`` remain global for quota attribution; they
are NOT overridable per-route (only ``Authorization`` Bearer varies per
tenant). When ``IAI_MODEL_ROUTING_JSON`` is set but the legacy
``IAI_API_KEY`` is unset, ``empId`` / ``iai-tag`` MUST still be provided
via their respective env vars.

Verified 2026-05-26 against ``google/gemini-3.1-pro-preview``:

* ``POST /chat/completions`` accepts standard OpenAI Chat Completions.
* Response is verbatim OpenAI Chat Completions; ``tool_calls`` use
  string-encoded ``function.arguments`` (OpenAI shape, not Google
  ``functionCall.args`` object). Vertex appends an
  ``extra_content.google.thought_signature`` field which OpenAI SDK
  silently ignores. Multi-turn tool calls that need chain-of-thought
  preservation must echo the signature back; openclaw does not do this
  but single-turn tool calls work fine without it.

The proxy writes its PID to ``/tmp/iai_proxy_<port>.pid`` so the agent's
cleanup can kill it deterministically; ``pkill -f 'IAI_PROXY_PORT=<port>'``
is the fallback (the env var lands in ``/proc/<pid>/environ``).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

# -- Config ------------------------------------------------------------------

PORT_ENV = "IAI_PROXY_PORT"
API_KEY_ENV = "IAI_API_KEY"
EMP_ID_ENV = "IAI_EMP_ID"
TAG_ENV = "IAI_TAG"
BASE_URL_ENV = "IAI_BASE_URL"
DEFAULT_PUBLISHER_ENV = "IAI_DEFAULT_PUBLISHER"
ROUTING_JSON_ENV = "IAI_MODEL_ROUTING_JSON"
HOST_ENV = "IAI_HOST"
PHOENIX_TOKEN_ENV = "PHOENIX_EVAL_TOKEN"
PHOENIX_GATEWAY_HOST_ENV = "PHOENIX_EVAL_GATEWAY_HOST"
PHOENIX_DOMAIN_PROXY_ENV = "PHOENIX_EVAL_DOMAIN_PROXY"
PHOENIX_TIMEOUT_ENV = "PHOENIX_EVAL_TIMEOUT"

DEFAULT_HOST = "https://iai.alibaba-inc.com"
DEFAULT_BASE_URL = "https://iai.alibaba-inc.com/google"
DEFAULT_PHOENIX_GATEWAY_HOST = "http://phoenix-gw-eval.alibaba.com/eval"
DEFAULT_PUBLISHER = "google"
DEFAULT_TOKEN_PARAM = "max_tokens"
UPSTREAM_TIMEOUT_SEC = 600.0
DEFAULT_MAX_TOKENS = int(
    os.environ.get(
        "IAI_DEFAULT_MAX_TOKENS",
        # Backward-compatible alias for deployments that picked up the first
        # DeepSeek-specific version of this workaround.
        os.environ.get("IAI_REASONING_MAX_TOKENS", "65536"),
    )
)


def _log(msg: str, *, level: str = "info") -> None:
    print(f"[iai-proxy {level}] {msg}", file=sys.stderr, flush=True)


def _require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        _log(f"{name} env var is required", level="error")
        sys.exit(2)
    return v


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_configured_host = os.environ.get(HOST_ENV)
PHOENIX_EVAL_TOKEN = os.environ.get(PHOENIX_TOKEN_ENV) or os.environ.get("X_EVAL_TOKEN")
USE_PHOENIX_GATEWAY = _env_bool(
    "IAI_USE_PHOENIX_GW",
    default=bool(PHOENIX_EVAL_TOKEN)
    or bool(_configured_host and "phoenix-gw-eval" in _configured_host),
)
PHOENIX_GATEWAY_HOST = os.environ.get(
    PHOENIX_GATEWAY_HOST_ENV, DEFAULT_PHOENIX_GATEWAY_HOST
).rstrip("/")
PHOENIX_DOMAIN_PROXY = os.environ.get(PHOENIX_DOMAIN_PROXY_ENV, DEFAULT_HOST)
PHOENIX_TIMEOUT = os.environ.get(PHOENIX_TIMEOUT_ENV, "60")


@dataclass(frozen=True)
class _RouteSpec:
    """Per-model routing target for outbound IAI dispatch.

    ``match`` is matched against the inbound request's ``model`` field
    by exact equality; the literal ``"*"`` matches any value.

    ``route`` is appended to ``IAI_HOST`` to form the upstream base URL
    (so it should start with a slash, e.g. ``"/google"``).

    ``bearer`` is the IAI tenant key sent as ``Authorization: Bearer ...``.

    ``publisher`` is auto-prepended to bare model names; empty string
    disables prefixing entirely (used for Azure / DashScope routes
    where the model is already the gateway-side identifier).

    ``token_param`` is the request body key for the max-output cap.
    OpenAI / Vertex accept ``max_tokens``; Azure rejects that and
    requires ``max_completion_tokens``.

    ``cache_thought_signatures`` gates the Gemini-specific
    ``extra_content.google.thought_signature`` echo logic. Safe ONLY
    for ``/google``; other providers do not return this field, and
    enabling it elsewhere just wastes CPU on no-op cache scans.

    ``request_defaults`` contains optional model-specific request fields.
    Values are applied with ``setdefault`` so an explicit caller value always
    wins. This keeps the shared proxy behavior unchanged while allowing a
    model endpoint to require non-standard OpenAI-compatible extensions such
    as DeepSeek's ``thinking`` object.
    """

    match: str
    route: str
    bearer: str
    publisher: str
    token_param: str
    cache_thought_signatures: bool
    request_defaults: dict[str, Any]


def _parse_routing_table() -> list[_RouteSpec]:
    """Parse routing table from env, or synthesize from legacy single-route envs.

    When ``IAI_MODEL_ROUTING_JSON`` is set, it is parsed as a JSON list;
    each entry contributes one ``_RouteSpec``. When unset, the legacy
    ``IAI_API_KEY`` / ``IAI_BASE_URL`` / ``IAI_DEFAULT_PUBLISHER`` envs
    are required, and we synthesize a single catch-all entry that
    preserves today's single-route behavior verbatim.
    """
    raw = os.environ.get(ROUTING_JSON_ENV)
    if raw:
        try:
            entries = json.loads(raw)
        except json.JSONDecodeError as exc:
            _log(f"{ROUTING_JSON_ENV} is not valid JSON: {exc}", level="error")
            sys.exit(2)
        if not isinstance(entries, list) or not entries:
            _log(
                f"{ROUTING_JSON_ENV} must be a non-empty JSON list",
                level="error",
            )
            sys.exit(2)
        specs: list[_RouteSpec] = []
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                _log(
                    f"{ROUTING_JSON_ENV}[{i}] must be an object, got {type(entry).__name__}",
                    level="error",
                )
                sys.exit(2)
            try:
                specs.append(
                    _RouteSpec(
                        match=str(entry["match"]),
                        route=str(entry["route"]),
                        bearer=str(entry["bearer"]),
                        publisher=str(entry.get("publisher", "")),
                        token_param=str(entry.get("token_param", DEFAULT_TOKEN_PARAM)),
                        cache_thought_signatures=bool(
                            entry.get("cache_thought_signatures", False)
                        ),
                        request_defaults=(
                            dict(entry.get("request_defaults", {}))
                            if isinstance(entry.get("request_defaults", {}), dict)
                            else {}
                        ),
                    )
                )
            except KeyError as exc:
                _log(
                    f"{ROUTING_JSON_ENV}[{i}] missing required key: {exc}",
                    level="error",
                )
                sys.exit(2)
        return specs

    # Legacy single-route fallback. Legacy mode requires IAI_API_KEY;
    # empId / iai-tag are required by both modes and validated at import time.
    legacy_key = os.environ.get(API_KEY_ENV) or (
        "phoenix-agent" if USE_PHOENIX_GATEWAY else _require_env(API_KEY_ENV)
    )
    legacy_base = os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL).rstrip("/")
    legacy_publisher = os.environ.get(DEFAULT_PUBLISHER_ENV, DEFAULT_PUBLISHER)
    # Derive the route suffix from legacy IAI_BASE_URL by stripping the
    # configured HOST prefix. If callers point IAI_BASE_URL elsewhere,
    # we still need a working "route" appended to IAI_HOST -- the
    # cleanest preservation is to use the legacy base verbatim as host
    # and "/chat/completions" gets joined directly. We model this by
    # setting the route to the suffix after HOST and overriding the
    # spec semantics: when route starts with "http", it is the full URL.
    host = IAI_HOST
    if legacy_base.startswith(host + "/"):
        legacy_route = legacy_base[len(host) :]
    elif legacy_base == host:
        legacy_route = ""
    else:
        # The legacy IAI_BASE_URL points somewhere unrelated to IAI_HOST.
        # Store the full URL in the route slot; _upstream_url() handles it.
        legacy_route = legacy_base
    return [
        _RouteSpec(
            match="*",
            route=legacy_route,
            bearer=legacy_key,
            publisher=legacy_publisher,
            token_param=DEFAULT_TOKEN_PARAM,
            cache_thought_signatures=True,
            request_defaults={},
        )
    ]


# Read at import time so misconfigured deploys fail before binding the port.
# empId / iai-tag are global (per-tenant quota attribution) and required
# in both legacy and multi-route modes.
EMP_ID = os.environ.get(EMP_ID_ENV) or (
    "pre" if USE_PHOENIX_GATEWAY else _require_env(EMP_ID_ENV)
)
IAI_TAG = os.environ.get(TAG_ENV) or (
    "accio-bench-test" if USE_PHOENIX_GATEWAY else _require_env(TAG_ENV)
)
IAI_HOST = (
    _configured_host
    or (PHOENIX_GATEWAY_HOST if USE_PHOENIX_GATEWAY else DEFAULT_HOST)
).rstrip("/")
if USE_PHOENIX_GATEWAY and not PHOENIX_EVAL_TOKEN:
    _log(
        f"{PHOENIX_TOKEN_ENV} or X_EVAL_TOKEN is required when "
        "IAI_USE_PHOENIX_GW is enabled",
        level="error",
    )
    sys.exit(2)
ROUTING_TABLE: list[_RouteSpec] = _parse_routing_table()


def _redact_bearer(bearer: str) -> str:
    """Return a shortened form safe to log (first 4 chars + length)."""
    if not bearer:
        return "(empty)"
    if len(bearer) <= 8:
        return f"{bearer[:2]}***"
    return f"{bearer[:4]}***(len={len(bearer)})"


def _resolve_route(model: str | None) -> _RouteSpec:
    """Return the first ``_RouteSpec`` whose ``match`` accepts ``model``.

    Raises HTTP 400 if no entry matches. Wildcard ``"*"`` matches any
    model name including ``None``/empty.
    """
    for spec in ROUTING_TABLE:
        if spec.match == "*":
            return spec
        if model is not None and spec.match == model:
            return spec
    raise HTTPException(
        status_code=400,
        detail=(
            f"no IAI route matches model={model!r}; configure "
            f"{ROUTING_JSON_ENV} with an entry for this model or a "
            '"*" catch-all'
        ),
    )


def _upstream_url(route: _RouteSpec) -> str:
    """Compose the upstream chat/completions URL for a route."""
    if route.route.startswith(("http://", "https://")):
        # Legacy IAI_BASE_URL that pointed outside IAI_HOST; use verbatim.
        return f"{route.route.rstrip('/')}/chat/completions"
    return f"{IAI_HOST}{route.route}/chat/completions"


# -- Thought-signature cache --------------------------------------------------
#
# Gemini models (via Vertex/IAI) return a `thought_signature` field in each
# tool_call's `extra_content.google`. Subsequent requests MUST echo this
# signature back in the assistant message's tool_calls for the API to accept
# the multi-turn conversation. Most OpenAI-SDK clients (including claw-eval)
# strip non-standard fields, so the proxy caches them and re-injects before
# forwarding upstream.
_thought_sig_cache: dict[str, dict] = {}  # normalized tool_call_id -> extra_content


def _normalize_tc_id(tc_id: str) -> str:
    """Normalize a tool_call id to the form Vertex stores internally.

    Openclaw (and likely other harnesses targeting Gemini via OpenAI-compat)
    strip non-alphanumeric chars and truncate to 40 chars before echoing
    tool_call ids back upstream — matching Vertex's internal
    function_call.id constraint. Our SSE parser captures the original id
    Vertex returns (with dashes, full length); without normalization the
    cache lookup on the next turn misses, leaving extra_content unset and
    causing Vertex to reject with HTTP 400 "missing thought_signature".

    Normalize on BOTH write and read so the cache matches regardless of
    which form the caller used.
    """
    return "".join(c for c in tc_id if c.isalnum() or c == "_")[:40]


def _cache_thought_signatures(payload: dict[str, Any]) -> None:
    """Extract and cache thought_signatures from an upstream response."""
    choices = payload.get("choices")
    if not choices:
        return
    for choice in choices:
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            continue
        for tc in tool_calls:
            tc_id = tc.get("id")
            extra = tc.get("extra_content")
            if tc_id and extra:
                _thought_sig_cache[_normalize_tc_id(tc_id)] = extra


def _inject_thought_signatures(body: dict[str, Any]) -> None:
    """Inject cached thought_signatures into outbound request messages."""
    messages = body.get("messages")
    if not messages:
        return
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            continue
        for tc in tool_calls:
            tc_id = tc.get("id")
            if not tc_id:
                continue
            key = _normalize_tc_id(tc_id)
            if key in _thought_sig_cache:
                tc["extra_content"] = _thought_sig_cache[key]


# Headers we drop from the inbound request before forwarding. ``host`` and
# ``content-length`` will be recomputed by httpx; ``authorization`` would
# clobber our injected key. Everything else (including ``user-agent``) is
# passed through so IAI sees who the caller is.
_DROP_INBOUND_HEADERS: frozenset[str] = frozenset(
    {"host", "content-length", "authorization", "connection", "transfer-encoding"}
)


def _ensure_publisher_prefix(model: str, publisher: str) -> str:
    """Prepend ``<publisher>/`` to ``model`` if it lacks a publisher slash.

    IAI's ``/google`` route maps to Vertex AI's openapi endpoint, which
    requires a ``<publisher>/<model>`` form. YAML configs commonly omit
    the prefix; auto-prepending here keeps the configs clean while still
    allowing explicit ``anthropic/...`` style names to pass through if
    Vertex ever supports cross-publisher routing on this path.

    When ``publisher`` is empty (Azure / DashScope routes), the model
    name is returned unchanged — those routes use the gateway-side
    identifier directly.
    """
    if not publisher:
        return model
    if "/" in model:
        return model
    return f"{publisher}/{model}"


def _maybe_rewrite_token_param(body: dict[str, Any], route: _RouteSpec) -> None:
    """Rewrite ``max_tokens`` -> ``max_completion_tokens`` for Azure routes.

    Azure's OpenAI-compat endpoint rejects ``max_tokens`` outright with
    HTTP 400; the spelling is ``max_completion_tokens``. Other routes
    keep the OpenAI spelling untouched.
    """
    if route.token_param == DEFAULT_TOKEN_PARAM:
        return
    if "max_tokens" in body:
        body[route.token_param] = body.pop("max_tokens")


def _ensure_token_budget(body: dict[str, Any]) -> None:
    """Give requests an explicit output budget when clients omit it.

    Some OpenClaw versions omit ``max_tokens`` for custom providers. This
    sidecar only fronts OpenAI-compatible Gemini/DashScope routes, all of which
    use the route's configured token parameter. Never override a caller's cap.
    """
    if "max_tokens" not in body and "max_completion_tokens" not in body:
        body["max_tokens"] = DEFAULT_MAX_TOKENS


def _make_reasoning_response_openclaw_compatible(payload: Any) -> None:
    """Expose reasoning-only terminal responses as assistant content.

    Preserve tool calls unchanged.  This fallback is only used when the
    upstream returned neither final content nor a tool call.
    """
    if not isinstance(payload, dict):
        return
    for choice in payload.get("choices") or []:
        message = choice.get("message") or {}
        reasoning = message.get("reasoning_content")
        if not message.get("content") and not message.get("tool_calls") and reasoning:
            message["content"] = reasoning
            _log("promoted reasoning-only response to content for OpenClaw")


def _build_outbound_headers(
    inbound: dict[str, str], route: _RouteSpec
) -> dict[str, str]:
    """Return the header dict to send upstream.

    Strategy: take the inbound headers minus our drop list, lower-case
    keys for de-duping, then overlay the injected ones. Lower-case
    matters because httpx (h11) is case-insensitive but Python dicts
    are not, and we don't want both ``authorization`` and
    ``Authorization`` to slip through.

    ``empId`` / ``iai-tag`` are module-global (per-tenant quota
    attribution); only ``Authorization`` Bearer varies per route.
    """
    out: dict[str, str] = {}
    for k, v in inbound.items():
        kl = k.lower()
        if kl in _DROP_INBOUND_HEADERS:
            continue
        out[kl] = v
    out["authorization"] = f"Bearer {route.bearer}"
    out["empid"] = EMP_ID
    out["iai-tag"] = IAI_TAG
    if USE_PHOENIX_GATEWAY:
        out["x-eval-token"] = PHOENIX_EVAL_TOKEN or ""
        out["x-eval-domain-proxy"] = PHOENIX_DOMAIN_PROXY
        out["x-eval-timeout"] = PHOENIX_TIMEOUT
    out["content-type"] = "application/json"
    return out


# -- App ---------------------------------------------------------------------

app = FastAPI(title="iai-openai-passthrough")


@app.get("/v1/health")
@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "host": IAI_HOST,
        "iai_tag": IAI_TAG,
        "phoenix_gateway": USE_PHOENIX_GATEWAY,
        "phoenix_domain_proxy": PHOENIX_DOMAIN_PROXY if USE_PHOENIX_GATEWAY else None,
        "routes": [
            {
                "match": spec.match,
                "route": spec.route,
                "publisher": spec.publisher,
                "token_param": spec.token_param,
                "cache_thought_signatures": spec.cache_thought_signatures,
            }
            for spec in ROUTING_TABLE
        ],
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    """Minimal models stub. The OpenAI SDK does not hit this on chat
    requests but some defensive client paths do (e.g. Aider's preflight
    discovery). We return an opaque ``default`` entry; callers should
    pass model names explicitly via the request body anyway.
    """
    return {
        "object": "list",
        "data": [{"id": "default", "object": "model", "owned_by": "iai-proxy"}],
    }


@app.post("/v1/chat/completions", response_model=None)
@app.post("/chat/completions", response_model=None)
async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
    try:
        body = await request.json()
    except Exception as exc:
        _log(f"bad json body: {exc}", level="error")
        raise HTTPException(status_code=400, detail="invalid json body") from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")

    model = body.get("model")
    route = _resolve_route(model if isinstance(model, str) else None)

    if isinstance(model, str) and model:
        body["model"] = _ensure_publisher_prefix(model, route.publisher)

    _ensure_token_budget(body)
    # Only apply explicitly configured model-specific defaults. General
    # sampling parameters are intentionally left to the upstream provider.
    for key, value in route.request_defaults.items():
        body.setdefault(key, value)
    _maybe_rewrite_token_param(body, route)

    streaming = bool(body.get("stream"))
    headers = _build_outbound_headers(dict(request.headers), route)
    upstream_url = _upstream_url(route)

    # DEBUG: dump inbound message structure (tool_call presence + thought_sig)
    msgs = body.get("messages") or []
    tc_summary = []
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                tc_summary.append(
                    f"msg[{i}].tc[{tc.get('id', '?')[:12]}] has_extra={bool(tc.get('extra_content'))}"
                )
    _log(
        f">>> REQ stream={streaming} model={body.get('model')} "
        f"route={route.route} msgs={len(msgs)} "
        f"max_tokens={body.get('max_tokens', body.get('max_completion_tokens'))} "
        f"temperature={body.get('temperature')} top_p={body.get('top_p')} "
        f"thinking={body.get('thinking')} "
        f"reasoning_effort={body.get('reasoning_effort')} "
        f"cache_size={len(_thought_sig_cache)} "
        f"tcs=[{'; '.join(tc_summary) if tc_summary else 'none'}] "
        f"cache_keys={list(_thought_sig_cache.keys())[:5]}"
    )
    # DEBUG: full tool_call dump for each assistant message
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                _log(f"    REQ tc full: {tc}")

    # Re-inject thought_signatures stripped by the client (Gemini-only)
    if route.cache_thought_signatures:
        _inject_thought_signatures(body)

        # DEBUG: post-inject status
        if tc_summary:
            after = []
            for m in msgs:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        after.append(
                            f"tc[{tc.get('id', '?')[:12]}] has_extra={bool(tc.get('extra_content'))}"
                        )
            _log(f">>> POST-INJECT {'; '.join(after)}")

    if streaming:
        return await _forward_streaming(upstream_url, headers, body, route)
    return await _forward_unary(upstream_url, headers, body, route)


async def _forward_unary(
    url: str, headers: dict[str, str], body: dict[str, Any], route: _RouteSpec
) -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_SEC) as client:
            r = await client.post(url, headers=headers, json=body)
    except httpx.HTTPError as exc:
        _log(f"upstream transport error: {exc}", level="error")
        raise HTTPException(status_code=502, detail=f"upstream error: {exc}") from exc

    # Pass response status verbatim so OpenAI SDK's error mapping behaves
    # the same against the proxy as it would against OpenAI directly.
    try:
        payload = r.json()
    except ValueError:
        # IAI sometimes returns a 200 with a plain-text error body when
        # it intercepts pre-routing (auth, quota); surface it as JSON.
        payload = {"error": {"message": r.text, "type": "iai_passthrough_raw"}}

    # Cache thought_signatures from responses for re-injection on next turn.
    if route.cache_thought_signatures and isinstance(payload, dict):
        _cache_thought_signatures(payload)

    _make_reasoning_response_openclaw_compatible(payload)

    # DEBUG: unary response summary
    _log(
        f"<<< RESP-UNARY status={r.status_code} "
        f"choices={len(payload.get('choices', [])) if isinstance(payload, dict) else '?'} "
        f"cache_size={len(_thought_sig_cache)} "
        f"body_first200={str(payload)[:200]}"
    )

    return JSONResponse(content=payload, status_code=r.status_code)


async def _forward_streaming(
    url: str, headers: dict[str, str], body: dict[str, Any], route: _RouteSpec
) -> StreamingResponse:
    """Forward a streaming SSE response from IAI back to the caller.

    We open the upstream stream inside an async generator and yield the
    raw bytes. ``StreamingResponse`` keeps the generator alive across
    the response lifecycle; httpx's ``aiter_bytes()`` iterator will
    exit cleanly when the upstream terminates the stream.

    While forwarding, we also parse SSE lines to extract
    thought_signatures from streamed tool_call deltas so the cache
    stays populated for multi-turn conversations (Gemini routes only).
    """

    async def _stream():  # pragma: no cover - exercised in integration only
        client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_SEC)
        buf = b""
        first_chunk_logged = False
        total_bytes = 0
        sig_hits = 0
        upstream_status = None
        try:
            async with client.stream(
                "POST", url, headers=headers, json=body
            ) as response:
                upstream_status = response.status_code
                async for chunk in response.aiter_bytes():
                    if chunk:
                        if not first_chunk_logged:
                            _log(
                                f"<<< RESP-STREAM status={upstream_status} "
                                f"first_chunk_first200={chunk[:200]!r}"
                            )
                            first_chunk_logged = True
                        total_bytes += len(chunk)
                        yield chunk
                        # Parse SSE lines for thought_signature caching
                        if route.cache_thought_signatures:
                            buf += chunk
                            while b"\n" in buf:
                                line, buf = buf.split(b"\n", 1)
                                sig_before = len(_thought_sig_cache)
                                _parse_sse_line_for_signatures(line)
                                if len(_thought_sig_cache) > sig_before:
                                    sig_hits += 1
        finally:
            if route.cache_thought_signatures and buf:
                sig_before = len(_thought_sig_cache)
                _parse_sse_line_for_signatures(buf)
                if len(_thought_sig_cache) > sig_before:
                    sig_hits += 1
            await client.aclose()
            _log(
                f"<<< RESP-STREAM-END status={upstream_status} "
                f"bytes={total_bytes} sig_hits_this_call={sig_hits} "
                f"cache_size={len(_thought_sig_cache)}"
            )

    return StreamingResponse(_stream(), media_type="text/event-stream")


def _parse_sse_line_for_signatures(line: bytes) -> None:
    """Extract thought_signatures from a single SSE data line."""
    try:
        text = line.decode("utf-8", errors="ignore").strip()
        if not text.startswith("data: ") or text == "data: [DONE]":
            return
        import json as _json

        payload = _json.loads(text[6:])
        choices = payload.get("choices")
        if not choices:
            return
        for choice in choices:
            delta = choice.get("delta") or {}
            tool_calls = delta.get("tool_calls")
            if not tool_calls:
                continue
            for tc in tool_calls:
                tc_id = tc.get("id")
                tc_idx = tc.get("index")
                extra = tc.get("extra_content")
                if extra:
                    _log(
                        f"    SSE delta tc: id={tc_id!r} index={tc_idx!r} "
                        f"has_extra=True keys_now={list(_thought_sig_cache.keys())[:3]}"
                    )
                if tc_id and extra:
                    _thought_sig_cache[_normalize_tc_id(tc_id)] = extra
    except Exception:
        pass


# -- Entrypoint --------------------------------------------------------------


def main() -> None:
    port_str = _require_env(PORT_ENV)
    try:
        port = int(port_str)
    except ValueError:
        _log(f"{PORT_ENV} must be an integer, got: {port_str!r}", level="error")
        sys.exit(2)

    pid_path = f"/tmp/iai_proxy_{port}.pid"
    try:
        with open(pid_path, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    except OSError as exc:
        _log(f"could not write {pid_path}: {exc}", level="warn")

    route_summary = ", ".join(
        f"{spec.match}->{spec.route}(pub={spec.publisher or '-'},"
        f"tok={spec.token_param},ts={spec.cache_thought_signatures},"
        f"bearer={_redact_bearer(spec.bearer)})"
        for spec in ROUTING_TABLE
    )
    bind_host = os.environ.get("IAI_PROXY_BIND_HOST", "127.0.0.1")
    _log(
        f"starting on {bind_host}:{port} host={IAI_HOST} "
        f"empId={EMP_ID} iai-tag={IAI_TAG} "
        f"phoenix_gateway={USE_PHOENIX_GATEWAY} "
        f"routes=[{route_summary}] pid={os.getpid()}"
    )

    import uvicorn

    uvicorn.run(app, host=bind_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
