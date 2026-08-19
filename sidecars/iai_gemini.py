"""Shared Alibaba IAI Gemini judge client with primary→fallback tenant routing.

The IAI gateway exposes Google's native Gemini API at
``http://iai.alibaba-inc.com/google``. Two tenants are available:

* **Primary** — ``icbu-buyer-agent-algo`` (empId 465640). Personal quota,
  may run dry under heavy load.
* **Fallback** — ``phoenix-agent`` (empId pre). Larger quota.

Strategy:

1. Each request first targets the primary tenant.
2. If the response/exception text matches a quota signature (see
   ``_QUOTA_MARKERS``), the request is retried once on the fallback
   tenant, and a module-level circuit-breaker flag is set so subsequent
   requests skip the primary for ``_PRIMARY_COOLDOWN_SEC`` seconds.
3. After the cooldown the primary is probed again. If it still 429s,
   the cooldown is re-armed.

Used by both the host-side pinchbench verifier
(``accio_bench.verifier.pinchbench_host``) and the in-container
openai→gemini proxy that fronts claw-eval. The in-container proxy
imports a build-time-copied snapshot of this file — keep the public
surface (``GeminiClient``, ``IAI_BASE_URL``) stable, or update the
build script in lockstep.

External ECS hosts that cannot reach internal IAI can set
``PHOENIX_EVAL_TOKEN``. In that mode requests are routed through:

``http://phoenix-gw-eval.alibaba.com/eval/google``

with the Phoenix eval headers described in
``/Users/casowang/Desktop/phoenix_gw_eval_test_report.md``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# --- Hardcoded tenant credentials --------------------------------------------
# These are intra-Alibaba gateway credentials, not external secrets. Same
# pattern as pinchbench's prior baked-in defaults.

DIRECT_IAI_BASE_URL = "http://iai.alibaba-inc.com/google"
DIRECT_IAI_DOMAIN_PROXY = "https://iai.alibaba-inc.com"
PHOENIX_EVAL_BASE_URL = os.environ.get(
    "PHOENIX_EVAL_GEMINI_BASE_URL", "http://phoenix-gw-eval.alibaba.com/eval/google"
).rstrip("/")
PHOENIX_EVAL_TOKEN = os.environ.get("PHOENIX_EVAL_TOKEN") or os.environ.get(
    "X_EVAL_TOKEN"
)
PHOENIX_EVAL_DOMAIN_PROXY = os.environ.get(
    "PHOENIX_EVAL_DOMAIN_PROXY", DIRECT_IAI_DOMAIN_PROXY
)
PHOENIX_EVAL_TIMEOUT = os.environ.get("PHOENIX_EVAL_TIMEOUT", "60")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_configured_base_url = os.environ.get("IAI_GEMINI_BASE_URL") or os.environ.get(
    "IAI_BASE_URL"
)
USE_PHOENIX_GATEWAY = _env_bool(
    "IAI_USE_PHOENIX_GW",
    default=bool(PHOENIX_EVAL_TOKEN)
    or bool(_configured_base_url and "phoenix-gw-eval" in _configured_base_url),
)
IAI_BASE_URL = (
    _configured_base_url
    or (PHOENIX_EVAL_BASE_URL if USE_PHOENIX_GATEWAY else DIRECT_IAI_BASE_URL)
).rstrip("/")

IAI_PRIMARY_API_KEY = "icbu-buyer-agent-algo"
IAI_PRIMARY_EMPID = "465640"

IAI_FALLBACK_API_KEY = "phoenix-agent"
IAI_FALLBACK_EMPID = "pre"

# --- Defaults ----------------------------------------------------------------

DEFAULT_MODEL = "gemini-3-flash-preview"
DEFAULT_THINKING_BUDGET = 0
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_API_VERSION = "v1beta1"

# Seconds the primary tenant stays "exhausted" after a quota hit. The next
# request after this window probes the primary again.
_PRIMARY_COOLDOWN_SEC = 300.0

# Substrings in the exception/response that imply the *tenant* is out of
# quota (vs. a generic transient error). Matching any of these triggers a
# fallback hop and arms the cooldown.
_QUOTA_MARKERS: tuple[str, ...] = (
    "quota",
    "exceeded",
    "resource_exhausted",
    "rate limit",
    "rate-limit",
    "ratelimit",
    "429",
    "limit",
    "budget",
)

# Substrings that mean "transient — retry same tenant".
_TRANSIENT_MARKERS: tuple[str, ...] = (
    "500",
    "502",
    "503",
    "504",
    "server error",
    "unavailable",
    "internal",
    "deadline",
    "timeout",
    "temporar",
)


# --- Module-level circuit breaker --------------------------------------------

_state_lock = threading.Lock()
_primary_exhausted_until: float = 0.0


def _is_quota_error(exc_or_text: BaseException | str) -> bool:
    msg = str(exc_or_text).lower()
    return any(m in msg for m in _QUOTA_MARKERS)


def _is_transient_error(exc_or_text: BaseException | str) -> bool:
    msg = str(exc_or_text).lower()
    return any(m in msg for m in _TRANSIENT_MARKERS)


def _primary_available() -> bool:
    with _state_lock:
        return time.monotonic() >= _primary_exhausted_until


def _mark_primary_exhausted(cooldown_sec: float = _PRIMARY_COOLDOWN_SEC) -> None:
    global _primary_exhausted_until
    with _state_lock:
        _primary_exhausted_until = max(
            _primary_exhausted_until, time.monotonic() + cooldown_sec
        )
        logger.warning(
            "IAI primary tenant marked exhausted for %.0fs; routing to fallback",
            cooldown_sec,
        )


# --- GeminiClient ------------------------------------------------------------


class GeminiClient:
    """Thin wrapper around google-genai targeting the IAI gateway.

    One client instance can serve many calls; the dual-tenant routing
    state lives at module scope so concurrent clients share the same
    circuit-breaker.

    Args:
        model: Gemini model id, e.g. ``gemini-3-flash-preview``.
        iai_tag: Required; goes into the ``iai-tag`` HTTP header. Use a
            per-benchmark slug like ``accio-bench-pinchbench`` so quota
            usage is attributable.
        thinking_budget: Forwarded to Gemini's ``thinking_config``.
            ``0`` disables chain-of-thought tokens (cheapest).
        max_output_tokens: Cap on generated tokens.
        api_version: Gateway path component, default ``v1beta1``.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        iai_tag: str,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        api_version: str = DEFAULT_API_VERSION,
    ) -> None:
        import google.genai as genai
        import google.genai.types as types

        self.model = model
        self.thinking_budget = thinking_budget
        self.max_output_tokens = max_output_tokens
        self._iai_tag = iai_tag
        self._api_version = api_version
        self._genai = genai
        self._types = types

        # Lazily-constructed per-tenant clients (each carries its own
        # default headers, so we build them once and re-use).
        self._primary_client: Any | None = None
        self._fallback_client: Any | None = None

    # -- Tenant client construction ------------------------------------------

    def _make_client(self, *, api_key: str, empid: str) -> Any:
        headers = {"empId": empid, "iai-tag": self._iai_tag}
        if USE_PHOENIX_GATEWAY:
            if not PHOENIX_EVAL_TOKEN:
                raise RuntimeError(
                    "PHOENIX_EVAL_TOKEN is required when IAI_USE_PHOENIX_GW is enabled"
                )
            headers.update(
                {
                    "x-eval-token": PHOENIX_EVAL_TOKEN,
                    "x-eval-domain-proxy": PHOENIX_EVAL_DOMAIN_PROXY,
                    "x-eval-timeout": PHOENIX_EVAL_TIMEOUT,
                }
            )
        http_options = self._types.HttpOptions(
            api_version=self._api_version,
            base_url=IAI_BASE_URL,
            headers=headers,
        )
        return self._genai.Client(api_key=api_key, http_options=http_options)

    def _get_primary(self) -> Any:
        if self._primary_client is None:
            self._primary_client = self._make_client(
                api_key=IAI_PRIMARY_API_KEY, empid=IAI_PRIMARY_EMPID
            )
        return self._primary_client

    def _get_fallback(self) -> Any:
        if self._fallback_client is None:
            self._fallback_client = self._make_client(
                api_key=IAI_FALLBACK_API_KEY, empid=IAI_FALLBACK_EMPID
            )
        return self._fallback_client

    # -- Config helper -------------------------------------------------------

    def _build_config(self, **kwargs: Any) -> Any:
        config_kwargs = dict(kwargs)
        thinking_budget = config_kwargs.pop("thinking_budget", self.thinking_budget)
        max_output_tokens = config_kwargs.pop(
            "max_output_tokens", self.max_output_tokens
        )
        config_kwargs["max_output_tokens"] = max_output_tokens
        if thinking_budget is not None:
            config_kwargs["thinking_config"] = self._types.ThinkingConfig(
                thinking_budget=thinking_budget
            )
        return self._types.GenerateContentConfig(**config_kwargs)

    # -- Public API ----------------------------------------------------------

    def complete(
        self,
        contents: list[Any],
        *,
        max_retries: int = 3,
        **config_kwargs: Any,
    ) -> str:
        """Generate content with dual-tenant fallback.

        Within a single call, behavior is:
          1. If primary is not in cooldown, try primary up to ``max_retries``
             times for transient errors. On a quota error, immediately fail
             over to step (3) and arm the cooldown.
          2. Otherwise, skip directly to step (3).
          3. Try fallback up to ``max_retries`` times for transient errors.
          4. If fallback also raises quota, surface the exception (both
             tenants are out — there's no further escalation).
        """
        config = self._build_config(**config_kwargs)

        if USE_PHOENIX_GATEWAY:
            return self._call(
                self._get_fallback(),
                contents=contents,
                config=config,
                max_retries=max_retries,
                tenant_label="phoenix-gateway",
            )

        if _primary_available():
            try:
                return self._call(
                    self._get_primary(),
                    contents=contents,
                    config=config,
                    max_retries=max_retries,
                    tenant_label="primary",
                )
            except _QuotaError:
                _mark_primary_exhausted()
                # Fall through to fallback tenant.
        else:
            logger.debug("IAI primary still in cooldown; using fallback")

        try:
            return self._call(
                self._get_fallback(),
                contents=contents,
                config=config,
                max_retries=max_retries,
                tenant_label="fallback",
            )
        except _QuotaError as exc:
            # Both tenants exhausted; surface the original gateway exception.
            raise exc.__cause__ or exc

    def _call(
        self,
        client: Any,
        *,
        contents: list[Any],
        config: Any,
        max_retries: int,
        tenant_label: str,
    ) -> str:
        attempts = max(1, max_retries + 1)
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return response.text or ""
            except Exception as exc:
                last_exc = exc
                if _is_quota_error(exc):
                    raise _QuotaError(tenant_label) from exc
                if attempt + 1 < attempts and _is_transient_error(exc):
                    logger.debug(
                        "IAI %s tenant transient error (attempt %d/%d): %s",
                        tenant_label,
                        attempt + 1,
                        attempts,
                        exc,
                    )
                    continue
                break
        if last_exc is not None:
            raise last_exc
        return ""


class _QuotaError(RuntimeError):
    """Internal: signals a tenant-level quota error to the dispatcher."""

    def __init__(self, tenant_label: str) -> None:
        super().__init__(f"IAI {tenant_label} tenant out of quota")
        self.tenant_label = tenant_label

