"""Provider-agnostic LLM + embedding clients.

Every call site depends on these protocols, never on a vendor SDK. That keeps
model swaps to a one-line config change and makes the whole pipeline testable
offline via the Echo/Hashing implementations.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import threading
import time
import zlib
from collections.abc import Callable
from typing import Any, Protocol, TypeVar, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.utils import get_logger, log_event

logger = get_logger("llm")

_T = TypeVar("_T")

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_LLM_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_LLM_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash",
    "gemini-2.5-flash-lite",
)
GEMINI_EMBEDDING_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-embedding-001",
    "gemini-embedding-2",
)


@runtime_checkable
class LLM(Protocol):
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class LLMResponse:
    def __init__(
        self,
        text: str = "",
        tool_calls: list[dict] | None = None,
        tokens: int = 0,
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls or []
        self.tokens = tokens

    def json(self, default: Any = None) -> Any:
        """Parse the response as JSON, tolerating fenced blocks and preamble."""
        raw = self.text.strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"[\[{].*[\]}]", raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return default


class AnthropicLLM:
    def __init__(self, settings: Settings) -> None:
        import anthropic  # imported lazily so offline tests don't need it

        self._s = settings
        timeout = getattr(settings, "llm_timeout_seconds", 60.0)
        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=timeout,
        )
        self._max_retries = getattr(settings, "llm_max_retries", 3)

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self._s.llm_model,
            "max_tokens": max_tokens or self._s.llm_max_tokens,
            "temperature": self._s.llm_temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        retries = 0
        backoff = 1.0
        t0 = time.perf_counter()

        while True:
            try:
                msg = self._client.messages.create(**kwargs)
                text = "".join(b.text for b in msg.content if b.type == "text")
                calls = [
                    {"name": b.name, "input": b.input, "id": b.id}
                    for b in msg.content
                    if b.type == "tool_use"
                ]
                tokens = msg.usage.input_tokens + msg.usage.output_tokens
                latency_ms = (time.perf_counter() - t0) * 1000
                log_event(
                    logger,
                    logging.INFO,
                    "llm_completion",
                    provider="anthropic",
                    model=self._s.llm_model,
                    tokens=tokens,
                    latency_ms=round(latency_ms, 1),
                    tool_calls_count=len(calls),
                )
                return LLMResponse(text=text, tool_calls=calls, tokens=tokens)
            except (
                anthropic.RateLimitError,
                anthropic.APIConnectionError,
                anthropic.InternalServerError,
                anthropic.APITimeoutError,
            ) as exc:
                retries += 1
                if retries > self._max_retries:
                    log_event(
                        logger,
                        logging.ERROR,
                        "llm_completion_failed",
                        provider="anthropic",
                        model=self._s.llm_model,
                        retries=retries - 1,
                        error=str(exc),
                    )
                    raise
                log_event(
                    logger,
                    logging.WARNING,
                    "llm_retry",
                    provider="anthropic",
                    attempt=retries,
                    max_retries=self._max_retries,
                    backoff_seconds=backoff,
                    error=str(exc),
                )
                time.sleep(backoff)
                backoff *= 2.0


def _build_openai_client(
    api_key: str | None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> Any:
    from openai import OpenAI

    # Retries are handled explicitly in `_retry_openai_call` so we do not stack
    # OpenAI SDK's built-in retries on top of our own RateLimit/Timeout loops.
    client_kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
    if base_url and base_url.strip():
        client_kwargs["base_url"] = base_url.strip()
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    return OpenAI(**client_kwargs)


def _resolve_openai_llm_params(settings: Settings) -> tuple[str, str | None, str | None, str]:
    if settings.llm_provider == "gemini":
        model = (
            DEFAULT_GEMINI_LLM_MODEL
            if not settings.llm_model or settings.llm_model == "claude-sonnet-4-5"
            else settings.llm_model
        )
        base_url = getattr(settings, "llm_base_url", None) or GEMINI_OPENAI_BASE_URL
        return "gemini", getattr(settings, "gemini_api_key", None), base_url, model
    return "openai", settings.openai_api_key, getattr(settings, "llm_base_url", None), settings.llm_model


def _resolve_openai_embedding_params(
    settings: Settings,
) -> tuple[str, str | None, str | None, str, int]:
    if settings.embedding_provider == "gemini":
        model = (
            DEFAULT_GEMINI_EMBEDDING_MODEL
            if not settings.embedding_model or settings.embedding_model == "voyage-finance-2"
            else settings.embedding_model
        )
        base_url = (
            getattr(settings, "embedding_base_url", None)
            or getattr(settings, "llm_base_url", None)
            or GEMINI_OPENAI_BASE_URL
        )
        return "gemini", getattr(settings, "gemini_api_key", None), base_url, model, 16
    base_url = getattr(settings, "embedding_base_url", None) or getattr(
        settings, "llm_base_url", None
    )
    return "openai", settings.openai_api_key, base_url, settings.embedding_model, 128


_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "default",
        "$schema",
        "$id",
        "patternProperties",
        "minimum",
        "maximum",
    }
)


def _clean_gemini_schema(node: Any) -> Any:
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {
                    prop_name: _clean_gemini_schema(prop_schema)
                    for prop_name, prop_schema in v.items()
                }
            else:
                cleaned[k] = _clean_gemini_schema(v)
        return cleaned
    if isinstance(node, list):
        return [_clean_gemini_schema(item) for item in node]
    return node


def _to_openai_tool(tool: dict[str, Any], *, sanitize_gemini: bool = False) -> dict[str, Any]:
    if "function" in tool:
        out = dict(tool)
        if sanitize_gemini and isinstance(out.get("function"), dict):
            fn_copy = dict(out["function"])
            if "parameters" in fn_copy:
                fn_copy["parameters"] = _clean_gemini_schema(fn_copy["parameters"])
            out["function"] = fn_copy
        return out
    fn: dict[str, Any] = {
        "name": tool["name"],
        "description": tool.get("description", ""),
    }
    raw_params = tool.get("parameters")
    if raw_params is None:
        raw_params = tool.get("input_schema")
    if raw_params is not None:
        fn["parameters"] = _clean_gemini_schema(raw_params) if sanitize_gemini else raw_params
    return {"type": "function", "function": fn}


_RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    match = _RETRY_IN_RE.search(str(exc))
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            pass
    return None


def _is_zero_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "limit: 0" in msg and ("quota" in msg or "429" in msg or type(exc).__name__ == "RateLimitError")


def _retry_openai_call(
    fn: Callable[[], _T],
    *,
    provider: str,
    model: str,
    max_retries: int,
    abort_if_retry_after_gt: float | None = None,
    max_total_wait: float | None = None,
) -> _T:
    import openai

    retries = 0
    backoff = 1.0
    slept = 0.0
    while True:
        try:
            return fn()
        except (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.InternalServerError,
            openai.APITimeoutError,
        ) as exc:
            if _is_zero_quota_error(exc):
                log_event(
                    logger,
                    logging.WARNING,
                    "llm_retry_skipped_zero_quota",
                    provider=provider,
                    model=model,
                    error=str(exc),
                )
                raise
            hinted_wait = _extract_retry_after_seconds(exc)
            if (
                abort_if_retry_after_gt is not None
                and hinted_wait is not None
                and hinted_wait > abort_if_retry_after_gt
            ):
                log_event(
                    logger,
                    logging.WARNING,
                    "llm_retry_skipped_long_wait",
                    provider=provider,
                    model=model,
                    retry_after_seconds=round(hinted_wait, 2),
                    error=str(exc),
                )
                raise
            retries += 1
            if retries > max_retries:
                log_event(
                    logger,
                    logging.ERROR,
                    "llm_completion_failed",
                    provider=provider,
                    model=model,
                    retries=retries - 1,
                    error=str(exc),
                )
                raise
            wait_seconds = min(
                max(backoff, (hinted_wait + 0.5) if hinted_wait is not None else 0.0),
                65.0,
            )
            if max_total_wait is not None and slept + wait_seconds > max_total_wait:
                log_event(
                    logger,
                    logging.WARNING,
                    "llm_retry_budget_exceeded",
                    provider=provider,
                    model=model,
                    slept_seconds=round(slept, 2),
                    next_wait_seconds=round(wait_seconds, 2),
                    error=str(exc),
                )
                raise
            log_event(
                logger,
                logging.WARNING,
                "llm_retry",
                provider=provider,
                attempt=retries,
                max_retries=max_retries,
                backoff_seconds=round(wait_seconds, 2),
                error=str(exc),
            )
            time.sleep(wait_seconds)
            slept += wait_seconds
            backoff *= 2.0


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


_GEMINI_MODEL_COOLDOWNS_DEFAULT = {
    "not_found": 3600.0,
    "zero_quota": 1800.0,
    "rate_limit": 45.0,
    "server_error": 90.0,
    "timeout": 60.0,
}


def _is_not_found_error(exc: Exception, openai_mod: Any) -> bool:
    not_found_cls = getattr(openai_mod, "NotFoundError", None)
    if isinstance(not_found_cls, type) and isinstance(exc, not_found_cls):
        return True
    msg = str(exc).lower()
    return "error code: 404" in msg or "not found" in msg and "model" in msg


def _is_server_or_timeout_error(exc: Exception, openai_mod: Any) -> bool:
    for cls_name in ("InternalServerError", "APITimeoutError", "APIConnectionError"):
        cls = getattr(openai_mod, cls_name, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "error code: 503",
            "error code: 500",
            "error code: 502",
            "error code: 504",
            "unavailable",
            "overloaded",
            "high demand",
            "timed out",
        )
    )


def _is_rate_limit_error(exc: Exception, openai_mod: Any) -> bool:
    rl_cls = getattr(openai_mod, "RateLimitError", None)
    if isinstance(rl_cls, type) and isinstance(exc, rl_cls):
        return True
    msg = str(exc).lower()
    return "error code: 429" in msg or "rate limit" in msg or "quota exceeded" in msg


def _cooldown_reason_and_seconds(exc: Exception, openai_mod: Any) -> tuple[str, float] | None:
    if _is_not_found_error(exc, openai_mod):
        return "not_found", _GEMINI_MODEL_COOLDOWNS_DEFAULT["not_found"]
    if _is_zero_quota_error(exc):
        return "zero_quota", _GEMINI_MODEL_COOLDOWNS_DEFAULT["zero_quota"]
    if _is_rate_limit_error(exc, openai_mod):
        hinted = _extract_retry_after_seconds(exc) or _GEMINI_MODEL_COOLDOWNS_DEFAULT["rate_limit"]
        return "rate_limit", min(max(hinted, 30.0), 300.0)
    if _is_server_or_timeout_error(exc, openai_mod):
        name = type(exc).__name__.lower()
        if "timeout" in name or "timed out" in str(exc).lower():
            return "timeout", _GEMINI_MODEL_COOLDOWNS_DEFAULT["timeout"]
        return "server_error", _GEMINI_MODEL_COOLDOWNS_DEFAULT["server_error"]
    return None


def _short_error_tag(exc: Exception, openai_mod: Any) -> str:
    if _is_not_found_error(exc, openai_mod):
        return "404"
    if _is_zero_quota_error(exc):
        return "limit:0"
    if _is_rate_limit_error(exc, openai_mod):
        return "429"
    msg = str(exc).lower()
    if "timed out" in msg or "timeout" in type(exc).__name__.lower():
        return "timeout"
    if "error code: 503" in msg or "overloaded" in msg or "high demand" in msg:
        return "503"
    if _is_server_or_timeout_error(exc, openai_mod):
        return "5xx"
    return type(exc).__name__


def _format_fallback_summary(failures: list[tuple[str, str, Exception]], *, max_items: int = 6) -> str:
    # Keep the latest outcome per model while preserving first-seen order.
    by_model: dict[str, str] = {}
    for model_name, tag, _ in failures:
        by_model[model_name] = tag
    items = [f"{m}: {tag}" for m, tag in list(by_model.items())[:max_items]]
    extra = len(by_model) - len(items)
    if extra > 0:
        items.append(f"+{extra} more")
    return ", ".join(items)


def _pick_primary_error(failures: list[tuple[str, str, Exception]]) -> Exception:
    # Prefer transient capacity errors over trailing 404/zero-quota probes,
    # unless every model failed with 404/zero-quota (keep the initial model's error).
    capacity_tags = ("503", "5xx", "timeout", "429")
    for tag in capacity_tags:
        for _, err_tag, exc in failures:
            if err_tag == tag:
                return exc
    return failures[0][2]


def format_provider_error(exc: Exception) -> str:
    """Turn raw SDK exceptions into clear, actionable user-facing messages."""
    name = type(exc).__name__
    msg = str(exc)
    low = msg.lower()
    summary = getattr(exc, "_alpha_fallback_summary", None)
    count = int(getattr(exc, "_alpha_fallback_count", 0) or 0)
    if name in ("AuthenticationError", "PermissionDeniedError") or "api key not valid" in low or "error code: 401" in low or "error code: 403" in low:
        return "LLM API authentication failed. Verify ALPHA_GEMINI_API_KEY (or your configured provider key) on the server."
    if "error code: 503" in low or "overloaded" in low or "high demand" in low or name == "InternalServerError":
        if summary:
            return (
                f"Upstream AI model is temporarily overloaded (HTTP 503). "
                f"Tried {count} model(s) ({summary})—please retry in a few seconds."
            )
        return "Upstream AI model is temporarily overloaded (HTTP 503)—please retry in a few seconds."
    suffix = f" [Tried {count} model(s): {summary}]" if summary else ""
    if "limit: 0" in low:
        return (
            "Configured AI model has zero quota on this API key (HTTP 429 limit: 0). "
            f"Switch ALPHA_LLM_MODEL to an active model or check billing/quota.{suffix}"
        )
    if "error code: 429" in low or "quota" in low or "rate limit" in low or name == "RateLimitError":
        return f"Upstream AI rate limit reached (HTTP 429). Please wait a short moment and retry.{suffix}"
    if name == "APITimeoutError" or "timed out" in low:
        return f"Upstream AI request timed out. Please retry or narrow the question.{suffix}"
    if name == "NotFoundError" or "error code: 404" in low:
        return f"Configured AI model was not found (HTTP 404): {msg[:240]}{suffix}"
    return f"{name}: {msg[:300]}{suffix}"


def _gemini_model_tier(model_id: str, *, kind: str) -> int:
    ml = model_id.lower()
    if kind == "embedding":
        return 0 if "gemini-embedding" in ml else 1
    if "flash" in ml and "lite" not in ml and "preview" not in ml and "exp" not in ml:
        return 0
    if "flash-lite" in ml and "preview" not in ml and "exp" not in ml:
        return 1
    if "flash" in ml:
        return 2
    return 3


def _interleave_by_tier(models: list[str], *, kind: str) -> list[str]:
    buckets: dict[int, list[str]] = {}
    for mid in models:
        buckets.setdefault(_gemini_model_tier(mid, kind=kind), []).append(mid)
    tiers = sorted(buckets)
    out: list[str] = []
    idx = 0
    while True:
        added = False
        for tier in tiers:
            bucket = buckets[tier]
            if idx < len(bucket):
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _order_gemini_candidates(
    *,
    fallback_models: tuple[str, ...],
    discovered: list[str],
    exclude: set[str],
    kind: str,
    cooldowns: dict[str, float] | None,
    now: float,
) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set(exclude)

    def _add(mid: str) -> None:
        if mid not in seen:
            seen.add(mid)
            candidates.append(mid)

    if discovered:
        discovered_set = set(discovered)
        for m in fallback_models:
            if m in discovered_set:
                _add(m)
        extra_discovered = [m for m in discovered if m not in seen]
        for m in _interleave_by_tier(extra_discovered, kind=kind):
            _add(m)
    for m in fallback_models:
        _add(m)

    if not cooldowns:
        return candidates
    active = [m for m in candidates if cooldowns.get(m, 0.0) <= now]
    cooled = sorted(
        (m for m in candidates if cooldowns.get(m, 0.0) > now),
        key=lambda m: cooldowns[m],
    )
    return active + cooled


def _discover_gemini_models(client: Any, *, kind: str) -> list[str]:
    """List and rank active Gemini chat or embedding models via OpenAI-compat endpoint."""
    try:
        resp = client.models.list()
    except Exception:
        return []
    items = getattr(resp, "data", resp)
    if items is None:
        return []

    excluded_tokens = (
        "embedding",
        "imagen",
        "veo",
        "tts",
        "audio",
        "robotics",
        "computer-use",
        "lyria",
        "aqa",
        "bison",
        "gecko",
        "live",
        "deep-research",
        "gemma",
        "learnlm",
        "nano",
        "thinking",
    )
    ranked: list[tuple[int, str]] = []
    seen: set[str] = set()
    for item in items:
        raw_id = getattr(item, "id", None)
        if raw_id is None and isinstance(item, dict):
            raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            continue
        mid = raw_id.strip().removeprefix("models/")
        ml = mid.lower()
        if mid in seen:
            continue
        seen.add(mid)
        if kind == "embedding":
            if "embedding" not in ml:
                continue
            tier = _gemini_model_tier(mid, kind=kind)
            ranked.append((tier, mid))
        else:
            if "gemini" not in ml or any(tok in ml for tok in excluded_tokens):
                continue
            if "image" in ml:
                continue
            tier = _gemini_model_tier(mid, kind=kind)
            ranked.append((tier, mid))

    ranked.sort(key=lambda pair: pair[1], reverse=True)
    ranked.sort(key=lambda pair: pair[0])
    return [mid for _, mid in ranked]


def _call_openai_with_gemini_fallback(
    call_for_model: Callable[[str], _T],
    *,
    provider: str,
    initial_model: str,
    fallback_models: tuple[str, ...],
    client: Any,
    kind: str,
    max_retries: int,
    abort_if_retry_after_gt: float | None = None,
    max_total_wait: float | None = None,
    max_fallback_attempts: int = 6,
    max_total_seconds: float | None = None,
    cooldowns: dict[str, float] | None = None,
    discover_fn: Callable[[], list[str]] | None = None,
) -> tuple[_T, str]:
    """Invoke OpenAI-compatible call, falling back across active Gemini models on 404/429/5xx/timeout."""
    import openai

    t_start = time.monotonic()
    deadline = (t_start + max_total_seconds) if max_total_seconds is not None else None
    now = t_start

    def _invoke(model_name: str, *, retries_override: int | None = None, wait_override: float | None = None) -> _T:
        return _retry_openai_call(
            lambda: call_for_model(model_name),
            provider=provider,
            model=model_name,
            max_retries=max_retries if retries_override is None else retries_override,
            abort_if_retry_after_gt=abort_if_retry_after_gt,
            max_total_wait=wait_override if wait_override is not None else max_total_wait,
        )

    def _should_fallback(exc: Exception) -> bool:
        if provider != "gemini":
            return False
        if _is_not_found_error(exc, openai) or _is_zero_quota_error(exc):
            return True
        if kind == "llm" and (_is_server_or_timeout_error(exc, openai) or _is_rate_limit_error(exc, openai)):
            return True
        return False

    def _record_cooldown(model_name: str, exc: Exception) -> None:
        if cooldowns is None or provider != "gemini":
            return
        info = _cooldown_reason_and_seconds(exc, openai)
        if info is not None:
            reason, secs = info
            cooldowns[model_name] = time.monotonic() + secs
            log_event(
                logger,
                logging.INFO,
                "gemini_model_cooldown",
                kind=kind,
                model=model_name,
                reason=reason,
                cooldown_seconds=round(secs, 1),
            )

    def _discover_once() -> list[str]:
        return discover_fn() if discover_fn is not None else _discover_gemini_models(client, kind=kind)

    # For Gemini LLM calls, fail over immediately to healthy alternatives instead of
    # stalling ~35-100s retrying an overloaded/retired model.
    fast_retries = 0 if (provider == "gemini" and kind == "llm") else None
    fast_wait = 0.0 if (provider == "gemini" and kind == "llm") else None

    failures: list[tuple[str, str, Exception]] = []
    discovered_cache: list[str] | None = None
    first_model = initial_model
    skipped_cooled_initial = False

    # Avoid hammering a model already known to be failing/timing out when a healthy sibling exists.
    if provider == "gemini" and cooldowns and cooldowns.get(initial_model, 0.0) > now:
        discovered_cache = _discover_once()
        warm_candidates = _order_gemini_candidates(
            fallback_models=fallback_models,
            discovered=discovered_cache,
            exclude={initial_model},
            kind=kind,
            cooldowns=cooldowns,
            now=now,
        )
        if warm_candidates and (
            cooldowns.get(warm_candidates[0], 0.0) <= now
            or cooldowns.get(warm_candidates[0], 0.0) < cooldowns.get(initial_model, 0.0)
        ):
            first_model = warm_candidates[0]
            skipped_cooled_initial = True
            log_event(
                logger,
                logging.INFO,
                "gemini_skip_cooled_model",
                kind=kind,
                skipped_model=initial_model,
                selected_model=first_model,
            )

    try:
        result = _invoke(first_model, retries_override=fast_retries, wait_override=fast_wait)
        if skipped_cooled_initial:
            log_event(
                logger,
                logging.WARNING,
                "gemini_model_fallback",
                kind=kind,
                previous_model=initial_model,
                fallback_model=first_model,
            )
        return result, first_model
    except Exception as exc:
        if not _should_fallback(exc):
            raise
        _record_cooldown(first_model, exc)
        failures.append((first_model, _short_error_tag(exc, openai), exc))

    tried: set[str] = {first_model}
    if discovered_cache is None:
        discovered_cache = _discover_once()
    candidates = _order_gemini_candidates(
        fallback_models=fallback_models,
        discovered=discovered_cache,
        exclude=tried,
        kind=kind,
        cooldowns=cooldowns,
        now=time.monotonic(),
    )

    # Instant 404/limit:0 misses should not consume the capacity-fallback budget.
    max_total_fallbacks = max(max_fallback_attempts + 4, max_fallback_attempts)
    capacity_failures = 0
    total_fallbacks = 0
    for candidate in candidates:
        if capacity_failures >= max_fallback_attempts or total_fallbacks >= max_total_fallbacks:
            break
        if deadline is not None and time.monotonic() >= deadline:
            log_event(
                logger,
                logging.WARNING,
                "gemini_fallback_deadline_reached",
                kind=kind,
                previous_model=initial_model,
                tried=len(tried),
            )
            break
        tried.add(candidate)
        total_fallbacks += 1
        try:
            result = _invoke(candidate, retries_override=fast_retries, wait_override=fast_wait)
        except Exception as fallback_exc:
            if not _should_fallback(fallback_exc):
                raise
            _record_cooldown(candidate, fallback_exc)
            tag = _short_error_tag(fallback_exc, openai)
            failures.append((candidate, tag, fallback_exc))
            if tag not in ("404", "limit:0"):
                capacity_failures += 1
            continue
        log_event(
            logger,
            logging.WARNING,
            "gemini_model_fallback",
            kind=kind,
            previous_model=initial_model,
            fallback_model=candidate,
        )
        return result, candidate

    # One brief jittered retry wave for transient 503/timeout/429 spikes when budget allows.
    if provider == "gemini" and kind == "llm":
        transient_order = {"503": 0, "5xx": 1, "timeout": 2, "429": 3}
        transient_candidates: list[str] = []
        for rank_tag in sorted(transient_order, key=transient_order.__getitem__):
            for model_name, tag, _ in failures:
                if tag == rank_tag and model_name not in transient_candidates:
                    transient_candidates.append(model_name)
        if transient_candidates:
            remaining = (deadline - time.monotonic()) if deadline is not None else float("inf")
            if remaining >= 8.0:
                delay = 0.8 + random.uniform(0.0, 0.5)
                if deadline is not None:
                    delay = min(delay, max(0.0, remaining - 5.0))
                if delay > 0.0:
                    time.sleep(delay)
                for candidate in transient_candidates[:2]:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    try:
                        result = _invoke(candidate, retries_override=0, wait_override=0.0)
                    except Exception as retry_exc:
                        if not _should_fallback(retry_exc):
                            raise
                        _record_cooldown(candidate, retry_exc)
                        failures.append((candidate, _short_error_tag(retry_exc, openai), retry_exc))
                        continue
                    log_event(
                        logger,
                        logging.WARNING,
                        "gemini_model_fallback_recovered_on_retry",
                        kind=kind,
                        previous_model=initial_model,
                        fallback_model=candidate,
                        delay_seconds=round(delay, 2),
                    )
                    return result, candidate

    primary_exc = _pick_primary_error(failures)
    summary = _format_fallback_summary(failures)
    unique_count = len({m for m, _, _ in failures})
    if provider == "gemini":
        try:
            setattr(primary_exc, "_alpha_fallback_summary", summary)
            setattr(primary_exc, "_alpha_fallback_count", unique_count)
        except Exception:
            pass
        log_event(
            logger,
            logging.ERROR,
            "gemini_fallback_exhausted",
            kind=kind,
            initial_model=initial_model,
            attempts=len(failures),
            unique_models=unique_count,
            summary=summary,
            elapsed_seconds=round(time.monotonic() - t_start, 2),
        )
    raise primary_exc


class OpenAILLM:
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        timeout = getattr(settings, "llm_timeout_seconds", 30.0)
        provider, api_key, base_url, model = _resolve_openai_llm_params(settings)
        self._provider = provider
        self._configured_model = model
        self._model = model
        self._client = _build_openai_client(api_key, base_url=base_url, timeout=timeout)
        self._max_retries = getattr(settings, "llm_max_retries", 3)
        self._cooldowns: dict[str, float] = {}
        self._no_reasoning_effort: set[str] = set()
        self._discovered_models: list[str] | None = None
        self._discovered_at: float = 0.0
        self._state_lock = threading.Lock()

    @property
    def active_model(self) -> str:
        return self._model

    @property
    def configured_model(self) -> str:
        return self._configured_model

    def _get_discovered_models(self) -> list[str]:
        with self._state_lock:
            now = time.monotonic()
            if self._discovered_models is None or (now - self._discovered_at) > 600.0:
                self._discovered_models = _discover_gemini_models(self._client, kind="llm")
                self._discovered_at = now
            return list(self._discovered_models)

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens or self._s.llm_max_tokens,
            "temperature": self._s.llm_temperature,
        }
        if tools:
            sanitize = self._provider == "gemini"
            kwargs["tools"] = [_to_openai_tool(t, sanitize_gemini=sanitize) for t in tools]

        def _is_reasoning_param_error(exc: Exception) -> bool:
            msg = str(exc).lower()
            return (
                ("400" in msg or type(exc).__name__ == "BadRequestError")
                and ("reasoning_effort" in msg or "thinking" in msg or "unsupported" in msg)
            )

        def _call_chat(model_name: str) -> Any:
            req_kwargs = dict(kwargs)
            req_kwargs["model"] = model_name
            if self._provider == "gemini" and model_name not in self._no_reasoning_effort:
                req_kwargs["reasoning_effort"] = "low"
            try:
                return self._client.chat.completions.create(**req_kwargs)
            except Exception as exc:
                if "reasoning_effort" in req_kwargs and _is_reasoning_param_error(exc):
                    self._no_reasoning_effort.add(model_name)
                    req_kwargs.pop("reasoning_effort", None)
                    return self._client.chat.completions.create(**req_kwargs)
                raise

        t0 = time.perf_counter()
        resp, active_model = _call_openai_with_gemini_fallback(
            _call_chat,
            provider=self._provider,
            initial_model=self._model,
            fallback_models=GEMINI_LLM_FALLBACK_MODELS,
            client=self._client,
            kind="llm",
            max_retries=self._max_retries,
            max_total_wait=35.0 if self._provider == "gemini" else None,
            max_total_seconds=90.0 if self._provider == "gemini" else None,
            cooldowns=self._cooldowns if self._provider == "gemini" else None,
            discover_fn=self._get_discovered_models if self._provider == "gemini" else None,
        )
        self._model = active_model
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise RuntimeError(f"LLM ({self._provider}/{self._model}) returned empty choices")
        choice = choices[0].message
        calls = []
        if getattr(choice, "tool_calls", None):
            for tc in choice.tool_calls:
                fn = getattr(tc, "function", None)
                if fn is None:
                    continue
                call_args: dict[str, Any] = {}
                try:
                    call_args = json.loads(fn.arguments) if fn.arguments else {}
                except Exception:
                    pass
                calls.append({"name": fn.name, "input": call_args, "id": tc.id})
        tokens = resp.usage.total_tokens if resp.usage else 0
        latency_ms = (time.perf_counter() - t0) * 1000
        log_event(
            logger,
            logging.INFO,
            "llm_completion",
            provider=self._provider,
            model=self._model,
            tokens=tokens,
            latency_ms=round(latency_ms, 1),
            tool_calls_count=len(calls),
        )
        return LLMResponse(
            text=choice.content or "",
            tool_calls=calls,
            tokens=tokens,
        )


class EchoLLM:
    """Deterministic stub so the pipeline and tests run with no API key.

    Returns empty JSON structures, which every caller must already handle
    (an LLM will occasionally return garbage in production too).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.calls: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(prompt)
        tokens = len(prompt) // 4
        log_event(logger, logging.DEBUG, "echo_llm_complete", tokens=tokens)
        if "JSON array" in prompt or "json array" in prompt:
            return LLMResponse(text="[]", tokens=tokens)
        return LLMResponse(text="{}", tokens=tokens)


class ProviderUnavailableError(RuntimeError):
    """Raised when an LLM or embedding provider is requested but required credentials are missing."""
    pass


def check_provider_status(settings: Settings | None = None) -> dict[str, Any]:
    """Inspect and report the operational status of LLM and embedding providers."""
    s = settings or get_settings()

    # LLM status
    llm_model = s.llm_model
    if s.llm_provider == "echo":
        llm_status = "demo"
        llm_available = True
    elif s.llm_provider in ("anthropic", "openai", "gemini"):
        key_map = {
            "anthropic": s.anthropic_api_key,
            "openai": s.openai_api_key,
            "gemini": getattr(s, "gemini_api_key", None),
        }
        key = key_map[s.llm_provider]
        llm_available = bool(key and key.strip())
        llm_status = "operational" if llm_available else "missing_api_key"
        if s.llm_provider == "gemini":
            _, _, _, llm_model = _resolve_openai_llm_params(s)
    else:
        llm_available = False
        llm_status = "unknown_provider"

    # Embedding status
    emb_model = s.embedding_model
    if s.embedding_provider == "hashing":
        emb_status = "demo"
        emb_available = True
    elif s.embedding_provider == "fastembed":
        emb_status = "operational"
        emb_available = True
        emb_model = getattr(s, "fastembed_model", None) or "BAAI/bge-small-en-v1.5"
    elif s.embedding_provider in ("sentence_transformers", "sentence-transformers"):
        emb_status = "operational"
        emb_available = True
        emb_model = getattr(s, "sentence_transformer_model", None) or "all-MiniLM-L6-v2"
    elif s.embedding_provider in ("voyage", "openai", "gemini"):
        emb_key_map = {
            "voyage": s.voyage_api_key,
            "openai": s.openai_api_key,
            "gemini": getattr(s, "gemini_api_key", None),
        }
        emb_key = emb_key_map[s.embedding_provider]
        emb_available = bool(emb_key and emb_key.strip())
        emb_status = "operational" if emb_available else "missing_api_key"
        if s.embedding_provider == "gemini":
            _, _, _, emb_model, _ = _resolve_openai_embedding_params(s)
    else:
        emb_available = False
        emb_status = "unknown_provider"

    if not llm_available or not emb_available:
        mode = "configured_unavailable"
    elif llm_status == "demo" and emb_status == "demo":
        mode = "demo"
    else:
        mode = "operational"

    return {
        "mode": mode,
        "llm": {
            "provider": s.llm_provider,
            "model": llm_model,
            "status": llm_status,
            "available": llm_available,
        },
        "embeddings": {
            "provider": s.embedding_provider,
            "model": emb_model,
            "dim": s.embedding_dim,
            "status": emb_status,
            "available": emb_available,
        },
    }


def get_llm(settings: Settings | None = None, fail_fast: bool = True) -> LLM:
    s = settings or get_settings()
    if s.llm_provider == "echo":
        return EchoLLM(s)
    if s.llm_provider in ("anthropic", "openai", "gemini"):
        key_env_map: dict[str, tuple[str | None, str, Callable[[Settings], LLM]]] = {
            "anthropic": (s.anthropic_api_key, "ALPHA_ANTHROPIC_API_KEY", AnthropicLLM),
            "openai": (s.openai_api_key, "ALPHA_OPENAI_API_KEY", OpenAILLM),
            "gemini": (getattr(s, "gemini_api_key", None), "ALPHA_GEMINI_API_KEY", OpenAILLM),
        }
        key, env_name, cls = key_env_map[s.llm_provider]
        if not key or not key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    f"LLM provider '{s.llm_provider}' is configured, but {env_name} is not set. "
                    "Provide a valid API key or set ALPHA_LLM_PROVIDER='echo' for demo mode."
                )
            return EchoLLM(s)
        return cls(s)
    raise ValueError(f"Unsupported LLM provider: {s.llm_provider}")


# --------------------------------------------------------------------------
# embeddings
# --------------------------------------------------------------------------

@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]: ...


class VoyageEmbedder:
    def __init__(self, settings: Settings) -> None:
        import voyageai

        self._client = voyageai.Client(api_key=settings.voyage_api_key)
        self._model = settings.embedding_model
        self.dim = settings.embedding_dim

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):  # provider batch cap
            batch = texts[i : i + 128]
            res = self._client.embed(
                batch, model=self._model, input_type="query" if is_query else "document"
            )
            # voyageai types res.embeddings as list[list[float]] | list[list[int]]
            out.extend([float(v) for v in vec] for vec in res.embeddings)
        return out


class OpenAIEmbedder:
    def __init__(self, settings: Settings) -> None:
        provider, api_key, base_url, model, batch_size = _resolve_openai_embedding_params(settings)
        timeout = getattr(settings, "llm_timeout_seconds", 30.0)
        self._provider = provider
        self._configured_model = model
        self._client = _build_openai_client(api_key, base_url=base_url, timeout=timeout)
        self._model = model
        self._batch_size = batch_size
        self._max_retries = getattr(settings, "llm_max_retries", 3)
        self._cooldowns: dict[str, float] = {}
        self.dim = settings.embedding_dim

    @property
    def active_model(self) -> str:
        return self._model

    def _embed_batch(self, batch: list[str], *, model: str | None = None) -> Any:
        target_model = model or self._model
        if self._provider == "gemini":
            return self._client.embeddings.create(
                input=batch, model=target_model, dimensions=self.dim
            )
        return self._client.embeddings.create(input=batch, model=target_model)

    def _embed_batch_with_fallback(self, batch: list[str], *, is_query: bool = False) -> Any:
        bulk_gemini = self._provider == "gemini" and not is_query
        res, active_model = _call_openai_with_gemini_fallback(
            lambda model_name: self._embed_batch(batch, model=model_name),
            provider=self._provider,
            initial_model=self._model,
            fallback_models=GEMINI_EMBEDDING_FALLBACK_MODELS,
            client=self._client,
            kind="embedding",
            max_retries=1 if bulk_gemini else self._max_retries,
            abort_if_retry_after_gt=8.0 if bulk_gemini else None,
            max_total_wait=12.0 if bulk_gemini else None,
            max_total_seconds=25.0 if bulk_gemini else 35.0 if self._provider == "gemini" else None,
            cooldowns=self._cooldowns if self._provider == "gemini" else None,
        )
        self._model = active_model
        return res

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            res = self._embed_batch_with_fallback(batch, is_query=is_query)
            for d in res.data:
                vec = [float(v) for v in d.embedding]
                out.append(_l2_normalize(vec) if self._provider == "gemini" else vec)
        return out


class HashingEmbedder:
    """Offline fallback: hashed bag-of-words projected to `dim`, L2 normalised.

    Not semantic. It exists so the retrieval and fusion code paths are
    exercisable without network access or spend. Swap it out before you draw
    any conclusion from retrieval quality.
    """

    _TOKEN = re.compile(r"[a-z0-9']+")

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = self._TOKEN.findall(text.lower())
            for tok in tokens:
                idx = zlib.crc32(tok.encode("utf-8")) % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def get_embedder(settings: Settings | None = None, fail_fast: bool = True) -> Embedder:
    s = settings or get_settings()
    if s.embedding_provider == "fastembed":
        from alpha.knowledge.embeddings import FastEmbedEmbedder
        return FastEmbedEmbedder(s)
    if s.embedding_provider in ("sentence_transformers", "sentence-transformers"):
        from alpha.knowledge.embeddings import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(s)
    if s.embedding_provider in ("voyage", "openai", "gemini"):
        emb_key_map: dict[str, tuple[str | None, str, Callable[[Settings], Embedder]]] = {
            "voyage": (s.voyage_api_key, "ALPHA_VOYAGE_API_KEY", VoyageEmbedder),
            "openai": (s.openai_api_key, "ALPHA_OPENAI_API_KEY", OpenAIEmbedder),
            "gemini": (getattr(s, "gemini_api_key", None), "ALPHA_GEMINI_API_KEY", OpenAIEmbedder),
        }
        key, env_name, cls = emb_key_map[s.embedding_provider]
        if not key or not key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    f"Embedding provider '{s.embedding_provider}' is configured, but {env_name} is not set. "
                    "Provide a valid API key or set ALPHA_EMBEDDING_PROVIDER='hashing' for demo mode."
                )
            return HashingEmbedder(dim=s.embedding_dim)
        return cls(s)
    if s.embedding_provider == "hashing":
        return HashingEmbedder(dim=s.embedding_dim)
    raise ValueError(f"Unsupported embedding provider: {s.embedding_provider}")
