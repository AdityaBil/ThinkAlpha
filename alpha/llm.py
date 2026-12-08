"""Provider-agnostic LLM + embedding clients.

Every call site depends on these protocols, never on a vendor SDK. That keeps
model swaps to a one-line config change and makes the whole pipeline testable
offline via the Echo/Hashing implementations.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import zlib
from typing import Any, Protocol, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.utils import get_logger, log_event

logger = get_logger("llm")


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


class OpenAILLM:
    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self._s = settings
        timeout = getattr(settings, "llm_timeout_seconds", 60.0)
        self._client = OpenAI(
            api_key=settings.openai_api_key,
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
        import openai

        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        kwargs: dict[str, Any] = {
            "model": self._s.llm_model,
            "messages": messages,
            "max_tokens": max_tokens or self._s.llm_max_tokens,
            "temperature": self._s.llm_temperature,
        }
        if tools:
            formatted_tools = [
                {"type": "function", "function": t} if "function" not in t else t
                for t in tools
            ]
            kwargs["tools"] = formatted_tools

        retries = 0
        backoff = 1.0
        t0 = time.perf_counter()

        while True:
            try:
                resp = self._client.chat.completions.create(**kwargs)
                choice = resp.choices[0].message
                calls = []
                if getattr(choice, "tool_calls", None):
                    for tc in choice.tool_calls:
                        call_args: dict[str, Any] = {}
                        try:
                            call_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                        except Exception:
                            pass
                        calls.append({"name": tc.function.name, "input": call_args, "id": tc.id})
                tokens = resp.usage.total_tokens if resp.usage else 0
                latency_ms = (time.perf_counter() - t0) * 1000
                log_event(
                    logger,
                    logging.INFO,
                    "llm_completion",
                    provider="openai",
                    model=self._s.llm_model,
                    tokens=tokens,
                    latency_ms=round(latency_ms, 1),
                    tool_calls_count=len(calls),
                )
                return LLMResponse(
                    text=choice.content or "",
                    tool_calls=calls,
                    tokens=tokens,
                )
            except (
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.InternalServerError,
                openai.APITimeoutError,
            ) as exc:
                retries += 1
                if retries > self._max_retries:
                    log_event(
                        logger,
                        logging.ERROR,
                        "llm_completion_failed",
                        provider="openai",
                        model=self._s.llm_model,
                        retries=retries - 1,
                        error=str(exc),
                    )
                    raise
                log_event(
                    logger,
                    logging.WARNING,
                    "llm_retry",
                    provider="openai",
                    attempt=retries,
                    max_retries=self._max_retries,
                    backoff_seconds=backoff,
                    error=str(exc),
                )
                time.sleep(backoff)
                backoff *= 2.0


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
    if s.llm_provider == "echo":
        llm_status = "demo"
        llm_available = True
    elif s.llm_provider == "anthropic":
        llm_available = bool(s.anthropic_api_key and s.anthropic_api_key.strip())
        llm_status = "operational" if llm_available else "missing_api_key"
    elif s.llm_provider == "openai":
        llm_available = bool(s.openai_api_key and s.openai_api_key.strip())
        llm_status = "operational" if llm_available else "missing_api_key"
    else:
        llm_available = False
        llm_status = "unknown_provider"

    # Embedding status
    if s.embedding_provider == "hashing":
        emb_status = "demo"
        emb_available = True
    elif s.embedding_provider in ("sentence_transformers", "sentence-transformers"):
        emb_status = "operational"
        emb_available = True
    elif s.embedding_provider == "voyage":
        emb_available = bool(s.voyage_api_key and s.voyage_api_key.strip())
        emb_status = "operational" if emb_available else "missing_api_key"
    elif s.embedding_provider == "openai":
        emb_available = bool(s.openai_api_key and s.openai_api_key.strip())
        emb_status = "operational" if emb_available else "missing_api_key"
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
            "model": s.llm_model,
            "status": llm_status,
            "available": llm_available,
        },
        "embeddings": {
            "provider": s.embedding_provider,
            "model": s.embedding_model,
            "dim": s.embedding_dim,
            "status": emb_status,
            "available": emb_available,
        },
    }


def get_llm(settings: Settings | None = None, fail_fast: bool = True) -> LLM:
    s = settings or get_settings()
    if s.llm_provider == "anthropic":
        if not s.anthropic_api_key or not s.anthropic_api_key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    "LLM provider 'anthropic' is configured, but ALPHA_ANTHROPIC_API_KEY is not set. "
                    "Provide a valid API key or set ALPHA_LLM_PROVIDER='echo' for demo mode."
                )
            return EchoLLM(s)
        return AnthropicLLM(s)
    if s.llm_provider == "openai":
        if not s.openai_api_key or not s.openai_api_key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    "LLM provider 'openai' is configured, but ALPHA_OPENAI_API_KEY is not set. "
                    "Provide a valid API key or set ALPHA_LLM_PROVIDER='echo' for demo mode."
                )
            return EchoLLM(s)
        return OpenAILLM(s)
    if s.llm_provider == "echo":
        return EchoLLM(s)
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
        from openai import OpenAI

        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.embedding_model
        self.dim = settings.embedding_dim

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            res = self._client.embeddings.create(
                input=texts[i : i + 128], model=self._model
            )
            out.extend(d.embedding for d in res.data)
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
    if s.embedding_provider in ("sentence_transformers", "sentence-transformers"):
        from alpha.knowledge.embeddings import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(s)
    if s.embedding_provider == "voyage":
        if not s.voyage_api_key or not s.voyage_api_key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    "Embedding provider 'voyage' is configured, but ALPHA_VOYAGE_API_KEY is not set. "
                    "Provide a valid API key or set ALPHA_EMBEDDING_PROVIDER='hashing' for demo mode."
                )
            return HashingEmbedder(dim=s.embedding_dim)
        return VoyageEmbedder(s)
    if s.embedding_provider == "openai":
        if not s.openai_api_key or not s.openai_api_key.strip():
            if fail_fast:
                raise ProviderUnavailableError(
                    "Embedding provider 'openai' is configured, but ALPHA_OPENAI_API_KEY is not set. "
                    "Provide a valid API key or set ALPHA_EMBEDDING_PROVIDER='hashing' for demo mode."
                )
            return HashingEmbedder(dim=s.embedding_dim)
        return OpenAIEmbedder(s)
    if s.embedding_provider == "hashing":
        return HashingEmbedder(dim=s.embedding_dim)
    raise ValueError(f"Unsupported embedding provider: {s.embedding_provider}")
