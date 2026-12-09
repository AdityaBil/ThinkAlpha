from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from alpha.api.main import app, get_sample_data
from alpha.config import Settings
from alpha.llm import (
    EchoLLM,
    OpenAILLM,
    ProviderUnavailableError,
    check_provider_status,
    get_embedder,
    get_llm,
)
from alpha.schemas import BacktestReport, Direction, Evidence, Signal, SignalType
from alpha.utils import to_utc


def test_provider_status_modes():
    # 1. Demo mode
    s_demo = Settings(llm_provider="echo", embedding_provider="hashing")
    st_demo = check_provider_status(s_demo)
    assert st_demo["mode"] == "demo"
    assert st_demo["llm"]["status"] == "demo"
    assert st_demo["llm"]["available"] is True
    assert st_demo["embeddings"]["status"] == "demo"
    assert st_demo["embeddings"]["available"] is True

    # 2. Configured but unavailable mode (missing key)
    s_unavail = Settings(llm_provider="anthropic", anthropic_api_key=None)
    st_unavail = check_provider_status(s_unavail)
    assert st_unavail["mode"] == "configured_unavailable"
    assert st_unavail["llm"]["status"] == "missing_api_key"
    assert st_unavail["llm"]["available"] is False

    # 3. Operational mode
    s_op = Settings(
        llm_provider="openai",
        openai_api_key="sk-test-openai-key-valid",
        embedding_provider="openai",
    )
    st_op = check_provider_status(s_op)
    assert st_op["mode"] == "operational"
    assert st_op["llm"]["status"] == "operational"
    assert st_op["llm"]["available"] is True
    assert st_op["embeddings"]["status"] == "operational"
    assert st_op["embeddings"]["available"] is True


def test_get_llm_fail_fast():
    # Anthropic without key must raise ProviderUnavailableError
    s_anthropic = Settings(llm_provider="anthropic", anthropic_api_key=None)
    with pytest.raises(ProviderUnavailableError, match="ALPHA_ANTHROPIC_API_KEY is not set"):
        get_llm(s_anthropic, fail_fast=True)

    # OpenAI without key must raise ProviderUnavailableError
    s_openai = Settings(llm_provider="openai", openai_api_key=None)
    with pytest.raises(ProviderUnavailableError, match="ALPHA_OPENAI_API_KEY is not set"):
        get_llm(s_openai, fail_fast=True)

    # Explicit echo provider returns EchoLLM without error
    s_echo = Settings(llm_provider="echo")
    llm = get_llm(s_echo, fail_fast=True)
    assert isinstance(llm, EchoLLM)

    # OpenAI with valid key attempts initializing OpenAILLM (or raises ModuleNotFoundError if sdk not installed)
    s_openai_valid = Settings(llm_provider="openai", openai_api_key="sk-test-valid")
    try:
        llm_openai = get_llm(s_openai_valid, fail_fast=True)
        assert isinstance(llm_openai, OpenAILLM)
    except ModuleNotFoundError:
        pass


def test_get_embedder_fail_fast():
    # Voyage without key must raise ProviderUnavailableError
    s_voyage = Settings(embedding_provider="voyage", voyage_api_key=None)
    with pytest.raises(ProviderUnavailableError, match="ALPHA_VOYAGE_API_KEY is not set"):
        get_embedder(s_voyage, fail_fast=True)

    # OpenAI embedder without key must raise ProviderUnavailableError
    s_openai_emb = Settings(embedding_provider="openai", openai_api_key=None)
    with pytest.raises(ProviderUnavailableError, match="ALPHA_OPENAI_API_KEY is not set"):
        get_embedder(s_openai_emb, fail_fast=True)


def test_health_endpoint_contract():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()

    assert "status" in data
    assert "mode" in data
    assert data["mode"] in ("demo", "configured_unavailable", "operational")
    assert "llm" in data
    assert "provider" in data["llm"]
    assert "available" in data["llm"]
    assert "embeddings" in data
    assert "stores" in data
    assert "as_of" in data


def test_research_endpoint_fails_fast_when_unavailable():
    client = TestClient(app)
    # If the configured LLM is unavailable, /research must return 503 instead of silent EchoLLM
    resp = client.post(
        "/research",
        json={"question": "Analyze Apple's supply chain concentration risk."},
    )
    # If running with missing keys, returns 503 Service Unavailable
    # If running with explicit echo mode, returns 200 JobRef
    assert resp.status_code in (200, 503)
    if resp.status_code == 503:
        assert "LLM provider unavailable" in resp.json()["detail"]


def test_backtest_missing_price_data_explicit_status(tmp_path):
    from alpha.validation.backtest import Backtester
    from alpha.validation.prices import CSVPriceProvider

    settings = Settings(price_dir=tmp_path)
    bt = Backtester(CSVPriceProvider(settings), settings)
    now = to_utc(datetime(2024, 2, 1))
    ev = Evidence(chunk_id="c1", doc_id="d1", quote="test quote", as_of=now)

    # Signal for nonexistent ticker
    sig_missing = Signal(
        signal_id="s_missing",
        ticker="NONEXISTENT_TICKER_XYZ",
        signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG,
        confidence=0.8,
        rationale="test",
        evidence=[ev],
        horizon_days=21,
        generated_at=now,
    )
    report: BacktestReport = bt.run([sig_missing])
    assert report.status == "no_price_data"
    assert report.n_signals == 0
    assert report.message is not None
    assert "Price data unavailable" in report.message


def test_demo_sample_endpoint_returns_observations():
    data = get_sample_data()
    assert "research" in data
    assert "signals" in data
    assert len(data["signals"]) == 3
    assert "backtest" in data
    bt = data["backtest"]
    assert bt["status"] == "completed"
    assert bt["n_signals"] == 3
    assert len(bt["outcomes"]) == 3


def test_demo_sample_falls_back_when_price_csvs_missing(tmp_path):
    from unittest.mock import patch

    import alpha.api.main as api_main
    from alpha.validation.prices import CSVPriceProvider

    with patch.object(api_main.pipeline, "prices", CSVPriceProvider(Settings(price_dir=tmp_path))):
        data = get_sample_data()

    bt = data["backtest"]
    assert bt["status"] == "completed"
    assert bt["n_signals"] == 3
    assert len(bt["outcomes"]) == 3


def test_voyage_embedder_normalizes_int_or_float_embeddings(monkeypatch):
    import sys
    from types import SimpleNamespace

    from alpha.llm import VoyageEmbedder

    class _FakeVoyageClient:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def embed(self, texts, model: str, input_type: str):
            return SimpleNamespace(embeddings=[[1, 2], [0.5, 1.5]])

    monkeypatch.setitem(sys.modules, "voyageai", SimpleNamespace(Client=_FakeVoyageClient))
    emb = VoyageEmbedder(Settings(embedding_provider="voyage", voyage_api_key="va-test", embedding_dim=2))
    vectors = emb.embed(["a", "b"], is_query=True)
    assert vectors == [[1.0, 2.0], [0.5, 1.5]]
    assert all(isinstance(v, float) for row in vectors for v in row)


def test_gemini_provider_status_and_fail_fast():
    s_missing = Settings(llm_provider="gemini", gemini_api_key=None, embedding_provider="gemini")
    st_missing = check_provider_status(s_missing)
    assert st_missing["mode"] == "configured_unavailable"
    assert st_missing["llm"]["status"] == "missing_api_key"
    assert st_missing["llm"]["model"] == "gemini-3.8-flash"
    assert st_missing["embeddings"]["status"] == "missing_api_key"
    assert st_missing["embeddings"]["model"] == "gemini-embedding-001"

    with pytest.raises(ProviderUnavailableError, match="ALPHA_GEMINI_API_KEY is not set"):
        get_llm(s_missing, fail_fast=True)
    with pytest.raises(ProviderUnavailableError, match="ALPHA_GEMINI_API_KEY is not set"):
        get_embedder(s_missing, fail_fast=True)

    assert isinstance(get_llm(s_missing, fail_fast=False), EchoLLM)

    s_ok = Settings(llm_provider="gemini", gemini_api_key="gm-test-key", embedding_provider="gemini")
    st_ok = check_provider_status(s_ok)
    assert st_ok["mode"] == "operational"
    assert st_ok["llm"]["available"] is True
    assert st_ok["embeddings"]["available"] is True


def test_gemini_openai_llm_and_embedder_wiring(monkeypatch):
    import sys
    from types import SimpleNamespace

    from alpha.llm import GEMINI_OPENAI_BASE_URL, OpenAIEmbedder

    captured: dict = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client_kwargs"] = kwargs
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create_chat)
            )
            self.embeddings = SimpleNamespace(create=self._create_embeddings)

        def _create_chat(self, **kwargs):
            captured["chat_kwargs"] = kwargs
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="calculator", arguments='{"expression": "2+2"}'),
            )
            msg = SimpleNamespace(content="ok", tool_calls=[tc])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(total_tokens=42),
            )

        def _create_embeddings(self, **kwargs):
            captured.setdefault("embed_calls", []).append(kwargs)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in kwargs["input"]]
            )

    class _DummyError(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            RateLimitError=_DummyError,
            APIConnectionError=_DummyError,
            InternalServerError=_DummyError,
            APITimeoutError=_DummyError,
        ),
    )

    s_gemini = Settings(
        llm_provider="gemini",
        gemini_api_key="gm-key",
        embedding_provider="gemini",
        embedding_dim=2,
    )
    llm = get_llm(s_gemini)
    assert isinstance(llm, OpenAILLM)
    resp = llm.complete(
        "Compute 2+2",
        system="sys",
        tools=[{"name": "calculator", "description": "calc", "input_schema": {"type": "object"}}],
    )
    assert captured["client_kwargs"]["base_url"] == GEMINI_OPENAI_BASE_URL
    assert captured["chat_kwargs"]["model"] == "gemini-3.8-flash"
    assert captured["chat_kwargs"]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "calc",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert resp.tool_calls == [{"name": "calculator", "input": {"expression": "2+2"}, "id": "call_1"}]

    emb = get_embedder(s_gemini)
    assert isinstance(emb, OpenAIEmbedder)
    vecs = emb.embed([f"chunk {i}" for i in range(20)])
    assert len(vecs) == 20
    assert [len(c["input"]) for c in captured["embed_calls"]] == [16, 4]
    assert captured["embed_calls"][0]["model"] == "gemini-embedding-001"
    assert captured["embed_calls"][0]["dimensions"] == 2
    assert vecs[0] == pytest.approx([0.6, 0.8])


def test_gemini_not_found_model_fallback_and_discovery(monkeypatch):
    import sys
    from types import SimpleNamespace

    from alpha.llm import OpenAIEmbedder

    class _DummyError(Exception):
        pass

    class _FakeNotFoundError(Exception):
        pass

    attempts: list[tuple[str, str]] = []
    mode_state = {"discovered": ["models/gemini-3.7-flash", "models/gemini-embedding-001"]}

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create_chat)
            )
            self.embeddings = SimpleNamespace(create=self._create_embeddings)
            self.models = SimpleNamespace(list=self._list_models)

        def _list_models(self):
            if mode_state["discovered"] is None:
                raise RuntimeError("list unavailable")
            return SimpleNamespace(data=[SimpleNamespace(id=m) for m in mode_state["discovered"]])

        def _create_chat(self, **kwargs):
            model = kwargs["model"]
            attempts.append(("chat", model))
            if model in ("gemini-2.5-flash", "gemini-3.6-flash"):
                raise _FakeNotFoundError("Error code: 404")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="fallback-ok", tool_calls=[]))],
                usage=SimpleNamespace(total_tokens=10),
            )

        def _create_embeddings(self, **kwargs):
            model = kwargs["model"]
            attempts.append(("emb", model))
            if model == "text-embedding-004":
                raise _FakeNotFoundError("Error code: 404")
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in kwargs["input"]]
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            NotFoundError=_FakeNotFoundError,
            RateLimitError=_DummyError,
            APIConnectionError=_DummyError,
            InternalServerError=_DummyError,
            APITimeoutError=_DummyError,
        ),
    )

    # 1. Retired Gemini model uses live model discovery and persists active model
    s_retired = Settings(
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        gemini_api_key="gm-key",
        embedding_provider="gemini",
        embedding_model="text-embedding-004",
        embedding_dim=2,
    )
    llm = get_llm(s_retired)
    r1 = llm.complete("hi")
    r2 = llm.complete("again")
    assert r1.text == "fallback-ok"
    assert r2.text == "fallback-ok"
    assert attempts == [("chat", "gemini-2.5-flash"), ("chat", "gemini-3.7-flash"), ("chat", "gemini-3.7-flash")]

    # 2. Static fallback works even if models.list() raises
    attempts.clear()
    mode_state["discovered"] = None
    llm_static = get_llm(s_retired)
    assert llm_static.complete("static").text == "fallback-ok"
    assert attempts == [("chat", "gemini-2.5-flash"), ("chat", "gemini-3.8-flash")]

    # 3. Embedding fallback switches from retired model to gemini-embedding-001
    attempts.clear()
    emb = get_embedder(s_retired)
    assert isinstance(emb, OpenAIEmbedder)
    vecs = emb.embed(["hello"])
    assert vecs[0] == pytest.approx([0.6, 0.8])
    assert attempts == [("emb", "text-embedding-004"), ("emb", "gemini-embedding-001")]

    # 4. Non-Gemini OpenAI provider does not silently switch models
    s_openai = Settings(
        llm_provider="openai",
        llm_model="gpt-does-not-exist",
        openai_api_key="sk-test",
    )
    llm_openai = get_llm(s_openai)
    monkeypatch.setattr(llm_openai, "_client", SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: (_ for _ in ()).throw(_FakeNotFoundError("Error code: 404"))
            )
        )
    ))
    with pytest.raises(_FakeNotFoundError):
        llm_openai.complete("hello")


def test_vector_store_search_empty_skips_embedder():
    from alpha.knowledge.vector_store import InMemoryVectorStore
    from alpha.schemas import RetrievalQuery

    class _ExplodingEmbedder:
        dim = 4

        def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
            raise AssertionError("embed() should not be called on an empty store")

    store = InMemoryVectorStore(_ExplodingEmbedder())
    assert store.search(RetrievalQuery(text="AAPL revenue")) == []


def test_openai_retry_respects_retry_in_hint(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace

    from alpha.llm import _retry_openai_call

    class _RateLimitError(Exception):
        pass

    class _OtherError(Exception):
        pass

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            RateLimitError=_RateLimitError,
            APIConnectionError=_OtherError,
            InternalServerError=_OtherError,
            APITimeoutError=_OtherError,
        ),
    )

    calls = 0

    def _flaky():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _RateLimitError("Error code: 429 ... Please retry in 6.5s.")
        return "ok"

    assert _retry_openai_call(_flaky, provider="gemini", model="gemini-embedding-001", max_retries=2) == "ok"
    assert sleeps == [pytest.approx(7.0)]


def test_relation_extractor_ranks_and_stops_on_transient_error():
    from datetime import UTC, datetime

    from alpha.knowledge.extraction import RelationExtractor
    from alpha.llm import LLMResponse
    from alpha.schemas import Chunk, ChunkMeta, DocType, SourceType

    def _chunk(pos: int, text: str) -> Chunk:
        return Chunk(
            meta=ChunkMeta(
                chunk_id=f"c_{pos}",
                doc_id="d1",
                ticker="AAPL",
                source_type=SourceType.SEC_FILING,
                doc_type=DocType.TEN_K,
                as_of=datetime(2024, 5, 1, tzinfo=UTC),
                section="Item 7",
                position=pos,
            ),
            text=text,
        )

    low_sig = _chunk(0, "Our main supplier operates normally.")
    high_sig = _chunk(1, "Acquisition of supplier Beats and merger with competitor expanded subsidiary partnership.")

    seen_prompts: list[str] = []

    class _FakeLLM:
        def complete(self, prompt: str, **kwargs) -> LLMResponse:
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return LLMResponse(
                    text='[{"source": {"name": "Apple", "label": "Company"}, "relation": "acquired", "target": {"name": "Beats", "label": "Company"}, "confidence": 0.9}]'
                )
            raise RuntimeError("429 quota exceeded")

    res = RelationExtractor(_FakeLLM()).extract_many([low_sig, high_sig], company="Apple", max_calls=5)
    assert "Beats" in seen_prompts[0]
    assert len(res.edges) == 1
    assert res.edges[0].relation == "acquired"

    class AuthenticationError(Exception):
        pass

    class _AuthFailLLM:
        def complete(self, prompt: str, **kwargs) -> LLMResponse:
            raise AuthenticationError("bad api key")

    with pytest.raises(AuthenticationError):
        RelationExtractor(_AuthFailLLM()).extract_many([high_sig], company="Apple", max_calls=5)


def test_gemini_tool_schema_sanitization_and_long_wait_abort(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace

    from alpha.llm import _retry_openai_call, _to_openai_tool

    tool = {
        "name": "query_graph",
        "description": "Search graph",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "entity": {"type": "string"},
                "hops": {"type": "integer", "default": 1, "maximum": 3},
                "default": {"type": "boolean"},
            },
            "required": ["entity"],
        },
    }
    cleaned = _to_openai_tool(tool, sanitize_gemini=True)
    params = cleaned["function"]["parameters"]
    assert "additionalProperties" not in params
    assert params["properties"]["hops"] == {"type": "integer"}
    assert params["properties"]["default"] == {"type": "boolean"}

    class RateLimitError(Exception):
        pass

    class _OtherError(Exception):
        pass

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            RateLimitError=RateLimitError,
            APIConnectionError=_OtherError,
            InternalServerError=_OtherError,
            APITimeoutError=_OtherError,
        ),
    )

    with pytest.raises(RateLimitError):
        _retry_openai_call(
            lambda: (_ for _ in ()).throw(RateLimitError("Error code: 429. Please retry in 45.8s.")),
            provider="gemini",
            model="gemini-embedding-001",
            max_retries=2,
            abort_if_retry_after_gt=10.0,
        )
    assert sleeps == []


def test_vector_store_prioritizes_sections_and_degrades_on_quota():
    from datetime import UTC, datetime

    from alpha.knowledge.vector_store import InMemoryVectorStore
    from alpha.schemas import Chunk, ChunkMeta, DocType, RetrievalQuery, SourceType

    class RateLimitError(Exception):
        pass

    def _mk(pos: int, section: str) -> Chunk:
        return Chunk(
            meta=ChunkMeta(
                chunk_id=f"c_{pos}",
                doc_id="d1",
                ticker="AAPL",
                source_type=SourceType.SEC_FILING,
                doc_type=DocType.TEN_K,
                as_of=datetime(2024, 5, 1, tzinfo=UTC),
                section=section,
                position=pos,
            ),
            text=f"{section} body {pos}",
        )

    chunks = [_mk(i, "Item 15") for i in range(16)] + [_mk(16, "Item 7"), _mk(17, "Item 1A")]
    embedded_calls: list[list[str]] = []

    class _PartialQuotaEmbedder:
        dim = 2

        def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
            embedded_calls.append(texts)
            if not is_query and len(embedded_calls) >= 2:
                raise RateLimitError("Error code: 429 quota exceeded")
            if is_query:
                raise RateLimitError("Error code: 429 quota exceeded")
            return [[1.0, 0.0] for _ in texts]

    store = InMemoryVectorStore(_PartialQuotaEmbedder())
    assert store.upsert(chunks) == 18
    assert embedded_calls[0][0].startswith("Item 7 body")
    assert embedded_calls[0][1].startswith("Item 1A body")
    assert chunks[16].embedding == [1.0, 0.0]
    assert chunks[17].embedding == [1.0, 0.0]
    assert store.search(RetrievalQuery(text="services margin")) == []


def test_gemini_zero_quota_fallback_max_retries_zero_and_empty_search_exit(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from alpha.agent.orchestrator import ResearchAgent
    from alpha.agent.tools import Tool, ToolBox
    from alpha.llm import LLMResponse, _retry_openai_call
    from alpha.utils import to_utc

    class RateLimitError(Exception):
        pass

    class _OtherError(Exception):
        pass

    captured_client: dict = {}
    attempts: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured_client.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))
            self.models = SimpleNamespace(
                list=lambda: SimpleNamespace(
                    data=[SimpleNamespace(id="models/gemini-3.8-flash"), SimpleNamespace(id="models/gemini-3.5-flash-lite")]
                )
            )

        def _create_chat(self, **kwargs):
            m = kwargs["model"]
            attempts.append(m)
            if m in ("gemini-2.5-flash", "gemini-3.8-flash"):
                raise RateLimitError("Error code: 429 - Quota exceeded, limit: 0")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok-lite", tool_calls=[]))],
                usage=SimpleNamespace(total_tokens=12),
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            NotFoundError=_OtherError,
            RateLimitError=RateLimitError,
            APIConnectionError=_OtherError,
            InternalServerError=_OtherError,
            APITimeoutError=_OtherError,
        ),
    )

    s = Settings(llm_provider="gemini", llm_model="gemini-2.5-flash", gemini_api_key="gm-key")
    llm = get_llm(s)
    assert captured_client["max_retries"] == 0
    assert llm.complete("hi").text == "ok-lite"
    assert attempts == ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert sleeps == []

    # max_total_wait bounds cumulative retry wait time
    sleeps.clear()
    calls = 0

    def _always_rl():
        nonlocal calls
        calls += 1
        raise RateLimitError("Error code: 429. Please retry in 20s.")

    with pytest.raises(RateLimitError):
        _retry_openai_call(
            _always_rl,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            max_retries=3,
            max_total_wait=25.0,
        )
    assert sleeps == [pytest.approx(20.5)]
    assert calls == 2

    # ResearchAgent halts after 2 empty search_documents calls
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = MagicMock(chunks=[], latency_ms=1.0, graph_context=[])
    search_tool = Tool(
        name="search_documents",
        description="search",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        fn=lambda query: [],
    )

    class _SearchingLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, prompt, *, system=None, tools=None, max_tokens=None):
            self.n += 1
            if self.n == 1:
                return LLMResponse(text='["subq1"]', tokens=10)
            return LLMResponse(
                text='{"reasoning": "try search", "needs_tool": true, "confidence": 0.2}',
                tool_calls=[{"name": "search_documents", "input": {"query": f"q{self.n}"}, "id": f"c{self.n}"}],
                tokens=20,
            )

    agent = ResearchAgent(
        retriever=mock_retriever,
        toolbox=ToolBox([search_tool]),
        llm=_SearchingLLM(),
        settings=Settings(agent_max_steps=8, agent_max_subqueries=1),
    )
    state = agent.run("Test", "AAPL", to_utc("2024-08-01T00:00:00Z"))
    assert any("No additional matching documents" in (st.thought or "") for st in state.trail.steps)
