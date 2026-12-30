"""Tests for Gemini 503 failover, embedder timeout, XBRL stripping, SQLite corpus persistence,
async ingestion jobs, /corpus, and research corpus/cutoff fast-fail."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import alpha.api.main as api_main
from alpha.agent.orchestrator import ResearchAgent
from alpha.agent.tools import Tool, ToolBox
from alpha.config import Settings
from alpha.ingestion.sec import SECFilingParser
from alpha.knowledge.builder import IndexStats
from alpha.knowledge.graph import NetworkXGraph
from alpha.knowledge.vector_store import InMemoryVectorStore
from alpha.llm import (
    HashingEmbedder,
    LLMResponse,
    OpenAIEmbedder,
    format_provider_error,
    get_llm,
)
from alpha.pipeline import AlphaPipeline
from alpha.schemas import (
    Chunk,
    ChunkMeta,
    DocType,
    GraphEdge,
    GraphNode,
    NodeLabel,
    RetrievalQuery,
    SourceType,
)
from alpha.storage.corpus_store import LocalCorpusStore
from alpha.utils import to_utc


def test_gemini_503_immediate_failover_and_cooldown(monkeypatch):
    class _RateLimitError(Exception):
        pass

    class _InternalServerError(Exception):
        pass

    class _NotFoundError(Exception):
        pass

    class _TimeoutError(Exception):
        pass

    attempts: list[str] = []
    client_timeouts: list[float | None] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            client_timeouts.append(kwargs.get("timeout"))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))
            self.embeddings = SimpleNamespace(create=self._create_emb)
            self.models = SimpleNamespace(
                list=lambda: SimpleNamespace(
                    data=[
                        SimpleNamespace(id="models/gemini-3.8-flash"),
                        SimpleNamespace(id="models/gemini-3.5-flash-lite"),
                    ]
                )
            )

        def _create_chat(self, **kwargs):
            m = kwargs["model"]
            attempts.append(m)
            if m == "gemini-2.5-flash":
                raise _InternalServerError("Error code: 503 - model is overloaded")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="healthy", tool_calls=[]))],
                usage=SimpleNamespace(total_tokens=9),
            )

        def _create_emb(self, **kwargs):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in kwargs["input"]]
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            NotFoundError=_NotFoundError,
            RateLimitError=_RateLimitError,
            APIConnectionError=_TimeoutError,
            InternalServerError=_InternalServerError,
            APITimeoutError=_TimeoutError,
        ),
    )

    s = Settings(
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        gemini_api_key="gm-key",
        llm_timeout_seconds=18.0,
        embedding_provider="gemini",
        embedding_dim=2,
    )
    llm = get_llm(s)
    r1 = llm.complete("hi")
    r2 = llm.complete("again")
    assert r1.text == "healthy"
    assert r2.text == "healthy"
    assert attempts == ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.8-flash"]
    assert llm.active_model == "gemini-3.8-flash"  # type: ignore[attr-defined]
    assert client_timeouts[0] == 18.0

    # OpenAIEmbedder also enforces configured timeout instead of OpenAI SDK's 600s default
    OpenAIEmbedder(s)
    assert client_timeouts[1] == 18.0

    # Human-readable error messages
    assert "overloaded" in format_provider_error(_InternalServerError("Error code: 503")).lower()
    assert "rate limit" in format_provider_error(_RateLimitError("Error code: 429")).lower()


def test_vector_store_search_degrades_on_503():
    class InternalServerError(Exception):
        pass

    class _FlakyEmbedder:
        dim = 2

        def embed(self, texts: list[str], *, is_query: bool = False):
            if is_query:
                raise InternalServerError("Error code: 503 overloaded")
            return [[1.0, 0.0] for _ in texts]

    store = InMemoryVectorStore(_FlakyEmbedder())
    chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="c1",
            doc_id="d1",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_Q,
            as_of=datetime(2026, 8, 1, tzinfo=UTC),
        ),
        text="Services margin expanded.",
    )
    store.upsert([chunk])
    assert store.search(RetrievalQuery(text="services margin", tickers=["AAPL"])) == []


def test_sec_parser_strips_inline_xbrl_hidden_blocks():
    html = """
    <html><body>
      <ix:header><ix:hidden>us-gaap:NoiseTag 999999999</ix:hidden></ix:header>
      <div style="display:none">hidden boilerplate</div>
      <noscript>enable javascript</noscript>
      <svg><text>chart noise</text></svg>
      <p>Item 7. Management Discussion and Analysis</p>
      <table><tr><td>Services revenue</td><td>$25.0 billion</td></tr></table>
    </body></html>
    """
    doc = SECFilingParser().parse(
        html,
        form="10-Q",
        cik="320193",
        ticker="AAPL",
        filing_date="2026-08-01",
        url="https://sec.gov/example.htm",
    )
    assert "us-gaap:NoiseTag" not in doc.text
    assert "hidden boilerplate" not in doc.text
    assert "enable javascript" not in doc.text
    assert "chart noise" not in doc.text
    assert "Services revenue" in doc.text
    assert "$25.0 billion" in doc.text


def test_local_corpus_store_round_trip_and_hydration(tmp_path):
    db_path = tmp_path / "alpha.db"
    corpus = LocalCorpusStore(db_path)

    as_of = datetime(2026, 5, 1, 16, 30, tzinfo=UTC)
    chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="chk_persist_1",
            doc_id="doc_persist_1",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_Q,
            as_of=as_of,
            section="Item 7",
            accession="0000320193-26-000001",
        ),
        text="Services margin rose to 74.2%.",
        embedding=[0.25, 0.75],
    )
    node_a = GraphNode(node_id="n_aapl", label=NodeLabel.COMPANY, name="Apple Inc.")
    node_b = GraphNode(node_id="n_fox", label=NodeLabel.COMPANY, name="Foxconn")
    edge = GraphEdge(
        source_id="n_fox",
        target_id="n_aapl",
        relation="supplier_to",
        as_of=as_of,
        doc_id="doc_persist_1",
        confidence=0.9,
        props={"chunk_id": "chk_persist_1"},
    )

    assert corpus.save_chunks([chunk]) == 1
    assert corpus.save_graph([node_a, node_b], [edge]) == (2, 1)

    settings = Settings(llm_provider="echo", embedding_provider="hashing", data_dir=tmp_path)
    p = AlphaPipeline.build(settings)
    p.corpus_store = LocalCorpusStore(db_path)
    n_chunks, n_nodes, n_edges = p.hydrate_local_corpus()
    assert (n_chunks, n_nodes, n_edges) == (1, 2, 1)
    assert "chk_persist_1" in p.retriever.bm25._docs
    loaded_chunk = p.vector_store.get(["chk_persist_1"])[0]
    assert loaded_chunk.embedding == [0.25, 0.75]
    assert p.vector_store.indexed_accessions("AAPL") == {"0000320193-26-000001"}  # type: ignore[attr-defined]
    assert isinstance(p.graph, NetworkXGraph)
    assert p.graph.stats() == {"nodes": 2, "edges": 1}


def test_async_ingest_job_corpus_and_research_fast_fail(monkeypatch):
    client = TestClient(api_main.app)

    # Mock pipeline.ingest_sec to report live stages cleanly
    def _fake_ingest_sec(**kwargs):
        cb = kwargs.get("progress_cb")
        if cb:
            cb(stage="downloading", current=1, total=2, message="Downloading 10-Q (1/2)…")
            cb(stage="embedding", current=16, total=32, message="Generating embeddings (16/32)…")
        return IndexStats(
            chunks_indexed=32,
            embedded_chunks=32,
            nodes=4,
            edges=5,
            warnings=["Graph extraction paused after 4/8 sections (time budget reached)."],
            earliest_as_of="2026-05-01T16:30:00+00:00",
            latest_as_of="2026-08-01T16:30:00+00:00",
        )

    monkeypatch.setattr(api_main.pipeline, "ingest_sec", _fake_ingest_sec)
    resp = client.post(
        "/ingest/sec/jobs",
        json={"cik": "0000320193", "ticker": "AAPL", "limit": 2, "build_graph": False},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    poll = client.get(f"/ingest/jobs/{job_id}")
    assert poll.status_code == 200
    body = poll.json()
    assert body["status"] == "done"
    assert body["progress"] == 100
    assert body["result"]["chunks_indexed"] == 32
    assert body["result"]["graph_edges"] == 5
    assert body["warnings"]

    # /corpus and /health respond with structured corpus summary
    corpus_resp = client.get("/corpus")
    assert corpus_resp.status_code == 200
    assert "tickers" in corpus_resp.json()
    assert "graph_nodes" in corpus_resp.json()

    health = client.get("/health").json()
    assert "corpus" in health

    # Research fast-fails cleanly (HTTP 200 with status="error") when ticker has no indexed filings
    r_missing = client.post(
        "/research",
        json={"question": "What are the key risks?", "ticker": "NOFILING"},
    )
    assert r_missing.status_code == 200
    poll_missing = client.get(f"/research/{r_missing.json()['job_id']}")
    assert poll_missing.status_code == 200
    assert poll_missing.json()["status"] == "error"
    assert "NOFILING" in poll_missing.json()["error"]

    # Research fast-fails cleanly on point-in-time cutoff mismatch
    isolated_store = InMemoryVectorStore(HashingEmbedder(dim=16))
    future_chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="chk_cutoff_1",
            doc_id="doc_cutoff_1",
            ticker="CUTOFF",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_Q,
            as_of=datetime(2026, 8, 1, 16, 30, tzinfo=UTC),
        ),
        text="Future filing text.",
    )
    isolated_store.upsert([future_chunk])
    monkeypatch.setitem(api_main.pipeline.retriever.bm25._docs, "chk_cutoff_1", future_chunk)
    r_cutoff = client.post(
        "/research",
        json={
            "question": "Check older date mismatch",
            "ticker": "CUTOFF",
            "as_of": "2024-08-01T16:45:00Z",
        },
    )
    assert r_cutoff.status_code == 200
    poll_cutoff = client.get(f"/research/{r_cutoff.json()['job_id']}")
    assert poll_cutoff.status_code == 200
    assert poll_cutoff.json()["status"] == "error"
    assert "2026-08-01" in poll_cutoff.json()["error"]


def test_agent_reason_populates_thought_for_tool_call_without_text():
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = MagicMock(chunks=[], latency_ms=1.0, graph_context=[])
    toolbox = ToolBox(
        [
            Tool(
                name="calc",
                description="calc",
                parameters={"type": "object", "properties": {"x": {"type": "number"}}},
                fn=lambda x: {"ok": x},
            )
        ]
    )

    class _ToolOnlyOnceLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt, *, system=None, tools=None, max_tokens=None):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(text='["subq"]', tokens=5)
            if self.calls == 2:
                return LLMResponse(
                    text="",
                    tool_calls=[{"name": "calc", "input": {"x": 2}, "id": "t1"}],
                    tokens=10,
                )
            return LLMResponse(text='{"reasoning": "done", "needs_tool": false, "confidence": 0.5}', tokens=10)

    agent = ResearchAgent(
        retriever=mock_retriever,
        toolbox=toolbox,
        llm=_ToolOnlyOnceLLM(),
        settings=Settings(agent_max_steps=3, agent_max_subqueries=1),
    )
    state = agent.run("Test", "AAPL", to_utc("2026-08-01T00:00:00Z"))
    reason_steps = [s for s in state.trail.steps if s.kind == "reason"]
    assert reason_steps[0].thought and "calc" in reason_steps[0].thought


@pytest.mark.parametrize("bad_msg", ["", "   "])
def test_ingest_request_rejects_empty_ticker_and_cik(bad_msg):
    from pydantic import ValidationError

    from alpha.api.main import IngestSECRequest

    with pytest.raises(ValidationError):
        IngestSECRequest(cik=bad_msg, ticker=bad_msg)


def test_gemini_low_reasoning_effort_and_bad_request_strip(monkeypatch):
    class _BadRequestError(Exception):
        pass

    class _DummyError(Exception):
        pass

    seen_calls: list[dict] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

        def _create_chat(self, **kwargs):
            seen_calls.append(dict(kwargs))
            if kwargs["model"] == "gemini-legacy" and "reasoning_effort" in kwargs:
                raise _BadRequestError("Error code: 400 - reasoning_effort is unsupported")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="fast-ok", tool_calls=[]))],
                usage=SimpleNamespace(total_tokens=7),
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            BadRequestError=_BadRequestError,
            NotFoundError=_DummyError,
            RateLimitError=_DummyError,
            APIConnectionError=_DummyError,
            InternalServerError=_DummyError,
            APITimeoutError=_DummyError,
        ),
    )

    s_modern = Settings(llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="gm-key")
    llm_modern = get_llm(s_modern)
    assert llm_modern.complete("hi").text == "fast-ok"
    assert seen_calls[0]["reasoning_effort"] == "low"

    seen_calls.clear()
    s_legacy = Settings(llm_provider="gemini", llm_model="gemini-legacy", gemini_api_key="gm-key")
    llm_legacy = get_llm(s_legacy)
    assert llm_legacy.complete("first").text == "fast-ok"
    assert llm_legacy.complete("second").text == "fast-ok"
    assert "reasoning_effort" in seen_calls[0]
    assert "reasoning_effort" not in seen_calls[1]
    assert "reasoning_effort" not in seen_calls[2]


def test_decompose_and_report_writer_transient_fallbacks():
    from alpha.agent.orchestrator import AgentState
    from alpha.analysis.report import ReportWriter
    from alpha.schemas import Evidence, FinancialAnalysis, Finding, ReasoningTrail

    class _TimeoutLLM:
        def complete(self, prompt, *, system=None, tools=None, max_tokens=None):
            raise TimeoutError("timed out")

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = MagicMock(chunks=[], latency_ms=1.0, graph_context=[])
    agent = ResearchAgent(
        retriever=mock_retriever,
        toolbox=ToolBox([]),
        llm=_TimeoutLLM(),
        settings=Settings(agent_max_steps=1, agent_max_subqueries=2),
    )
    st = AgentState(
        question="What drives margins?",
        ticker="NVDA",
        as_of=to_utc("2026-12-09T00:00:00Z"),
        trail=ReasoningTrail(question="What drives margins?"),
    )
    assert agent._decompose(st) == ["What drives margins?"]

    ev = Evidence(
        chunk_id="c1",
        doc_id="d1",
        quote="Data center revenue rose sharply.",
        as_of=to_utc("2026-12-09T00:00:00Z"),
    )
    analysis = FinancialAnalysis(
        ticker="NVDA",
        as_of=to_utc("2026-12-09T00:00:00Z"),
        findings=[
            Finding(
                category="trend",
                statement="Data center revenue rose sharply.",
                polarity="positive",
                magnitude=0.7,
                evidence=[ev],
            )
        ],
    )
    out = ReportWriter(_TimeoutLLM()).write(st, analysis, [])
    assert "Data center revenue rose sharply." in out.report_markdown
    assert "assembled from extracted findings" in out.report_markdown


def test_gemini_skips_cooled_initial_model_and_retries_transient_503(monkeypatch):
    import time

    class _InternalServerError(Exception):
        pass

    class _NotFoundError(Exception):
        pass

    class _RateLimitError(Exception):
        pass

    attempts: list[str] = []
    sleeps: list[float] = []
    state = {"round": 0}
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))
            self.models = SimpleNamespace(
                list=lambda: SimpleNamespace(
                    data=[
                        SimpleNamespace(id="models/gemini-3.8-flash"),
                        SimpleNamespace(id="models/gemini-3.5-flash-lite"),
                    ]
                )
            )

        def _create_chat(self, **kwargs):
            m = kwargs["model"]
            attempts.append(m)
            # First call: every model 503s on pass 1, then recovers on pass 2 retry wave.
            if state["round"] == 1:
                if len(attempts) <= 7:
                    raise _InternalServerError("Error code: 503 - model is overloaded")
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="recovered-on-retry", tool_calls=[]))],
                    usage=SimpleNamespace(total_tokens=11),
                )
            # Second scenario: initial model is cooled; healthy sibling responds on first call.
            if m == "gemini-3.5-flash-lite":
                raise _InternalServerError("Error code: 503 - model is overloaded")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="skipped-cooled", tool_calls=[]))],
                usage=SimpleNamespace(total_tokens=6),
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=_FakeOpenAI,
            NotFoundError=_NotFoundError,
            RateLimitError=_RateLimitError,
            APIConnectionError=_InternalServerError,
            InternalServerError=_InternalServerError,
            APITimeoutError=_InternalServerError,
        ),
    )

    s = Settings(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="gm-key",
        llm_timeout_seconds=18.0,
    )
    llm = get_llm(s)

    # 1. Transient 503 sweep recovers via single short jittered retry wave
    state["round"] = 1
    r1 = llm.complete("recover")
    assert r1.text == "recovered-on-retry"
    assert len(sleeps) == 1
    assert 0.8 <= sleeps[0] <= 1.3

    # 2. If configured initial model is cooled down, next call skips it immediately
    state["round"] = 2
    attempts.clear()
    sleeps.clear()
    llm2 = get_llm(s)
    llm2._cooldowns["gemini-3.5-flash-lite"] = time.monotonic() + 90.0  # type: ignore[attr-defined]
    r2 = llm2.complete("skip")
    assert r2.text == "skipped-cooled"
    assert attempts == ["gemini-3.8-flash"]
    assert sleeps == []


def test_gemini_fallback_interleaves_tiers_skips_404_budget_and_summarizes_errors(monkeypatch):
    import time

    from alpha.llm import _call_openai_with_gemini_fallback

    class _InternalServerError(Exception):
        pass

    class _NotFoundError(Exception):
        pass

    class _RateLimitError(Exception):
        pass

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            NotFoundError=_NotFoundError,
            RateLimitError=_RateLimitError,
            APIConnectionError=_InternalServerError,
            InternalServerError=_InternalServerError,
            APITimeoutError=_InternalServerError,
        ),
    )

    # 1. Extra discovered flash models must not crowd out flash-lite/pro; 404s don't consume capacity cap.
    seen: list[str] = []
    discovered = [
        "gemini-4.9-flash",
        "gemini-4.8-flash",
        "gemini-4.7-flash",
        "gemini-4.6-flash",
        "gemini-4.5-flash",
        "gemini-4.4-flash",
        "gemini-4.0-flash-lite",
        "gemini-4.0-pro",
    ]

    def _call_diverse(model_name: str):
        seen.append(model_name)
        if model_name == "gemini-4.0-flash-lite":
            return "lite-hit"
        if model_name in ("gemini-4.9-flash", "gemini-4.8-flash"):
            raise _NotFoundError("Error code: 404 - not found")
        raise _InternalServerError("Error code: 503 - overloaded")

    res, chosen = _call_openai_with_gemini_fallback(
        _call_diverse,
        provider="gemini",
        initial_model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite",),
        client=None,
        kind="llm",
        max_retries=0,
        max_fallback_attempts=3,
        max_total_seconds=90.0,
        discover_fn=lambda: discovered,
    )
    assert res == "lite-hit"
    assert chosen == "gemini-4.0-flash-lite"
    # Order: initial, 4.9-flash (404), 4.0-flash-lite (tier 1 interleaved -> HIT!)
    assert seen == ["gemini-3.5-flash-lite", "gemini-4.9-flash", "gemini-4.0-flash-lite"]

    # 2. Primary error prefers 503 over trailing 404 and includes compact model summary
    def _call_mixed(model_name: str):
        if model_name == "gemini-3.5-flash-lite":
            raise _InternalServerError("Error code: 503 - overloaded")
        raise _NotFoundError("Error code: 404 - not found")

    with pytest.raises(_InternalServerError) as exc_info:
        _call_openai_with_gemini_fallback(
            _call_mixed,
            provider="gemini",
            initial_model="gemini-3.5-flash-lite",
            fallback_models=("gemini-3.5-flash-lite", "gemini-3.8-flash"),
            client=None,
            kind="llm",
            max_retries=0,
            max_fallback_attempts=2,
            max_total_seconds=5.0,  # skip retry pass
            discover_fn=lambda: [],
        )
    msg = format_provider_error(exc_info.value)
    assert "HTTP 503" in msg
    assert "gemini-3.5-flash-lite: 503" in msg
    assert "gemini-3.8-flash: 404" in msg

    # 3. Single non-Gemini 503 does not claim fallback models were tried
    plain_msg = format_provider_error(_InternalServerError("Error code: 503"))
    assert "fallback" not in plain_msg.lower()
    assert "overloaded" in plain_msg.lower()


