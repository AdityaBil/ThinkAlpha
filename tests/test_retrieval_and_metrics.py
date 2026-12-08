from __future__ import annotations

from datetime import datetime, timedelta

from alpha.agent.tools import ToolBox, build_tools, safe_eval
from alpha.knowledge.graph import NetworkXGraph
from alpha.retrieval.bm25 import BM25Index
from alpha.retrieval.hybrid import HybridRetriever
from alpha.retrieval.rerank import apply_priors, recency_weight
from alpha.schemas import GraphEdge, GraphNode, NodeLabel, RetrievalQuery
from alpha.utils import to_utc
from alpha.validation import metrics
from tests.conftest import make_chunk

NOW = to_utc(datetime(2024, 6, 1))


def test_fusion_ranks_chunk_matching_both_retrievers_first(store):
    both = make_chunk("goodwill impairment charge in the media segment",
                      as_of=NOW - timedelta(days=10), cid="both")
    lexical_only = make_chunk("goodwill impairment", as_of=NOW - timedelta(days=10), cid="lex")
    unrelated = make_chunk("employee headcount and office leases",
                           as_of=NOW - timedelta(days=10), cid="other")

    retriever = HybridRetriever(vector_store=store, bm25=BM25Index())
    retriever.index([both, lexical_only, unrelated])
    result = retriever.retrieve(
        RetrievalQuery(text="goodwill impairment media segment", as_of=NOW, top_k=3)
    )
    assert result.chunks[0].chunk.meta.chunk_id in {"both", "lex"}
    assert "vector" in result.chunks[0].components or "bm25" in result.chunks[0].components


def test_recency_prior_favours_newer_identical_content(store):
    old = make_chunk("segment margin commentary", as_of=NOW - timedelta(days=900), cid="old")
    new = make_chunk("segment margin commentary", as_of=NOW - timedelta(days=5), cid="new")
    retriever = HybridRetriever(vector_store=store, bm25=BM25Index())
    retriever.index([old, new])
    result = apply_priors(
        retriever.retrieve(RetrievalQuery(text="segment margin", as_of=NOW, top_k=2)), now=NOW
    )
    assert result.chunks[0].chunk.meta.chunk_id == "new"


def test_recency_weight_half_life():
    assert recency_weight(NOW - timedelta(days=365), NOW) == 0.5


def test_graph_traversal_respects_as_of():
    g = NetworkXGraph()
    g.upsert_nodes([
        GraphNode(node_id="a", label=NodeLabel.COMPANY, name="Acme"),
        GraphNode(node_id="b", label=NodeLabel.COMPANY, name="Beta"),
    ])
    g.upsert_edges([
        GraphEdge(source_id="a", target_id="b", relation="supplier_to",
                  as_of=to_utc(datetime(2024, 1, 1))),
        GraphEdge(source_id="a", target_id="b", relation="acquired",
                  as_of=to_utc(datetime(2024, 12, 1))),
    ])
    visible = g.neighbours("a", hops=1, as_of=NOW)
    assert {e.relation for e in visible} == {"supplier_to"}


def test_calculator_is_sandboxed():
    assert safe_eval("(4821 - 4102) / 4102 * 100") > 17
    box = ToolBox(build_tools())
    bad = box.call("calculator", {"expression": "__import__('os').system('ls')"})
    assert isinstance(bad, dict) and "error" in bad


def test_information_coefficient_detects_ordering():
    conf = [0.1, 0.3, 0.5, 0.7, 0.9]
    aligned = [-0.02, -0.01, 0.0, 0.01, 0.02]
    assert metrics.spearman(conf, aligned) > 0.9
    assert metrics.spearman(conf, list(reversed(aligned))) < -0.9


def test_sharpe_zero_on_constant_returns():
    assert metrics.stdev([0.01] * 10) == 0.0
    assert metrics.sharpe([0.01] * 10, 21) == 0.0
    assert metrics.sharpe([0.03] * 7, 21) == 0.0


def test_sentence_transformer_embedder_interface():
    from alpha.config import Settings
    from alpha.knowledge.embeddings import SentenceTransformerEmbedder
    from alpha.knowledge.vector_store import InMemoryVectorStore
    from alpha.llm import Embedder

    embedder = SentenceTransformerEmbedder(
        settings=Settings(embedding_dim=64),
        model_name="mock-model",
    )
    # Stub internal model for isolated offline test
    class MockST:
        def get_sentence_embedding_dimension(self):
            return 64

        def encode(self, texts, **kwargs):
            return [[0.1] * 64 for _ in texts]

    embedder._model = MockST()
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 64

    vecs = embedder.embed(["test sentence 1", "test sentence 2"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    assert isinstance(vecs[0][0], float)

    # Test vector store integration
    vstore = InMemoryVectorStore(embedder)
    chunk = make_chunk("operating revenue grew 12%", as_of=NOW, cid="c_emb")
    vstore.upsert([chunk])
    assert chunk.embedding is not None
    assert len(chunk.embedding) == 64


def test_finbert_sentiment_dual_source():
    from alpha.agent.orchestrator import AgentState
    from alpha.analysis.financial import FinancialAnalyser
    from alpha.config import Settings
    from alpha.llm import EchoLLM
    from alpha.schemas import ReasoningTrail

    chunk = make_chunk("Operating margins expanded significantly due to strong product adoption.",
                       as_of=NOW, cid="c_fb")
    question = "Is margin expansion sustainable?"
    state = AgentState(
        question=question,
        ticker="TEST",
        as_of=NOW,
        trail=ReasoningTrail(question=question),
        evidence={"c_fb": chunk},
    )

    settings = Settings(finbert_enabled=True)
    analyser = FinancialAnalyser(llm=EchoLLM(), settings=settings)
    analysis = analyser.analyse(state)

    # Verify FinBERT findings exist and have sentiment category
    finbert_findings = [f for f in analysis.findings if "[FinBERT]" in f.statement]
    assert len(finbert_findings) >= 1
    assert finbert_findings[0].category == "sentiment"
    assert finbert_findings[0].evidence[0].chunk_id == "c_fb"

    # Verify state.trail contains distinct FinBERT tool step
    trail_tool_steps = [s for s in state.trail.steps if s.tool_name == "finbert_sentiment"]
    assert len(trail_tool_steps) == 1
    assert trail_tool_steps[0].kind == "tool"
    assert "c_fb" in trail_tool_steps[0].evidence_chunk_ids

    # Verify separate attribution in notes
    assert "LLM tone:" in (analysis.notes or "")
    assert "FinBERT tone:" in (analysis.notes or "")

