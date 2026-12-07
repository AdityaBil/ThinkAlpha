from __future__ import annotations

from datetime import datetime

from alpha.agent.orchestrator import AgentState
from alpha.analysis.alpha_gen import AlphaGenerator
from alpha.analysis.financial import build_evidence
from alpha.knowledge.graph import NetworkXGraph
from alpha.llm import EchoLLM
from alpha.preprocessing.chunker import SemanticChunker
from alpha.schemas import (
    DocType,
    DocumentMeta,
    FinancialAnalysis,
    Finding,
    GraphEdge,
    GraphNode,
    NodeLabel,
    RawDocument,
    ReasoningTrail,
    SourceType,
)
from alpha.utils import to_utc


def test_risk_feature_negative_magnitude_handling():
    gen = AlphaGenerator(llm=EchoLLM())
    now = to_utc(datetime(2024, 6, 1))

    # Finding with negative magnitude (the bug noted in the audit)
    findings = [
        Finding(
            category="risk",
            statement="Supply chain concentration in Asia.",
            polarity="negative",
            magnitude=-0.75,
        ),
        Finding(
            category="trend",
            statement="Services revenue expanding strongly.",
            polarity="positive",
            magnitude=0.60,
        ),
        Finding(
            category="catalyst",
            statement="Product launch in Q3.",
            polarity="negative",
            magnitude=0.40,
        ),
    ]
    analysis = FinancialAnalysis(
        ticker="AAPL",
        as_of=now,
        findings=findings,
        management_tone=0.2,
    )
    trail = ReasoningTrail(question="Assess risk")
    state = AgentState(question="Assess risk", ticker="AAPL", as_of=now, trail=trail)

    # extract_rag_features should succeed without raising ValidationError
    rag = gen.extract_rag_features(analysis, state)
    assert 0.0 <= rag.risk_score <= 1.0
    assert rag.risk_score == 0.75
    assert rag.trend_score == 0.60
    assert rag.catalyst_score == -0.40


def test_provenance_propagation():
    now = to_utc(datetime(2024, 6, 1))
    source_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000084/aapl-20240801.htm"
    doc_meta = DocumentMeta(
        doc_id="doc_aapl_1",
        ticker="AAPL",
        source_type=SourceType.SEC_FILING,
        doc_type=DocType.TEN_Q,
        source_url=source_url,
        as_of=now,
        extra={
            "accession": "0000320193-24-000084",
            "title": "AAPL 10-Q Q3 2024",
            "publisher": "U.S. SEC",
        },
    )
    doc = RawDocument(
        meta=doc_meta,
        text="Services revenue grew 14% to $22.3 billion.",
        sections={"Item 1. Financial Statements": "Services revenue grew 14% to $22.3 billion."},
    )

    chunker = SemanticChunker()
    chunks = chunker.chunk(doc)
    assert len(chunks) > 0
    c = chunks[0]
    assert c.meta.source_url == source_url
    assert c.meta.accession == "0000320193-24-000084"
    assert c.meta.title == "AAPL 10-Q Q3 2024"
    assert c.meta.publisher == "U.S. SEC"

    evidence = build_evidence(c)
    assert evidence.source_url == source_url
    assert evidence.accession == "0000320193-24-000084"
    assert evidence.title == "AAPL 10-Q Q3 2024"
    assert evidence.publisher == "U.S. SEC"
    assert evidence.doc_type == DocType.TEN_Q


def test_graph_edge_directionality_preserved_on_incoming():
    g = NetworkXGraph()
    now = to_utc(datetime(2024, 6, 1))
    g.upsert_nodes([
        GraphNode(node_id="supplier_corp", label=NodeLabel.COMPANY, name="Supplier Corp"),
        GraphNode(node_id="oem_corp", label=NodeLabel.COMPANY, name="OEM Corp"),
    ])
    # Edge: supplier_corp -> supplier_to -> oem_corp
    g.upsert_edges([
        GraphEdge(
            source_id="supplier_corp",
            target_id="oem_corp",
            relation="supplier_to",
            as_of=now,
        )
    ])

    # Inbound traversal from target: querying neighbours of oem_corp
    edges = g.neighbours("oem_corp", hops=1, as_of=now)
    assert len(edges) == 1
    edge = edges[0]
    # True source and target must NOT be reversed
    assert edge.source_id == "supplier_corp"
    assert edge.target_id == "oem_corp"
    assert edge.relation == "supplier_to"
