from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

from alpha.knowledge.graph import Neo4jGraph, NetworkXGraph
from alpha.retrieval.hybrid import HybridRetriever
from alpha.schemas import GraphNode, NodeLabel
from alpha.utils import to_utc


def test_networkx_get_node_and_props():
    g = NetworkXGraph()
    n = GraphNode(
        node_id="aapl",
        label=NodeLabel.COMPANY,
        name="Apple Inc.",
        props={"cik": "0000320193", "exchange": "NASDAQ"},
    )
    g.upsert_nodes([n])

    # get_node by ID
    found_by_id = g.get_node("aapl")
    assert found_by_id is not None
    assert found_by_id.name == "Apple Inc."
    assert found_by_id.label == NodeLabel.COMPANY
    assert found_by_id.props.get("cik") == "0000320193"

    # find_node by name
    found_by_name = g.find_node("Apple Inc.", NodeLabel.COMPANY)
    assert found_by_name is not None
    assert found_by_name.node_id == "aapl"
    assert found_by_name.props.get("exchange") == "NASDAQ"


def test_hybrid_name_of_uses_get_node():
    g = NetworkXGraph()
    n = GraphNode(node_id="nvda", label=NodeLabel.COMPANY, name="NVIDIA Corp")
    g.upsert_nodes([n])

    retriever = HybridRetriever(vector_store=MagicMock(), bm25=MagicMock(), graph=g)
    assert retriever._name_of("nvda") == "NVIDIA Corp"
    assert retriever._name_of("unknown_id") is None


def test_neo4j_neighbours_unpacks_edge_provenance_and_props():
    # Mock Neo4j driver and session
    mock_session = MagicMock()
    mock_driver = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    now = to_utc(datetime(2024, 6, 1))

    # Mock query returning a relationship with raw_props (including chunk_id)
    mock_rows = [
        {
            "source_id": "foxconn",
            "target_id": "aapl",
            "relation": "supplier_to",
            "as_of": now.isoformat(),
            "doc_id": "doc_10k_2024",
            "confidence": 0.95,
            "raw_props": {
                "chunk_id": "chk_sec_supply_01",
                "component": "assembly",
                "relation": "supplier_to",
                "as_of": now.isoformat(),
            },
        }
    ]
    mock_session.run.return_value.data.return_value = mock_rows

    neo = Neo4jGraph.__new__(Neo4jGraph)
    neo._driver = mock_driver

    edges = neo.neighbours("aapl", hops=1, as_of=now)
    assert len(edges) == 1
    edge = edges[0]
    assert edge.source_id == "foxconn"
    assert edge.target_id == "aapl"
    assert edge.relation == "supplier_to"
    assert edge.doc_id == "doc_10k_2024"
    assert edge.props.get("chunk_id") == "chk_sec_supply_01"
    assert edge.props.get("component") == "assembly"
    assert "relation" not in edge.props


def test_neo4j_get_node_and_find_node_unpacks_props():
    mock_session = MagicMock()
    mock_driver = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    mock_row = {
        "node_id": "msft",
        "name": "Microsoft Corp",
        "label": "Company",
        "raw_props": {"ticker": "MSFT", "sector": "Technology", "node_id": "msft", "name": "Microsoft Corp"},
    }
    mock_session.run.return_value.single.return_value = mock_row

    neo = Neo4jGraph.__new__(Neo4jGraph)
    neo._driver = mock_driver

    node = neo.get_node("msft")
    assert node is not None
    assert node.node_id == "msft"
    assert node.name == "Microsoft Corp"
    assert node.label == NodeLabel.COMPANY
    assert node.props.get("sector") == "Technology"
    assert "node_id" not in node.props

    node_found = neo.find_node("Microsoft Corp", NodeLabel.COMPANY)
    assert node_found is not None
    assert node_found.node_id == "msft"
