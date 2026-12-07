"""Wires preprocessing output into both knowledge stores."""

from __future__ import annotations

from dataclasses import dataclass

from alpha.knowledge.extraction import RelationExtractor
from alpha.knowledge.graph import KnowledgeGraph, get_graph
from alpha.knowledge.vector_store import VectorStore, get_vector_store
from alpha.schemas import Chunk


@dataclass
class IndexStats:
    chunks_indexed: int = 0
    nodes: int = 0
    edges: int = 0


class KnowledgeBuilder:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        graph: KnowledgeGraph | None = None,
        extractor: RelationExtractor | None = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.graph = graph or get_graph()
        self.extractor = extractor or RelationExtractor()

    def build(
        self, chunks: list[Chunk], company: str | None = None, build_graph: bool = True
    ) -> IndexStats:
        stats = IndexStats(chunks_indexed=self.vector_store.upsert(chunks))
        if not build_graph:
            return stats
        result = self.extractor.extract_many(chunks, company=company)
        stats.nodes = self.graph.upsert_nodes(result.nodes)
        stats.edges = self.graph.upsert_edges(result.edges)
        return stats
