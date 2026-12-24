"""Wires preprocessing output into both knowledge stores."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from alpha.knowledge.extraction import RelationExtractor
from alpha.knowledge.graph import KnowledgeGraph, get_graph
from alpha.knowledge.vector_store import VectorStore, get_vector_store
from alpha.schemas import Chunk
from alpha.utils import to_utc


@dataclass
class IndexStats:
    chunks_indexed: int = 0
    nodes: int = 0
    edges: int = 0
    embedded_chunks: int = 0
    total_chunks: int = 0
    skipped_docs: int = 0
    warnings: list[str] = field(default_factory=list)
    earliest_as_of: str | None = None
    latest_as_of: str | None = None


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
        self,
        chunks: list[Chunk],
        company: str | None = None,
        build_graph: bool = True,
        *,
        embed_progress_cb: Callable[[int, int], None] | None = None,
        graph_progress_cb: Callable[[int, int], None] | None = None,
    ) -> IndexStats:
        stats = IndexStats(total_chunks=len(chunks))
        if chunks:
            dates = [to_utc(c.meta.as_of) for c in chunks]
            stats.earliest_as_of = min(dates).isoformat()
            stats.latest_as_of = max(dates).isoformat()
        try:
            stats.chunks_indexed = self.vector_store.upsert(chunks, progress_cb=embed_progress_cb)  # type: ignore[call-arg]
        except TypeError:
            stats.chunks_indexed = self.vector_store.upsert(chunks)
        if hasattr(self.vector_store, "last_embedded_count"):
            stats.embedded_chunks = int(getattr(self.vector_store, "last_embedded_count", 0))
        else:
            stats.embedded_chunks = sum(1 for c in chunks if c.embedding is not None)
        emb_warning = getattr(self.vector_store, "last_embedding_warning", None)
        if emb_warning:
            stats.warnings.append(str(emb_warning))
        if not build_graph:
            return stats
        result = self.extractor.extract_many(
            chunks, company=company, progress_cb=graph_progress_cb
        )
        stats.nodes = self.graph.upsert_nodes(result.nodes)
        stats.edges = self.graph.upsert_edges(result.edges)
        graph_warning = getattr(self.extractor, "last_warning", None)
        if graph_warning:
            stats.warnings.append(str(graph_warning))
        return stats
