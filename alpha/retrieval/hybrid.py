"""Hybrid retrieval: vector + BM25 + graph expansion, fused with RRF.

Reciprocal rank fusion rather than weighted score addition, because BM25
scores and cosine similarities are not on a comparable scale and normalising
them per-query is unstable when result sets are small. Weights still apply,
but to ranks.

Graph contribution is an *expansion*, not a third ranking: entities within
`graph_hops` of the query's anchor entity produce an extra ticker-filtered
retrieval pass. That is the multi-hop capability the KG is there for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from alpha.config import Settings, get_settings
from alpha.knowledge.graph import KnowledgeGraph
from alpha.knowledge.vector_store import VectorStore
from alpha.retrieval.bm25 import BM25Index
from alpha.schemas import (
    Chunk,
    GraphEdge,
    NodeLabel,
    RetrievalQuery,
    RetrievalResult,
    ScoredChunk,
)
from alpha.utils import get_logger, log_event, timed

logger = get_logger("retrieval.hybrid")

RRF_K = 60  # standard smoothing constant


@dataclass
class HybridRetriever:
    vector_store: VectorStore
    bm25: BM25Index
    graph: KnowledgeGraph | None = None
    settings: Settings = field(default_factory=get_settings)

    def index(self, chunks: list[Chunk]) -> None:
        self.vector_store.upsert(chunks)
        self.bm25.add(chunks)

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        with timed() as t:
            pools: dict[str, list[ScoredChunk]] = {
                "vector": self.vector_store.search(self._widen(query)),
                "bm25": self.bm25.search(self._widen(query)),
            }

            graph_edges: list[GraphEdge] = []
            if self.graph and query.graph_hops > 0 and query.tickers:
                graph_edges, expanded = self._expand(query)
                if expanded:
                    pools["graph"] = expanded

            fused = self._fuse(pools, query.top_k)

        log_event(
            logger,
            logging.INFO,
            "retrieval_complete",
            query=query.text[:80],
            top_k=query.top_k,
            vector_count=len(pools.get("vector", [])),
            bm25_count=len(pools.get("bm25", [])),
            graph_count=len(pools.get("graph", [])),
            fused_count=len(fused),
            latency_ms=round(t["ms"], 2),
        )
        return RetrievalResult(
            query=query, chunks=fused, graph_context=graph_edges, latency_ms=t["ms"]
        )

    def _widen(self, query: RetrievalQuery) -> RetrievalQuery:
        """Over-fetch per retriever so fusion has something to work with."""
        return query.model_copy(update={"top_k": max(query.top_k * 3, 30)})

    def _expand(self, query: RetrievalQuery) -> tuple[list[GraphEdge], list[ScoredChunk]]:
        if self.graph is None:
            return [], []
        edges: list[GraphEdge] = []
        related_names: list[str] = []

        for ticker in query.tickers:
            node = self.graph.find_node(ticker, NodeLabel.COMPANY)
            if node is None:
                continue
            hop_edges = self.graph.neighbours(
                node.node_id, hops=query.graph_hops, as_of=query.as_of
            )
            edges.extend(hop_edges)
            for e in hop_edges:
                for nid in (e.source_id, e.target_id):
                    if nid == node.node_id:
                        continue
                    related = self._name_of(nid)
                    if related and related not in related_names:
                        related_names.append(related)

        if not edges:
            return edges, []

        # Pull actual provenance chunks stored directly on the traversed edges
        edge_chunk_ids = [
            e.props["chunk_id"] for e in edges if e.props and e.props.get("chunk_id")
        ]
        hits: list[ScoredChunk] = []
        if edge_chunk_ids:
            unique_ids = list(dict.fromkeys(edge_chunk_ids))
            chunks = self.vector_store.get(unique_ids)
            for c in chunks:
                if query.as_of and c.meta.as_of > query.as_of:
                    continue
                hits.append(
                    ScoredChunk(
                        chunk=c,
                        score=0.9,
                        components={"graph": 0.9},
                        retriever="graph",
                    )
                )

        # Fall back to semantic pass if no direct edge chunks were available
        if not hits and related_names:
            sub = query.model_copy(
                update={
                    "text": f"{query.text}\nRelated entities: {', '.join(related_names[:10])}",
                    "tickers": [],
                    "top_k": max(query.top_k * 2, 20),
                }
            )
            hits = self.vector_store.search(sub)
            for h in hits:
                h.retriever = "graph"
                h.components = {"graph": h.score}
        return edges, hits

    def _name_of(self, node_id: str) -> str | None:
        if self.graph and hasattr(self.graph, "get_node"):
            node = self.graph.get_node(node_id)
            if node:
                return node.name
        g = getattr(self.graph, "g", None)
        if g is not None and node_id in g:
            return g.nodes[node_id].get("name")
        return None

    def _fuse(self, pools: dict[str, list[ScoredChunk]], top_k: int) -> list[ScoredChunk]:
        weights = {
            "vector": self.settings.w_vector,
            "bm25": self.settings.w_bm25,
            "graph": self.settings.w_graph,
        }
        agg: dict[str, ScoredChunk] = {}
        components: dict[str, dict[str, float]] = {}

        for name, hits in pools.items():
            w = weights.get(name, 0.0)
            for rank, hit in enumerate(hits, start=1):
                cid = hit.chunk.meta.chunk_id
                contribution = w / (RRF_K + rank)
                if cid not in agg:
                    agg[cid] = ScoredChunk(chunk=hit.chunk, score=0.0, retriever="hybrid")
                    components[cid] = {}
                agg[cid].score += contribution
                components[cid][name] = round(hit.score, 6)

        for cid, sc in agg.items():
            sc.components = components[cid]

        ranked = sorted(agg.values(), key=lambda s: s.score, reverse=True)
        return ranked[:top_k]
