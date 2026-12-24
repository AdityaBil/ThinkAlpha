"""Vector store abstraction with pgvector and in-memory backends.

Every `search` takes an `as_of` cutoff. It is a mandatory filter, not an
optional one, because a vector index has no concept of time and will happily
return next quarter's 10-K when you are backtesting last quarter.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.llm import Embedder, format_provider_error, get_embedder
from alpha.schemas import Chunk, RetrievalQuery, ScoredChunk
from alpha.utils import get_logger, log_event, to_utc

logger = get_logger("knowledge.vector_store")


def _section_priority(chunk: Chunk) -> tuple[int, int]:
    sec = (chunk.meta.section or "").lower()
    if "item 7" in sec or "md&a" in sec or "qa" in sec:
        return (0, chunk.meta.position)
    if "item 1a" in sec or "risk" in sec:
        return (1, chunk.meta.position)
    if "item 1" in sec or "prepared" in sec:
        return (2, chunk.meta.position)
    return (3, chunk.meta.position)


def _is_quota_or_timeout_error(exc: Exception) -> bool:
    if type(exc).__name__ in (
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "TimeoutError",
    ):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "error code: 429",
            "error code: 503",
            "error code: 500",
            "quota exceeded",
            "rate limit",
            "overloaded",
            "high demand",
            "timed out",
        )
    )


def _populate_chunk_embeddings(
    chunks: list[Chunk],
    embedder: Embedder,
    batch_size: int = 16,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[int, str | None]:
    already_embedded = sum(1 for c in chunks if c.embedding is not None)
    pending = [c for c in chunks if c.embedding is None]
    if not pending:
        return already_embedded, None
    if len(pending) <= batch_size:
        batches = [pending]
    else:
        ordered = sorted(pending, key=_section_priority)
        batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]

    embedded = 0
    warning: str | None = None
    for batch in batches:
        try:
            vecs = embedder.embed([c.text for c in batch], is_query=False)
        except Exception as exc:
            if _is_quota_or_timeout_error(exc):
                log_event(
                    logger,
                    logging.WARNING,
                    "vector_embedding_quota_partial",
                    embedded=embedded,
                    total=len(pending),
                    error=str(exc),
                )
                remaining = len(pending) - embedded
                warning = (
                    f"Embedded {already_embedded + embedded}/{len(chunks)} chunks; "
                    f"{remaining} remain searchable via keyword BM25 ({format_provider_error(exc)})"
                )
                break
            raise
        for c, v in zip(batch, vecs):
            c.embedding = v
        embedded += len(batch)
        if progress_cb is not None:
            progress_cb(already_embedded + embedded, len(chunks))
    return already_embedded + embedded, warning


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk]) -> int: ...
    def search(self, query: RetrievalQuery) -> list[ScoredChunk]: ...
    def get(self, chunk_ids: list[str]) -> list[Chunk]: ...


def _matches(chunk: Chunk, q: RetrievalQuery) -> bool:
    m = chunk.meta
    # model_copy(update=...) can bypass Pydantic datetime validation.
    # Normalize both values at the filtering boundary.
    if q.as_of and to_utc(m.as_of) > to_utc(q.as_of):
        return False
    if q.tickers and (m.ticker or "") not in q.tickers:
        return False
    if q.source_types and m.source_type not in q.source_types:
        return False
    if q.sections:
        sec = (m.section or "").lower()
        if not any(s.lower() in sec for s in q.sections):
            return False
    return True


class InMemoryVectorStore:
    """Reference implementation. Fine up to ~100k chunks; use pgvector beyond."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or get_embedder()
        self._chunks: dict[str, Chunk] = {}
        self.last_embedded_count: int = 0
        self.last_embedding_warning: str | None = None

    def upsert(
        self,
        chunks: list[Chunk],
        *,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> int:
        embedded, warning = _populate_chunk_embeddings(
            chunks, self.embedder, progress_cb=progress_cb
        )
        self.last_embedded_count = embedded
        self.last_embedding_warning = warning
        for c in chunks:
            self._chunks[c.meta.chunk_id] = c
        return len(chunks)

    def load_chunks(self, chunks: list[Chunk]) -> int:
        """Load pre-indexed chunks (preserving stored embeddings) without calling the embedder."""
        for c in chunks:
            self._chunks[c.meta.chunk_id] = c
        return len(chunks)

    def indexed_accessions(self, ticker: str | None = None) -> set[str]:
        sym = ticker.upper() if ticker else None
        out: set[str] = set()
        for c in self._chunks.values():
            if sym and (c.meta.ticker or "").upper() != sym:
                continue
            if c.meta.accession:
                out.add(c.meta.accession)
        return out

    def corpus_summary(self) -> dict[str, Any]:
        by_ticker: dict[str, dict[str, Any]] = {}
        docs_all: set[str] = set()
        embedded_total = 0
        for c in self._chunks.values():
            m = c.meta
            t = (m.ticker or "UNSPECIFIED").upper()
            dt = to_utc(m.as_of)
            docs_all.add(m.doc_id)
            has_emb = c.embedding is not None
            if has_emb:
                embedded_total += 1
            entry = by_ticker.setdefault(
                t,
                {
                    "ticker": t,
                    "chunks": 0,
                    "embedded_chunks": 0,
                    "_docs": set(),
                    "_sources": set(),
                    "_doc_types": set(),
                    "earliest_as_of": dt,
                    "latest_as_of": dt,
                },
            )
            entry["chunks"] += 1
            if has_emb:
                entry["embedded_chunks"] += 1
            entry["_docs"].add(m.doc_id)
            src = str(m.extra.get("source") or m.source_type.value)
            entry["_sources"].add(src)
            entry["_doc_types"].add(m.doc_type.value)
            if dt < entry["earliest_as_of"]:
                entry["earliest_as_of"] = dt
            if dt > entry["latest_as_of"]:
                entry["latest_as_of"] = dt

        tickers_out = []
        for entry in sorted(by_ticker.values(), key=lambda x: x["ticker"]):
            tickers_out.append(
                {
                    "ticker": entry["ticker"],
                    "docs": len(entry["_docs"]),
                    "chunks": entry["chunks"],
                    "embedded_chunks": entry["embedded_chunks"],
                    "earliest_as_of": entry["earliest_as_of"].isoformat(),
                    "latest_as_of": entry["latest_as_of"].isoformat(),
                    "sources": sorted(entry["_sources"]),
                    "doc_types": sorted(entry["_doc_types"]),
                }
            )
        return {
            "total_chunks": len(self._chunks),
            "embedded_chunks": embedded_total,
            "total_docs": len(docs_all),
            "tickers": tickers_out,
        }

    def search(self, query: RetrievalQuery) -> list[ScoredChunk]:
        candidates = [
            chunk
            for chunk in self._chunks.values()
            if _matches(chunk, query) and chunk.embedding is not None
        ]
        if not candidates:
            return []
        try:
            qvec = self.embedder.embed([query.text], is_query=True)[0]
        except Exception as exc:
            if _is_quota_or_timeout_error(exc):
                log_event(
                    logger,
                    logging.WARNING,
                    "vector_search_quota_skipped",
                    error=str(exc),
                )
                return []
            raise
        scored: list[ScoredChunk] = []
        for chunk in candidates:
            if chunk.embedding is None:
                continue
            sim = _cosine(qvec, chunk.embedding)
            scored.append(
                ScoredChunk(chunk=chunk, score=sim, components={"vector": sim},
                            retriever="vector")
            )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[: query.top_k]

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        return [self._chunks[i] for i in chunk_ids if i in self._chunks]

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())


class PgVectorStore:
    """Postgres + pgvector. Metadata filters push down into SQL so the
    point-in-time cutoff is applied by the index, not in Python."""

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        from sqlalchemy import create_engine

        self._s = settings or get_settings()
        self.embedder = embedder or get_embedder(self._s)
        self.engine = create_engine(self._s.postgres_dsn, pool_pre_ping=True)

    def upsert(self, chunks: list[Chunk]) -> int:
        from sqlalchemy import text as sql

        _populate_chunk_embeddings(chunks, self.embedder)

        doc_stmt = sql(
            """
            INSERT INTO documents (doc_id, ticker, source_type, doc_type, as_of, raw_text, meta, source_url)
            VALUES (:doc_id, :ticker, :source_type, :doc_type, :as_of, '', '{}'::jsonb, :source_url)
            ON CONFLICT (doc_id) DO UPDATE SET source_url = COALESCE(EXCLUDED.source_url, documents.source_url)
            """
        )
        stmt = sql(
            """
            INSERT INTO chunks
              (chunk_id, doc_id, ticker, source_type, doc_type, as_of,
               section, position, body, meta, embedding)
            VALUES
              (:chunk_id, :doc_id, :ticker, :source_type, :doc_type, :as_of,
               :section, :position, :body, CAST(:meta AS jsonb), :embedding)
            ON CONFLICT (chunk_id) DO UPDATE
              SET body = EXCLUDED.body,
                  meta = EXCLUDED.meta,
                  embedding = EXCLUDED.embedding
            """
        )
        with self.engine.begin() as conn:
            seen_docs = set()
            for c in chunks:
                if c.meta.doc_id not in seen_docs:
                    conn.execute(
                        doc_stmt,
                        {
                            "doc_id": c.meta.doc_id,
                            "ticker": c.meta.ticker,
                            "source_type": c.meta.source_type.value,
                            "doc_type": c.meta.doc_type.value,
                            "as_of": c.meta.as_of,
                            "source_url": c.meta.source_url,
                        },
                    )
                    seen_docs.add(c.meta.doc_id)
                conn.execute(stmt, self._row(c))
        return len(chunks)

    def search(self, query: RetrievalQuery) -> list[ScoredChunk]:
        from sqlalchemy import text as sql

        qvec = self.embedder.embed([query.text], is_query=True)[0]
        where = ["TRUE"]
        params: dict = {"qvec": str(qvec), "k": query.top_k}
        if query.as_of:
            where.append("as_of <= :as_of")
            params["as_of"] = query.as_of
        if query.tickers:
            where.append("ticker = ANY(:tickers)")
            params["tickers"] = query.tickers
        if query.source_types:
            where.append("source_type = ANY(:source_types)")
            params["source_types"] = [s.value for s in query.source_types]
        if query.sections:
            sec_clauses = [f"LOWER(section) LIKE :sec_{i}" for i in range(len(query.sections))]
            where.append(f"({' OR '.join(sec_clauses)})")
            for i, s in enumerate(query.sections):
                params[f"sec_{i}"] = f"%{s.lower()}%"

        stmt = sql(
            f"""
            SELECT chunk_id, body, meta, 1 - (embedding <=> CAST(:qvec AS vector)) AS score
            FROM chunks
            WHERE {' AND '.join(where)}
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :k
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        return [
            ScoredChunk(
                chunk=self._to_chunk(r), score=float(r["score"]),
                components={"vector": float(r["score"])}, retriever="vector",
            )
            for r in rows
        ]

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        from sqlalchemy import text as sql

        with self.engine.connect() as conn:
            rows = conn.execute(
                sql("SELECT chunk_id, body, meta FROM chunks WHERE chunk_id = ANY(:ids)"),
                {"ids": chunk_ids},
            ).mappings().all()
        return [self._to_chunk(r) for r in rows]

    def all_chunks(self, limit: int = 50_000) -> list[Chunk]:
        from sqlalchemy import text as sql

        with self.engine.connect() as conn:
            rows = conn.execute(
                sql("SELECT chunk_id, body, meta FROM chunks ORDER BY as_of DESC LIMIT :lim"),
                {"lim": limit},
            ).mappings().all()
        return [self._to_chunk(r) for r in rows]

    @staticmethod
    def _row(c: Chunk) -> dict:
        import json

        return {
            "chunk_id": c.meta.chunk_id,
            "doc_id": c.meta.doc_id,
            "ticker": c.meta.ticker,
            "source_type": c.meta.source_type.value,
            "doc_type": c.meta.doc_type.value,
            "as_of": c.meta.as_of,
            "section": c.meta.section,
            "position": c.meta.position,
            "body": c.text,
            "meta": json.dumps(c.meta.model_dump(mode="json")),
            "embedding": str(c.embedding) if c.embedding is not None else None,
        }

    @staticmethod
    def _to_chunk(row) -> Chunk:
        from alpha.schemas import ChunkMeta

        return Chunk(meta=ChunkMeta.model_validate(row["meta"]), text=row["body"])


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    s = settings or get_settings()
    if s.vector_backend == "pgvector":
        return PgVectorStore(s)
    return InMemoryVectorStore(get_embedder(s))
