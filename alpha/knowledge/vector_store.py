"""Vector store abstraction with pgvector and in-memory backends.

Every `search` takes an `as_of` cutoff. It is a mandatory filter, not an
optional one, because a vector index has no concept of time and will happily
return next quarter's 10-K when you are backtesting last quarter.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.llm import Embedder, get_embedder
from alpha.schemas import Chunk, RetrievalQuery, ScoredChunk
from alpha.utils import to_utc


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

    def upsert(self, chunks: list[Chunk]) -> int:
        pending = [c for c in chunks if c.embedding is None]
        if pending:
            vecs = self.embedder.embed([c.text for c in pending])
            for c, v in zip(pending, vecs):
                c.embedding = v
        for c in chunks:
            self._chunks[c.meta.chunk_id] = c
        return len(chunks)

    def search(self, query: RetrievalQuery) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        qvec = self.embedder.embed([query.text], is_query=True)[0]
        scored: list[ScoredChunk] = []
        for chunk in self._chunks.values():
            if not _matches(chunk, query) or chunk.embedding is None:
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

        pending = [c for c in chunks if c.embedding is None]
        if pending:
            vecs = self.embedder.embed([c.text for c in pending])
            for c, v in zip(pending, vecs):
                c.embedding = v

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
            "embedding": str(c.embedding),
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
