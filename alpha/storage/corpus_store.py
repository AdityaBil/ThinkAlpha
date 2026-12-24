"""Lightweight SQLite persistence for local (memory + networkx) corpus state.

Render Starter mounts a persistent disk at /app/data while defaulting to the
in-memory vector store and NetworkX graph. Persisting chunks (with embeddings)
and graph triples into dedicated `local_*` tables in alpha.db prevents losing
ingested filings on restarts without conflicting with Postgres/pgvector schemas.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from alpha.schemas import Chunk, ChunkMeta, GraphEdge, GraphNode, NodeLabel
from alpha.utils import to_utc


class LocalCorpusStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS local_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    ticker TEXT,
                    accession TEXT,
                    as_of TEXT NOT NULL,
                    meta_json TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_local_chunks_ticker ON local_chunks(ticker)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_local_chunks_accession ON local_chunks(accession)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS local_graph_nodes (
                    node_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    name TEXT NOT NULL,
                    props_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS local_graph_edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    as_of TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    props_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, relation, as_of, doc_id)
                )
                """
            )
            conn.commit()

    def save_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        rows = [
            (
                c.meta.chunk_id,
                c.meta.doc_id,
                (c.meta.ticker or "").upper() or None,
                c.meta.accession,
                to_utc(c.meta.as_of).isoformat(),
                json.dumps(c.meta.model_dump(mode="json")),
                c.text,
                json.dumps(c.embedding) if c.embedding is not None else None,
            )
            for c in chunks
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO local_chunks
                  (chunk_id, doc_id, ticker, accession, as_of, meta_json, text, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                  doc_id = excluded.doc_id,
                  ticker = excluded.ticker,
                  accession = excluded.accession,
                  as_of = excluded.as_of,
                  meta_json = excluded.meta_json,
                  text = excluded.text,
                  embedding_json = COALESCE(excluded.embedding_json, local_chunks.embedding_json)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def load_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT meta_json, text, embedding_json FROM local_chunks ORDER BY as_of DESC"
            ).fetchall()
        chunks: list[Chunk] = []
        for meta_json, text, emb_json in rows:
            meta = ChunkMeta.model_validate(json.loads(meta_json))
            embedding = json.loads(emb_json) if emb_json else None
            chunks.append(Chunk(meta=meta, text=text, embedding=embedding))
        return chunks

    def save_graph(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> tuple[int, int]:
        if not nodes and not edges:
            return 0, 0
        node_rows = [
            (n.node_id, n.label.value, n.name, json.dumps(n.props))
            for n in nodes
        ]
        edge_rows = [
            (
                e.source_id,
                e.target_id,
                e.relation,
                to_utc(e.as_of).isoformat(),
                e.doc_id or "",
                float(e.confidence),
                json.dumps(e.props),
            )
            for e in edges
        ]
        with self._connect() as conn:
            if node_rows:
                conn.executemany(
                    """
                    INSERT INTO local_graph_nodes (node_id, label, name, props_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(node_id) DO UPDATE SET
                      label = excluded.label,
                      name = excluded.name,
                      props_json = excluded.props_json
                    """,
                    node_rows,
                )
            if edge_rows:
                conn.executemany(
                    """
                    INSERT INTO local_graph_edges
                      (source_id, target_id, relation, as_of, doc_id, confidence, props_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, target_id, relation, as_of, doc_id) DO UPDATE SET
                      confidence = excluded.confidence,
                      props_json = excluded.props_json
                    """,
                    edge_rows,
                )
            conn.commit()
        return len(node_rows), len(edge_rows)

    def load_graph(self) -> tuple[list[GraphNode], list[GraphEdge]]:
        with self._connect() as conn:
            node_rows = conn.execute(
                "SELECT node_id, label, name, props_json FROM local_graph_nodes"
            ).fetchall()
            edge_rows = conn.execute(
                "SELECT source_id, target_id, relation, as_of, doc_id, confidence, props_json FROM local_graph_edges"
            ).fetchall()
        nodes = [
            GraphNode(
                node_id=nid,
                label=NodeLabel(label),
                name=name,
                props=json.loads(props_json) if props_json else {},
            )
            for nid, label, name, props_json in node_rows
        ]
        edges = [
            GraphEdge(
                source_id=src,
                target_id=tgt,
                relation=rel,
                as_of=to_utc(as_of),
                doc_id=doc_id or None,
                confidence=float(conf),
                props=json.loads(props_json) if props_json else {},
            )
            for src, tgt, rel, as_of, doc_id, conf, props_json in edge_rows
        ]
        return nodes, edges
