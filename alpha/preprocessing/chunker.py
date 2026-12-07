"""Section-aware chunking.

Naive fixed-window chunking destroys financial documents: it splits a risk
factor from its heading, and cuts tables in half. This chunker works
section-by-section, packs paragraphs up to a token budget, and carries the
section label into every chunk's metadata so retrieval can filter on it
("only risk factors", "only MD&A").
"""

from __future__ import annotations

import re

from alpha.config import Settings, get_settings
from alpha.schemas import Chunk, ChunkMeta, RawDocument
from alpha.utils import estimate_tokens, stable_id

PARA = re.compile(r"\n\s*\n")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


class SemanticChunker:
    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        self.target = s.chunk_target_tokens
        self.overlap = s.chunk_overlap_tokens

    def chunk(self, doc: RawDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        position = 0
        sections = doc.sections or {"body": doc.text}

        for label, body in sections.items():
            for text in self._pack(body):
                meta = ChunkMeta(
                    chunk_id=stable_id(doc.meta.doc_id, label, position),
                    doc_id=doc.meta.doc_id,
                    ticker=doc.meta.ticker,
                    source_type=doc.meta.source_type,
                    doc_type=doc.meta.doc_type,
                    as_of=doc.meta.as_of,
                    section=label,
                    position=position,
                    source_url=doc.meta.source_url,
                    accession=doc.meta.extra.get("accession"),
                    title=doc.meta.extra.get("title") or doc.meta.extra.get("headline"),
                    publisher=doc.meta.extra.get("publisher"),
                    extra={
                        k: v
                        for k, v in {
                            "source": doc.meta.source,
                            "country": doc.meta.country,
                            "exchange": doc.meta.exchange,
                        }.items()
                        if v is not None
                    },
                )
                # prepend the heading so the chunk is self-describing to the LLM
                header = f"[{doc.meta.ticker or ''} {doc.meta.doc_type.value} {doc.meta.as_of:%Y-%m-%d} | {label}]"
                chunks.append(Chunk(meta=meta, text=f"{header}\n{text}"))
                position += 1
        return chunks

    def _pack(self, body: str) -> list[str]:
        units = self._units(body)
        out: list[str] = []
        buf: list[str] = []
        budget = 0

        for unit in units:
            cost = estimate_tokens(unit)
            if buf and budget + cost > self.target:
                out.append("\n\n".join(buf))
                buf = self._tail(buf, self.overlap)
                budget = sum(estimate_tokens(b) for b in buf)
            buf.append(unit)
            budget += cost

        if buf:
            joined = "\n\n".join(buf)
            # avoid emitting a trailing fragment that is pure overlap
            if not out or estimate_tokens(joined) > self.overlap:
                out.append(joined)
        return out

    def _units(self, body: str) -> list[str]:
        """Paragraphs, but split any paragraph that alone exceeds the budget."""
        units: list[str] = []
        for para in PARA.split(body):
            para = para.strip()
            if not para:
                continue
            if estimate_tokens(para) <= self.target:
                units.append(para)
                continue
            sentences = SENT.split(para)
            buf: list[str] = []
            budget = 0
            for sent in sentences:
                cost = estimate_tokens(sent)
                if buf and budget + cost > self.target:
                    units.append(" ".join(buf))
                    buf, budget = [], 0
                buf.append(sent)
                budget += cost
            if buf:
                units.append(" ".join(buf))
        return units

    @staticmethod
    def _tail(buf: list[str], overlap_tokens: int) -> list[str]:
        tail: list[str] = []
        total = 0
        for unit in reversed(buf):
            cost = estimate_tokens(unit)
            if total + cost > overlap_tokens:
                break
            tail.insert(0, unit)
            total += cost
        return tail
