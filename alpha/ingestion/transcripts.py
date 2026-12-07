"""Earnings call transcript parser.

Transcripts have structure worth preserving: prepared remarks read very
differently from Q&A, and speaker identity matters (CFO hedging on a margin
question is a different signal from an analyst asking about it).
"""

from __future__ import annotations

import re
from datetime import datetime

from alpha.ingestion.base import register
from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
from alpha.utils import normalise_whitespace, stable_id

SPEAKER = re.compile(r"^([A-Z][A-Za-z.\-' ]{2,60})\s*[-–—:]\s*(.{0,80})$", re.MULTILINE)
QA_MARKER = re.compile(r"question[\s-]and[\s-]answer|q\s*&\s*a session", re.IGNORECASE)


@register
class TranscriptParser:
    source_type = SourceType.EARNINGS_CALL

    def parse(self, payload: bytes | str, **meta) -> RawDocument:
        text = payload.decode("utf-8", "ignore") if isinstance(payload, bytes) else payload
        text = normalise_whitespace(text)

        split = QA_MARKER.search(text)
        if split:
            sections = {
                "prepared_remarks": text[: split.start()].strip(),
                "qa": text[split.end() :].strip(),
            }
        else:
            sections = {"prepared_remarks": text}

        as_of = meta.get("as_of")
        if isinstance(as_of, str):
            as_of = datetime.fromisoformat(as_of)
        if as_of is None:
            raise ValueError("transcript requires as_of (call datetime)")

        doc_meta = DocumentMeta(
            doc_id=stable_id(meta.get("url", ""), meta.get("ticker", ""), as_of, len(text)),
            ticker=meta.get("ticker"),
            company_name=meta.get("company_name"),
            source_type=SourceType.EARNINGS_CALL,
            doc_type=DocType.TRANSCRIPT,
            source_url=meta.get("url"),
            as_of=as_of,
            extra={"speakers": self._speakers(text), "quarter": meta.get("quarter")},
        )
        return RawDocument(meta=doc_meta, text=text, sections=sections)

    @staticmethod
    def _speakers(text: str) -> list[str]:
        seen: list[str] = []
        for m in SPEAKER.finditer(text):
            name = m.group(1).strip()
            if name not in seen and len(name.split()) <= 4:
                seen.append(name)
        return seen[:40]
