"""Analyst / research PDF parser."""

from __future__ import annotations

import io

from alpha.ingestion.base import register
from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
from alpha.utils import normalise_whitespace, stable_id, to_utc


@register
class PDFReportParser:
    source_type = SourceType.ANALYST_REPORT

    def parse(self, payload: bytes | str, **meta) -> RawDocument:
        if isinstance(payload, str):
            text = payload
            pages = 0
        else:
            text, pages = self._extract(payload)

        as_of = meta.get("as_of") or meta.get("published_at")
        if as_of is None:
            raise ValueError(
                "PDF report requires an explicit as_of or published_at timestamp to prevent look-ahead bias"
            )
        as_of = to_utc(as_of)

        doc_meta = DocumentMeta(
            doc_id=stable_id(meta.get("url", ""), meta.get("title", ""), len(text)),
            ticker=meta.get("ticker"),
            company_name=meta.get("company_name"),
            source_type=SourceType.ANALYST_REPORT,
            doc_type=DocType.PDF_REPORT,
            source_url=meta.get("url"),
            as_of=as_of,
            extra={"pages": pages, "title": meta.get("title")},
        )
        return RawDocument(meta=doc_meta, text=text, sections={"body": text})

    @staticmethod
    def _extract(payload: bytes) -> tuple[str, int]:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(io.BytesIO(payload))
        parts = []
        for page in pdf:
            parts.append(page.get_textpage().get_text_range())
        return normalise_whitespace("\n\n".join(parts)), len(pdf)
