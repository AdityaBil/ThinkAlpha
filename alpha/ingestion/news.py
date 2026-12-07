"""Real-time news feed parser.

News is the source where look-ahead bias creeps in most quietly: vendors
routinely backfill and revise articles. Trust the vendor's original publish
timestamp, and store the ingest time separately so you can audit the gap.
"""

from __future__ import annotations

from alpha.ingestion.base import register
from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
from alpha.utils import normalise_whitespace, stable_id, to_utc, utcnow


@register
class NewsParser:
    source_type = SourceType.NEWS

    def parse(self, payload: bytes | str, **meta) -> RawDocument:
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8", "ignore")
        body = normalise_whitespace(payload)
        headline = meta.get("headline", "")
        text = f"{headline}\n\n{body}".strip()

        published = meta.get("published_at")
        if published is None:
            raise ValueError("news item requires published_at")
        published = to_utc(published)

        ingested = utcnow()
        doc_meta = DocumentMeta(
            doc_id=stable_id(meta.get("url", ""), headline, published),
            ticker=meta.get("ticker"),
            source_type=SourceType.NEWS,
            doc_type=DocType.NEWS_ARTICLE,
            source_url=meta.get("url"),
            as_of=published,
            extra={
                "headline": headline,
                "publisher": meta.get("publisher"),
                "ingested_at": ingested.isoformat(),
                "ingest_lag_sec": (ingested - published).total_seconds(),
            },
        )
        return RawDocument(meta=doc_meta, text=text, sections={"body": body})
