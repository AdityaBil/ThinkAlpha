"""SEC EDGAR client + 10-K/10-Q/8-K parser.

Spec section 5 says: get one source working end to end first. This is that
source. Two things matter here and both are easy to get wrong:

1. `as_of` must be the *acceptance* datetime, not the period end date. A 10-K
   for FY2023 filed in Feb 2024 was not knowable in Dec 2023.
2. SEC enforces a rate limit and requires a descriptive User-Agent. Ignore
   either and you get blocked at the network level.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Any

import httpx
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from alpha.config import Settings, get_settings
from alpha.ingestion.base import register
from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
from alpha.utils import RateLimiter, get_logger, log_event, normalise_whitespace, stable_id, to_utc

logger = get_logger("ingestion.sec")

EDGAR_BASE = "https://www.sec.gov"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"

# Item headings we care about, in filing order. Section-aware chunking uses these.
ITEM_PATTERN = re.compile(
    r"^\s*(item\s+(?:\d{1,2}[A-Z]?)\.?\s*[-–—]?\s*[A-Za-z][^\n]{0,80})$",
    re.IGNORECASE | re.MULTILINE,
)

HIGH_VALUE_SECTIONS = (
    "item 1a",  # risk factors
    "item 7",   # MD&A
    "item 7a",  # market risk
    "item 8",   # financial statements
)


class SECClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()
        self._limiter = RateLimiter(self._s.sec_rate_limit_per_sec)
        self._max_retries = getattr(self._s, "sec_max_retries", 3)
        self._timeout = getattr(self._s, "sec_timeout_seconds", 30.0)
        self._http = httpx.Client(
            headers={"User-Agent": self._s.sec_user_agent},
            timeout=self._timeout,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        if hasattr(self, "_http") and self._http and not self._http.is_closed:
            self._http.close()

    def __enter__(self) -> SECClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _get(self, url: str) -> httpx.Response:
        retries = 0
        backoff = 1.0

        while True:
            self._limiter.wait()
            try:
                resp = self._http.get(url)
                if resp.status_code == 429 or resp.status_code >= 500:
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp
            except (httpx.HTTPStatusError, httpx.TransportError, httpx.TimeoutException) as exc:
                retries += 1
                if retries > self._max_retries:
                    log_event(
                        logger,
                        logging.ERROR,
                        "sec_request_failed",
                        url=url,
                        retries=retries - 1,
                        error=str(exc),
                    )
                    raise

                wait_time = backoff
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    retry_after = exc.response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait_time = max(float(retry_after), backoff)
                        except ValueError:
                            pass

                log_event(
                    logger,
                    logging.WARNING,
                    "sec_request_retry",
                    url=url,
                    attempt=retries,
                    max_retries=self._max_retries,
                    wait_seconds=round(wait_time, 2),
                    error=str(exc),
                )
                time.sleep(wait_time)
                backoff *= 2.0

    def list_filings(
        self,
        cik: str,
        forms: tuple[str, ...] = ("10-K", "10-Q", "8-K"),
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent filing descriptors, newest first."""
        log_event(logger, logging.INFO, "sec_list_filings_start", cik=cik, forms=list(forms), limit=limit)
        url = SUBMISSIONS.format(cik=cik)
        data = self._get(url).json()
        recent = data["filings"]["recent"]
        rows: list[dict[str, Any]] = []
        for i, form in enumerate(recent["form"]):
            if form not in forms:
                continue
            accession = recent["accessionNumber"][i].replace("-", "")
            rows.append(
                {
                    "form": form,
                    "cik": str(int(cik)),
                    "company_name": data.get("name"),
                    "tickers": data.get("tickers", []),
                    "accession": recent["accessionNumber"][i],
                    "filing_date": recent["filingDate"][i],
                    "acceptance": recent.get("acceptanceDateTime", [None] * len(
                        recent["form"]
                    ))[i],
                    "period": recent.get("reportDate", [None] * len(recent["form"]))[i],
                    "url": (
                        f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/"
                        f"{accession}/{recent['primaryDocument'][i]}"
                    ),
                }
            )
            if len(rows) >= limit:
                break
        log_event(logger, logging.INFO, "sec_list_filings_done", cik=cik, found_count=len(rows))
        return rows

    def fetch(self, url: str) -> str:
        log_event(logger, logging.DEBUG, "sec_fetch_filing", url=url)
        return self._get(url).text


@register
class SECFilingParser:
    source_type = SourceType.SEC_FILING

    _FORM_MAP = {
        "10-K": DocType.TEN_K,
        "10-Q": DocType.TEN_Q,
        "8-K": DocType.EIGHT_K,
        "20-F": DocType.TWENTY_F,
        "40-F": DocType.FORTY_F,
        "6-K": DocType.SIX_K,
    }

    def parse(self, payload: bytes | str, **meta) -> RawDocument:
        html = payload.decode("utf-8", "ignore") if isinstance(payload, bytes) else payload
        text = self._html_to_text(html)
        sections = self._split_items(text)

        as_of = self._resolve_as_of(meta)
        url = meta.get("url")
        doc_meta = DocumentMeta(
            doc_id=stable_id(url or "", meta.get("accession", ""), len(text)),
            ticker=meta.get("ticker") or ((meta.get("tickers") or [None])[0]),
            cik=str(meta["cik"]) if meta.get("cik") else None,
            company_name=meta.get("company_name"),
            source_type=SourceType.SEC_FILING,
            doc_type=self._FORM_MAP.get(meta.get("form", ""), DocType.OTHER),
            source_url=url,
            source=meta.get("source") or "sec_edgar",
            country=meta.get("country") or "United States",
            exchange=meta.get("exchange"),
            as_of=as_of,
            fiscal_period_end=(
                datetime.fromisoformat(meta["period"]).date()
                if meta.get("period")
                else None
            ),
            extra={"accession": meta.get("accession"), "form": meta.get("form")},
        )
        return RawDocument(meta=doc_meta, text=text, sections=sections)

    @staticmethod
    def _resolve_as_of(meta: dict) -> datetime:
        """Acceptance timestamp if available, else filing date at market close."""
        if meta.get("acceptance"):
            return to_utc(meta["acceptance"])
        if meta.get("filing_date"):
            d = datetime.fromisoformat(meta["filing_date"])
            return to_utc(d.replace(hour=17, minute=30))  # ET close, conservative
        raise ValueError("SEC filing needs acceptance or filing_date for as_of")

    @staticmethod
    def _html_to_text(html: str) -> str:
        tree = HTMLParser(html)
        for tag in tree.css(
            "script, style, noscript, svg, table.hidden, [hidden], "
            "[style*='display:none'], [style*='display: none']"
        ):
            tag.decompose()
        # Strip inline-XBRL metadata blocks (often megabytes of hidden XML/taxonomy text).
        for node in list(tree.css("*")):
            if node.tag and node.tag.lower() in (
                "ix:header",
                "ix:hidden",
                "ix:resources",
                "ix:references",
            ):
                node.decompose()
        # keep table text -- financial statements live in tables
        text = tree.body.text(separator="\n") if tree.body else tree.text(separator="\n")
        return normalise_whitespace(text)

    @staticmethod
    def _split_items(text: str) -> dict[str, str]:
        """Split on `Item N.` headings. Falls back to a single section."""
        matches = list(ITEM_PATTERN.finditer(text))
        if len(matches) < 2:
            return {"body": text}

        sections: dict[str, str] = {}
        for i, m in enumerate(matches):
            label = normalise_whitespace(m.group(1)).rstrip(". ")
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end() : end].strip()
            if len(body) < 200:  # table-of-contents entry, not the real section
                continue
            # later occurrence wins: the TOC appears before the real content
            sections[label] = body
        return sections or {"body": text}


def is_high_value(section_label: str) -> bool:
    low = section_label.lower()
    return any(low.startswith(s) for s in HIGH_VALUE_SECTIONS)
