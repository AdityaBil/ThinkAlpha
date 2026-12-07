"""Public non-US regulatory/exchange filing adapters and local document importer.

Every adapter preserves strict point-in-time provenance (`as_of` = public
announcement / acceptance timestamp, never reporting period-end), plus ticker,
source, document type, URL/identifier, country, and exchange.

Never fabricates missing filings: if a market lacks an open public regulatory
API or returns zero records, returns an empty list and logs cleanly, while
supporting local JSON/JSONL/PDF/TXT imports under `data/documents/`.
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import httpx
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from alpha.config import Settings, get_settings
from alpha.ingestion.pdf_report import PDFReportParser
from alpha.ingestion.sec import SECClient, SECFilingParser
from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType
from alpha.utils import RateLimiter, get_logger, normalise_whitespace, stable_id, to_utc
from alpha.validation.universe import UniverseAsset

logger = get_logger("ingestion.international")

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, application/xml;q=0.9, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@runtime_checkable
class PublicDocumentSource(Protocol):
    source_name: str

    def supports(self, asset: UniverseAsset) -> bool: ...
    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 40,
    ) -> list[RawDocument]: ...


def _make_doc(
    *,
    ticker: str,
    company_name: str | None,
    source_type: SourceType,
    doc_type: DocType,
    source: str,
    country: str,
    exchange: str,
    as_of: datetime,
    title: str,
    body: str,
    source_url: str | None = None,
    doc_id_seed: str | None = None,
    extra: dict[str, Any] | None = None,
) -> RawDocument:
    clean_body = normalise_whitespace(body) or normalise_whitespace(title)
    text = f"{title.strip()}\n\n{clean_body}".strip() if title.strip() and title.strip() not in clean_body else clean_body
    meta = DocumentMeta(
        doc_id=stable_id(ticker, source, doc_id_seed or source_url or title, as_of.isoformat()),
        ticker=ticker,
        company_name=company_name,
        source_type=source_type,
        doc_type=doc_type,
        source_url=source_url,
        source=source,
        country=country,
        exchange=exchange,
        as_of=to_utc(as_of),
        extra={"title": title, **(extra or {})},
    )
    return RawDocument(meta=meta, text=text, sections={"body": clean_body})


def _stratified_downsample(docs: list[RawDocument], max_docs: int) -> list[RawDocument]:
    """Select up to max_docs uniformly across chronological order, preserving start and end."""
    if max_docs <= 0:
        return []
    ordered = sorted(docs, key=lambda x: x.meta.as_of)
    if len(ordered) <= max_docs:
        return ordered
    if max_docs == 1:
        return [ordered[-1]]
    n = len(ordered)
    indices = [round(i * (n - 1) / (max_docs - 1)) for i in range(max_docs)]
    # Deduplicate any rounded collision while preserving order
    seen_idx: set[int] = set()
    picked: list[RawDocument] = []
    for idx in indices:
        if idx not in seen_idx:
            seen_idx.add(idx)
            picked.append(ordered[idx])
    return picked


def _uncovered_windows(
    docs: list[RawDocument],
    start_date: date,
    end_date: date,
    window_days: int = 120,
) -> list[tuple[date, date]]:
    """Return date windows inside [start_date, end_date] that currently contain zero docs."""
    doc_dates = [d.meta.as_of.date() for d in docs]
    missing: list[tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        win_end = min(end_date, cur + timedelta(days=window_days - 1))
        if not any(cur <= dt <= win_end for dt in doc_dates):
            missing.append((cur, win_end))
        cur = win_end + timedelta(days=1)
    return missing


class SECFilingAdapter:
    """Fetches SEC EDGAR 10-K/10-Q/8-K (US) and 20-F/40-F/6-K (foreign issuers)."""

    source_name = "sec_edgar"

    def __init__(self, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()
        self._parser = SECFilingParser()

    def supports(self, asset: UniverseAsset) -> bool:
        return bool(asset.sec_cik)

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 10,
    ) -> list[RawDocument]:
        if not asset.sec_cik:
            return []
        forms = ("10-K", "10-Q", "8-K") if asset.market == "US" else ("20-F", "40-F", "6-K")
        docs: list[RawDocument] = []
        with SECClient(self._s) as client:
            filings = client.list_filings(asset.sec_cik, forms=forms, limit=max(max_docs * 6, 40))
            in_range: list[dict[str, Any]] = []
            for desc in filings:
                fdate_str = desc.get("filing_date")
                if fdate_str:
                    fdate = date.fromisoformat(fdate_str[:10])
                    if fdate < start_date or fdate > end_date:
                        continue
                in_range.append(desc)

            in_range.sort(key=lambda d: d.get("filing_date") or "")
            if len(in_range) > max_docs > 1:
                n = len(in_range)
                idxs = sorted({round(i * (n - 1) / (max_docs - 1)) for i in range(max_docs)})
                selected = [in_range[i] for i in idxs]
            else:
                selected = in_range[:max_docs]

            for desc in selected:
                try:
                    html = client.fetch(desc["url"])
                    desc["ticker"] = asset.ticker
                    desc["source"] = self.source_name
                    desc["country"] = asset.country
                    desc["exchange"] = asset.exchange
                    docs.append(self._parser.parse(html, **desc))
                except Exception as exc:
                    logger.warning("SEC fetch failed for %s (%s): %s", asset.ticker, desc.get("url"), exc)
        return docs


class NSECorporateAdapter:
    """Fetches authentic NSE India corporate announcements (`an_dt` in IST -> UTC)."""

    source_name = "nse_india"
    _IST = ZoneInfo("Asia/Kolkata")
    _MATERIAL_KEYWORDS = (
        "result", "financial", "quarter", "annual", "dividend", "acquisition",
        "merger", "order", "guidance", "outlook", "board meeting", "press release",
        "investor", "earnings", "revenue", "profit", "credit rating", "expansion",
    )

    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout
        self._limiter = RateLimiter(3.0)
        self._cookies_ready = False
        self._client = httpx.Client(headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def _warmup(self) -> None:
        if self._cookies_ready:
            return
        try:
            self._client.get("https://www.nseindia.com/")
            self._client.get("https://www.nseindia.com/companies-listing/corporate-filings-announcements")
        except Exception:
            pass
        self._cookies_ready = True

    def supports(self, asset: UniverseAsset) -> bool:
        return asset.market == "India" and bool(asset.local_code or asset.ticker.endswith(".NS"))

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 35,
    ) -> list[RawDocument]:
        if not self.supports(asset):
            return []
        symbol = asset.local_code or asset.ticker.replace(".NS", "")
        encoded_sym = urllib.parse.quote(symbol, safe="")
        from_str = start_date.strftime("%d-%m-%Y")
        to_str = end_date.strftime("%d-%m-%Y")
        url = (
            "https://www.nseindia.com/api/corporate-announcements"
            f"?index=equities&symbol={encoded_sym}&from_date={from_str}&to_date={to_str}"
        )

        self._warmup()
        self._limiter.wait()
        try:
            resp = self._client.get(
                url,
                headers={
                    **BROWSER_HEADERS,
                    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                },
            )
            if resp.status_code in (401, 403):
                self._cookies_ready = False
                self._warmup()
                self._limiter.wait()
                resp = self._client.get(url)
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            logger.warning("NSE announcements failed for %s: %s", asset.ticker, exc)
            return []

        if not isinstance(rows, list):
            return []

        # Prioritize material announcements first, then spread across timeline
        material = [
            r for r in rows
            if any(k in f"{r.get('desc', '')} {r.get('attchmntText', '')}".lower() for k in self._MATERIAL_KEYWORDS)
        ]
        selected = material if len(material) >= min(max_docs, 10) else rows
        if len(selected) > max_docs > 1:
            n_sel = len(selected)
            idxs = sorted({round(i * (n_sel - 1) / (max_docs - 1)) for i in range(max_docs)})
            sampled = [selected[i] for i in idxs]
        else:
            sampled = selected[:max_docs]

        docs: list[RawDocument] = []
        for r in sampled:
            raw_dt = (r.get("an_dt") or r.get("exchdisstime") or "").strip()
            as_of = self._parse_nse_dt(raw_dt)
            if as_of is None:
                continue
            subject = (r.get("desc") or "Corporate Announcement").strip()
            summary = (r.get("attchmntText") or "").strip()
            att_url = (r.get("attchmntFile") or "").strip() or None
            body = f"Subject: {subject}\nDetails: {summary}"
            docs.append(
                _make_doc(
                    ticker=asset.ticker,
                    company_name=asset.name or r.get("sm_name"),
                    source_type=SourceType.EXCHANGE_FILING,
                    doc_type=DocType.CORPORATE_ANNOUNCEMENT,
                    source=self.source_name,
                    country=asset.country,
                    exchange=asset.exchange,
                    as_of=as_of,
                    title=subject,
                    body=body,
                    source_url=att_url or "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                    doc_id_seed=f"{raw_dt}:{subject}:{att_url or ''}",
                    extra={"nse_symbol": symbol, "seq_id": r.get("seq_id")},
                )
            )
        return docs

    @classmethod
    def _parse_nse_dt(cls, value: str) -> datetime | None:
        for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%m-%Y %H:%M:%S"):
            try:
                naive = datetime.strptime(value, fmt)
                return naive.replace(tzinfo=cls._IST).astimezone(UTC)
            except ValueError:
                continue
        return None


class InvestegateRNSAdapter:
    """Fetches UK London Stock Exchange RNS announcements via Investegate."""

    source_name = "investegate_rns"
    _LONDON = ZoneInfo("Europe/London")

    def __init__(self, timeout: float = 12.0) -> None:
        self._limiter = RateLimiter(3.0)
        self._client = httpx.Client(headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def supports(self, asset: UniverseAsset) -> bool:
        return asset.market == "UK" and asset.ticker.endswith(".L")

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 35,
        max_pages: int = 12,
    ) -> list[RawDocument]:
        if not self.supports(asset):
            return []
        code = (asset.local_code or asset.ticker.replace(".L", "")).strip()
        candidates = [code, f"{code}."] if len(code) <= 2 and not code.endswith(".") else [code]

        docs: list[RawDocument] = []
        active_slug: str | None = None
        collect_cap = max(max_docs * 2, 40)

        for page in range(1, max_pages + 1):
            slugs = [active_slug] if active_slug else candidates
            html_text = ""
            for slug in slugs:
                self._limiter.wait()
                try:
                    resp = self._client.get(f"https://www.investegate.co.uk/company/{slug}?page={page}")
                    if resp.status_code == 200 and "/announcement/" in resp.text:
                        html_text = resp.text
                        active_slug = slug
                        break
                except Exception:
                    continue
            if not html_text:
                break

            tree = HTMLParser(html_text)
            rows = tree.css("tr")
            reached_before_start = False
            for tr in rows:
                tds = [td.text(strip=True) for td in tr.css("td")]
                if len(tds) < 4:
                    continue
                date_str, time_str, source_tag, headline = tds[0], tds[1], tds[2], tds[3]
                as_of = self._parse_uk_dt(date_str, time_str)
                if as_of is None:
                    continue
                if as_of.date() < start_date:
                    reached_before_start = True
                    continue
                if as_of.date() > end_date:
                    continue

                link_node = tr.css_first("a[href*='/announcement/']")
                href = link_node.attributes.get("href") if link_node else None
                body = f"[{source_tag}] {headline}"
                # Fetch full RNS text for key financial updates
                if href and len(docs) < 8 and any(
                    k in headline.lower()
                    for k in ("result", "trading", "quarter", "interim", "annual", "outlook", "acquisition")
                ):
                    full = self._fetch_rns_body(href)
                    if full:
                        body = full

                docs.append(
                    _make_doc(
                        ticker=asset.ticker,
                        company_name=asset.name,
                        source_type=SourceType.EXCHANGE_FILING,
                        doc_type=DocType.RNS_ANNOUNCEMENT,
                        source=self.source_name,
                        country=asset.country,
                        exchange=asset.exchange,
                        as_of=as_of,
                        title=headline,
                        body=body,
                        source_url=href,
                        doc_id_seed=f"{href or headline}:{as_of.isoformat()}",
                        extra={"rns_source": source_tag},
                    )
                )
                if len(docs) >= collect_cap:
                    break

            if len(docs) >= collect_cap or reached_before_start:
                break

        return _stratified_downsample(docs, max_docs)

    def _fetch_rns_body(self, url: str) -> str | None:
        self._limiter.wait()
        try:
            r = self._client.get(url)
            if r.status_code != 200:
                return None
            tree = HTMLParser(r.text)
            for tag in tree.css("script, style, nav, header, footer"):
                tag.decompose()
            container = tree.css_first("#announcementContent, .announcement-body, main, article")
            text = (container.text(separator="\n") if container else tree.body.text(separator="\n")) if tree.body else ""
            cleaned = normalise_whitespace(text)
            return cleaned[:8000] if len(cleaned) > 80 else None
        except Exception:
            return None

    @classmethod
    def _parse_uk_dt(cls, date_str: str, time_str: str) -> datetime | None:
        combined = f"{date_str.strip()} {time_str.strip()}"
        for fmt in ("%d %b %Y %I:%M %p", "%d %b %Y %H:%M", "%d %B %Y %I:%M %p"):
            try:
                naive = datetime.strptime(combined, fmt)
                return naive.replace(tzinfo=cls._LONDON).astimezone(UTC)
            except ValueError:
                continue
        return None


class ASXAnnouncementAdapter:
    """Fetches official Australian Securities Exchange announcements."""

    source_name = "asx_announcements"

    def __init__(self, timeout: float = 12.0) -> None:
        self._limiter = RateLimiter(3.0)
        self._client = httpx.Client(headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def supports(self, asset: UniverseAsset) -> bool:
        return asset.market == "Australia" and asset.ticker.endswith(".AX")

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 35,
    ) -> list[RawDocument]:
        if not self.supports(asset):
            return []
        code = asset.local_code or asset.ticker.replace(".AX", "")
        fetch_count = min(100, max(50, max_docs * 2))
        url = f"https://asx.api.markitdigital.com/asx-research/1.0/companies/{code}/announcements?count={fetch_count}"
        self._limiter.wait()
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            items = resp.json().get("data", {}).get("items", [])
        except Exception as exc:
            logger.warning("ASX announcements failed for %s: %s", asset.ticker, exc)
            return []

        docs: list[RawDocument] = []
        for item in items:
            raw_dt = item.get("date")
            if not raw_dt:
                continue
            as_of = to_utc(raw_dt)
            if as_of.date() < start_date or as_of.date() > end_date:
                continue
            headline = str(item.get("headline") or "").strip()
            ann_type = str(item.get("announcementType") or "ANNOUNCEMENT").strip()
            doc_key = str(item.get("documentKey") or "")
            doc_url = (
                f"https://announcements.asx.com.au/asxpdf/{doc_key}.pdf"
                if doc_key
                else None
            )
            docs.append(
                _make_doc(
                    ticker=asset.ticker,
                    company_name=asset.name,
                    source_type=SourceType.EXCHANGE_FILING,
                    doc_type=DocType.CORPORATE_ANNOUNCEMENT,
                    source=self.source_name,
                    country=asset.country,
                    exchange=asset.exchange,
                    as_of=as_of,
                    title=headline,
                    body=f"[{ann_type}] {headline} (price_sensitive={item.get('isPriceSensitive')})",
                    source_url=doc_url,
                    doc_id_seed=doc_key or f"{raw_dt}:{headline}",
                    extra={"announcement_type": ann_type, "price_sensitive": item.get("isPriceSensitive")},
                )
            )
        return _stratified_downsample(docs, max_docs)


class HKEXAnnouncementAdapter:
    """Fetches official Hong Kong Stock Exchange (HKEXnews) filings."""

    source_name = "hkexnews"
    _HKT = ZoneInfo("Asia/Hong_Kong")

    def __init__(self, timeout: float = 15.0) -> None:
        self._limiter = RateLimiter(2.0)
        self._client = httpx.Client(headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def supports(self, asset: UniverseAsset) -> bool:
        return asset.market == "Hong Kong" and asset.ticker.endswith(".HK")

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 30,
    ) -> list[RawDocument]:
        if not self.supports(asset):
            return []
        code = (asset.local_code or asset.ticker.replace(".HK", "")).zfill(5)
        stock_id = self._resolve_stock_id(code)
        if not stock_id:
            return []

        url = (
            "https://www1.hkexnews.hk/search/titleSearchServlet.do"
            f"?sortDir=0&sortByOptions=DateTime&category=0&market=SEHK&stockId={stock_id}"
            f"&documentType=-1&fromDate={start_date:%Y%m%d}&toDate={end_date:%Y%m%d}"
            f"&title=&searchType=0&t1code=-2&t2Gcode=-2&t2code=-2&rowRange={max_docs}&lang=E"
        )
        self._limiter.wait()
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            raw_res = payload.get("result")
            items = json.loads(raw_res) if isinstance(raw_res, str) and raw_res not in ("null", "") else []
        except Exception as exc:
            logger.warning("HKEX search failed for %s: %s", asset.ticker, exc)
            return []

        docs: list[RawDocument] = []
        for it in items:
            raw_dt = str(it.get("DATE_TIME") or "").strip()
            as_of = self._parse_hk_dt(raw_dt)
            if as_of is None:
                continue
            title = str(it.get("TITLE") or "").strip()
            cat = str(it.get("LONG_TEXT") or "").strip()
            link = it.get("FILE_LINK")
            full_url = f"https://www1.hkexnews.hk{link}" if link and str(link).startswith("/") else link
            docs.append(
                _make_doc(
                    ticker=asset.ticker,
                    company_name=asset.name,
                    source_type=SourceType.EXCHANGE_FILING,
                    doc_type=DocType.CORPORATE_ANNOUNCEMENT,
                    source=self.source_name,
                    country=asset.country,
                    exchange=asset.exchange,
                    as_of=as_of,
                    title=title,
                    body=f"[{cat}] {title}" if cat else title,
                    source_url=full_url,
                    doc_id_seed=str(it.get("NEWS_ID") or f"{raw_dt}:{title}"),
                    extra={"stock_id": stock_id, "category": cat},
                )
            )
        return docs

    def _resolve_stock_id(self, padded_code: str) -> str | None:
        self._limiter.wait()
        try:
            r = self._client.get(
                f"https://www1.hkexnews.hk/search/prefix.do?&lang=EN&type=A&name={padded_code}&market=SEHK"
            )
            m = re.search(r'"stockId"\s*:\s*(\d+)', r.text)
            return m.group(1) if m else None
        except Exception:
            return None

    @classmethod
    def _parse_hk_dt(cls, value: str) -> datetime | None:
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"):
            try:
                naive = datetime.strptime(value, fmt)
                return naive.replace(tzinfo=cls._HKT).astimezone(UTC)
            except ValueError:
                continue
        return None


class TMXDisclosureAdapter:
    """Fetches TSX corporate news & earnings disclosures via TMX Money GraphQL."""

    source_name = "tmx_money"
    _QUERY = (
        "query getNewsForSymbol($symbol: String!, $locale: String!, $page: Int!, $limit: Int!) { "
        "getNewsForSymbol(symbol: $symbol, locale: $locale, page: $page, limit: $limit) "
        "{ newsid headline datetime source } }"
    )

    def __init__(self, timeout: float = 12.0) -> None:
        self._limiter = RateLimiter(3.0)
        self._client = httpx.Client(
            headers={**BROWSER_HEADERS, "Content-Type": "application/json", "Referer": "https://money.tmx.com/"},
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def supports(self, asset: UniverseAsset) -> bool:
        return asset.market == "Canada" and asset.ticker.endswith(".TO")

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 35,
        max_pages: int = 6,
    ) -> list[RawDocument]:
        if not self.supports(asset):
            return []
        symbol = asset.local_code or asset.ticker.replace(".TO", "")
        docs: list[RawDocument] = []
        seen_ids: set[str] = set()
        collect_cap = max(max_docs * 2, 60)

        for page in range(1, max_pages + 1):
            self._limiter.wait()
            try:
                resp = self._client.post(
                    "https://app-money.tmx.com/graphql",
                    json={
                        "operationName": "getNewsForSymbol",
                        "variables": {"symbol": symbol, "locale": "en", "page": page, "limit": 50},
                        "query": self._QUERY,
                    },
                )
                resp.raise_for_status()
                items = resp.json().get("data", {}).get("getNewsForSymbol") or []
            except Exception as exc:
                logger.warning("TMX disclosures failed for %s (page=%d): %s", asset.ticker, page, exc)
                break

            if not items:
                break

            reached_before_start = False
            for it in items:
                raw_dt = it.get("datetime")
                if not raw_dt:
                    continue
                as_of = to_utc(raw_dt)
                if as_of.date() < start_date:
                    reached_before_start = True
                    continue
                if as_of.date() > end_date:
                    continue
                headline = str(it.get("headline") or "").strip()
                src = str(it.get("source") or "TMX").strip()
                nid = str(it.get("newsid") or "")
                dedup_key = nid or f"{raw_dt}:{headline}"
                if dedup_key in seen_ids:
                    continue
                seen_ids.add(dedup_key)
                docs.append(
                    _make_doc(
                        ticker=asset.ticker,
                        company_name=asset.name,
                        source_type=SourceType.EXCHANGE_FILING,
                        doc_type=DocType.CORPORATE_ANNOUNCEMENT,
                        source=self.source_name,
                        country=asset.country,
                        exchange=asset.exchange,
                        as_of=as_of,
                        title=headline,
                        body=f"[{src}] {headline}",
                        source_url=f"https://money.tmx.com/en/quote/{symbol}/news/{nid}" if nid else None,
                        doc_id_seed=dedup_key,
                        extra={"wire_source": src},
                    )
                )
                if len(docs) >= collect_cap:
                    break

            if len(docs) >= collect_cap or reached_before_start or len(items) < 50:
                break

        return _stratified_downsample(docs, max_docs)


class PublicDisclosureNewsAdapter:
    """Historical financial-disclosure RSS adapter (Google News RSS + Yahoo Finance RSS).

    Used across markets lacking unauthenticated full-text statutory APIs (Europe,
    Japan, Singapore) and to fill historical periods between discrete filings,
    stepping through quarterly date windows with exact publication timestamps.
    """

    source_name = "public_financial_rss"

    def __init__(self, timeout: float = 12.0) -> None:
        self._limiter = RateLimiter(3.0)
        self._client = httpx.Client(headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def supports(self, asset: UniverseAsset) -> bool:
        return True

    def fetch_documents(
        self,
        asset: UniverseAsset,
        *,
        start_date: date,
        end_date: date,
        max_docs: int = 60,
        window_days: int = 90,
        windows: list[tuple[date, date]] | None = None,
    ) -> list[RawDocument]:
        query_name = self._clean_company_query(asset.name or asset.ticker)
        if windows is None:
            windows = []
            cur = start_date
            while cur <= end_date:
                win_end = min(end_date, cur + timedelta(days=window_days))
                windows.append((cur, win_end))
                cur = win_end + timedelta(days=1)

        per_window = max(3, math.ceil(max_docs / max(len(windows), 1)))
        docs: list[RawDocument] = []
        seen_titles: set[str] = set()

        for w_start, w_end in windows:
            added_in_win = 0
            query_templates = (
                f'"{query_name}" (earnings OR results OR guidance OR revenue OR outlook) '
                f"after:{w_start.isoformat()} before:{w_end.isoformat()}",
                f'"{query_name}" (profit OR financial OR quarter OR shares OR sales) '
                f"after:{w_start.isoformat()} before:{w_end.isoformat()}",
            )
            for q_raw in query_templates:
                if added_in_win >= per_window:
                    break
                q = urllib.parse.quote(q_raw)
                url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
                self._limiter.wait()
                try:
                    resp = self._client.get(url)
                    if resp.status_code != 200:
                        continue
                    root = ET.fromstring(resp.text)
                    items = root.findall("./channel/item")
                except Exception as exc:
                    logger.debug("RSS fetch error for %s: %s", asset.ticker, exc)
                    continue

                for it in items:
                    pub_raw = it.findtext("pubDate") or ""
                    title = (it.findtext("title") or "").strip()
                    link = (it.findtext("link") or "").strip() or None
                    src_el = it.find("source")
                    publisher = (src_el.text or "").strip() if src_el is not None else None
                    if not pub_raw or not title:
                        continue
                    try:
                        as_of = parsedate_to_datetime(pub_raw).astimezone(UTC)
                    except Exception:
                        continue
                    if as_of.date() < start_date or as_of.date() > end_date:
                        continue
                    norm_title = title.lower()
                    if norm_title in seen_titles:
                        continue
                    seen_titles.add(norm_title)

                    docs.append(
                        _make_doc(
                            ticker=asset.ticker,
                            company_name=asset.name,
                            source_type=SourceType.NEWS,
                            doc_type=DocType.NEWS_ARTICLE,
                            source=self.source_name,
                            country=asset.country,
                            exchange=asset.exchange,
                            as_of=as_of,
                            title=title,
                            body=f"{title}" + (f" (Publisher: {publisher})" if publisher else ""),
                            source_url=link,
                            doc_id_seed=f"{title}:{as_of.isoformat()}",
                            extra={"publisher": publisher, "window": f"{w_start}..{w_end}"},
                        )
                    )
                    added_in_win += 1
                    if added_in_win >= per_window:
                        break
                if added_in_win >= 2:
                    break

        # Also pull recent Yahoo Finance RSS items if coverage is light or recent tail is sparse
        recent_cutoff = end_date - timedelta(days=90)
        recent_count = sum(1 for d in docs if d.meta.as_of.date() >= recent_cutoff)
        if len(docs) < max_docs or recent_count < 2:
            self._limiter.wait()
            try:
                yf_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(asset.primary_symbol)}&region=US&lang=en-US"
                yr = self._client.get(yf_url)
                if yr.status_code == 200 and "<item>" in yr.text:
                    yroot = ET.fromstring(yr.text)
                    for it in yroot.findall("./channel/item"):
                        pub_raw = it.findtext("pubDate") or ""
                        title = (it.findtext("title") or "").strip()
                        desc = (it.findtext("description") or "").strip()
                        link = (it.findtext("link") or "").strip() or None
                        if not pub_raw or not title or title.lower() in seen_titles:
                            continue
                        try:
                            as_of = parsedate_to_datetime(pub_raw).astimezone(UTC)
                        except Exception:
                            continue
                        if as_of.date() < start_date or as_of.date() > end_date:
                            continue
                        seen_titles.add(title.lower())
                        docs.append(
                            _make_doc(
                                ticker=asset.ticker,
                                company_name=asset.name,
                                source_type=SourceType.NEWS,
                                doc_type=DocType.NEWS_ARTICLE,
                                source="yahoo_finance_rss",
                                country=asset.country,
                                exchange=asset.exchange,
                                as_of=as_of,
                                title=title,
                                body=desc or title,
                                source_url=link,
                                doc_id_seed=f"{title}:{as_of.isoformat()}",
                            )
                        )
            except Exception:
                pass

        return _stratified_downsample(docs, max_docs)

    @staticmethod
    def _clean_company_query(name: str) -> str:
        cleaned = re.sub(
            r"\b(Limited|Ltd\.?|Inc\.?|Corporation|Corp\.?|PLC|plc|SE|S\.A\.|S\.E\.|N\.V\.|"
            r"AG|Aktiengesellschaft|Holdings|Group|Company|Co\.|S\.p\.A\.|SA|AB)\b",
            "",
            name,
            flags=re.IGNORECASE,
        )
        cleaned = " ".join(cleaned.replace(",", " ").split())
        # Keep concise core name (first 3 tokens) for reliable search matching
        tokens = cleaned.split()[:3]
        return " ".join(tokens) or name


class LocalDocumentImporter:
    """Import user-provided historical filings from a documented folder/JSON interface.

    Supported layouts under `documents_dir`:
    - `documents_dir/manifest.jsonl`: JSON lines, each with `ticker`, `as_of`, and `text` or `file_path`
    - `documents_dir/<TICKER>/*.json`: JSON object or list with `as_of` and `text`
    - `documents_dir/<TICKER>/*.pdf` or `*.txt` paired with a `<filename>.meta.json` containing `as_of`
    """

    source_name = "local_import"

    def __init__(self, documents_dir: Path) -> None:
        self.documents_dir = Path(documents_dir)
        self._pdf_parser = PDFReportParser()

    def load_for_asset(self, asset: UniverseAsset) -> list[RawDocument]:
        if not self.documents_dir.is_dir():
            return []
        docs: list[RawDocument] = []

        manifest_path = self.documents_dir / "manifest.jsonl"
        if manifest_path.is_file():
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("ticker", "")).upper() != asset.ticker.upper():
                    continue
                docs.append(self._row_to_doc(row, asset))

        ticker_dir = self.documents_dir / asset.ticker
        if ticker_dir.is_dir():
            for path in sorted(ticker_dir.iterdir()):
                if path.suffix.lower() == ".json" and not path.name.endswith(".meta.json"):
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    rows = payload if isinstance(payload, list) else [payload]
                    for row in rows:
                        docs.append(self._row_to_doc(row, asset, base_dir=ticker_dir))
                elif path.suffix.lower() in (".pdf", ".txt"):
                    meta_file = path.with_suffix(path.suffix + ".meta.json")
                    if not meta_file.is_file():
                        raise ValueError(
                            f"Local document {path} requires sidecar {meta_file.name} with explicit as_of timestamp."
                        )
                    row = json.loads(meta_file.read_text(encoding="utf-8"))
                    row["file_path"] = str(path)
                    docs.append(self._row_to_doc(row, asset, base_dir=ticker_dir))

        return docs

    def _row_to_doc(
        self, row: dict[str, Any], asset: UniverseAsset, base_dir: Path | None = None
    ) -> RawDocument:
        raw_as_of = row.get("as_of") or row.get("published_at")
        if not raw_as_of:
            raise ValueError(f"Imported document for {asset.ticker} missing required as_of timestamp")
        as_of = to_utc(raw_as_of)

        text = str(row.get("text") or "")
        if not text and row.get("file_path"):
            fpath = Path(row["file_path"])
            if not fpath.is_absolute() and base_dir is not None:
                fpath = base_dir / fpath
            if fpath.suffix.lower() == ".pdf":
                parsed = self._pdf_parser.parse(
                    fpath.read_bytes(),
                    as_of=as_of,
                    ticker=asset.ticker,
                    company_name=asset.name,
                    url=row.get("source_url") or str(fpath),
                    title=row.get("title") or fpath.name,
                )
                text = parsed.text
            else:
                text = fpath.read_text(encoding="utf-8", errors="ignore")

        if not text.strip():
            raise ValueError(f"Imported document for {asset.ticker} has empty text")

        raw_stype = str(row.get("source_type") or "regulatory_disclosure")
        raw_dtype = str(row.get("doc_type") or "corporate_announcement")
        stype = SourceType(raw_stype) if raw_stype in {e.value for e in SourceType} else SourceType.REGULATORY_DISCLOSURE
        dtype = DocType(raw_dtype) if raw_dtype in {e.value for e in DocType} else DocType.OTHER

        return _make_doc(
            ticker=asset.ticker,
            company_name=asset.name,
            source_type=stype,
            doc_type=dtype,
            source=str(row.get("source") or self.source_name),
            country=str(row.get("country") or asset.country),
            exchange=str(row.get("exchange") or asset.exchange),
            as_of=as_of,
            title=str(row.get("title") or f"{asset.ticker} disclosure"),
            body=text,
            source_url=row.get("source_url"),
            doc_id_seed=row.get("doc_id"),
            extra=row.get("extra"),
        )


def fetch_documents_for_asset(
    asset: UniverseAsset,
    *,
    start_date: date,
    end_date: date,
    settings: Settings | None = None,
    sec_adapter: SECFilingAdapter | None = None,
    nse_adapter: NSECorporateAdapter | None = None,
    uk_adapter: InvestegateRNSAdapter | None = None,
    asx_adapter: ASXAnnouncementAdapter | None = None,
    hkex_adapter: HKEXAnnouncementAdapter | None = None,
    tmx_adapter: TMXDisclosureAdapter | None = None,
    rss_adapter: PublicDisclosureNewsAdapter | None = None,
    local_importer: LocalDocumentImporter | None = None,
    max_docs_per_asset: int = 60,
) -> tuple[list[RawDocument], list[str]]:
    """Fetch all authentic historical documents for one asset without fabricating data."""
    s = settings or get_settings()
    docs: list[RawDocument] = []
    sources_used: list[str] = []

    if local_importer is not None:
        local_docs = [
            d for d in local_importer.load_for_asset(asset)
            if start_date <= d.meta.as_of.date() <= end_date
        ]
        if local_docs:
            docs.extend(local_docs)
            sources_used.append("local_import")

    if sec_adapter is not None and sec_adapter.supports(asset):
        sec_docs = sec_adapter.fetch_documents(
            asset,
            start_date=start_date,
            end_date=end_date,
            max_docs=min(10, max_docs_per_asset) if asset.market == "US" else min(6, max_docs_per_asset),
        )
        if sec_docs:
            docs.extend(sec_docs)
            sources_used.append("sec_edgar")

    if nse_adapter is not None and nse_adapter.supports(asset):
        nse_docs = nse_adapter.fetch_documents(
            asset, start_date=start_date, end_date=end_date, max_docs=max_docs_per_asset
        )
        if nse_docs:
            docs.extend(nse_docs)
            sources_used.append("nse_india")

    if uk_adapter is not None and uk_adapter.supports(asset):
        uk_docs = uk_adapter.fetch_documents(
            asset, start_date=start_date, end_date=end_date, max_docs=min(30, max_docs_per_asset)
        )
        if uk_docs:
            docs.extend(uk_docs)
            sources_used.append("investegate_rns")

    if asx_adapter is not None and asx_adapter.supports(asset):
        asx_docs = asx_adapter.fetch_documents(
            asset, start_date=start_date, end_date=end_date, max_docs=min(30, max_docs_per_asset)
        )
        if asx_docs:
            docs.extend(asx_docs)
            sources_used.append("asx_announcements")

    if hkex_adapter is not None and hkex_adapter.supports(asset):
        hk_docs = hkex_adapter.fetch_documents(
            asset, start_date=start_date, end_date=end_date, max_docs=min(35, max_docs_per_asset)
        )
        if hk_docs:
            docs.extend(hk_docs)
            sources_used.append("hkexnews")

    if tmx_adapter is not None and tmx_adapter.supports(asset):
        tmx_docs = tmx_adapter.fetch_documents(
            asset, start_date=start_date, end_date=end_date, max_docs=min(35, max_docs_per_asset)
        )
        if tmx_docs:
            docs.extend(tmx_docs)
            sources_used.append("tmx_money")

    # Supplement with historical financial disclosure RSS across uncovered date windows
    # when primary regulatory feeds are absent, sparse, or cover only recent months.
    missing_windows = _uncovered_windows(docs, start_date, end_date, window_days=120)
    if rss_adapter is not None and (len(docs) < 12 or missing_windows):
        if len(docs) < 12:
            needed = max(24, max_docs_per_asset - len(docs))
            rss_docs = rss_adapter.fetch_documents(
                asset, start_date=start_date, end_date=end_date, max_docs=needed
            )
        else:
            needed = max(len(missing_windows) * 4, min(36, max_docs_per_asset - len(docs)))
            rss_docs = rss_adapter.fetch_documents(
                asset,
                start_date=start_date,
                end_date=end_date,
                max_docs=max(12, needed),
                windows=missing_windows,
            )
        if rss_docs:
            docs.extend(rss_docs)
            sources_used.append("public_financial_rss")

    # Deduplicate by doc_id preserving chronological order
    seen: set[str] = set()
    unique: list[RawDocument] = []
    for d in sorted(docs, key=lambda x: x.meta.as_of):
        if d.meta.doc_id in seen:
            continue
        seen.add(d.meta.doc_id)
        unique.append(d)

    # Ensure deterministic upper bound while preserving full-span temporal coverage
    if len(unique) > max_docs_per_asset:
        unique = _stratified_downsample(unique, max_docs_per_asset)

    _ = s  # reserved for settings hooks
    return unique, sources_used
