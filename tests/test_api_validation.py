from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from alpha.api.main import IngestSECRequest, ResearchRequest, app
from alpha.ingestion.pdf_report import PDFReportParser
from alpha.schemas import (
    Direction,
    Evidence,
    Signal,
    SignalType,
)
from alpha.utils import to_utc, utcnow


def test_research_request_validation():
    # Empty question rejected
    with pytest.raises(ValidationError):
        ResearchRequest(question="")

    # Whitespace question rejected
    with pytest.raises(ValidationError):
        ResearchRequest(question="   ")

    # Short question (< 3 chars) rejected
    with pytest.raises(ValidationError):
        ResearchRequest(question="hi")

    # Valid question succeeds and is stripped
    req = ResearchRequest(question="  What are Apple's service margins?  ", ticker="aapl")
    assert req.question == "What are Apple's service margins?"
    assert req.ticker == "AAPL"

    # Invalid ticker format rejected
    with pytest.raises(ValidationError):
        ResearchRequest(question="Valid question here", ticker="INVALID$$$")


def test_ingest_sec_request_validation():
    # CIK normalized to 10 digits
    req = IngestSECRequest(cik="320193", ticker="aapl")
    assert req.cik == "0000320193"
    assert req.ticker == "AAPL"

    # Non-numeric CIK rejected
    with pytest.raises(ValidationError):
        IngestSECRequest(cik="invalid_cik")


def test_timezone_aware_utc_standardization():
    # utcnow is timezone-aware UTC
    now = utcnow()
    assert now.tzinfo is not None
    assert now.tzinfo == UTC

    # Naive datetime normalized to UTC
    naive = datetime(2024, 6, 1, 12, 0, 0)
    aware = to_utc(naive)
    assert aware.tzinfo == UTC
    assert aware.hour == 12

    # ISO string with Z normalized to UTC
    from_z = to_utc("2024-06-01T12:00:00Z")
    assert from_z.tzinfo == UTC

    # ISO string with offset converted to UTC
    from_offset = to_utc("2024-06-01T17:30:00+05:30")
    assert from_offset.tzinfo == UTC
    assert from_offset.hour == 12

    # Evidence and Signal timestamps are strictly aware UTC
    ev = Evidence(chunk_id="c1", doc_id="d1", quote="test", as_of=naive)
    assert ev.as_of.tzinfo == UTC

    sig = Signal(
        signal_id="s1",
        ticker="AAPL",
        signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG,
        confidence=0.8,
        rationale="Strong margins",
        evidence=[ev],
        generated_at=naive + timedelta(hours=1),
    )
    assert sig.generated_at.tzinfo == UTC
    sig.assert_point_in_time()


def test_pdf_report_requires_explicit_timestamp():
    parser = PDFReportParser()
    # Missing as_of and published_at must raise ValueError to prevent lookahead bias
    with pytest.raises(ValueError, match="explicit as_of or published_at"):
        parser.parse("Sample analyst report content without timestamp")


def test_signals_confidence_filter_zero_confidence():
    client = TestClient(app)
    # Test health check returns ok and valid ISO timestamp
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "as_of" in data

    # Test backtest endpoint validates point-in-time
    now = utcnow()
    bad_signal = {
        "signal_id": "bad_sig",
        "ticker": "AAPL",
        "signal_type": "fundamental_trend",
        "direction": "long",
        "confidence": 0.8,
        "rationale": "lookahead bug",
        "evidence": [
            {
                "chunk_id": "c1",
                "doc_id": "d1",
                "quote": "future evidence",
                "as_of": (now + timedelta(days=1)).isoformat(),
            }
        ],
        "horizon_days": 21,
        "generated_at": now.isoformat(),
        "model_version": "v1",
    }
    # Should fail validation (assert_point_in_time) with 422
    bt_resp = client.post("/backtest", json=[bad_signal])
    assert bt_resp.status_code == 422
    assert "Point-in-time validation failed" in bt_resp.text


def test_ingest_routes_international_and_rejects_unknown_ticker(monkeypatch):
    from datetime import UTC, datetime

    import alpha.api.main as api_main
    from alpha.knowledge.builder import IndexStats
    from alpha.schemas import DocType, DocumentMeta, RawDocument, SourceType

    # Empty CIK is valid when ticker is provided; neither still fails validation
    req_sbin = IngestSECRequest(cik="", ticker="sbin")
    assert req_sbin.cik == ""
    assert req_sbin.ticker == "SBIN"
    with pytest.raises(ValidationError):
        IngestSECRequest(cik="", ticker=None)

    assert api_main._find_universe_asset("SBIN").ticker == "SBIN.NS"

    fake_doc = RawDocument(
        meta=DocumentMeta(
            doc_id="sbin_doc_1",
            ticker="SBIN.NS",
            company_name="State Bank of India",
            source_type=SourceType.EXCHANGE_FILING,
            doc_type=DocType.CORPORATE_ANNOUNCEMENT,
            source="nse_india",
            country="India",
            exchange="NSE",
            as_of=datetime(2025, 11, 1, tzinfo=UTC),
        ),
        text="State Bank of India reported healthy NIM expansion and lower slippages.",
    )
    monkeypatch.setattr(
        api_main,
        "fetch_documents_for_asset",
        lambda asset, **kwargs: ([fake_doc], ["nse_india"]),
    )
    indexed_tickers: list[str | None] = []

    def _fake_index(docs, build_graph=True):
        indexed_tickers.extend(d.meta.ticker for d in docs)
        return IndexStats(chunks_indexed=2, nodes=1, edges=1)

    monkeypatch.setattr(api_main.pipeline, "index", _fake_index)

    client = TestClient(app)
    resp = client.post(
        "/ingest/sec",
        json={"cik": "0000320193", "ticker": "SBIN", "limit": 2, "build_graph": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["chunks_indexed"] == 2
    assert body["source"] == "nse_india"
    assert indexed_tickers == ["SBIN"]

    monkeypatch.setattr(api_main, "_lookup_sec_cik_by_ticker", lambda t, s: None)
    unknown_resp = client.post(
        "/ingest/sec",
        json={"cik": "0000320193", "ticker": "NO_SUCH", "limit": 1, "build_graph": False},
    )
    # Invalid character '_' is rejected at validation; valid unknown returns 404
    assert unknown_resp.status_code == 422
    unknown_valid = client.post(
        "/ingest/sec",
        json={"cik": "0000320193", "ticker": "ZZZZZZ", "limit": 1, "build_graph": False},
    )
    assert unknown_valid.status_code == 404
    assert "ZZZZZZ" in unknown_valid.json()["detail"]
