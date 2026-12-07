"""Prefect flows for scheduled ingestion and nightly revalidation.

Split deliberately: ingestion is idempotent and safe to retry; research spends
money and should not be re-run blindly on failure.
"""

from __future__ import annotations

from datetime import timedelta

from prefect import flow, get_run_logger, task

from alpha.pipeline import AlphaPipeline
from alpha.schemas import Direction, Signal, SignalType
from alpha.storage.repository import SignalRepository
from alpha.utils import utcnow

WATCHLIST: dict[str, str] = {
    # ticker -> CIK
    "AAPL": "320193",
    "MSFT": "789019",
    "NVDA": "1045810",
}


@task(retries=3, retry_delay_seconds=60)
def ingest_one(ticker: str, cik: str, limit: int = 2) -> int:
    pipeline = AlphaPipeline.build()
    stats = pipeline.ingest_sec(cik=cik, ticker=ticker, limit=limit)
    return stats.chunks_indexed


@task(retries=0)
def research_one(ticker: str, question: str) -> list[Signal]:
    pipeline = AlphaPipeline.build()
    return pipeline.research(question, ticker).signals


@flow(name="daily-ingest")
def daily_ingest() -> dict[str, int]:
    logger = get_run_logger()
    results = {}
    for ticker, cik in WATCHLIST.items():
        results[ticker] = ingest_one(ticker, cik)
        logger.info("indexed %s chunks for %s", results[ticker], ticker)
    return results


@flow(name="weekly-research")
def weekly_research(question: str = "What changed materially this quarter?") -> int:
    repo = SignalRepository()
    repo.create_all()
    total = 0
    for ticker in WATCHLIST:
        signals = research_one(ticker, question)
        total += repo.save_signals(signals)
    return total


@flow(name="nightly-revalidate")
def nightly_revalidate(lookback_days: int = 365) -> dict:
    """Re-backtest matured signals and refit the confidence calibrator."""
    from alpha.schemas import Signal as S

    pipeline = AlphaPipeline.build()
    repo = SignalRepository()
    since = utcnow() - timedelta(days=lookback_days)
    rows = repo.recent(since=since, limit=5000)

    signals = [
        S(
            signal_id=r.signal_id, ticker=r.ticker, signal_type=SignalType(r.signal_type),
            direction=Direction(r.direction), confidence=r.confidence, rationale=r.rationale,
            evidence=r.evidence, horizon_days=r.horizon_days,
            generated_at=r.generated_at, model_version=r.model_version,
        )
        for r in rows
    ]
    kept, report = pipeline.validate_and_filter(signals)
    repo.save_outcomes(report.outcomes)
    return {
        "evaluated": report.n_signals,
        "hit_rate": report.hit_rate,
        "ic": report.information_coefficient,
        "kept": len(kept),
    }
