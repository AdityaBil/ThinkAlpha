"""Tests for Phase 5: Durable jobs and signal persistence."""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from alpha.api.main import app
from alpha.schemas import Direction, Evidence, Signal, SignalType
from alpha.storage.models import Base
from alpha.storage.repository import JobRepository, SignalRepository
from alpha.utils import to_utc


def test_job_repository_crud_and_idempotency(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs_test.db'}")
    repo = JobRepository(engine=engine)

    # 1. Create job
    job, created = repo.create_job(
        question="What are AAPL supply risks?",
        ticker="AAPL",
        idempotency_key="req-12345",
    )
    assert created is True
    assert job.status == "queued"
    assert job.ticker == "AAPL"
    assert job.idempotency_key == "req-12345"

    # 2. Idempotent call with same key
    job_dup, created_dup = repo.create_job(
        question="Different question but same key",
        ticker="AAPL",
        idempotency_key="req-12345",
    )
    assert created_dup is False
    assert job_dup.job_id == job.job_id
    assert job_dup.question == "What are AAPL supply risks?"

    # 3. Update job
    updated = repo.update_job(
        job.job_id,
        status="done",
        result={"summary": "all good"},
    )
    assert updated.status == "done"
    assert updated.result == {"summary": "all good"}

    # 4. Fetch job
    fetched = repo.get_job(job.job_id)
    assert fetched is not None
    assert fetched.status == "done"

    # Nonexistent job
    assert repo.get_job("non-existent-id") is None


def test_job_repository_cleanup_expired(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs_expire.db'}")
    repo = JobRepository(engine=engine)

    # Job that is already expired
    job_expired, _ = repo.create_job(
        question="Old question",
        ttl_days=-1,  # in the past
    )
    # Job that is active
    job_active, _ = repo.create_job(
        question="Active question",
        ttl_days=7,
    )

    purged = repo.cleanup_expired()
    assert purged == 1
    assert repo.get_job(job_expired.job_id) is None
    assert repo.get_job(job_active.job_id) is not None


def test_signal_repository_filtering_and_persistence(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'signals_test.db'}")
    Base.metadata.create_all(engine)
    repo = SignalRepository(engine=engine)

    t0 = to_utc(datetime(2024, 6, 1, 10, 0))
    ev = [
        Evidence(
            chunk_id="c1",
            doc_id="d1",
            quote="Test quote for evidence",
            as_of=t0,
            source_url="https://sec.gov/filing1",
        )
    ]

    s1 = Signal(
        signal_id="sig_aapl_1",
        ticker="AAPL",
        signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG,
        confidence=0.85,
        calibrated_confidence=0.80,
        rationale="Strong revenue momentum",
        evidence=ev,
        horizon_days=30,
        generated_at=t0,
        model_version="v1",
    )
    s2 = Signal(
        signal_id="sig_msft_1",
        ticker="MSFT",
        signal_type=SignalType.RISK_DISCLOSURE,
        direction=Direction.SHORT,
        confidence=0.40,
        calibrated_confidence=0.35,
        rationale="Weak margins",
        evidence=ev,
        horizon_days=14,
        generated_at=t0,
        model_version="v1",
    )

    repo.save_signals([s1, s2])

    # Filter by ticker
    aapl_sigs = repo.list_signals(ticker="AAPL")
    assert len(aapl_sigs) == 1
    assert aapl_sigs[0].signal_id == "sig_aapl_1"
    assert aapl_sigs[0].evidence[0].source_url == "https://sec.gov/filing1"

    # Filter by min_confidence using calibrated confidence
    high_conf = repo.list_signals(min_confidence=0.5)
    assert len(high_conf) == 1
    assert high_conf[0].ticker == "AAPL"

    # Low confidence returns both
    all_sigs = repo.list_signals(min_confidence=0.2)
    assert len(all_sigs) == 2


def test_api_research_and_signals_flow():
    client = TestClient(app)

    # 1. Trigger research with idempotency key
    idemp_key = f"idemp-{uuid.uuid4().hex[:8]}"
    resp = client.post(
        "/research",
        json={
            "question": "Assess Apple supply chain risks and margins",
            "ticker": "AAPL",
            "idempotency_key": idemp_key,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    job_id = data["job_id"]
    assert data["status"] in ("queued", "running", "done")

    # 2. Duplicate submission with same idempotency key returns same job_id
    resp_dup = client.post(
        "/research",
        json={
            "question": "Assess Apple supply chain risks and margins",
            "ticker": "AAPL",
            "idempotency_key": idemp_key,
        },
    )
    assert resp_dup.status_code == 200
    assert resp_dup.json()["job_id"] == job_id

    # 3. Poll research status
    resp_status = client.get(f"/research/{job_id}")
    assert resp_status.status_code == 200

    # 4. Cleanup endpoint returns count
    resp_clean = client.post("/jobs/cleanup")
    assert resp_clean.status_code == 200
    assert "purged_expired_jobs" in resp_clean.json()
