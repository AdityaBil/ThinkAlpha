from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

import alpha.api.main as api_main
from alpha.config import Settings
from alpha.knowledge.vector_store import InMemoryVectorStore
from alpha.llm import HashingEmbedder
from alpha.pipeline import AlphaPipeline
from alpha.schemas import Chunk, ChunkMeta, DocType, SourceType
from alpha.storage.repository import JobRepository, get_db_engine
from alpha.utils import to_utc


def test_ready_endpoint_reports_ready_in_demo_mode():
    client = TestClient(api_main.app)
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"]["providers"] is True
    assert body["checks"]["database"] is True


def test_ready_endpoint_returns_503_when_provider_unavailable():
    client = TestClient(api_main.app)
    unavail = Settings(llm_provider="anthropic", anthropic_api_key=None)
    with patch.object(api_main, "get_settings", return_value=unavail):
        resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["providers"] is False


def test_optional_api_key_authentication():
    client = TestClient(api_main.app)
    secured = Settings(
        llm_provider="echo",
        embedding_provider="hashing",
        api_key="super-secret-token",
    )
    with patch.object(api_main, "get_settings", return_value=secured):
        # Health & readiness stay open for orchestrator probes
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Protected endpoints reject missing or wrong credentials
        assert client.get("/signals").status_code == 401
        assert client.get("/signals", headers={"X-API-Key": "wrong"}).status_code == 401

        # Valid X-API-Key or Bearer token succeeds
        ok_header = client.get("/signals", headers={"X-API-Key": "super-secret-token"})
        assert ok_header.status_code == 200
        ok_bearer = client.get(
            "/signals", headers={"Authorization": "Bearer super-secret-token"}
        )
        assert ok_bearer.status_code == 200


def test_ingest_sec_fails_fast_when_llm_unavailable_for_graph():
    client = TestClient(api_main.app)
    unavail = Settings(llm_provider="anthropic", anthropic_api_key=None)
    with patch.object(api_main, "get_settings", return_value=unavail):
        resp = client.post(
            "/ingest/sec",
            json={"cik": "320193", "ticker": "AAPL", "build_graph": True},
        )
    assert resp.status_code == 503
    assert "LLM provider unavailable" in resp.json()["detail"]


def test_job_repository_recovers_interrupted_jobs(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'recover.db'}")
    repo = JobRepository(engine=engine)

    queued_job, _ = repo.create_job(question="Queued before crash", ticker="AAPL")
    running_job, _ = repo.create_job(question="Running before crash", ticker="MSFT")
    repo.update_job(running_job.job_id, status="running")
    done_job, _ = repo.create_job(question="Already done", ticker="NVDA")
    repo.update_job(done_job.job_id, status="done", result={"ok": True})

    recovered = repo.recover_interrupted_jobs()
    assert recovered == 2

    q_after = repo.get_job(queued_job.job_id)
    r_after = repo.get_job(running_job.job_id)
    d_after = repo.get_job(done_job.job_id)
    assert q_after is not None and q_after.status == "error"
    assert r_after is not None and r_after.status == "error"
    assert d_after is not None and d_after.status == "done"


def test_strict_backends_disables_silent_sqlite_fallback(tmp_path):
    settings = Settings(
        vector_backend="pgvector",
        postgres_dsn="postgresql+psycopg://bad:bad@127.0.0.1:1/nonexistent",
        strict_backends=True,
        data_dir=tmp_path,
    )
    import pytest

    with pytest.raises(Exception):
        get_db_engine(settings)


def test_pipeline_hydrate_bm25_loads_existing_chunks(tmp_path):
    settings = Settings(
        llm_provider="echo",
        embedding_provider="hashing",
        data_dir=tmp_path,
    )
    pipeline = AlphaPipeline.build(settings)
    chunk = Chunk(
        meta=ChunkMeta(
            chunk_id="chk_hydrate_1",
            doc_id="doc_1",
            ticker="AAPL",
            source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_K,
            as_of=to_utc(datetime(2024, 6, 1)),
            section="Item 7",
        ),
        text="Services gross margin expanded 180 basis points.",
    )
    # Simulate chunks already stored in the backing VectorStore prior to startup
    assert isinstance(pipeline.vector_store, InMemoryVectorStore)
    pipeline.vector_store.upsert([chunk])
    assert len(pipeline.retriever.bm25._docs) == 0

    added = pipeline.hydrate_bm25()
    assert added == 1
    assert "chk_hydrate_1" in pipeline.retriever.bm25._docs
    # Idempotent if called again (BM25Index skips duplicates; add() returns input length, _docs stays 1)
    pipeline.hydrate_bm25()
    assert len(pipeline.retriever.bm25._docs) == 1
    assert isinstance(HashingEmbedder(dim=16).dim, int)


def test_ready_endpoint_allows_demo_and_blocks_operational_after_startup_fallback():
    client = TestClient(api_main.app)
    demo = Settings(llm_provider="echo", embedding_provider="hashing")
    operational = Settings(
        llm_provider="anthropic",
        anthropic_api_key="sk-test-key",
        embedding_provider="hashing",
    )

    with patch.object(api_main, "_provider_init_error", "missing key at startup"):
        with patch.object(api_main, "get_settings", return_value=demo):
            assert client.get("/ready").status_code == 200
            assert client.get("/health").json()["status"] == "ok"
        with patch.object(api_main, "get_settings", return_value=operational):
            assert client.get("/ready").status_code == 503
            assert client.get("/health").json()["status"] == "degraded"
