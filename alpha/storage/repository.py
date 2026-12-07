"""Persistence for signals, outcomes, and research jobs."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from alpha.config import Settings, get_settings
from alpha.schemas import Direction, Evidence, Signal, SignalOutcome, SignalType
from alpha.storage.models import Base, JobRow, OutcomeRow, SignalRow
from alpha.utils import to_utc, utcnow


def get_db_engine(settings: Settings | None = None):
    """Resolve database engine: PostgreSQL if pgvector backend configured and reachable, else persistent SQLite."""
    from sqlalchemy import create_engine

    s = settings or get_settings()
    if s.vector_backend == "pgvector":
        try:
            engine = create_engine(s.postgres_dsn, pool_pre_ping=True)
            with engine.connect():
                pass
            return engine
        except Exception:
            if s.strict_backends:
                raise

    db_file = s.data_dir / "alpha.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})


def check_db_connection(engine) -> tuple[bool, str | None]:
    """Verify the SQL database engine responds to a trivial query."""
    from sqlalchemy import text as sql

    try:
        with engine.connect() as conn:
            conn.execute(sql("SELECT 1"))
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


class SignalRepository:
    def __init__(self, settings: Settings | None = None, engine=None) -> None:
        from sqlalchemy.orm import sessionmaker

        self.engine = engine or get_db_engine(settings)
        self._Session = sessionmaker(bind=self.engine)
        self.create_all()

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    def save_signals(self, signals: list[Signal], trail: dict | None = None) -> int:
        with self._Session() as session:
            for s in signals:
                session.merge(
                    SignalRow(
                        signal_id=s.signal_id,
                        ticker=s.ticker,
                        signal_type=s.signal_type.value,
                        direction=s.direction.value,
                        confidence=s.confidence,
                        calibrated_confidence=s.calibrated_confidence,
                        rationale=s.rationale,
                        horizon_days=s.horizon_days,
                        generated_at=s.generated_at,
                        model_version=s.model_version,
                        evidence=[e.model_dump(mode="json") for e in s.evidence],
                        trail=trail or {},
                    )
                )
            session.commit()
        return len(signals)

    def save_outcomes(self, outcomes: list[SignalOutcome]) -> int:
        with self._Session() as session:
            for o in outcomes:
                session.merge(OutcomeRow(**o.model_dump()))
            session.commit()
        return len(outcomes)

    def list_signals(
        self, ticker: str | None = None, min_confidence: float = 0.0, limit: int = 50
    ) -> list[Signal]:
        from sqlalchemy import select

        stmt = select(SignalRow).order_by(SignalRow.generated_at.desc())
        if ticker:
            stmt = stmt.where(SignalRow.ticker == ticker.upper())
        with self._Session() as session:
            rows = list(session.scalars(stmt))

        signals: list[Signal] = []
        for r in rows:
            conf = r.calibrated_confidence if r.calibrated_confidence is not None else r.confidence
            if conf < min_confidence:
                continue
            evidences = [Evidence(**e) for e in r.evidence] if r.evidence else []
            signals.append(
                Signal(
                    signal_id=r.signal_id,
                    ticker=r.ticker,
                    signal_type=SignalType(r.signal_type),
                    direction=Direction(r.direction),
                    confidence=r.confidence,
                    calibrated_confidence=r.calibrated_confidence,
                    rationale=r.rationale,
                    evidence=evidences,
                    horizon_days=r.horizon_days,
                    generated_at=r.generated_at,
                    model_version=r.model_version,
                )
            )
            if len(signals) >= limit:
                break
        return signals

    def recent(
        self, ticker: str | None = None, since: datetime | None = None, limit: int = 100
    ) -> list[SignalRow]:
        from sqlalchemy import select

        stmt = select(SignalRow).order_by(SignalRow.generated_at.desc()).limit(limit)
        if ticker:
            stmt = stmt.where(SignalRow.ticker == ticker.upper())
        if since:
            stmt = stmt.where(SignalRow.generated_at >= since)
        with self._Session() as session:
            return list(session.scalars(stmt))


class JobRepository:
    def __init__(self, settings: Settings | None = None, engine=None) -> None:
        from sqlalchemy.orm import sessionmaker

        self.engine = engine or get_db_engine(settings)
        self._Session = sessionmaker(bind=self.engine)
        Base.metadata.create_all(
            self.engine, tables=[Base.metadata.tables[JobRow.__tablename__]]
        )

    def create_job(
        self,
        question: str,
        ticker: str | None = None,
        as_of: datetime | None = None,
        idempotency_key: str | None = None,
        job_id: str | None = None,
        ttl_days: int = 7,
    ) -> tuple[JobRow, bool]:
        """Create a job or return existing one if idempotency_key matches. Returns (job, created)."""
        from sqlalchemy import select

        now = utcnow()
        as_of_dt = to_utc(as_of) if as_of else now
        expires = now + timedelta(days=ttl_days)

        with self._Session() as session:
            if idempotency_key:
                existing = session.scalar(
                    select(JobRow).where(JobRow.idempotency_key == idempotency_key)
                )
                if existing:
                    return existing, False

            jid = job_id or uuid.uuid4().hex
            job = JobRow(
                job_id=jid,
                idempotency_key=idempotency_key,
                status="queued",
                question=question,
                ticker=ticker.upper() if ticker else None,
                as_of=as_of_dt,
                created_at=now,
                updated_at=now,
                expires_at=expires,
                retry_count=0,
                max_retries=3,
                error=None,
                result=None,
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            return job, True

    def get_job(self, job_id: str) -> JobRow | None:
        from sqlalchemy import select

        with self._Session() as session:
            return session.scalar(select(JobRow).where(JobRow.job_id == job_id))

    def update_job(
        self,
        job_id: str,
        status: str,
        result: dict | None = None,
        error: str | None = None,
        increment_retry: bool = False,
    ) -> JobRow | None:
        from sqlalchemy import select

        with self._Session() as session:
            job = session.scalar(select(JobRow).where(JobRow.job_id == job_id))
            if not job:
                return None
            job.status = status
            job.updated_at = utcnow()
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if increment_retry:
                job.retry_count += 1
            session.commit()
            session.refresh(job)
            return job

    def cleanup_expired(self) -> int:
        from sqlalchemy import delete

        now = utcnow()
        with self._Session() as session:
            res = session.execute(delete(JobRow).where(JobRow.expires_at <= now))
            session.commit()
            return int(getattr(res, "rowcount", 0) or 0)

    def recover_interrupted_jobs(self) -> int:
        """Mark leftover queued/running jobs from an unexpected restart as error."""
        from sqlalchemy import update

        now = utcnow()
        with self._Session() as session:
            res = session.execute(
                update(JobRow)
                .where(JobRow.status.in_(("queued", "running")))
                .values(
                    status="error",
                    error="Server restarted before job completed.",
                    updated_at=now,
                )
            )
            session.commit()
            return int(getattr(res, "rowcount", 0) or 0)
