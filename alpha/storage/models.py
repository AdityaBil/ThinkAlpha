"""SQLAlchemy models. Postgres holds chunks (+pgvector), signals, outcomes."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ticker: Mapped[str | None] = mapped_column(String(12), index=True)
    cik: Mapped[str | None] = mapped_column(String(16))
    source_type: Mapped[str] = mapped_column(String(32), index=True)
    doc_type: Mapped[str] = mapped_column(String(32))
    source_url: Mapped[str | None] = mapped_column(Text)
    as_of: Mapped[datetime] = mapped_column(DateTime, index=True)
    raw_text: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)


class ChunkRow(Base):
    """Embedding column is created by migrations/001_init.sql as vector(N),
    since the dimension depends on the configured embedding model."""

    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(32), ForeignKey("documents.doc_id"), index=True)
    ticker: Mapped[str | None] = mapped_column(String(12), index=True)
    source_type: Mapped[str] = mapped_column(String(32), index=True)
    doc_type: Mapped[str] = mapped_column(String(32))
    as_of: Mapped[datetime] = mapped_column(DateTime, index=True)
    section: Mapped[str | None] = mapped_column(String(160), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    body: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)


class SignalRow(Base):
    __tablename__ = "signals"

    signal_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(12), index=True)
    signal_type: Mapped[str] = mapped_column(String(32), index=True)
    direction: Mapped[str] = mapped_column(String(8))
    confidence: Mapped[float] = mapped_column(Float)
    calibrated_confidence: Mapped[float | None] = mapped_column(Float)
    rationale: Mapped[str] = mapped_column(Text)
    horizon_days: Mapped[int] = mapped_column(Integer)
    generated_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    model_version: Mapped[str] = mapped_column(String(32), default="v0")
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    trail: Mapped[dict] = mapped_column(JSON, default=dict)


class OutcomeRow(Base):
    __tablename__ = "signal_outcomes"

    signal_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("signals.signal_id"), primary_key=True
    )
    ticker: Mapped[str] = mapped_column(String(12), index=True)
    entry_date: Mapped[Date] = mapped_column(Date)
    exit_date: Mapped[Date] = mapped_column(Date)
    entry_price: Mapped[float] = mapped_column(Float)
    exit_price: Mapped[float] = mapped_column(Float)
    raw_return: Mapped[float] = mapped_column(Float)
    excess_return: Mapped[float | None] = mapped_column(Float)
    hit: Mapped[bool] = mapped_column(Boolean)


class JobRow(Base):
    """Durable state for asynchronous research jobs."""

    __tablename__ = "research_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(64), unique=True, index=True, nullable=True
    )
    status: Mapped[str] = mapped_column(
        String(32), index=True, default="queued"
    )  # queued, running, done, error, expired
    question: Mapped[str] = mapped_column(Text)
    ticker: Mapped[str | None] = mapped_column(String(12), index=True, nullable=True)
    as_of: Mapped[datetime] = mapped_column(DateTime, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, index=True, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    max_retries: Mapped[int] = mapped_column(Integer, default=3)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
