-- Postgres schema. Set the vector dimension to match ALPHA_EMBEDDING_DIM.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       VARCHAR(32) PRIMARY KEY,
    ticker       VARCHAR(12),
    cik          VARCHAR(16),
    source_type  VARCHAR(32) NOT NULL,
    doc_type     VARCHAR(32) NOT NULL,
    source_url   TEXT,
    as_of        TIMESTAMPTZ NOT NULL,
    raw_text     TEXT NOT NULL,
    meta         JSONB DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS documents_ticker_asof ON documents (ticker, as_of DESC);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     VARCHAR(32) PRIMARY KEY,
    doc_id       VARCHAR(32) REFERENCES documents(doc_id) ON DELETE CASCADE,
    ticker       VARCHAR(12),
    source_type  VARCHAR(32) NOT NULL,
    doc_type     VARCHAR(32) NOT NULL,
    as_of        TIMESTAMPTZ NOT NULL,
    section      VARCHAR(160),
    position     INTEGER DEFAULT 0,
    body         TEXT NOT NULL,
    meta         JSONB DEFAULT '{}'::jsonb,
    embedding    vector(1024)
);

-- The point-in-time filter runs on every query, so index it first.
CREATE INDEX IF NOT EXISTS chunks_asof       ON chunks (as_of);
CREATE INDEX IF NOT EXISTS chunks_ticker_asof ON chunks (ticker, as_of DESC);
CREATE INDEX IF NOT EXISTS chunks_section    ON chunks (section);
CREATE INDEX IF NOT EXISTS chunks_body_trgm  ON chunks USING gin (body gin_trgm_ops);

-- HNSW over cosine distance. Build after bulk load, not before.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS signals (
    signal_id             VARCHAR(32) PRIMARY KEY,
    ticker                VARCHAR(12) NOT NULL,
    signal_type           VARCHAR(32) NOT NULL,
    direction             VARCHAR(8)  NOT NULL,
    confidence            DOUBLE PRECISION NOT NULL,
    calibrated_confidence DOUBLE PRECISION,
    rationale             TEXT NOT NULL,
    horizon_days          INTEGER NOT NULL,
    generated_at          TIMESTAMPTZ NOT NULL,
    model_version         VARCHAR(32) DEFAULT 'v0',
    evidence              JSONB DEFAULT '[]'::jsonb,
    trail                 JSONB DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS signals_ticker_time ON signals (ticker, generated_at DESC);

CREATE TABLE IF NOT EXISTS signal_outcomes (
    signal_id     VARCHAR(32) PRIMARY KEY REFERENCES signals(signal_id) ON DELETE CASCADE,
    ticker        VARCHAR(12) NOT NULL,
    entry_date    DATE NOT NULL,
    exit_date     DATE NOT NULL,
    entry_price   DOUBLE PRECISION NOT NULL,
    exit_price    DOUBLE PRECISION NOT NULL,
    raw_return    DOUBLE PRECISION NOT NULL,
    excess_return DOUBLE PRECISION,
    hit           BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS research_jobs (
    job_id          VARCHAR(64) PRIMARY KEY,
    idempotency_key VARCHAR(64) UNIQUE,
    status          VARCHAR(32) NOT NULL DEFAULT 'queued',
    question        TEXT NOT NULL,
    ticker          VARCHAR(12),
    as_of           TIMESTAMPTZ NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ,
    retry_count     INTEGER NOT NULL DEFAULT 0,
    max_retries     INTEGER NOT NULL DEFAULT 3,
    error           TEXT,
    result          JSONB
);
CREATE INDEX IF NOT EXISTS research_jobs_status ON research_jobs (status);
CREATE INDEX IF NOT EXISTS research_jobs_expires_at ON research_jobs (expires_at);
