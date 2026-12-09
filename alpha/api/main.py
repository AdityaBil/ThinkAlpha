"""FastAPI service layer (spec 4).

Research runs are slow (many LLM calls), so /research is fire-and-poll rather
than a blocking request. Swap the in-process job dict for Redis or a Celery
result backend when you run more than one worker.
"""

from __future__ import annotations

import hmac
import logging
import re
import time
from bisect import bisect_right
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from alpha.config import ROOT, Settings, get_settings
from alpha.ingestion.international import (
    ASXAnnouncementAdapter,
    HKEXAnnouncementAdapter,
    InvestegateRNSAdapter,
    NSECorporateAdapter,
    PublicDisclosureNewsAdapter,
    SECFilingAdapter,
    TMXDisclosureAdapter,
    fetch_documents_for_asset,
)
from alpha.ingestion.sec import SECClient
from alpha.llm import ProviderUnavailableError, check_provider_status
from alpha.pipeline import AlphaPipeline
from alpha.schemas import (
    AgentStep,
    BacktestReport,
    Direction,
    Evidence,
    FinancialAnalysis,
    Finding,
    OptionalUTCDateTime,
    ReasoningTrail,
    ResearchOutput,
    Signal,
    SignalType,
)
from alpha.storage.repository import JobRepository, SignalRepository, check_db_connection
from alpha.utils import get_logger, log_event, to_utc, utcnow
from alpha.validation.backtest import Backtester
from alpha.validation.universe import UniverseAsset, UniverseManifest, load_universe

logger = get_logger("api")

JobStatusLiteral = Literal["queued", "running", "done", "error"]


def _as_job_status(status: str) -> JobStatusLiteral:
    if status in ("queued", "running", "done", "error"):
        return cast(JobStatusLiteral, status)
    return "error"


_init_error: str | None = None
_provider_init_error: str | None = None
try:
    pipeline: AlphaPipeline = AlphaPipeline.build()
except ProviderUnavailableError as exc:
    _provider_init_error = str(exc)
    pipeline = AlphaPipeline.build(Settings(llm_provider="echo", embedding_provider="hashing"))
except Exception as exc:
    _init_error = str(exc)
    pipeline = AlphaPipeline.build(Settings(llm_provider="echo", embedding_provider="hashing"))


def _provider_error_for_mode(mode: str) -> str | None:
    """Return startup/config error when the active mode cannot run on the loaded pipeline."""
    if _init_error:
        return _init_error
    if mode == "configured_unavailable":
        return _provider_init_error or "Configured provider is unavailable due to missing credentials"
    if mode == "operational" and _provider_init_error:
        return _provider_init_error
    return None

job_repo: JobRepository = JobRepository()
signal_repo: SignalRepository = SignalRepository()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    try:
        hydrated = pipeline.hydrate_bm25()
        if hydrated:
            log_event(logger, logging.INFO, "bm25_hydrated", chunks=hydrated)
    except Exception as exc:
        log_event(logger, logging.WARNING, "bm25_hydrate_failed", error=str(exc))

    try:
        recovered = job_repo.recover_interrupted_jobs()
        if recovered:
            log_event(logger, logging.WARNING, "interrupted_jobs_recovered", count=recovered)
    except Exception as exc:
        log_event(logger, logging.WARNING, "job_recovery_failed", error=str(exc))

    provider_info = check_provider_status(settings)
    if provider_info["mode"] == "operational" and not (settings.api_key and settings.api_key.strip()):
        log_event(
            logger,
            logging.WARNING,
            "api_auth_disabled",
            message="Running in operational mode without ALPHA_API_KEY; set ALPHA_API_KEY before exposing publicly.",
        )

    log_event(
        logger,
        logging.INFO,
        "api_started",
        mode=provider_info["mode"],
        vector_backend=settings.vector_backend,
        graph_backend=settings.graph_backend,
        auth_enabled=bool(settings.api_key and settings.api_key.strip()),
    )
    try:
        yield
    finally:
        if hasattr(pipeline.graph, "close"):
            try:
                pipeline.graph.close()
            except Exception:
                pass


app = FastAPI(title="ThinkAlpha", version="0.1.0", lifespan=lifespan)

_cors_origins = [o.strip() for o in get_settings().cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    expected = (get_settings().api_key or "").strip()
    if not expected:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


class IngestSECRequest(BaseModel):
    cik: str = Field(
        default="",
        max_length=10,
        description="SEC Central Index Key (1-10 digits, optional when ticker can be resolved)",
    )
    ticker: str | None = Field(default=None, max_length=16)
    forms: list[str] = Field(default_factory=lambda: ["10-K", "10-Q"])
    limit: int = Field(default=4, ge=1, le=40)
    build_graph: bool = True

    @field_validator("cik")
    @classmethod
    def _validate_cik(cls, v: str) -> str:
        raw = v.strip()
        if not raw:
            return ""
        s = raw.lstrip("0")
        if not s.isdigit() and s != "":
            raise ValueError("CIK must contain numeric digits")
        return s.zfill(10)

    @field_validator("ticker")
    @classmethod
    def _validate_ticker(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip().upper()
        if not s:
            return None
        if not re.match(r"^[A-Z0-9\.\-]+$", s):
            raise ValueError(f"Invalid ticker format: {s}")
        return s

    @model_validator(mode="after")
    def _validate_cik_or_ticker(self) -> IngestSECRequest:
        if not self.cik and not self.ticker:
            raise ValueError("Provide either a numeric CIK or a ticker symbol")
        return self


class ResearchRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="Non-empty research question to analyze",
    )
    ticker: str | None = Field(default=None, max_length=16)
    as_of: OptionalUTCDateTime = Field(
        default=None,
        description="Point-in-time cutoff. Documents after this are invisible.",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=64,
        description="Optional client idempotency key to prevent duplicate execution",
    )

    @field_validator("question")
    @classmethod
    def _validate_question(cls, v: str) -> str:
        s = v.strip()
        if len(s) < 3:
            raise ValueError("question must contain at least 3 non-whitespace characters")
        return s

    @field_validator("ticker")
    @classmethod
    def _validate_ticker(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip().upper()
        if not s:
            return None
        if not re.match(r"^[A-Z0-9\.\-]+$", s):
            raise ValueError(f"Invalid ticker format: {s}")
        return s


class JobRef(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "error"]


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    mode = provider_info["mode"]
    provider_err = _provider_error_for_mode(mode)

    status = "ok" if mode in ("operational", "demo") and not provider_err else "degraded"
    payload = {
        "status": status,
        "mode": mode,
        "as_of": utcnow().isoformat(),
        "auth_required": bool(settings.api_key and settings.api_key.strip()),
        "bm25_chunks": len(pipeline.retriever.bm25._docs),
        "llm": provider_info["llm"],
        "embeddings": provider_info["embeddings"],
        "stores": {
            "vector": settings.vector_backend,
            "graph": settings.graph_backend,
        },
    }
    if provider_err:
        payload["error"] = provider_err
    return payload


@app.get("/ready")
def ready() -> JSONResponse:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    mode = provider_info["mode"]

    db_ok, db_err = check_db_connection(job_repo.engine)
    graph_ok, graph_err = True, None
    if settings.graph_backend == "neo4j" and hasattr(pipeline.graph, "ping"):
        graph_ok, graph_err = pipeline.graph.ping()

    provider_err = _provider_error_for_mode(mode)
    providers_ok = mode in ("operational", "demo") and not provider_err
    is_ready = providers_ok and db_ok and graph_ok
    payload: dict[str, object] = {
        "status": "ready" if is_ready else "not_ready",
        "mode": mode,
        "checks": {
            "providers": providers_ok,
            "database": db_ok,
            "graph": graph_ok,
        },
    }
    errors = {}
    if not providers_ok:
        errors["providers"] = provider_err or "Configured provider credentials missing"
    if not db_ok and db_err:
        errors["database"] = db_err
    if not graph_ok and graph_err:
        errors["graph"] = graph_err
    if errors:
        payload["errors"] = errors
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)


TICKER_CIK_MAP: dict[str, str] = {
    "AAPL": "320193",
    "NVDA": "1045810",
    "MSFT": "789019",
    "GOOGL": "1652044",
    "GOOG": "1652044",
    "AMZN": "1018724",
    "META": "1326801",
    "TSLA": "1318605",
    "AMD": "2488",
    "INTC": "50863",
    "SPY": "884394",
}

_SEC_TICKER_CIK_CACHE: dict[str, str] = {}


@lru_cache(maxsize=1)
def _load_universe_manifest() -> UniverseManifest | None:
    settings = get_settings()
    for candidate in (Path(settings.universe_path), ROOT / "data" / "universe.json"):
        if candidate.is_file():
            try:
                return load_universe(candidate)
            except Exception as exc:
                logger.warning("Failed to load universe manifest %s: %s", candidate, exc)
    return None


def _find_universe_asset(ticker: str | None) -> UniverseAsset | None:
    if not ticker:
        return None
    sym = ticker.strip().upper()
    manifest = _load_universe_manifest()
    if manifest is None:
        return None
    direct = manifest.by_ticker(sym)
    if direct is not None:
        return direct
    for asset in manifest.assets:
        if asset.local_code and asset.local_code.upper() == sym:
            return asset
        if asset.sec_ticker and asset.sec_ticker.upper() == sym:
            return asset
    return None


def _lookup_sec_cik_by_ticker(ticker: str, settings: Settings) -> str | None:
    sym = ticker.strip().upper()
    if not sym:
        return None
    if sym in TICKER_CIK_MAP:
        return TICKER_CIK_MAP[sym].zfill(10)
    asset = _find_universe_asset(sym)
    if asset is not None and asset.sec_cik:
        return asset.sec_cik.strip().zfill(10)
    if sym in _SEC_TICKER_CIK_CACHE:
        return _SEC_TICKER_CIK_CACHE[sym]
    try:
        with SECClient(settings) as client:
            payload = client._get("https://www.sec.gov/files/company_tickers.json").json()
        if isinstance(payload, dict):
            for entry in payload.values():
                if not isinstance(entry, dict):
                    continue
                t = str(entry.get("ticker") or "").strip().upper()
                cik_val = entry.get("cik_str")
                if t and cik_val is not None and str(cik_val).isdigit():
                    _SEC_TICKER_CIK_CACHE[t] = str(cik_val).zfill(10)
    except Exception as exc:
        logger.warning("SEC ticker lookup failed for %s: %s", sym, exc)
    return _SEC_TICKER_CIK_CACHE.get(sym)


def _ingest_international_asset(
    asset: UniverseAsset,
    *,
    requested_ticker: str | None,
    limit: int,
    build_graph: bool,
    settings: Settings,
) -> tuple[int, int, int, list[str]]:
    nse = NSECorporateAdapter(timeout=6.0) if asset.market == "India" else None
    uk = InvestegateRNSAdapter(timeout=8.0) if asset.market == "UK" else None
    asx = ASXAnnouncementAdapter(timeout=8.0) if asset.market == "Australia" else None
    hkex = HKEXAnnouncementAdapter(timeout=8.0) if asset.market == "Hong Kong" else None
    tmx = TMXDisclosureAdapter(timeout=8.0) if asset.market == "Canada" else None
    sec = SECFilingAdapter(settings) if asset.sec_cik else None
    rss = PublicDisclosureNewsAdapter(timeout=8.0)
    try:
        end_date = utcnow().date()
        start_date = end_date - timedelta(days=180)
        docs, sources = fetch_documents_for_asset(
            asset,
            start_date=start_date,
            end_date=end_date,
            settings=settings,
            sec_adapter=sec,
            nse_adapter=nse,
            uk_adapter=uk,
            asx_adapter=asx,
            hkex_adapter=hkex,
            tmx_adapter=tmx,
            rss_adapter=rss,
            max_docs_per_asset=max(limit * 4, 8),
        )
    finally:
        for adapter in (nse, uk, asx, hkex, tmx, rss):
            if adapter is not None:
                adapter.close()

    if not docs:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No public disclosures or filings were found for {requested_ticker or asset.ticker} "
                f"({asset.name or asset.market})."
            ),
        )
    if requested_ticker:
        for d in docs:
            d.meta = d.meta.model_copy(update={"ticker": requested_ticker})
    stats = pipeline.index(docs, build_graph=build_graph)
    return stats.chunks_indexed, stats.nodes, stats.edges, sources


@app.post("/ingest/sec", dependencies=[Depends(require_api_key)])
def ingest_sec(req: IngestSECRequest) -> dict:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    provider_err = _provider_error_for_mode(provider_info["mode"])
    if req.build_graph and provider_err:
        raise HTTPException(status_code=503, detail=f"LLM provider unavailable: {provider_err}")

    raw_cik = req.cik.strip()
    ticker = (req.ticker or "").strip().upper() or None
    has_explicit_cik = bool(raw_cik) and not (
        raw_cik in ("0000320193", "320193") and ticker not in (None, "AAPL")
    )

    asset = _find_universe_asset(ticker) if ticker else None

    try:
        if not has_explicit_cik and asset is not None and asset.market != "US":
            chunks_idx, nodes_cnt, edges_cnt, sources = _ingest_international_asset(
                asset,
                requested_ticker=ticker,
                limit=req.limit,
                build_graph=req.build_graph,
                settings=settings,
            )
            return {
                "chunks_indexed": chunks_idx,
                "graph_nodes": nodes_cnt,
                "graph_edges": edges_cnt,
                "source": ", ".join(sources) if sources else asset.market,
                "ticker": ticker or asset.ticker,
            }

        cik = raw_cik if has_explicit_cik else ""
        if not cik and ticker:
            cik = _lookup_sec_cik_by_ticker(ticker, settings) or ""
        if not cik:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No SEC CIK or supported market asset found for ticker '{ticker}'. "
                    "Enter a 10-digit SEC CIK or try a supported US or international ticker (e.g. AAPL, MSFT, SBIN)."
                ),
            )

        stats = pipeline.ingest_sec(
            cik=cik,
            ticker=ticker,
            forms=tuple(req.forms),
            limit=req.limit,
            build_graph=req.build_graph,
        )
    except HTTPException:
        raise
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "ingest_sec_failed",
            cik=raw_cik or None,
            ticker=ticker,
            error=str(exc),
        )
        raise HTTPException(status_code=502, detail=f"Filing ingestion failed: {exc}") from exc
    return {
        "chunks_indexed": stats.chunks_indexed,
        "graph_nodes": stats.nodes,
        "graph_edges": stats.edges,
        "source": "sec_edgar",
        "ticker": ticker,
    }


@app.post("/research", response_model=JobRef, dependencies=[Depends(require_api_key)])
def start_research(req: ResearchRequest, background: BackgroundTasks) -> JobRef:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    provider_err = _provider_error_for_mode(provider_info["mode"])
    if provider_err:
        raise HTTPException(status_code=503, detail=f"LLM provider unavailable: {provider_err}")

    job, created = job_repo.create_job(
        question=req.question,
        ticker=req.ticker,
        as_of=req.as_of,
        idempotency_key=req.idempotency_key,
    )

    log_event(
        logger,
        logging.INFO,
        "job_created",
        job_id=job.job_id,
        created=created,
        ticker=job.ticker,
        status=job.status,
    )

    if not created and job.status in ("queued", "running", "done"):
        return JobRef(job_id=job.job_id, status=_as_job_status(job.status))

    def _run() -> None:
        t0 = time.perf_counter()
        job_repo.update_job(job.job_id, status="running")
        log_event(logger, logging.INFO, "job_started", job_id=job.job_id, ticker=req.ticker)
        try:
            output = pipeline.research(req.question, req.ticker, req.as_of)
            job_repo.update_job(job.job_id, status="done", result=output.model_dump(mode="json"))
            if output.signals:
                signal_repo.save_signals(output.signals, trail=output.trail.model_dump(mode="json"))
            duration_ms = (time.perf_counter() - t0) * 1000
            log_event(
                logger,
                logging.INFO,
                "job_completed",
                job_id=job.job_id,
                signals_count=len(output.signals),
                tokens=output.trail.total_tokens,
                duration_ms=round(duration_ms, 1),
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000
            job_repo.update_job(
                job.job_id, status="error", error=f"{type(exc).__name__}: {exc}", increment_retry=True
            )
            log_event(
                logger,
                logging.ERROR,
                "job_failed",
                job_id=job.job_id,
                duration_ms=round(duration_ms, 1),
                error=str(exc),
            )

    background.add_task(_run)
    return JobRef(job_id=job.job_id, status=_as_job_status(job.status))


@app.get(
    "/research/{job_id}",
    response_model=ResearchOutput | JobRef,
    dependencies=[Depends(require_api_key)],
)
def get_research(job_id: str):
    job = job_repo.get_job(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.status == "error":
        raise HTTPException(500, job.error or "Job execution failed")
    if job.status != "done":
        return JobRef(job_id=job.job_id, status=_as_job_status(job.status))
    return job.result


@app.get("/signals", response_model=list[Signal], dependencies=[Depends(require_api_key)])
def list_signals(
    ticker: str | None = None,
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    limit: int = Query(default=50, le=500),
) -> list[Signal]:
    """Signal feed assembled from persistent database repository."""
    return signal_repo.list_signals(ticker=ticker, min_confidence=min_confidence, limit=limit)


@app.post("/jobs/cleanup", dependencies=[Depends(require_api_key)])
def cleanup_jobs() -> dict:
    purged = job_repo.cleanup_expired()
    return {"purged_expired_jobs": purged}


@app.post("/backtest", response_model=BacktestReport, dependencies=[Depends(require_api_key)])
def backtest(signals: list[Signal]) -> BacktestReport:
    for s in signals:
        try:
            s.assert_point_in_time()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Point-in-time validation failed: {exc}")
    return pipeline.backtest(signals)


def _build_sample_research() -> ResearchOutput:
    as_of = to_utc(datetime(2024, 8, 1, 16, 45))
    e1 = Evidence(
        chunk_id="chunk_aapl_sec_01",
        doc_id="doc_aapl_10q_2024q3",
        quote="Services revenue grew 14% year over year to $22.3 billion, and services gross margin expanded 180 basis points to 71.0%. Management attributes expansion to subscription mix and digital advertising scale.",
        as_of=as_of,
        source_url="https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm",
    )
    e2 = Evidence(
        chunk_id="chunk_aapl_sec_02",
        doc_id="doc_aapl_10q_2024q3",
        quote="A single contract manufacturer assembled approximately 62% of finished hardware units during the trailing nine months. Disruptions at supplier facilities would materially impair shipping capacity.",
        as_of=as_of,
        source_url="https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm",
    )
    e3 = Evidence(
        chunk_id="chunk_aapl_sec_03",
        doc_id="doc_aapl_10q_2024q3",
        quote="Operating expenses grew 9% year-over-year compared to 11% consolidated net revenue growth. Days sales outstanding improved to 26 days compared to 31 days in the prior year period.",
        as_of=as_of,
        source_url="https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm",
    )
    e4 = Evidence(
        chunk_id="chunk_aapl_sec_04",
        doc_id="doc_aapl_10q_2024q3",
        quote="Foreign currency volatility accounted for a negative 120 basis point headwind on reported net sales, primarily driven by Japanese Yen and Euro depreciations.",
        as_of=as_of,
        source_url="https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm",
    )

    signals = [
        Signal(
            signal_id="sig_aapl_001",
            ticker="AAPL",
            signal_type=SignalType.FUNDAMENTAL_TREND,
            direction=Direction.LONG,
            confidence=0.68,
            calibrated_confidence=0.64,
            rationale="Services gross margin expanded 180 bps to 71.0% with opex growth (+9%) trailing top-line growth (+11%), confirming operating leverage and structural subscription revenue mix shift.",
            evidence=[e1, e3],
            horizon_days=21,
            generated_at=as_of,
            model_version="alpha-agent-v1",
        ),
        Signal(
            signal_id="sig_aapl_002",
            ticker="AAPL",
            signal_type=SignalType.RISK_DISCLOSURE,
            direction=Direction.SHORT,
            confidence=0.45,
            calibrated_confidence=0.42,
            rationale="Supplier concentration elevated with single contract assembler producing 62% of hardware volume, leaving supply chain fragile to regional manufacturing disruptions.",
            evidence=[e2],
            horizon_days=45,
            generated_at=as_of,
            model_version="alpha-agent-v1",
        ),
        Signal(
            signal_id="sig_aapl_003",
            ticker="AAPL",
            signal_type=SignalType.CATALYST,
            direction=Direction.LONG,
            confidence=0.58,
            calibrated_confidence=0.55,
            rationale="Working capital efficiency accelerating: DSO contracted to 26 days from 31 days alongside inventory turn improvements, signaling resilient end-market channel sell-through.",
            evidence=[e3],
            horizon_days=14,
            generated_at=as_of,
            model_version="alpha-agent-v1",
        ),
    ]

    findings = [
        Finding(
            category="trend",
            statement="Services revenue accelerated +14% YoY reaching $22.3B with gross margins expanding 180 bps to 71.0%.",
            polarity="positive",
            magnitude=0.72,
            horizon_days=21,
            evidence=[e1],
        ),
        Finding(
            category="risk",
            statement="Single manufacturing partner concentrated at 62% of unit hardware production volume.",
            polarity="negative",
            magnitude=-0.50,
            horizon_days=45,
            evidence=[e2],
        ),
        Finding(
            category="catalyst",
            statement="Cash conversion cycle contracted with days sales outstanding reducing to 26 days from 31 days.",
            polarity="positive",
            magnitude=0.45,
            horizon_days=14,
            evidence=[e3],
        ),
        Finding(
            category="trend",
            statement="Foreign currency translation represented a 120 bps drag on net sales across EUR and JPY.",
            polarity="negative",
            magnitude=-0.25,
            horizon_days=30,
            evidence=[e4],
        ),
    ]

    analysis = FinancialAnalysis(
        ticker="AAPL",
        as_of=as_of,
        findings=findings,
        management_tone=0.42,
        notes="High-conviction structural margin thesis driven by recurring high-margin Services mix offset by localized supply chain concentration.",
    )

    trail = ReasoningTrail(
        question="Is Apple's services gross margin expansion sustainable amidst supply chain risk disclosures?",
        steps=[
            AgentStep(
                index=1,
                kind="plan",
                thought="Decomposed into subqueries: (1) Services segment gross margin and subscription mix drivers, (2) Contract manufacturing supply chain concentration disclosures, (3) Opex vs revenue elasticity.",
                started_at=as_of,
            ),
            AgentStep(
                index=2,
                kind="retrieve",
                thought="Query: 'Services segment gross margin subscription advertising mix' [Point-in-Time as_of: 2024-08-01]",
                evidence_chunk_ids=[e1.chunk_id, e3.chunk_id],
                tool_output={"latency_ms": 42.4, "n_graph_edges": 3, "retriever": "hybrid_rrf"},
                started_at=as_of,
            ),
            AgentStep(
                index=3,
                kind="retrieve",
                thought="Query: 'Contract manufacturer volume concentration supplier facility risk' [Point-in-Time as_of: 2024-08-01]",
                evidence_chunk_ids=[e2.chunk_id],
                tool_output={"latency_ms": 38.1, "n_graph_edges": 2, "retriever": "hybrid_rrf"},
                started_at=as_of,
            ),
            AgentStep(
                index=4,
                kind="reason",
                thought="Evidence confirms 180 bps services margin expansion to 71.0% with opex (+9%) trailing revenue (+11%). However, Item 1A highlights 62% hardware unit dependence on single assembler.",
                evidence_chunk_ids=[e1.chunk_id, e2.chunk_id, e3.chunk_id],
                started_at=as_of,
            ),
            AgentStep(
                index=5,
                kind="synthesise",
                thought="Emitted 3 point-in-time compliant alpha hypotheses: LONG fundamental margin expansion (conf: 0.68), SHORT supply concentration risk (conf: 0.45), LONG working capital catalyst (conf: 0.58).",
                evidence_chunk_ids=[e1.chunk_id, e2.chunk_id, e3.chunk_id],
                started_at=as_of,
            ),
        ],
        total_tokens=1840,
    )

    report_markdown = """# Research Memorandum: AAPL (As of 2024-08-01)
## Executive Thesis: Services Margin Durability vs Supply Concentration

### 1. Structural Services Gross Margin Expansion
Services revenue grew **14% YoY to $22.3 billion**, with gross margin reaching **71.0% (+180 bps)**. The gross margin profile is supported by:
- Higher gross margin subscription revenue mix vs physical hardware.
- Operating leverage: operating expenses grew 9% YoY, trailing consolidated top-line growth of 11%.

### 2. Supply Chain & Hardware Concentration Risks
Item 1A Risk Factors indicate that a single contract manufacturer accounts for approximately **62% of hardware unit assembly**. While services revenue generates 71% gross margin, hardware volume remains the primary distribution engine for paid services.

### 3. Working Capital & Capital Efficiency
Working capital discipline improved substantially:
- Days Sales Outstanding (DSO) fell from 31 days to 26 days.
- Free cash flow conversion remained elevated, insulating against short-term FX volatility (-120 bps headwind).

### Conclusion & Generated Signals
We extract a **net positive stance** on structural margin expansion over a 21-day horizon, tempered by short-horizon supplier concentration disclosures.
"""

    return ResearchOutput(
        question="Is Apple's services gross margin expansion sustainable amidst supply chain risk disclosures?",
        ticker="AAPL",
        as_of=as_of,
        report_markdown=report_markdown,
        signals=signals,
        analysis=analysis,
        trail=trail,
        confidence=0.57,
    )


class _SamplePriceProvider:
    """Deterministic in-memory prices for /demo/sample when local CSV snapshots are absent."""

    def __init__(self) -> None:
        self._series: dict[str, list[tuple[date, float]]] = {}
        start = date(2024, 7, 1)
        for ticker, base, step in (("AAPL", 215.0, 0.25), ("SPY", 530.0, 0.35)):
            bars: list[tuple[date, float]] = []
            for offset in range(110):
                d = start + timedelta(days=offset)
                if d.weekday() < 5:
                    wobble = ((offset % 7) - 3) * 0.4
                    bars.append((d, round(base + len(bars) * step + wobble, 2)))
            self._series[ticker] = bars

    def history(
        self, ticker: str, *, end: datetime | None = None, lookback_days: int = 90
    ) -> list[tuple[date, float]]:
        bars = self._series.get(ticker.upper(), [])
        if not bars:
            return []
        end_date = (end or utcnow()).date()
        start_date = end_date - timedelta(days=lookback_days)
        return [(d, p) for d, p in bars if start_date <= d <= end_date]

    def price_on_or_after(self, ticker: str, when: date) -> tuple[date, float] | None:
        bars = self._series.get(ticker.upper(), [])
        if not bars:
            return None
        idx = bisect_right([d for d, _ in bars], when - timedelta(days=1))
        return bars[idx] if idx < len(bars) else None


@app.get("/demo/sample")
def get_sample_data() -> dict:
    sample = _build_sample_research()
    backtest_rep = pipeline.backtest(sample.signals)
    if backtest_rep.status == "no_price_data":
        backtest_rep = Backtester(
            prices=_SamplePriceProvider(), settings=pipeline.settings
        ).run(sample.signals)
    return {
        "research": sample.model_dump(mode="json"),
        "signals": [s.model_dump(mode="json") for s in sample.signals],
        "backtest": backtest_rep.model_dump(mode="json"),
    }


@app.post("/demo/seed", dependencies=[Depends(require_api_key)])
def seed_demo_job() -> dict:
    sample = _build_sample_research()
    job_id = "sample_research_job"
    job, _ = job_repo.create_job(
        question="Analyze Apple Inc. Q3 2024 financial performance and operational risks",
        ticker=sample.ticker,
        as_of=sample.as_of,
        job_id=job_id,
    )
    job_repo.update_job(job_id, status="done", result=sample.model_dump(mode="json"))
    if sample.signals:
        signal_repo.save_signals(sample.signals, trail=sample.trail.model_dump(mode="json"))
    return {
        "job_id": job_id,
        "ticker": sample.ticker,
        "signals_count": len(sample.signals),
        "status": "done",
    }


# Serve built frontend assets if present
_frontend_dist = ROOT / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")

