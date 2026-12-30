"""FastAPI service layer (spec 4).

Research runs are slow (many LLM calls), so /research is fire-and-poll rather
than a blocking request. Swap the in-process job dict for Redis or a Celery
result backend when you run more than one worker.
"""

from __future__ import annotations

import hmac
import logging
import re
import threading
import time
import uuid
from bisect import bisect_right
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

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
from alpha.llm import ProviderUnavailableError, check_provider_status, format_provider_error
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
from alpha.storage.corpus_store import LocalCorpusStore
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

_JOB_LOCK = threading.Lock()
_INGEST_JOBS: dict[str, dict[str, Any]] = {}
_RESEARCH_PROGRESS: dict[str, dict[str, Any]] = {}
_MAX_TRACKED_JOBS = 50


def _prune_dict(store: dict[str, Any], limit: int = _MAX_TRACKED_JOBS) -> None:
    while len(store) > limit:
        oldest_key = next(iter(store))
        store.pop(oldest_key, None)


def _corpus_summary_payload() -> dict[str, Any]:
    if hasattr(pipeline.vector_store, "corpus_summary"):
        summary: dict[str, Any] = dict(pipeline.vector_store.corpus_summary())
    else:
        summary = {
            "total_chunks": len(pipeline.retriever.bm25._docs),
            "embedded_chunks": 0,
            "total_docs": len({c.meta.doc_id for c in pipeline.retriever.bm25._docs.values()}),
            "tickers": [],
        }
    g_stats = pipeline.graph.stats() if hasattr(pipeline.graph, "stats") else {"nodes": 0, "edges": 0}
    summary["graph_nodes"] = g_stats["nodes"]
    summary["graph_edges"] = g_stats["edges"]
    return summary


def _set_ingest_job(job_id: str, **updates: Any) -> None:
    with _JOB_LOCK:
        entry = _INGEST_JOBS.setdefault(job_id, {"job_id": job_id, "warnings": []})
        entry.update(updates)
        entry["updated_at"] = utcnow().isoformat()


def _set_research_progress(job_id: str, *, stage: str, current: int = 0, total: int = 0, message: str = "") -> None:
    with _JOB_LOCK:
        _RESEARCH_PROGRESS[job_id] = {
            "stage": stage,
            "current": current,
            "total": total,
            "message": message,
        }
        _prune_dict(_RESEARCH_PROGRESS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.vector_backend == "memory" and pipeline.corpus_store is None:
        pipeline.corpus_store = LocalCorpusStore(Path(settings.data_dir) / "alpha.db")
    try:
        if pipeline.corpus_store is not None:
            n_chunks, n_nodes, n_edges = pipeline.hydrate_local_corpus()
            if n_chunks or n_nodes or n_edges:
                log_event(
                    logger,
                    logging.INFO,
                    "local_corpus_hydrated",
                    chunks=n_chunks,
                    nodes=n_nodes,
                    edges=n_edges,
                )
        else:
            hydrated = pipeline.hydrate_bm25()
            if hydrated:
                log_event(logger, logging.INFO, "bm25_hydrated", chunks=hydrated)
    except Exception as exc:
        log_event(logger, logging.WARNING, "corpus_hydrate_failed", error=str(exc))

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
    stage: str | None = None
    message: str | None = None
    current: int | None = None
    total: int | None = None
    error: str | None = None


class IngestJobRef(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "error"]
    stage: str = "queued"
    message: str = "Queued for ingestion…"
    current: int = 0
    total: int = 0
    progress: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    mode = provider_info["mode"]
    provider_err = _provider_error_for_mode(mode)

    llm_info = dict(provider_info["llm"])
    active_llm = getattr(pipeline.llm, "active_model", None)
    if active_llm and mode == "operational":
        llm_info["active_model"] = active_llm
    emb_info = dict(provider_info["embeddings"])
    active_emb = getattr(getattr(pipeline.vector_store, "embedder", None), "active_model", None)
    if active_emb and mode == "operational":
        emb_info["active_model"] = active_emb

    corpus = _corpus_summary_payload()
    status = "ok" if mode in ("operational", "demo") and not provider_err else "degraded"
    payload = {
        "status": status,
        "mode": mode,
        "as_of": utcnow().isoformat(),
        "auth_required": bool(settings.api_key and settings.api_key.strip()),
        "bm25_chunks": len(pipeline.retriever.bm25._docs),
        "corpus": {
            "total_chunks": corpus["total_chunks"],
            "embedded_chunks": corpus["embedded_chunks"],
            "total_docs": corpus["total_docs"],
            "graph_nodes": corpus["graph_nodes"],
            "graph_edges": corpus["graph_edges"],
            "tickers": [t["ticker"] for t in corpus["tickers"]],
        },
        "llm": llm_info,
        "embeddings": emb_info,
        "stores": {
            "vector": settings.vector_backend,
            "graph": settings.graph_backend,
        },
    }
    if provider_err:
        payload["error"] = provider_err
    return payload


@app.get("/corpus")
def get_corpus() -> dict[str, Any]:
    return _corpus_summary_payload()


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
    progress_cb: Callable[..., None] | None = None,
) -> tuple[Any, list[str]]:
    if progress_cb is not None:
        progress_cb(
            stage="downloading",
            current=0,
            total=1,
            message=f"Fetching disclosures for {requested_ticker or asset.ticker} ({asset.market})…",
        )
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
    try:
        stats = pipeline.index(docs, build_graph=build_graph, progress_cb=progress_cb)
    except TypeError:
        stats = pipeline.index(docs, build_graph=build_graph)
    return stats, sources


def _stats_to_payload(
    stats: Any,
    *,
    source: str,
    ticker: str | None,
) -> dict[str, Any]:
    earliest = getattr(stats, "earliest_as_of", None)
    latest = getattr(stats, "latest_as_of", None)
    skipped = int(getattr(stats, "skipped_docs", 0))
    if (not earliest or not latest) and ticker:
        summary = _corpus_summary_payload()
        for entry in summary["tickers"]:
            if entry["ticker"] == ticker.upper():
                earliest = earliest or entry["earliest_as_of"]
                latest = latest or entry["latest_as_of"]
                break
    return {
        "chunks_indexed": stats.chunks_indexed,
        "embedded_chunks": int(getattr(stats, "embedded_chunks", stats.chunks_indexed)),
        "skipped_existing": skipped,
        "graph_nodes": stats.nodes,
        "graph_edges": stats.edges,
        "source": source,
        "ticker": ticker,
        "warnings": list(getattr(stats, "warnings", []) or []),
        "earliest_as_of": earliest,
        "latest_as_of": latest,
    }


def _execute_ingest(
    req: IngestSECRequest,
    *,
    settings: Settings,
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    raw_cik = req.cik.strip()
    ticker = (req.ticker or "").strip().upper() or None
    has_explicit_cik = bool(raw_cik) and not (
        raw_cik in ("0000320193", "320193") and ticker not in (None, "AAPL")
    )

    asset = _find_universe_asset(ticker) if ticker else None

    if not has_explicit_cik and asset is not None and asset.market != "US":
        stats, sources = _ingest_international_asset(
            asset,
            requested_ticker=ticker,
            limit=req.limit,
            build_graph=req.build_graph,
            settings=settings,
            progress_cb=progress_cb,
        )
        return _stats_to_payload(
            stats,
            source=", ".join(sources) if sources else asset.market,
            ticker=ticker or asset.ticker,
        )

    cik = raw_cik if has_explicit_cik else ""
    if not cik and ticker:
        if progress_cb is not None:
            progress_cb(
                stage="listing",
                current=0,
                total=req.limit,
                message=f"Resolving SEC CIK for {ticker}…",
            )
        cik = _lookup_sec_cik_by_ticker(ticker, settings) or ""
    if not cik:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No SEC CIK or supported market asset found for ticker '{ticker}'. "
                "Enter a 10-digit SEC CIK or try a supported US or international ticker (e.g. AAPL, MSFT, SBIN)."
            ),
        )

    try:
        stats = pipeline.ingest_sec(
            cik=cik,
            ticker=ticker,
            forms=tuple(req.forms),
            limit=req.limit,
            build_graph=req.build_graph,
            skip_existing=True,
            progress_cb=progress_cb,
        )
    except TypeError:
        stats = pipeline.ingest_sec(
            cik=cik,
            ticker=ticker,
            forms=tuple(req.forms),
            limit=req.limit,
            build_graph=req.build_graph,
        )
    return _stats_to_payload(stats, source="sec_edgar", ticker=ticker)


def _progress_pct(stage: str, current: int, total: int) -> int:
    frac = (current / total) if total > 0 else 0.0
    frac = max(0.0, min(1.0, frac))
    ranges = {
        "queued": (2, 2),
        "listing": (5, 12),
        "downloading": (12, 42),
        "chunking": (42, 50),
        "embedding": (50, 78),
        "graph": (78, 98),
        "done": (100, 100),
    }
    lo, hi = ranges.get(stage, (10, 90))
    return int(round(lo + (hi - lo) * frac))


@app.post("/ingest/sec", dependencies=[Depends(require_api_key)])
def ingest_sec(req: IngestSECRequest) -> dict:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    provider_err = _provider_error_for_mode(provider_info["mode"])
    if req.build_graph and provider_err:
        raise HTTPException(status_code=503, detail=f"LLM provider unavailable: {provider_err}")

    try:
        return _execute_ingest(req, settings=settings)
    except HTTPException:
        raise
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "ingest_sec_failed",
            cik=req.cik.strip() or None,
            ticker=(req.ticker or "").strip().upper() or None,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502, detail=f"Filing ingestion failed: {format_provider_error(exc)}"
        ) from exc


@app.post("/ingest/sec/jobs", response_model=IngestJobRef, dependencies=[Depends(require_api_key)])
def start_ingest_sec_job(req: IngestSECRequest, background: BackgroundTasks) -> IngestJobRef:
    settings = get_settings()
    provider_info = check_provider_status(settings)
    provider_err = _provider_error_for_mode(provider_info["mode"])
    if req.build_graph and provider_err:
        raise HTTPException(status_code=503, detail=f"LLM provider unavailable: {provider_err}")

    job_id = uuid.uuid4().hex
    with _JOB_LOCK:
        _INGEST_JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": f"Queued ingestion for {req.ticker or req.cik}…",
            "current": 0,
            "total": req.limit,
            "progress": 2,
            "result": None,
            "error": None,
            "warnings": [],
            "updated_at": utcnow().isoformat(),
        }
        _prune_dict(_INGEST_JOBS)

    def _on_progress(stage: str, current: int = 0, total: int = 0, message: str = "") -> None:
        _set_ingest_job(
            job_id,
            status="running",
            stage=stage,
            current=current,
            total=total,
            progress=_progress_pct(stage, current, total),
            message=message or stage,
        )

    def _run_ingest() -> None:
        t0 = time.perf_counter()
        _on_progress("listing", 0, req.limit, f"Starting ingestion for {req.ticker or req.cik}…")
        try:
            result = _execute_ingest(req, settings=settings, progress_cb=_on_progress)
            duration_s = round(time.perf_counter() - t0, 1)
            result["duration_seconds"] = duration_s
            warnings = list(result.get("warnings") or [])
            if result.get("chunks_indexed", 0) == 0 and result.get("skipped_existing", 0) > 0:
                msg = f"All {result['skipped_existing']} recent filing(s) are already indexed."
            else:
                msg = (
                    f"Indexed {result['chunks_indexed']} chunks "
                    f"({result.get('embedded_chunks', 0)} embedded) and "
                    f"{result['graph_edges']} graph edges in {duration_s}s."
                )
            _set_ingest_job(
                job_id,
                status="done",
                stage="done",
                current=req.limit,
                total=req.limit,
                progress=100,
                message=msg,
                result=result,
                warnings=warnings,
            )
            log_event(
                logger,
                logging.INFO,
                "ingest_job_completed",
                job_id=job_id,
                ticker=req.ticker,
                chunks=result.get("chunks_indexed"),
                embedded=result.get("embedded_chunks"),
                edges=result.get("graph_edges"),
                duration_s=duration_s,
            )
        except HTTPException as exc:
            _set_ingest_job(
                job_id,
                status="error",
                stage="error",
                error=str(exc.detail),
                message=str(exc.detail),
            )
        except Exception as exc:
            formatted = format_provider_error(exc)
            _set_ingest_job(
                job_id,
                status="error",
                stage="error",
                error=formatted,
                message=formatted,
            )
            log_event(
                logger,
                logging.ERROR,
                "ingest_job_failed",
                job_id=job_id,
                ticker=req.ticker,
                error=str(exc),
            )

    background.add_task(_run_ingest)
    return IngestJobRef(
        job_id=job_id,
        status="queued",
        stage="queued",
        message=f"Queued ingestion for {req.ticker or req.cik}…",
        current=0,
        total=req.limit,
        progress=2,
    )


@app.get(
    "/ingest/jobs/{job_id}",
    response_model=IngestJobRef,
    dependencies=[Depends(require_api_key)],
)
def get_ingest_job(job_id: str) -> IngestJobRef:
    with _JOB_LOCK:
        entry = _INGEST_JOBS.get(job_id)
        if entry is None:
            raise HTTPException(404, "unknown ingestion job")
        data = dict(entry)
    return IngestJobRef(
        job_id=data["job_id"],
        status=_as_job_status(data["status"]),
        stage=str(data.get("stage") or data["status"]),
        message=str(data.get("message") or ""),
        current=int(data.get("current") or 0),
        total=int(data.get("total") or 0),
        progress=int(data.get("progress") or 0),
        result=data.get("result"),
        error=data.get("error"),
        warnings=list(data.get("warnings") or []),
    )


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

    def _check_corpus_coverage() -> str | None:
        if not req.ticker:
            return None
        sym = req.ticker.upper()
        cutoff = to_utc(req.as_of) if req.as_of else utcnow()
        bm25_docs = [
            c for c in pipeline.retriever.bm25._docs.values()
            if (c.meta.ticker or "").upper() == sym
        ]
        if not bm25_docs:
            return (
                f"No filings indexed for {sym} yet. Click 'Add filings' to ingest "
                f"{sym} filings before running research."
            )
        matching = [c for c in bm25_docs if to_utc(c.meta.as_of) <= cutoff]
        if not matching:
            dates = sorted(to_utc(c.meta.as_of).date() for c in bm25_docs)
            return (
                f"No indexed filings for {sym} on or before {cutoff.date().isoformat()}. "
                f"Available filings span {dates[0].isoformat()} to {dates[-1].isoformat()}. "
                f"Set 'Information available by' to {dates[-1].isoformat()} or later."
            )
        return None

    def _run() -> None:
        t0 = time.perf_counter()
        job_repo.update_job(job.job_id, status="running")
        _set_research_progress(
            job.job_id, stage="checking", current=0, total=1, message="Checking indexed filings…"
        )
        log_event(logger, logging.INFO, "job_started", job_id=job.job_id, ticker=req.ticker)
        try:
            coverage_err = _check_corpus_coverage()
            if coverage_err:
                job_repo.update_job(job.job_id, status="error", error=coverage_err)
                _set_research_progress(job.job_id, stage="error", message=coverage_err)
                return

            def _on_step(stage: str, current: int = 0, total: int = 0, message: str = "") -> None:
                _set_research_progress(
                    job.job_id, stage=stage, current=current, total=total, message=message
                )

            output = pipeline.research(
                req.question, req.ticker, req.as_of, progress_cb=_on_step
            )
            job_repo.update_job(job.job_id, status="done", result=output.model_dump(mode="json"))
            _set_research_progress(job.job_id, stage="done", current=1, total=1, message="Complete")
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
            friendly_err = format_provider_error(exc)
            job_repo.update_job(
                job.job_id, status="error", error=friendly_err, increment_retry=True
            )
            _set_research_progress(job.job_id, stage="error", message=friendly_err)
            log_event(
                logger,
                logging.ERROR,
                "job_failed",
                job_id=job.job_id,
                duration_ms=round(duration_ms, 1),
                error=str(exc),
            )

    background.add_task(_run)
    return JobRef(
        job_id=job.job_id,
        status=_as_job_status(job.status),
        stage="queued",
        message="Queued research run…",
    )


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
        return JobRef(
            job_id=job.job_id,
            status="error",
            stage="error",
            error=job.error or "Job execution failed",
        )
    if job.status != "done":
        with _JOB_LOCK:
            prog = dict(_RESEARCH_PROGRESS.get(job_id, {}))
        return JobRef(
            job_id=job.job_id,
            status=_as_job_status(job.status),
            stage=cast(str | None, prog.get("stage")),
            message=cast(str | None, prog.get("message")),
            current=cast(int | None, prog.get("current")),
            total=cast(int | None, prog.get("total")),
        )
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


@app.get("/model/card")
def get_model_card() -> dict[str, Any]:
    """Public read-only CAPM & walk-forward alpha benchmark model card."""
    from alpha.models.runtime_inference import load_model_card

    settings = get_settings()
    card = load_model_card(Path(settings.capm_model_card_path))
    if card is None:
        return {
            "status": "not_available",
            "message": "Run scripts/benchmark_capm_models.py to generate alpha_model_card.json.",
            "runtime_loaded": pipeline.runtime_capm_model is not None,
        }
    return {
        "status": "available",
        "runtime_loaded": pipeline.runtime_capm_model is not None,
        "ensemble_enabled": bool(settings.enable_ensemble),
        **card,
    }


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
        "is_sample": True,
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

