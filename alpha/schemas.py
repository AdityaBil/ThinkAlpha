"""Typed contracts between pipeline stages.

Every stage takes and returns models defined here. Nothing else crosses a
stage boundary. This is what makes the pipeline composable and testable.

The single most important field in this file is `as_of`. It is the timestamp
at which a piece of information became publicly available. Every downstream
stage filters on it. Getting this wrong is how backtests end up look-ahead
biased and how a project like this produces signals that are worthless live.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from alpha.utils import ensure_utc, to_utc, utcnow

UTCDateTime = Annotated[datetime, BeforeValidator(to_utc)]
OptionalUTCDateTime = Annotated[datetime | None, BeforeValidator(ensure_utc)]

# --------------------------------------------------------------------------
# enums
# --------------------------------------------------------------------------

class SourceType(str, Enum):
    SEC_FILING = "sec_filing"
    EXCHANGE_FILING = "exchange_filing"
    REGULATORY_DISCLOSURE = "regulatory_disclosure"
    EARNINGS_CALL = "earnings_call"
    ANALYST_REPORT = "analyst_report"
    NEWS = "news"
    REFERENCE = "reference"


class DocType(str, Enum):
    TEN_K = "10-K"
    TEN_Q = "10-Q"
    EIGHT_K = "8-K"
    TWENTY_F = "20-F"
    FORTY_F = "40-F"
    SIX_K = "6-K"
    CORPORATE_ANNOUNCEMENT = "corporate_announcement"
    RNS_ANNOUNCEMENT = "rns_announcement"
    TRANSCRIPT = "transcript"
    PDF_REPORT = "pdf_report"
    NEWS_ARTICLE = "news_article"
    OTHER = "other"


class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class SignalType(str, Enum):
    FUNDAMENTAL_TREND = "fundamental_trend"
    RISK_DISCLOSURE = "risk_disclosure"
    CATALYST = "catalyst"
    SENTIMENT_SHIFT = "sentiment_shift"
    RELATIONSHIP = "relationship"


class NodeLabel(str, Enum):
    COMPANY = "Company"
    PERSON = "Person"
    EVENT = "Event"
    INDUSTRY = "Industry"
    METRIC = "Metric"


# --------------------------------------------------------------------------
# ingestion
# --------------------------------------------------------------------------

class DocumentMeta(BaseModel):
    """Provenance for a raw document. Immutable once ingested."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(description="Stable hash of source_url + content")
    ticker: str | None = None
    cik: str | None = Field(default=None, description="SEC central index key")
    company_name: str | None = None
    source_type: SourceType
    doc_type: DocType
    source_url: str | None = None
    source: str | None = None
    country: str | None = None
    exchange: str | None = None
    # publication / filing timestamp -- the point-in-time gate
    as_of: UTCDateTime
    fiscal_period_end: date | None = None
    language: str = "en"
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ticker")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.upper() if v else v


class RawDocument(BaseModel):
    """Normalised text + provenance. Output of every ingestion parser."""

    meta: DocumentMeta
    text: str
    sections: dict[str, str] = Field(
        default_factory=dict,
        description="Section label -> text, e.g. 'Item 1A. Risk Factors'",
    )

    def __len__(self) -> int:
        return len(self.text)


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------

class FinancialFigure(BaseModel):
    raw: str
    value: float | None = None
    unit: Literal["USD", "percent", "count", "unknown"] = "unknown"
    scale: Literal["unit", "thousand", "million", "billion"] = "unit"
    context: str | None = None

    @property
    def normalised(self) -> float | None:
        if self.value is None:
            return None
        mult = {"unit": 1, "thousand": 1e3, "million": 1e6, "billion": 1e9}
        return self.value * mult[self.scale]


class ChunkMeta(BaseModel):
    chunk_id: str
    doc_id: str
    ticker: str | None = None
    source_type: SourceType
    doc_type: DocType
    as_of: UTCDateTime
    section: str | None = None
    position: int = 0
    source_url: str | None = None
    accession: str | None = None
    title: str | None = None
    publisher: str | None = None
    entities: list[str] = Field(default_factory=list)
    figures: list[FinancialFigure] = Field(default_factory=list)
    dates: list[date] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    meta: ChunkMeta
    text: str
    embedding: list[float] | None = None

    @property
    def token_estimate(self) -> int:
        return len(self.text) // 4


# --------------------------------------------------------------------------
# knowledge graph
# --------------------------------------------------------------------------

class GraphNode(BaseModel):
    node_id: str
    label: NodeLabel
    name: str
    props: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source_id: str
    target_id: str
    relation: str = Field(description="e.g. executive_of, subsidiary_of, mentions")
    as_of: UTCDateTime
    doc_id: str | None = None
    confidence: float = 1.0
    props: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------

class RetrievalQuery(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    tickers: list[str] = Field(default_factory=list)
    source_types: list[SourceType] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    # hard point-in-time cutoff -- nothing published after this is visible
    as_of: OptionalUTCDateTime = None
    top_k: int = Field(default=12, ge=1, le=100)
    graph_hops: int = Field(default=1, ge=0, le=5)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    # per-retriever contributions, useful for debugging fusion weights
    components: dict[str, float] = Field(default_factory=dict)
    retriever: str = "hybrid"


class RetrievalResult(BaseModel):
    query: RetrievalQuery
    chunks: list[ScoredChunk] = Field(default_factory=list)
    graph_context: list[GraphEdge] = Field(default_factory=list)
    latency_ms: float | None = None


# --------------------------------------------------------------------------
# agent
# --------------------------------------------------------------------------

class AgentStep(BaseModel):
    index: int
    kind: Literal["plan", "retrieve", "tool", "reason", "synthesise"]
    thought: str | None = None
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: Any | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    started_at: UTCDateTime = Field(default_factory=utcnow)


class ReasoningTrail(BaseModel):
    question: str
    steps: list[AgentStep] = Field(default_factory=list)
    total_tokens: int = 0

    def add(self, step: AgentStep) -> None:
        self.steps.append(step)

    @property
    def evidence_ids(self) -> list[str]:
        seen: list[str] = []
        for s in self.steps:
            for cid in s.evidence_chunk_ids:
                if cid not in seen:
                    seen.append(cid)
        return seen


# --------------------------------------------------------------------------
# analysis + alpha
# --------------------------------------------------------------------------

class Evidence(BaseModel):
    chunk_id: str
    doc_id: str
    quote: str = Field(max_length=400)
    as_of: UTCDateTime
    source_url: str | None = None
    accession: str | None = None
    title: str | None = None
    publisher: str | None = None
    doc_type: DocType | str | None = None


class Finding(BaseModel):
    category: Literal["trend", "risk", "catalyst", "sentiment", "relationship"]
    statement: str
    polarity: Literal["positive", "negative", "neutral"] = "neutral"
    magnitude: float = Field(default=0.0, ge=-1.0, le=1.0)
    horizon_days: int | None = None
    evidence: list[Evidence] = Field(default_factory=list)


class FinancialAnalysis(BaseModel):
    ticker: str
    as_of: UTCDateTime
    findings: list[Finding] = Field(default_factory=list)
    management_tone: float = Field(default=0.0, ge=-1.0, le=1.0)
    notes: str | None = None


class Signal(BaseModel):
    """The unit the validator scores and the API serves."""

    signal_id: str
    ticker: str
    signal_type: SignalType
    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[Evidence] = Field(default_factory=list)
    horizon_days: int = Field(default=21, ge=1, le=365)
    # when the signal became actionable; must be >= as_of of all evidence
    generated_at: UTCDateTime
    model_version: str = "v0"
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("evidence")
    @classmethod
    def _evidence_not_empty(cls, v: list[Evidence]) -> list[Evidence]:
        if not v:
            raise ValueError("a signal without evidence is not a signal")
        return v

    def assert_point_in_time(self) -> None:
        """Raise if any evidence post-dates the signal timestamp."""
        for e in self.evidence:
            if e.as_of > self.generated_at:
                raise ValueError(
                    f"look-ahead: evidence {e.chunk_id} @ {e.as_of} "
                    f"newer than signal @ {self.generated_at}"
                )


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

class SignalOutcome(BaseModel):
    signal_id: str
    ticker: str
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    raw_return: float
    excess_return: float | None = None
    hit: bool


class BacktestReport(BaseModel):
    n_signals: int
    hit_rate: float
    mean_return: float
    information_coefficient: float
    sharpe: float
    by_signal_type: dict[str, float] = Field(default_factory=dict)
    confidence_buckets: dict[str, float] = Field(default_factory=dict)
    outcomes: list[SignalOutcome] = Field(default_factory=list)
    status: Literal["completed", "insufficient_data", "no_price_data"] = "completed"
    message: str | None = None


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

class ResearchOutput(BaseModel):
    question: str
    ticker: str | None = None
    as_of: UTCDateTime
    report_markdown: str
    signals: list[Signal] = Field(default_factory=list)
    analysis: FinancialAnalysis | None = None
    trail: ReasoningTrail
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# --------------------------------------------------------------------------
# two-tower deep learning & fusion schemas
# --------------------------------------------------------------------------

class RAGFeatures(BaseModel):
    """Structured qualitative state vector output from Tower A (LLM + FinBERT)."""

    ticker: str
    as_of: UTCDateTime
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0, description="FinBERT/LLM tone polarity")
    sentiment_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Risk factor density / intensity")
    catalyst_score: float = Field(default=0.0, ge=-1.0, le=1.0, description="Catalyst event directional impact")
    trend_score: float = Field(default=0.0, ge=-1.0, le=1.0, description="Fundamental trajectory magnitude")
    feature_vector: list[float] = Field(
        default_factory=list,
        description="Dense vector embedding representing the synthesized qualitative narrative",
    )
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Chunk IDs supporting this qualitative representation",
    )
    provenance: Literal["real", "synthetic", "fallback", "missing"] = "real"
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_vector(self, target_dim: int | None = None) -> list[float]:
        """Return dense feature vector. If empty, packs scalar features."""
        if self.feature_vector:
            vec = list(self.feature_vector)
            if target_dim and len(vec) != target_dim:
                if len(vec) < target_dim:
                    vec = vec + [0.0] * (target_dim - len(vec))
                else:
                    vec = vec[:target_dim]
            return vec
        base = [
            self.sentiment_score,
            self.sentiment_confidence,
            self.risk_score,
            self.catalyst_score,
            self.trend_score,
        ]
        if target_dim:
            if len(base) < target_dim:
                base = base + [0.0] * (target_dim - len(base))
            else:
                base = base[:target_dim]
        return base


class CAPMFeatures(BaseModel):
    """Structured output from Tower B (DL time-series model) with dynamic CAPM estimation."""

    ticker: str
    as_of: UTCDateTime
    beta: float = Field(description="Dynamic conditional beta (beta_i) derived from DL time-series model")
    expected_return: float = Field(description="Baseline CAPM expected return: E(R_i) = R_f + beta_i * (E(R_m) - R_f)")
    market_return: float = Field(default=0.0, description="Expected / benchmark market return E(R_m)")
    risk_free_rate: float = Field(default=0.0, description="Risk-free rate R_f")
    volatility: float = Field(default=0.0, ge=0.0, description="Forecasted or realized idiosyncratic volatility")
    feature_vector: list[float] = Field(
        default_factory=list,
        description="Latent embedding vector from the time-series encoder (Tower B)",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_vector(self, target_dim: int | None = None) -> list[float]:
        """Return latent time-series vector. If empty, packs scalar metrics."""
        if self.feature_vector:
            vec = list(self.feature_vector)
            if target_dim and len(vec) != target_dim:
                if len(vec) < target_dim:
                    vec = vec + [0.0] * (target_dim - len(vec))
                else:
                    vec = vec[:target_dim]
            return vec
        base = [self.beta, self.expected_return, self.market_return, self.risk_free_rate, self.volatility]
        if target_dim:
            if len(base) < target_dim:
                base = base + [0.0] * (target_dim - len(base))
            else:
                base = base[:target_dim]
        return base


class FusionSignal(BaseModel):
    """The final output of the Neural Fusion layer predicting residual alpha and uncertainty."""

    signal_id: str
    ticker: str
    as_of: UTCDateTime
    predicted_alpha: float = Field(description="Predicted residual alpha (alpha_i) beyond CAPM baseline")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Confidence score")
    ci_lower: float = Field(description="Lower bound of confidence interval (epistemic uncertainty)")
    ci_upper: float = Field(description="Upper bound of confidence interval (epistemic uncertainty)")
    uncertainty: float = Field(default=0.0, ge=0.0, description="Epistemic standard deviation sigma_epistemic")
    direction: Direction = Field(default=Direction.NEUTRAL, description="Directional stance based on residual alpha")
    horizon_days: int = Field(default=21, description="Investment horizon in days")
    rag_features: RAGFeatures | None = None
    capm_features: CAPMFeatures | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def assert_point_in_time(self) -> None:
        """Enforce point-in-time consistency on nested features."""
        if self.rag_features and self.rag_features.as_of > self.as_of:
            raise ValueError(
                f"look-ahead: RAGFeatures as_of {self.rag_features.as_of} is newer than FusionSignal as_of {self.as_of}"
            )
        if self.capm_features and self.capm_features.as_of > self.as_of:
            raise ValueError(
                f"look-ahead: CAPMFeatures as_of {self.capm_features.as_of} is newer than FusionSignal as_of {self.as_of}"
            )

    def to_signal(self) -> Signal:
        """Convert FusionSignal to standard Signal for ensembling and pipeline consumption."""
        ev = Evidence(
            chunk_id=f"quant_fusion_{self.ticker}_{self.as_of.strftime('%Y%m%d')}",
            doc_id=f"market_data_{self.ticker}",
            quote=(
                f"Neural Fusion quantitative evidence: predicted residual alpha={self.predicted_alpha:+.4f} "
                f"[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}] with epistemic uncertainty={self.uncertainty:.4f}."
            ),
            as_of=self.as_of,
            source_url=f"market_data://prices/{self.ticker}",
        )
        return Signal(
            signal_id=self.signal_id,
            ticker=self.ticker,
            signal_type=SignalType.FUNDAMENTAL_TREND,
            direction=self.direction,
            confidence=self.confidence,
            calibrated_confidence=None,
            rationale=(
                f"Neural Fusion Alpha: {self.predicted_alpha:+.4f} "
                f"[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}] "
                f"(uncertainty={self.uncertainty:.4f})"
            ),
            evidence=[ev],
            horizon_days=self.horizon_days,
            generated_at=self.as_of,
            model_version=str(self.metadata.get("model_version", "neural-fusion-v1")),
        )
