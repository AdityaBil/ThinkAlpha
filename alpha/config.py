"""Central configuration. Everything reads from here, nothing reads os.environ."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(ROOT / ".env"), ".env"), env_prefix="ALPHA_", extra="ignore"
    )

    # --- deployment & API security ---
    api_key: str | None = None
    cors_origins: str = ""
    strict_backends: bool = False

    # --- LLM ---
    llm_provider: Literal["anthropic", "openai", "gemini", "echo"] = "anthropic"
    llm_model: str = "claude-sonnet-4-5"
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.0
    llm_max_retries: int = 3
    llm_timeout_seconds: float = 30.0
    llm_base_url: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None

    # --- embeddings ---
    embedding_provider: Literal[
        "voyage", "openai", "gemini", "hashing", "sentence_transformers", "fastembed"
    ] = "hashing"
    embedding_model: str = "voyage-finance-2"
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: str | None = None
    embedding_dim: int = 1024
    embedding_base_url: str | None = None
    voyage_api_key: str | None = None

    # --- optional distilled extraction model (e.g. Qwen QLoRA behind OpenAI-compat endpoint) ---
    extraction_provider: Literal["default", "openai_compat", "gemini", "echo"] = "default"
    extraction_model: str | None = None
    extraction_base_url: str | None = None
    extraction_api_key: str | None = None
    extraction_timeout_seconds: float = 20.0
    extraction_fallback_to_default: bool = True

    # --- stores ---
    postgres_dsn: str = "postgresql+psycopg://alpha:alpha@localhost:5432/alpha"
    vector_backend: Literal["pgvector", "memory"] = "memory"
    graph_backend: Literal["neo4j", "networkx"] = "networkx"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j"

    # --- ingestion ---
    sec_user_agent: str = Field(
        default="alpha-pipeline research contact@example.com",
        description="SEC requires a descriptive UA or it 403s you",
    )
    sec_rate_limit_per_sec: float = 8.0
    sec_max_retries: int = 3
    sec_timeout_seconds: float = 30.0

    # --- chunking ---
    chunk_target_tokens: int = 800
    chunk_overlap_tokens: int = 120

    # --- retrieval fusion weights ---
    w_vector: float = 0.55
    w_bm25: float = 0.30
    w_graph: float = 0.15

    # --- agent ---
    agent_max_steps: int = 4
    agent_max_subqueries: int = 3
    agent_token_budget: int = 50000

    # --- analysis ---
    finbert_enabled: bool = False
    finbert_model: str = "ProsusAI/finbert"

    # --- alpha generation & ensemble ---
    enable_ensemble: bool = False
    ensemble_quant_weight: float = 0.5
    model_checkpoint_path: str | None = None
    capm_model_card_path: str = str(ROOT / "data" / "models" / "alpha_model_card.json")
    capm_model_weights_path: str = str(ROOT / "data" / "models" / "alpha_model_weights.npz")

    # --- validation ---
    min_signal_confidence: float = 0.35
    default_horizon_days: int = 21
    benchmark_ticker: str = "SPY"
    calibration_min_samples: int = 15

    data_dir: Path = ROOT / "data"
    price_dir: Path = ROOT / "data" / "prices"
    universe_path: Path = ROOT / "data" / "universe.json"
    rag_features_path: Path = ROOT / "data" / "rag_features.jsonl"
    documents_dir: Path = ROOT / "data" / "documents"
    base_currency: str = "USD"


@lru_cache
def get_settings() -> Settings:
    return Settings()
