"""Authoritative multi-market universe manifest schema and loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class UniverseAsset(BaseModel):
    """A single security entry in data/universe.json."""

    ticker: str
    name: str | None = None
    exchange: str
    country: str
    market: str
    currency: str
    quote_currency: str | None = None
    primary_symbol: str
    fallback_symbol: str | None = None
    sector: str | None = None
    benchmark: str
    fallback_benchmark: str | None = None
    source_index: str
    universe_snapshot_date: str
    sec_cik: str | None = None
    sec_ticker: str | None = None
    local_code: str | None = None

    @field_validator("ticker", "primary_symbol", "benchmark")
    @classmethod
    def _clean_symbol(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("symbol cannot be empty")
        return s


class UniverseManifest(BaseModel):
    """Complete multi-market universe manifest with benchmarks and FX pairs."""

    snapshot_date: str
    base_currency: str = "USD"
    benchmarks: dict[str, str] = Field(default_factory=dict)
    benchmark_currencies: dict[str, str] = Field(default_factory=dict)
    fx_pairs: list[str] = Field(default_factory=list)
    fx_pair_map: dict[str, str | None] = Field(default_factory=dict)
    assets: list[UniverseAsset] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_deduplicated(self) -> UniverseManifest:
        seen: set[str] = set()
        dups: list[str] = []
        for a in self.assets:
            key = a.ticker.upper()
            if key in seen:
                dups.append(a.ticker)
            seen.add(key)
        if dups:
            raise ValueError(f"Duplicate tickers in universe manifest: {dups}")
        return self

    @property
    def tickers(self) -> list[str]:
        return [a.ticker for a in self.assets]

    def by_ticker(self, ticker: str) -> UniverseAsset | None:
        key = ticker.strip().upper()
        for a in self.assets:
            if a.ticker.upper() == key or a.primary_symbol.upper() == key:
                return a
        return None

    def benchmark_for(self, ticker: str) -> str:
        asset = self.by_ticker(ticker)
        if asset is None:
            raise KeyError(f"Ticker {ticker!r} is not present in universe manifest")
        return asset.benchmark

    def fx_pair_for_currency(self, currency: str) -> str | None:
        cur = currency.strip().upper()
        if cur == "GBP" and "GBP" in self.fx_pair_map:
            return self.fx_pair_map["GBP"]
        return self.fx_pair_map.get(cur)

    def required_benchmarks(self) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for sym in list(self.benchmarks.values()) + [a.benchmark for a in self.assets]:
            if sym and sym not in seen:
                seen.add(sym)
                ordered.append(sym)
        return ordered

    def summary_by_market(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for a in self.assets:
            counts[a.market] = counts.get(a.market, 0) + 1
        return counts

    def benchmark_mapping(self) -> dict[str, str]:
        return {a.ticker: a.benchmark for a in self.assets}

    def currency_mapping(self) -> dict[str, str]:
        return {a.ticker: a.currency for a in self.assets}


def manifest_sha256(path: Path) -> str:
    """Compute exact SHA-256 hash of a universe manifest file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_universe(path: Path) -> UniverseManifest:
    """Load and validate UniverseManifest from JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Universe manifest not found: {path}")
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return UniverseManifest.model_validate(payload)
