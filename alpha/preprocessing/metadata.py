"""Chunk-level metadata extraction: figures, dates, candidate entities.

Deliberately rule-based. It runs on every chunk, so it has to be cheap and
deterministic; the expensive LLM-based relation extraction happens later and
only on chunks that pass a relevance filter.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from alpha.schemas import Chunk, FinancialFigure

MONEY = re.compile(
    r"""\$\s?(\d[\d,]*\.?\d*)\s*(billion|million|thousand|bn|mm|m\b|k\b)?""",
    re.IGNORECASE | re.VERBOSE,
)
PERCENT = re.compile(r"(-?\d+\.?\d*)\s?%")
DATE_PATTERNS = [
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
    re.compile(
        r"\b(January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b"
    ),
]
# Proper-noun runs, filtered against sentence-start false positives
ENTITY = re.compile(r"\b([A-Z][a-zA-Z&.\-]+(?:\s+[A-Z][a-zA-Z&.\-]+){0,4})\b")
SUFFIXES = ("Inc", "Inc.", "Corp", "Corp.", "LLC", "Ltd", "plc", "Co.", "Group", "Holdings")

SCALE_MAP: dict[str, Literal["unit", "thousand", "million", "billion"]] = {
    "billion": "billion", "bn": "billion",
    "million": "million", "mm": "million", "m": "million",
    "thousand": "thousand", "k": "thousand",
}
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]
    )
}


def extract_figures(text: str) -> list[FinancialFigure]:
    figures: list[FinancialFigure] = []
    for m in MONEY.finditer(text):
        try:
            value = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        scale = SCALE_MAP.get((m.group(2) or "").lower().rstrip("."), "unit")
        figures.append(
            FinancialFigure(
                raw=m.group(0), value=value, unit="USD", scale=scale,
                context=_window(text, m.start(), m.end()),
            )
        )
    for m in PERCENT.finditer(text):
        figures.append(
            FinancialFigure(
                raw=m.group(0), value=float(m.group(1)), unit="percent",
                context=_window(text, m.start(), m.end()),
            )
        )
    return figures[:50]


def extract_dates(text: str) -> list[date]:
    found: list[date] = []
    for m in DATE_PATTERNS[0].finditer(text):
        try:
            found.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            continue
    for m in DATE_PATTERNS[1].finditer(text):
        try:
            found.append(date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2))))
        except (ValueError, KeyError):
            continue
    return sorted(set(found))[:25]


def extract_entity_candidates(text: str) -> list[str]:
    """Cheap candidate generation. The KG builder does the real disambiguation."""
    candidates: list[str] = []
    for m in ENTITY.finditer(text):
        name = m.group(1).strip()
        if len(name) < 4 or name.isupper():
            continue
        multiword = " " in name
        has_suffix = any(name.endswith(s) for s in SUFFIXES)
        if (multiword or has_suffix) and name not in candidates:
            candidates.append(name)
    return candidates[:30]


def enrich(chunk: Chunk) -> Chunk:
    chunk.meta.figures = extract_figures(chunk.text)
    chunk.meta.dates = extract_dates(chunk.text)
    chunk.meta.entities = extract_entity_candidates(chunk.text)
    return chunk


def _window(text: str, start: int, end: int, pad: int = 60) -> str:
    return text[max(0, start - pad) : min(len(text), end + pad)].replace("\n", " ")
