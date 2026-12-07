from __future__ import annotations

from datetime import datetime

from alpha.ingestion.sec import SECFilingParser
from alpha.preprocessing.chunker import SemanticChunker
from alpha.preprocessing.metadata import extract_dates, extract_figures
from alpha.preprocessing.pipeline import Preprocessor
from alpha.utils import to_utc

HTML = """<html><body>
<p>Item 1A. Risk Factors</p>
<p>{risk}</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>{mda}</p>
</body></html>"""


def _doc():
    return SECFilingParser().parse(
        HTML.format(risk="Supplier concentration risk. " * 40,
                    mda="Services revenue grew 14% to $22.3 billion. " * 40),
        form="10-K", cik="1", ticker="TEST", filing_date="2024-02-01",
        acceptance="2024-02-01T16:45:00", period="2023-12-31",
        accession="a1", url="https://example.com/x.htm",
    )


def test_as_of_uses_acceptance_not_period_end():
    doc = _doc()
    assert doc.meta.as_of == to_utc(datetime(2024, 2, 1, 16, 45))
    assert doc.meta.fiscal_period_end.isoformat() == "2023-12-31"
    assert doc.meta.as_of.date() > doc.meta.fiscal_period_end


def test_sections_are_split_and_labelled():
    doc = _doc()
    labels = " ".join(doc.sections).lower()
    assert "item 1a" in labels and "item 7" in labels


def test_chunks_inherit_section_and_timestamp():
    chunks = SemanticChunker().chunk(_doc())
    assert chunks
    assert all(c.meta.as_of == to_utc(datetime(2024, 2, 1, 16, 45)) for c in chunks)
    assert {c.meta.section for c in chunks}


def test_dedup_drops_repeated_boilerplate():
    doc = _doc()
    chunks = Preprocessor().run([doc, doc])  # same doc twice
    once = Preprocessor().run([doc])
    assert len(chunks) == len(once)


def test_figure_extraction():
    figs = extract_figures("Revenue of $22.3 billion, up 14% from $19.6 billion.")
    money = [f for f in figs if f.unit == "USD"]
    assert money[0].normalised == 22.3e9
    assert any(f.unit == "percent" and f.value == 14 for f in figs)


def test_date_extraction():
    dates = extract_dates("Filed on 2024-02-01 covering the period to December 31, 2023.")
    assert len(dates) == 2
