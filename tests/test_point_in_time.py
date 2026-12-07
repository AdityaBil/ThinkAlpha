"""The tests that matter most: nothing from the future may leak backwards."""

from __future__ import annotations

from datetime import datetime

import pytest

from alpha.retrieval.bm25 import BM25Index
from alpha.retrieval.hybrid import HybridRetriever
from alpha.schemas import (
    Direction,
    Evidence,
    RetrievalQuery,
    Signal,
    SignalType,
)
from alpha.utils import to_utc
from tests.conftest import make_chunk

PAST = to_utc(datetime(2024, 1, 15))
FUTURE = to_utc(datetime(2024, 9, 15))
CUTOFF = to_utc(datetime(2024, 6, 1))


def test_vector_store_excludes_future_chunks(store):
    store.upsert([
        make_chunk("margin expansion in the services segment", as_of=PAST, cid="past"),
        make_chunk("margin expansion in the services segment later", as_of=FUTURE, cid="future"),
    ])
    hits = store.search(RetrievalQuery(text="margin expansion services", as_of=CUTOFF, top_k=10))
    assert [h.chunk.meta.chunk_id for h in hits] == ["past"]


def test_bm25_excludes_future_chunks():
    index = BM25Index()
    index.add([
        make_chunk("inventory turns improved materially", as_of=PAST, cid="past"),
        make_chunk("inventory turns improved materially again", as_of=FUTURE, cid="future"),
    ])
    hits = index.search(RetrievalQuery(text="inventory turns", as_of=CUTOFF, top_k=10))
    assert all(h.chunk.meta.as_of <= CUTOFF for h in hits)
    assert hits


def test_hybrid_retrieval_never_leaks(store):
    chunks = [make_chunk(f"revenue grew {i} percent", as_of=PAST, cid=f"p{i}") for i in range(5)]
    chunks += [make_chunk(f"revenue grew {i} percent later", as_of=FUTURE, cid=f"f{i}")
               for i in range(5)]
    bm25 = BM25Index()
    retriever = HybridRetriever(vector_store=store, bm25=bm25)
    retriever.index(chunks)

    result = retriever.retrieve(RetrievalQuery(text="revenue grew", as_of=CUTOFF, top_k=10))
    assert result.chunks
    assert all(sc.chunk.meta.as_of <= CUTOFF for sc in result.chunks)


def test_signal_rejects_future_evidence():
    sig = Signal(
        signal_id="s1", ticker="TEST", signal_type=SignalType.CATALYST,
        direction=Direction.LONG, confidence=0.6, rationale="because",
        evidence=[Evidence(chunk_id="c1", doc_id="d1", quote="q", as_of=FUTURE)],
        generated_at=CUTOFF,
    )
    with pytest.raises(ValueError, match="look-ahead"):
        sig.assert_point_in_time()


def test_signal_requires_evidence():
    with pytest.raises(ValueError):
        Signal(
            signal_id="s2", ticker="TEST", signal_type=SignalType.CATALYST,
            direction=Direction.LONG, confidence=0.6, rationale="vibes",
            evidence=[], generated_at=CUTOFF,
        )


def test_blended_signal_rejects_lookahead_input():
    from alpha.analysis.ensemble import blend_signals

    valid_sig = Signal(
        signal_id="s_valid", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.6, rationale="valid past",
        evidence=[Evidence(chunk_id="c_past", doc_id="d1", quote="q", as_of=PAST)],
        generated_at=CUTOFF,
    )
    future_sig = Signal(
        signal_id="s_future", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.6, rationale="future leak",
        evidence=[Evidence(chunk_id="c_future", doc_id="d2", quote="q", as_of=FUTURE)],
        generated_at=CUTOFF,
    )

    # Blending must reject the future signal rather than silently blending it
    with pytest.raises(ValueError, match="look-ahead"):
        blend_signals(valid_sig, future_sig)


def test_blended_signal_preserves_point_in_time():
    from alpha.analysis.ensemble import blend_signals

    s1 = Signal(
        signal_id="s1", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.55, rationale="r1",
        evidence=[Evidence(chunk_id="c1", doc_id="d1", quote="q1", as_of=PAST)],
        generated_at=CUTOFF,
    )
    s2 = Signal(
        signal_id="s2", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.65, rationale="r2",
        evidence=[Evidence(chunk_id="c2", doc_id="d2", quote="q2", as_of=PAST)],
        generated_at=CUTOFF,
    )
    blended = blend_signals(s1, s2)
    # Confirm it passes real assert_point_in_time()
    blended.assert_point_in_time()
    assert blended.generated_at == CUTOFF
    assert len(blended.evidence) == 2


def test_blended_signal_confidence_dynamics():
    from alpha.analysis.ensemble import blend_signals

    s_long_1 = Signal(
        signal_id="s_l1", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.60, rationale="qual long",
        evidence=[Evidence(chunk_id="c1", doc_id="d1", quote="q1", as_of=PAST)],
        generated_at=CUTOFF,
    )
    s_long_2 = Signal(
        signal_id="s_l2", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.60, rationale="quant long",
        evidence=[Evidence(chunk_id="c2", doc_id="d2", quote="q2", as_of=PAST)],
        generated_at=CUTOFF,
    )
    s_short = Signal(
        signal_id="s_s1", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.SHORT, confidence=0.60, rationale="quant short",
        evidence=[Evidence(chunk_id="c3", doc_id="d3", quote="q3", as_of=PAST)],
        generated_at=CUTOFF,
    )

    # Agreement: confidence rises
    agree = blend_signals(s_long_1, s_long_2, weight_quant=0.5)
    assert agree.direction == Direction.LONG
    assert agree.confidence > 0.60

    # Disagreement: confidence drops
    disagree = blend_signals(s_long_1, s_short, weight_quant=0.5)
    assert disagree.confidence < 0.60
