from __future__ import annotations

import csv
from datetime import date, datetime, timedelta

import pytest

from alpha.config import Settings
from alpha.schemas import Direction, Evidence, Signal, SignalType
from alpha.validation.backtest import Backtester, ConfidenceCalibrator
from alpha.validation.prices import CSVPriceProvider


@pytest.fixture
def settings(tmp_path) -> Settings:
    price_dir = tmp_path / "prices"
    price_dir.mkdir()
    for ticker, step in (("TEST", 1.0), ("SPY", 0.2)):
        rows = [("date", "adj_close")]
        px, day = 100.0, date(2024, 1, 1)
        for _ in range(200):
            if day.weekday() < 5:
                rows.append((day.isoformat(), round(px, 4)))
                px += step
            day += timedelta(days=1)
        with (price_dir / f"{ticker}.csv").open("w", newline="") as fh:
            csv.writer(fh).writerows(rows)
    return Settings(price_dir=price_dir, benchmark_ticker="SPY")


def _signal(sid: str, when: datetime, direction=Direction.LONG, conf=0.6) -> Signal:
    return Signal(
        signal_id=sid, ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=direction, confidence=conf, rationale="test",
        evidence=[Evidence(chunk_id="c", doc_id="d", quote="q",
                           as_of=when - timedelta(days=1))],
        horizon_days=21, generated_at=when,
    )


def test_entry_is_next_bar_not_signal_day(settings):
    bt = Backtester(CSVPriceProvider(settings), settings)
    signal = _signal("s1", datetime(2024, 2, 1, 16, 45))
    outcome = bt._evaluate(signal)
    assert outcome is not None
    assert outcome.entry_date > date(2024, 2, 1)


def test_excess_return_strips_benchmark_drift(settings):
    bt = Backtester(CSVPriceProvider(settings), settings)
    outcome = bt._evaluate(_signal("s2", datetime(2024, 2, 1)))
    assert outcome.raw_return > outcome.excess_return > 0


def test_short_signal_in_rising_market_is_a_miss(settings):
    bt = Backtester(CSVPriceProvider(settings), settings)
    report = bt.run([_signal("s3", datetime(2024, 2, 1), direction=Direction.SHORT)])
    assert report.n_signals == 1
    assert report.hit_rate == 0.0


def test_neutral_signals_are_excluded(settings):
    bt = Backtester(CSVPriceProvider(settings), settings)
    report = bt.run([_signal("s4", datetime(2024, 2, 1), direction=Direction.NEUTRAL)])
    assert report.n_signals == 0


def test_calibrator_is_identity_without_enough_samples(settings):
    signals = [_signal(f"s{i}", datetime(2024, 2, 1) + timedelta(days=i)) for i in range(3)]
    report = Backtester(CSVPriceProvider(settings), settings).run(signals)
    cal = ConfidenceCalibrator().fit(signals, report)
    assert cal.is_stable is False
    assert cal.transform(0.62) == 0.62


def test_backtest_with_blended_signals(settings):
    from alpha.analysis.ensemble import blend_signals

    s_qual = _signal("s_qual", datetime(2024, 2, 1), direction=Direction.LONG, conf=0.6)
    s_quant = Signal(
        signal_id="s_quant", ticker="TEST", signal_type=SignalType.FUNDAMENTAL_TREND,
        direction=Direction.LONG, confidence=0.7, rationale="quant momentum",
        evidence=[Evidence(chunk_id="cq", doc_id="dq", quote="quant evidence",
                           as_of=datetime(2024, 1, 31))],
        horizon_days=21, generated_at=datetime(2024, 2, 1),
    )
    blended = blend_signals(s_qual, s_quant)

    bt = Backtester(CSVPriceProvider(settings), settings)
    report = bt.run([blended])
    assert report.n_signals == 1
    assert report.outcomes[0].signal_id == blended.signal_id


def test_isotonic_calibration_reproducibility():
    """Reproducibility test on synthetic data:

    Verifies Brier score reduction (from ~0.2548 down toward ~0.21) and monotonicity.
    """
    import random

    rng = random.Random(42)
    # Generate synthetic calibration pairs: overconfident predictor
    # Stated confidence: 0.50 to 0.90, true probability increases monotonically from 0.35 to 0.75
    pairs = []
    for _ in range(100):
        conf = round(rng.uniform(0.50, 0.90), 2)
        true_prob = 0.35 + (conf - 0.50) * 1.0  # true probability from 0.35 to 0.75
        hit = 1.0 if rng.random() < true_prob else 0.0
        pairs.append((conf, hit))

    cal = ConfidenceCalibrator(n_bins=5, min_samples=15)
    cal.fit_pairs(pairs)

    assert cal.is_stable is True
    assert cal.brier_raw is not None and cal.brier_calibrated is not None
    # Brier score should be reduced after isotonic calibration
    assert cal.brier_calibrated < cal.brier_raw

    # Monotonicity test: for any c1 < c2, transform(c1) <= transform(c2)
    eval_points = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    cal_scores = [cal.transform(p) for p in eval_points]
    for i in range(len(cal_scores) - 1):
        assert cal_scores[i] <= cal_scores[i + 1], (
            f"Monotonicity violated at {eval_points[i]} ({cal_scores[i]}) vs "
            f"{eval_points[i+1]} ({cal_scores[i+1]})"
        )
