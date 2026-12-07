"""Signal backtester (spec 3.8).

Design choices that determine whether the numbers mean anything:

- Entry is the NEXT close after the signal timestamp, never the same bar. A
  10-K accepted at 16:45 ET was not tradeable at that day's close.
- Returns are excess of a benchmark over the identical window. Raw returns in
  a bull market make every long signal look predictive.
- Confidence buckets are reported so you can see whether the model's stated
  confidence is monotonic in realised return. Usually it is not, which is why
  `ConfidenceCalibrator` exists below.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from alpha.config import Settings, get_settings
from alpha.schemas import BacktestReport, Direction, Signal, SignalOutcome
from alpha.validation import metrics
from alpha.validation.prices import CSVPriceProvider, PriceProvider


class Backtester:
    def __init__(
        self, prices: PriceProvider | None = None, settings: Settings | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.prices = prices or CSVPriceProvider(self.settings)

    def run(self, signals: list[Signal]) -> BacktestReport:
        if not signals:
            return BacktestReport(
                n_signals=0,
                hit_rate=0.0,
                mean_return=0.0,
                information_coefficient=0.0,
                sharpe=0.0,
                status="insufficient_data",
                message="No signals provided for backtesting.",
            )

        outcomes = [o for o in (self._evaluate(s) for s in signals) if o is not None]
        if not outcomes:
            return BacktestReport(
                n_signals=0,
                hit_rate=0.0,
                mean_return=0.0,
                information_coefficient=0.0,
                sharpe=0.0,
                status="no_price_data",
                message="Price data unavailable for signal tickers or date range.",
            )

        by_id = {s.signal_id: s for s in signals}
        returns = [o.excess_return if o.excess_return is not None else o.raw_return
                   for o in outcomes]
        directional = [
            r * (1 if by_id[o.signal_id].direction is Direction.LONG else -1)
            for o, r in zip(outcomes, returns)
        ]
        confidences = [by_id[o.signal_id].confidence for o in outcomes]
        avg_hold = metrics.mean(
            [float((o.exit_date - o.entry_date).days) for o in outcomes]
        ) or float(self.settings.default_horizon_days)

        by_type: dict[str, list[float]] = defaultdict(list)
        for o, r in zip(outcomes, directional):
            by_type[by_id[o.signal_id].signal_type.value].append(r)

        # Compute non-overlapping directional returns per ticker to prevent inflated Sharpe
        ticker_outcomes: dict[str, list[SignalOutcome]] = defaultdict(list)
        for o in outcomes:
            ticker_outcomes[o.ticker].append(o)

        independent_returns: list[float] = []
        for _, t_outcomes in ticker_outcomes.items():
            t_outcomes.sort(key=lambda x: x.entry_date)
            last_exit = None
            for o in t_outcomes:
                if last_exit is None or o.entry_date >= last_exit:
                    r = o.excess_return if o.excess_return is not None else o.raw_return
                    d = r * (1 if by_id[o.signal_id].direction is Direction.LONG else -1)
                    independent_returns.append(d)
                    last_exit = o.exit_date

        sharpe_sample = independent_returns if len(independent_returns) >= 2 else directional

        return BacktestReport(
            n_signals=len(outcomes),
            hit_rate=metrics.hit_rate([o.hit for o in outcomes]),
            mean_return=metrics.mean(directional),
            # IC: does stated confidence rank-predict realised directional return?
            information_coefficient=metrics.spearman(confidences, directional),
            sharpe=metrics.sharpe(sharpe_sample, avg_hold),
            by_signal_type={k: round(metrics.mean(v), 6) for k, v in by_type.items()},
            confidence_buckets=metrics.bucket_by_confidence(confidences, directional),
            outcomes=outcomes,
        )

    def _evaluate(self, signal: Signal) -> SignalOutcome | None:
        if signal.direction is Direction.NEUTRAL:
            return None

        # entry on the next available bar strictly after the signal timestamp
        entry_after = (signal.generated_at + timedelta(days=1)).date()
        entry = self.prices.price_on_or_after(signal.ticker, entry_after)
        if entry is None:
            return None

        exit_after = entry[0] + timedelta(days=signal.horizon_days)
        exit_ = self.prices.price_on_or_after(signal.ticker, exit_after)
        if exit_ is None or exit_[0] <= entry[0]:
            return None

        raw = exit_[1] / entry[1] - 1.0
        excess = raw
        bench = self._benchmark_return(entry[0], exit_[0])
        if bench is not None:
            excess = raw - bench

        signed = excess if signal.direction is Direction.LONG else -excess
        return SignalOutcome(
            signal_id=signal.signal_id,
            ticker=signal.ticker,
            entry_date=entry[0],
            exit_date=exit_[0],
            entry_price=entry[1],
            exit_price=exit_[1],
            raw_return=raw,
            excess_return=excess,
            hit=signed > 0,
        )

    def _benchmark_return(self, start, end) -> float | None:
        b0 = self.prices.price_on_or_after(self.settings.benchmark_ticker, start)
        b1 = self.prices.price_on_or_after(self.settings.benchmark_ticker, end)
        if not b0 or not b1 or b0[1] == 0:
            return None
        return b1[1] / b0[1] - 1.0


class ConfidenceCalibrator:
    """Maps stated confidence onto realised hit rate using Isotonic Regression.

    Fit on out-of-sample backtest outcomes from validation. If sample size
    is below threshold, flags the calibrator as unstable (is_stable=False)
    and returns uncalibrated confidence rather than over-smoothing.
    """

    def __init__(
        self,
        n_bins: int = 5,
        min_samples: int = 15,
        use_isotonic: bool = True,
    ) -> None:
        self.n_bins = n_bins
        self.min_samples = min_samples
        self.use_isotonic = use_isotonic
        self.is_stable: bool = False
        self._map: list[tuple[float, float, float]] = []  # (lo, hi, realised)
        self._x_cal: list[float] = []
        self._y_cal: list[float] = []
        self.brier_raw: float | None = None
        self.brier_calibrated: float | None = None

    def fit(self, signals: list[Signal], report: BacktestReport) -> ConfidenceCalibrator:
        by_id = {s.signal_id: s for s in signals}
        pairs = sorted(
            (by_id[o.signal_id].confidence, 1.0 if o.hit else 0.0)
            for o in report.outcomes
            if o.signal_id in by_id
        )
        return self.fit_pairs(pairs)

    def fit_pairs(self, pairs: list[tuple[float, float]]) -> ConfidenceCalibrator:
        pairs = sorted(pairs, key=lambda p: p[0])
        threshold = max(self.min_samples, self.n_bins * 3)
        if len(pairs) < threshold:
            # Low sample count: flag as unstable, avoid over-smoothing
            self.is_stable = False
            self._map = []
            self._x_cal = []
            self._y_cal = []
            self.brier_raw = (
                sum((c - y) ** 2 for c, y in pairs) / len(pairs) if pairs else None
            )
            self.brier_calibrated = self.brier_raw
            return self

        self.is_stable = True
        self.brier_raw = sum((c - y) ** 2 for c, y in pairs) / len(pairs)

        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]

        if self.use_isotonic:
            self._fit_isotonic(xs, ys)
        else:
            self._fit_binned(pairs)

        self.brier_calibrated = sum(
            (self.transform(c) - y) ** 2 for c, y in pairs
        ) / len(pairs)
        return self

    def _fit_isotonic(self, xs: list[float], ys: list[float]) -> None:
        """Full Pool-Adjacent-Violators Algorithm (PAVA) for monotonic regression."""
        try:
            from sklearn.isotonic import IsotonicRegression

            ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            y_hat = ir.fit_transform(xs, ys).tolist()
            self._x_cal = xs
            self._y_cal = y_hat
            return
        except ImportError:
            pass

        # Standalone PAVA implementation: block = [weight, sum_y, mean_y, min_x, max_x]
        blocks: list[list[float]] = []
        for x, y in zip(xs, ys):
            b = [1.0, float(y), float(y), float(x), float(x)]
            while blocks and blocks[-1][2] >= b[2]:
                prev = blocks.pop()
                w = prev[0] + b[0]
                sy = prev[1] + b[1]
                b = [w, sy, sy / w, prev[3], b[4]]
            blocks.append(b)

        self._map = [(b[3], b[4], round(b[2], 4)) for b in blocks]
        self._x_cal = [b[3] for b in blocks]
        self._y_cal = [b[2] for b in blocks]

    def _fit_binned(self, pairs: list[tuple[float, float]]) -> None:
        size = len(pairs) // self.n_bins
        self._map = []
        for i in range(self.n_bins):
            lo = i * size
            hi = len(pairs) if i == self.n_bins - 1 else (i + 1) * size
            window = pairs[lo:hi]
            realised = sum(h for _, h in window) / len(window)
            self._map.append((window[0][0], window[-1][0], realised))

        for i in range(1, len(self._map)):
            if self._map[i][2] < self._map[i - 1][2]:
                merged = (self._map[i][2] + self._map[i - 1][2]) / 2
                self._map[i - 1] = (*self._map[i - 1][:2], merged)
                self._map[i] = (*self._map[i][:2], merged)

    def apply(self, signal: Signal) -> Signal:
        signal.calibrated_confidence = self.transform(signal.confidence)
        return signal

    def transform(self, confidence: float) -> float:
        if not self.is_stable:
            return confidence

        if self._x_cal and self._y_cal:
            import bisect

            idx = bisect.bisect_right(self._x_cal, confidence)
            if idx == 0:
                return round(float(self._y_cal[0]), 4)
            if idx >= len(self._x_cal):
                return round(float(self._y_cal[-1]), 4)
            return round(float(self._y_cal[idx - 1]), 4)

        if not self._map:
            return confidence
        for lo, hi, realised in self._map:
            if lo <= confidence <= hi:
                return round(realised, 4)
        return round(self._map[0][2] if confidence < self._map[0][0] else self._map[-1][2], 4)


IsotonicConfidenceCalibrator = ConfidenceCalibrator



def filter_signals(
    signals: list[Signal], report: BacktestReport, min_hit_rate: float = 0.5
) -> list[Signal]:
    """Drop signal types whose historical performance does not clear the bar
    (spec 3.8: 'signals below threshold are flagged/discarded before output')."""
    by_id = {s.signal_id: s for s in signals}
    type_hits: dict[str, list[bool]] = defaultdict(list)
    for o in report.outcomes:
        sig = by_id.get(o.signal_id)
        if sig:
            type_hits[sig.signal_type.value].append(o.hit)

    weak = {k for k, v in report.by_signal_type.items() if v <= 0}
    for stype, hits in type_hits.items():
        if hits and (sum(hits) / len(hits)) < min_hit_rate:
            weak.add(stype)

    return [s for s in signals if s.signal_type.value not in weak]
