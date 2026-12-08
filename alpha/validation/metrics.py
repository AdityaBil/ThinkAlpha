"""Backtest statistics: hit rate, information coefficient, Sharpe.

Sharpe here is the Sharpe of the *signal portfolio's* per-trade returns
annualised by the average holding period. It is a comparison metric between
signal families, not a claim about a live strategy -- no costs, no slippage,
no capacity, no position sizing.
"""

from __future__ import annotations

import math
from collections import defaultdict

TRADING_DAYS = 252


def mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs) if xs else 0.0


def stdev(xs: list[float]) -> float:
    if len(xs) < 2 or all(x == xs[0] for x in xs):
        return 0.0
    mu = mean(xs)
    return math.sqrt(math.fsum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def rank(xs: list[float]) -> list[float]:
    """Average ranks, ties shared."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation. This is the information coefficient."""
    if len(a) != len(b) or len(a) < 3:
        return 0.0
    ra, rb = rank(a), rank(b)
    mra, mrb = mean(ra), mean(rb)
    num = sum((x - mra) * (y - mrb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - mra) ** 2 for x in ra) * sum((y - mrb) ** 2 for y in rb))
    return num / den if den else 0.0


def sharpe(returns: list[float], holding_days: float) -> float:
    if len(returns) < 2 or holding_days <= 0:
        return 0.0
    mu = mean(returns)
    sd = stdev(returns)
    if sd == 0 or sd <= 1e-12 * abs(mu):
        return 0.0
    periods_per_year = TRADING_DAYS / holding_days
    return (mu / sd) * math.sqrt(periods_per_year)


def hit_rate(hits: list[bool]) -> float:
    return sum(hits) / len(hits) if hits else 0.0


def bucket_by_confidence(
    confidences: list[float], returns: list[float], edges: tuple[float, ...] = (0.4, 0.55, 0.7)
) -> dict[str, float]:
    """Mean return per confidence bucket. If this is not monotonic, the
    model's confidence carries no information and should be recalibrated."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for c, r in zip(confidences, returns):
        if c < edges[0]:
            key = f"<{edges[0]}"
        elif c < edges[1]:
            key = f"{edges[0]}-{edges[1]}"
        elif c < edges[2]:
            key = f"{edges[1]}-{edges[2]}"
        else:
            key = f">={edges[2]}"
        buckets[key].append(r)
    return {k: round(mean(v), 6) for k, v in sorted(buckets.items())}
