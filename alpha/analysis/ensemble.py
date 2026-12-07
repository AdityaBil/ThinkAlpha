"""Alpha ensembling: blends qualitative (LLM) and quantitative (Transformer) signals.

Two invariants enforced:
1. Schema boundaries: Consumes and returns real alpha.schemas.Signal instances.
2. Point-in-time discipline: Rejects any signal or evidence post-dating generated_at
   by invoking Signal.assert_point_in_time().
"""

from __future__ import annotations

from collections.abc import Sequence

from alpha.schemas import Direction, Evidence, Signal
from alpha.utils import stable_id


def blend_signals(
    qual_signal: Signal,
    quant_signal: Signal,
    weight_quant: float = 0.5,
) -> Signal:
    """Blend a qualitative signal and a quantitative signal into one auditable Signal.

    - Confidence rises when the two sources agree.
    - Confidence drops when they disagree.
    - Rejects input or merged point-in-time violations.
    """
    # 1. Point-in-time validation on inputs (mandatory, never bypassed)
    qual_signal.assert_point_in_time()
    quant_signal.assert_point_in_time()

    if qual_signal.ticker != quant_signal.ticker:
        raise ValueError(
            f"Cannot blend signals for different tickers: {qual_signal.ticker} vs {quant_signal.ticker}"
        )

    # 2. Point-in-time timestamp: latest of the two signal generation timestamps
    blended_time = max(qual_signal.generated_at, quant_signal.generated_at)

    # 3. Merge and deduplicate evidence
    merged_evidence: list[Evidence] = list(qual_signal.evidence)
    seen_chunk_ids = {e.chunk_id for e in merged_evidence}
    for e in quant_signal.evidence:
        if e.chunk_id not in seen_chunk_ids:
            merged_evidence.append(e)
            seen_chunk_ids.add(e.chunk_id)

    # 4. Ensembling dynamics: Agreement boost & Disagreement penalty
    w_quant = max(0.0, min(1.0, float(weight_quant)))
    w_qual = 1.0 - w_quant

    d_qual = qual_signal.direction
    d_quant = quant_signal.direction
    c_qual = qual_signal.confidence
    c_quant = quant_signal.confidence

    base_conf = w_qual * c_qual + w_quant * c_quant

    if d_qual == d_quant:
        # Case A: Agreement
        blended_direction = d_qual
        if d_qual == Direction.NEUTRAL:
            blended_conf = base_conf
        else:
            # Boost confidence when both agree
            agreement_bonus = 0.15 * min(c_qual, c_quant) + 0.05
            blended_conf = min(1.0, base_conf + agreement_bonus)
    elif d_qual != Direction.NEUTRAL and d_quant != Direction.NEUTRAL:
        # Case B: Direct conflict (e.g. LONG vs SHORT)
        # Conviction score: +1 for LONG, -1 for SHORT
        val_qual = (1.0 if d_qual == Direction.LONG else -1.0) * c_qual * w_qual
        val_quant = (1.0 if d_quant == Direction.LONG else -1.0) * c_quant * w_quant
        net_val = val_qual + val_quant

        disagreement_penalty = 0.25 * (c_qual + c_quant) / 2.0
        blended_conf = max(0.0, abs(net_val) - disagreement_penalty)

        if abs(net_val) < 0.10 or blended_conf < 0.15:
            blended_direction = Direction.NEUTRAL
        elif net_val > 0:
            blended_direction = Direction.LONG
        else:
            blended_direction = Direction.SHORT
    else:
        # Case C: One is NEUTRAL and the other is directional
        active = qual_signal if d_qual != Direction.NEUTRAL else quant_signal
        active_w = w_qual if d_qual != Direction.NEUTRAL else w_quant
        blended_direction = active.direction
        # Slight discount because the other source found no edge
        blended_conf = max(0.0, active.confidence * (active_w + 0.2))

    blended_conf = round(max(0.0, min(1.0, blended_conf)), 4)

    # 5. Composite rationale with full audit trail
    rationale = (
        f"[Ensemble Blended: qual={d_qual.value} (conf={c_qual:.2f}, w={w_qual:.2f}), "
        f"quant={d_quant.value} (conf={c_quant:.2f}, w={w_quant:.2f}) -> "
        f"{blended_direction.value} (conf={blended_conf:.2f})] "
        f"Qualitative: {qual_signal.rationale} | "
        f"Quantitative: {quant_signal.rationale}"
    )

    blended_signal = Signal(
        signal_id=stable_id(
            qual_signal.ticker,
            blended_time,
            f"ensemble:{qual_signal.signal_id}:{quant_signal.signal_id}",
        ),
        ticker=qual_signal.ticker,
        signal_type=qual_signal.signal_type,
        direction=blended_direction,
        confidence=blended_conf,
        rationale=rationale,
        evidence=merged_evidence,
        horizon_days=min(qual_signal.horizon_days, quant_signal.horizon_days),
        generated_at=blended_time,
        model_version="ensemble-v1",
    )

    # 6. Validate point-in-time on the output signal
    blended_signal.assert_point_in_time()
    return blended_signal


def match_and_blend_signals(
    qual_signals: Sequence[Signal],
    quant_signals: Sequence[Signal],
    weight_quant: float = 0.5,
) -> list[Signal]:
    """Pair matching signals by ticker and blend them.

    Unmatched qualitative signals are preserved.
    """
    quant_by_ticker: dict[str, list[Signal]] = {}
    for qs in quant_signals:
        quant_by_ticker.setdefault(qs.ticker, []).append(qs)

    blended_results: list[Signal] = []
    used_quant_ids: set[str] = set()

    for qual in qual_signals:
        candidates = [
            qs for qs in quant_by_ticker.get(qual.ticker, [])
            if qs.signal_id not in used_quant_ids and qs.generated_at <= qual.generated_at
        ]
        if candidates:
            # Pick candidate closest in time
            best_quant = max(candidates, key=lambda s: s.generated_at)
            used_quant_ids.add(best_quant.signal_id)
            blended = blend_signals(qual, best_quant, weight_quant=weight_quant)
            blended_results.append(blended)
        else:
            blended_results.append(qual)

    return blended_results


# --------------------------------------------------------------------------
# Neural Fusion Layer (Two-Tower Architecture)
# --------------------------------------------------------------------------
from typing import Any


def fuse_two_towers(
    rag_features: Any,
    capm_features: Any,
    fusion_net: Any | None = None,
    horizon_days: int = 21,
) -> Any:
    """Neural Fusion layer for Two-Tower architecture (lazy-loaded)."""
    from alpha.analysis.neural_fusion import fuse_two_towers as _fuse

    return _fuse(rag_features, capm_features, fusion_net=fusion_net, horizon_days=horizon_days)
