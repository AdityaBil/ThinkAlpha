"""Neural Fusion Layer (Two-Tower Architecture)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from alpha.schemas import CAPMFeatures, FusionSignal, RAGFeatures

if TYPE_CHECKING:
    from alpha.models.fusion_net import NeuralFusionNet

_DEFAULT_FUSION_NET: NeuralFusionNet | None = None


def get_default_fusion_net() -> NeuralFusionNet:
    global _DEFAULT_FUSION_NET
    if _DEFAULT_FUSION_NET is None:
        from alpha.models.fusion_net import NeuralFusionNet

        _DEFAULT_FUSION_NET = NeuralFusionNet()
    return _DEFAULT_FUSION_NET


def fuse_two_towers(
    rag_features: RAGFeatures,
    capm_features: CAPMFeatures,
    fusion_net: NeuralFusionNet | None = None,
    horizon_days: int = 21,
) -> FusionSignal:
    """Neural Fusion layer for Two-Tower architecture.

    Passes concatenated [X_RAG, X_DL] through NeuralFusionNet to predict
    residual alpha and epistemic uncertainty without lookahead.
    """
    net = fusion_net or get_default_fusion_net()
    return net.fuse(rag_features, capm_features, horizon_days=horizon_days)
