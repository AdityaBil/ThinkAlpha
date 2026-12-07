"""Neural Fusion Layer: Fuses Tower A (RAG) and Tower B (DL Time-Series).

Concatenates the outputs of the two towers [X_RAG, X_DL] and uses an MLP with
cross-attention to predict residual alpha (alpha_i) and epistemic uncertainty:
    S_final = sigma(W_DL * X_DL + W_RAG * X_RAG + b)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from alpha.schemas import CAPMFeatures, Direction, FusionSignal, RAGFeatures
from alpha.utils import stable_id


class NeuralFusionNet(nn.Module):
    """PyTorch Neural Fusion Network for Two-Tower Alpha Pipeline."""

    def __init__(
        self,
        rag_dim: int = 128,
        dl_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        neutral_threshold: float = 0.005,
        is_trained: bool = False,
        checkpoint_path: str | None = None,
    ) -> None:
        super().__init__()
        self.rag_dim = rag_dim
        self.dl_dim = dl_dim
        self.hidden_dim = hidden_dim
        self.neutral_threshold = neutral_threshold
        self.is_trained = is_trained

        # Cross-tower linear projections: S_final = sigma(W_DL * X_DL + W_RAG * X_RAG + b)
        self.w_rag = nn.Linear(rag_dim, hidden_dim)
        self.w_dl = nn.Linear(dl_dim, hidden_dim)
        self.fuse_norm = nn.LayerNorm(hidden_dim)
        self.fuse_drop = nn.Dropout(dropout)

        # Cross-Attention interaction between qualitative and quantitative states
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True, dropout=dropout)

        # Deep MLP fusion block
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Output head 1: Residual Alpha (alpha_i), initialized near 0
        self.alpha_head = nn.Linear(hidden_dim // 2, 1)
        nn.init.normal_(self.alpha_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alpha_head.bias)

        # Output head 2: Epistemic Uncertainty (sigma_epistemic), fed directly from fused context
        unc_linear = nn.Linear(32, 1)
        nn.init.constant_(unc_linear.bias, -2.5)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            unc_linear,
            nn.Softplus(),
        )

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint.get("fusion_net_state", checkpoint)
            self.load_state_dict(state_dict)
            self.is_trained = True

    def forward(
        self, x_rag: torch.Tensor, x_dl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x_rag: (batch, rag_dim) qualitative representation from Tower A
            x_dl: (batch, dl_dim) quantitative time-series representation from Tower B

        Returns:
            predicted_alpha: (batch, 1) residual alpha prediction
            uncertainty: (batch, 1) epistemic standard deviation sigma
            confidence: (batch, 1) confidence score [0, 1]
        """
        # 1. Cross-modal projection: W_RAG * X_RAG + W_DL * X_DL + b
        h_rag = self.w_rag(x_rag)
        h_dl = self.w_dl(x_dl)
        fused = self.fuse_norm(F.gelu(h_rag + h_dl))  # (batch, hidden_dim)

        # 2. Cross-Attention between Tower A (qualitative) and Tower B (quantitative) tokens
        tokens = self.fuse_norm(F.gelu(torch.stack([h_rag, h_dl], dim=1)))  # (batch, 2, hidden_dim)
        attn_out, _ = self.cross_attn(tokens, tokens, tokens)
        context = fused + self.fuse_drop(attn_out.mean(dim=1))  # Residual connection

        # 3. Latent representation
        latent = self.mlp(context)

        # 4. Heads: Residual Alpha & Epistemic Uncertainty
        predicted_alpha = self.alpha_head(latent)
        uncertainty = self.uncertainty_head(context) + 1e-4

        # 5. Calibrated confidence: higher conviction when |alpha| exceeds uncertainty
        signal_to_noise = torch.abs(predicted_alpha) / uncertainty
        confidence = torch.sigmoid(signal_to_noise - 0.5)

        return predicted_alpha, uncertainty, confidence

    @torch.no_grad()
    def fuse(
        self,
        rag_features: RAGFeatures,
        capm_features: CAPMFeatures,
        horizon_days: int = 21,
    ) -> FusionSignal:
        """Fuse Tower A and Tower B representations into a validated FusionSignal."""
        self.eval()

        if rag_features.ticker != capm_features.ticker:
            raise ValueError(
                f"Ticker mismatch: RAG ({rag_features.ticker}) vs CAPM ({capm_features.ticker})"
            )

        # Point-in-time validation: latest timestamp of the two inputs
        as_of = max(rag_features.as_of, capm_features.as_of)

        # Prepare tensors
        x_rag_vec = rag_features.to_vector(target_dim=self.rag_dim)
        x_dl_vec = capm_features.to_vector(target_dim=self.dl_dim)

        x_rag_t = torch.tensor([x_rag_vec], dtype=torch.float32)
        x_dl_t = torch.tensor([x_dl_vec], dtype=torch.float32)

        pred_alpha_t, unc_t, conf_t = self.forward(x_rag_t, x_dl_t)

        alpha_val = float(pred_alpha_t[0, 0].item())
        unc_val = float(unc_t[0, 0].item())
        conf_val = float(conf_t[0, 0].item())

        # Epistemic confidence interval (95% CI: alpha +/- 1.96 * sigma)
        ci_half = 1.96 * unc_val
        ci_lower = alpha_val - ci_half
        ci_upper = alpha_val + ci_half

        # Determine directional stance based on residual threshold
        if alpha_val > self.neutral_threshold:
            direction = Direction.LONG
        elif alpha_val < -self.neutral_threshold:
            direction = Direction.SHORT
        else:
            direction = Direction.NEUTRAL

        sig_id = stable_id(rag_features.ticker, as_of.isoformat(), "fusion")

        signal = FusionSignal(
            signal_id=sig_id,
            ticker=rag_features.ticker,
            as_of=as_of,
            predicted_alpha=round(alpha_val, 6),
            confidence=round(max(0.0, min(1.0, conf_val)), 4),
            ci_lower=round(ci_lower, 6),
            ci_upper=round(ci_upper, 6),
            uncertainty=round(unc_val, 6),
            direction=direction,
            horizon_days=horizon_days,
            rag_features=rag_features,
            capm_features=capm_features,
            metadata={
                "capm_expected_return": capm_features.expected_return,
                "dynamic_beta": capm_features.beta,
                "benchmark_ticker": capm_features.metadata.get("benchmark_ticker"),
                "currency": capm_features.metadata.get("currency"),
                "sentiment_score": rag_features.sentiment_score,
                "is_trained": self.is_trained,
                "model_version": "checkpoint" if self.is_trained else "untrained_random_init",
            },
        )
        signal.assert_point_in_time()
        return signal
