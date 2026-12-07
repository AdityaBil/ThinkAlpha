"""Tower B: Deep Learning Time-Series Model with Dynamic CAPM estimation.

Computes dynamic beta (beta_i) natively and estimates baseline expected return:
    E(R_i) = R_f + beta_i * (E(R_m) - R_f)
Outputs latent quantitative representation X_DL for Neural Fusion.
"""

from __future__ import annotations

import math
from datetime import datetime

import torch
import torch.nn.functional as F
from torch import nn

from alpha.schemas import CAPMFeatures


class TemporalConvBlock(nn.Module):
    """Truly causal dilated 1D convolution block with residual connection.
    Pads strictly on the left (past) so future steps are never observed."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,  # Zero symmetric padding to guarantee causality
        )
        self.relu = nn.GELU()
        self.norm = nn.BatchNorm1d(out_channels)
        self.res = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        res = self.res(x)
        if self.padding > 0:
            import torch.nn.functional as F
            x_padded = F.pad(x, (self.padding, 0))  # Pad left (past) only
        else:
            x_padded = x
        out = self.conv1(x_padded)
        out = self.norm(self.relu(out))
        return out + res


class CAPMTimeSeriesModel(nn.Module):
    """PyTorch Time-Series Model (Tower B) natively estimating dynamic CAPM."""

    def __init__(
        self,
        in_features: int = 4,
        d_model: int = 64,
        seq_len: int = 60,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_model = d_model
        self.seq_len = seq_len

        # Feature projection
        self.input_proj = nn.Linear(in_features, d_model)
        self.input_drop = nn.Dropout(dropout)

        # Bi-directional LSTM + TCN hybrid for temporal feature extraction
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Temporal attention pooling
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1),
        )

        # Causal lookback risk/CAPM sufficient-statistics projection
        self.stats_proj = nn.Linear(4, d_model)
        self.stats_drop = nn.Dropout(dropout)

        # Dynamic beta head (centered at 1.0)
        self.beta_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

        # Volatility estimation head (annualized scale)
        vol_linear = nn.Linear(32, 1)
        nn.init.constant_(vol_linear.bias, -1.0)
        self.vol_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            vol_linear,
            nn.Softplus(),
        )

        # Risk-regime embedding into latent quantitative state X_DL
        self.risk_proj = nn.Linear(2, d_model)

        # Latent feature projection for Neural Fusion
        self.latent_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _causal_window_stats(x: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal lookback risk & OLS sensitivity summary from x."""
        r_i = x[:, :, 0]
        sqrt_252 = math.sqrt(252.0)
        vol_i = torch.clamp(
            torch.std(r_i, dim=1, unbiased=False, keepdim=True) * sqrt_252,
            min=0.0,
            max=5.0,
        )
        if x.shape[2] > 1:
            r_m = x[:, :, 1]
            r_f = x[:, :, 2] if x.shape[2] > 2 else torch.zeros_like(r_i)
            vol_m = torch.clamp(
                torch.std(r_m, dim=1, unbiased=False, keepdim=True) * sqrt_252,
                min=0.0,
                max=5.0,
            )
            ex_i = r_i - r_f
            ex_m = r_m - r_f
            ex_i_c = ex_i - torch.mean(ex_i, dim=1, keepdim=True)
            ex_m_c = ex_m - torch.mean(ex_m, dim=1, keepdim=True)
            cov = torch.mean(ex_i_c * ex_m_c, dim=1, keepdim=True)
            var_m = torch.mean(ex_m_c * ex_m_c, dim=1, keepdim=True)
            ols_beta_c = torch.clamp((cov + 1e-6) / (var_m + 1e-6), min=-0.5, max=3.5) - 1.0
            mean_ex = torch.clamp(
                (torch.mean(ex_i, dim=1, keepdim=True) - torch.mean(ex_m, dim=1, keepdim=True))
                * 252.0,
                min=-3.0,
                max=3.0,
            )
        else:
            vol_m = vol_i
            ols_beta_c = torch.zeros_like(vol_i)
            mean_ex = torch.zeros_like(vol_i)
        return torch.cat([ols_beta_c, vol_i, vol_m, mean_ex], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        market_expected_return: torch.Tensor | float | None = None,
        risk_free_rate: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Tensor of shape (batch, seq_len, in_features)
               Column 0: asset returns (R_i)
               Column 1: benchmark market returns (R_m)
               Column 2: risk-free rate (R_f)
               Column 3: realized volatility or spread

        Returns:
            expected_return: (batch, 1) CAPM baseline return
            beta: (batch, 1) dynamic beta_i
            volatility: (batch, 1) estimated volatility
            latent_embedding: (batch, d_model) quantitative latent state
        """
        batch_size, _seq_len, _ = x.shape

        # 1. Temporal projection and recurrent representation (scaled from daily returns)
        x_scaled = torch.clamp(x * math.sqrt(252.0), min=-5.0, max=5.0)
        proj = self.input_drop(F.gelu(self.input_proj(x_scaled)))  # (batch, seq_len, d_model)
        lstm_out, _ = self.lstm(proj)  # (batch, seq_len, d_model)

        # 2. Attention pooling over time + causal risk sufficient statistics
        weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        context = torch.sum(lstm_out * weights, dim=1)  # (batch, d_model)
        stats_vec = self._causal_window_stats(x)
        combined_ctx = context + self.stats_drop(F.gelu(self.stats_proj(stats_vec)))

        # 3. Predict dynamic beta (centered at 1.0) and annualized volatility
        beta = 1.0 + self.beta_head(combined_ctx)  # (batch, 1)
        volatility = self.vol_head(combined_ctx) + 1e-4  # (batch, 1)
        # Pass volatility regime (detached from beta tilt) so X_DL informs risk & uncertainty
        risk_features = torch.cat([torch.zeros_like(beta), volatility], dim=-1)
        risk_embed = self.risk_proj(risk_features)
        latent_embedding = self.latent_proj(context + risk_embed)  # (batch, d_model)

        # 4. Resolve R_f and E(R_m)
        if risk_free_rate is None:
            # Use latest risk-free rate from column 2 if present
            if self.in_features > 2:
                rf = x[:, -1, 2].unsqueeze(1)
            else:
                rf = torch.zeros((batch_size, 1), device=x.device, dtype=x.dtype)
        elif isinstance(risk_free_rate, (int, float)):
            rf = torch.full((batch_size, 1), float(risk_free_rate), device=x.device, dtype=x.dtype)
        else:
            rf = risk_free_rate.view(batch_size, 1)

        if market_expected_return is None:
            # Estimate benchmark expectation from historical mean of column 1
            if self.in_features > 1:
                rm = torch.mean(x[:, :, 1], dim=1, keepdim=True)
            else:
                rm = torch.full((batch_size, 1), 0.08 / 252.0, device=x.device, dtype=x.dtype)
        elif isinstance(market_expected_return, (int, float)):
            rm = torch.full((batch_size, 1), float(market_expected_return), device=x.device, dtype=x.dtype)
        else:
            rm = market_expected_return.view(batch_size, 1)

        # 5. Native dynamic CAPM formula: E(R_i) = R_f + beta_i * (E(R_m) - R_f)
        expected_return = rf + beta * (rm - rf)

        return expected_return, beta, volatility, latent_embedding

    @torch.no_grad()
    def predict_capm_features(
        self,
        x: torch.Tensor,
        ticker: str,
        as_of: datetime,
        market_expected_return: float = 0.08,
        risk_free_rate: float = 0.04,
        benchmark_ticker: str = "SPY",
        currency: str = "USD",
    ) -> CAPMFeatures:
        """Helper to evaluate and build a typed CAPMFeatures schema."""
        self.eval()
        if x.dim() == 2:
            x = x.unsqueeze(0)

        exp_ret, beta, vol, latent = self.forward(
            x, market_expected_return=market_expected_return, risk_free_rate=risk_free_rate
        )

        return CAPMFeatures(
            ticker=ticker,
            as_of=as_of,
            beta=float(beta[0, 0].item()),
            expected_return=float(exp_ret[0, 0].item()),
            market_return=float(market_expected_return),
            risk_free_rate=float(risk_free_rate),
            volatility=float(vol[0, 0].item()),
            feature_vector=latent[0].tolist(),
            metadata={"benchmark_ticker": benchmark_ticker, "currency": currency},
        )
