"""Marked Temporal Point Process (MTPP) self-supervised pretraining head.

Models the joint conditional distribution of the next trade event e_{t+1} given
the causal SSM hidden state h_t:
  p(Δt_{t+1}, side_{t+1}, size_{t+1}, Δp_{t+1} | h_t)
    = p(Δt_{t+1} | h_t) * p(marks_{t+1} | h_t, Δt_{t+1})

- Inter-arrival time Δt: Intensity-free Log-Normal Mixture (closed-form exact NLL).
- Side: Bernoulli (taker buy vs taker sell).
- Causal z-scored log trade size: Gaussian Mixture NLL.
- Price change in ticks: Categorical over [-max_tick, ..., 0, ..., +max_tick]
  (naturally captures zero-inflated microstructure + directional skew).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MTPPLossBreakdown:
    total: torch.Tensor
    dt_nll: torch.Tensor
    side_bce: torch.Tensor
    size_nll: torch.Tensor
    dprice_ce: torch.Tensor


class MTPPHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_time_components: int = 8,
        n_size_components: int = 4,
        max_price_ticks: int = 10,
        dt_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_time_components = n_time_components
        self.n_size_components = n_size_components
        self.max_price_ticks = max_price_ticks
        self.n_price_classes = 2 * max_price_ticks + 1
        self.dt_eps = dt_eps

        # Log-Normal Mixture parameters for log(dt + eps)
        self.dt_head = nn.Linear(d_model, 3 * n_time_components)

        # Condition mark predictions on [h_t, log1p(dt_{t+1} / 1e-3)]
        self.mark_fusion = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.SiLU(),
        )
        self.side_head = nn.Linear(d_model, 1)
        self.size_head = nn.Linear(d_model, 3 * n_size_components)
        self.dprice_head = nn.Linear(d_model, self.n_price_classes)

    @staticmethod
    def _gaussian_mixture_nll(
        target: torch.Tensor,
        params: torch.Tensor,
        n_comp: int,
        min_std: float = 0.05,
    ) -> torch.Tensor:
        """Exact Gaussian Mixture negative log-likelihood."""
        logits, means, raw_stds = params.split(n_comp, dim=-1)
        log_weights = F.log_softmax(logits, dim=-1)
        stds = F.softplus(raw_stds) + min_std
        z = (target.unsqueeze(-1) - means) / stds
        log_prob_comp = -0.5 * math.log(2.0 * math.pi) - torch.log(stds) - 0.5 * z.pow(2)
        log_prob = torch.logsumexp(log_weights + log_prob_comp, dim=-1)
        return -log_prob.mean()

    def forward(
        self,
        h: torch.Tensor,
        next_dt_sec: torch.Tensor,
        next_log_dt: torch.Tensor,
        next_side: torch.Tensor,
        next_z_log_size: torch.Tensor,
        next_dprice_ticks: torch.Tensor,
    ) -> MTPPLossBreakdown:
        """Compute exact MTPP negative log-likelihood over sequence positions 0..L-2.

        Args:
            h: (B, T, d_model) causal hidden states at t
            next_dt_sec: (B, T) physical inter-arrival time Δt_{t+1} >= 0
            next_log_dt: (B, T, 1) log1p(Δt_{t+1} / 1e-3)
            next_side: (B, T) in {-1, +1}
            next_z_log_size: (B, T) causal z-scored log trade size
            next_dprice_ticks: (B, T) float tick delta
        """
        # 1. Inter-arrival time NLL in log-time space: y = log(dt + eps)
        log_dt_target = torch.log(next_dt_sec.clamp_min(0.0) + self.dt_eps)
        dt_params = self.dt_head(h)
        dt_nll = self._gaussian_mixture_nll(log_dt_target, dt_params, self.n_time_components)

        # 2. Mark likelihoods conditioned on (h_t, Δt_{t+1})
        mark_h = self.mark_fusion(torch.cat([h, next_log_dt], dim=-1))

        # Side BCE: map {-1, +1} -> {0, 1}
        side_target = (next_side > 0).to(h.dtype)
        side_logits = self.side_head(mark_h).squeeze(-1)
        side_bce = F.binary_cross_entropy_with_logits(side_logits, side_target)

        # Size GMM NLL
        size_params = self.size_head(mark_h)
        size_nll = self._gaussian_mixture_nll(next_z_log_size, size_params, self.n_size_components)

        # Discretized price tick move cross-entropy
        tick_idx = (
            torch.round(next_dprice_ticks)
            .clamp(-self.max_price_ticks, self.max_price_ticks)
            .to(torch.long)
            + self.max_price_ticks
        )
        dprice_logits = self.dprice_head(mark_h)
        dprice_ce = F.cross_entropy(
            dprice_logits.reshape(-1, self.n_price_classes),
            tick_idx.reshape(-1),
        )

        total = dt_nll + side_bce + size_nll + dprice_ce
        return MTPPLossBreakdown(
            total=total,
            dt_nll=dt_nll,
            side_bce=side_bce,
            size_nll=size_nll,
            dprice_ce=dprice_ce,
        )
