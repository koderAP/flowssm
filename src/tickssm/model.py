"""FlowSSM: Continuous-Time Selective SSM + MTPP + Multi-Horizon Market-JEPA.

Combines:
  1. Δt-conditioned Selective SSM with multi-scale decay & exact stateful carry.
  2. Next-event Marked Temporal Point Process (MTPP) head for fine microstructure.
  3. Multi-Horizon Self-Supervised Summary & Latent JEPA heads (+16, +64, +192 events)
     so the backbone learns slow/medium-horizon volatility, arrival rate, and order-flow
     regimes rather than only 30ms tick-to-tick dynamics.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tickssm.mtpp import MTPPHead
from tickssm.ssm import ContinuousTimeSSMBlock, RMSNorm, SSMBlockState


@dataclass
class FlowSSMConfig:
    in_features: int = 6          # [log_dt, side, log_size, z_log_size, arcsinh(dprice), arcsinh(ret_bps)]
    d_model: int = 64
    n_layers: int = 2
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dropout: float = 0.05
    n_time_components: int = 8
    n_size_components: int = 4
    max_price_ticks: int = 10
    jepa_horizons: tuple[int, ...] = (16, 64, 192)
    jepa_weight: float = 1.0
    summary_weight: float = 2.0
    vicreg_weight: float = 1.0
    ema_decay: float = 0.99
    grad_checkpoint: bool = False
    a_min: float = 0.005

    def to_dict(self) -> dict:
        d = asdict(self)
        d["jepa_horizons"] = list(self.jepa_horizons)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> FlowSSMConfig:
        d = dict(d)
        if "jepa_horizons" in d:
            d["jepa_horizons"] = tuple(d["jepa_horizons"])
        return cls(**d)


@dataclass
class PretrainLossBreakdown:
    total: torch.Tensor
    dt_nll: torch.Tensor
    side_bce: torch.Tensor
    size_nll: torch.Tensor
    dprice_ce: torch.Tensor
    jepa_loss: torch.Tensor
    summary_loss: torch.Tensor
    vicreg_loss: torch.Tensor
    emb_std: torch.Tensor


class FlowSSMBackbone(nn.Module):
    """Core Δt-conditioned SSM encoder (shared architecture for online & EMA target)."""

    def __init__(self, config: FlowSSMConfig) -> None:
        super().__init__()
        self.grad_checkpoint = config.grad_checkpoint
        self.input_proj = nn.Sequential(
            nn.Linear(config.in_features, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.layers = nn.ModuleList(
            [
                ContinuousTimeSSMBlock(
                    d_model=config.d_model,
                    d_state=config.d_state,
                    d_conv=config.d_conv,
                    expand=config.expand,
                    dropout=config.dropout,
                    a_min=config.a_min,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        log_dt: torch.Tensor,
        states: list[SSMBlockState] | None = None,
    ) -> tuple[torch.Tensor, list[SSMBlockState]]:
        h = self.input_proj(x)
        new_states: list[SSMBlockState] = []
        for idx, layer in enumerate(self.layers):
            st = None if states is None else states[idx]
            if self.training and self.grad_checkpoint and st is None:
                h = torch.utils.checkpoint.checkpoint(
                    lambda _h, _dt, _layer=layer: _layer(_h, _dt, None)[0],
                    h,
                    log_dt,
                    use_reentrant=False,
                )
            else:
                h, new_st = layer(h, log_dt, state=st)
                new_states.append(new_st)
        return self.final_norm(h), new_states

    def init_states(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> list[SSMBlockState]:
        return [layer.init_state(batch_size, device, dtype) for layer in self.layers]

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        log_dt_t: torch.Tensor,
        states: list[SSMBlockState],
    ) -> tuple[torch.Tensor, list[SSMBlockState]]:
        h = self.input_proj(x_t)
        new_states: list[SSMBlockState] = []
        for layer, st in zip(self.layers, states):
            h, new_st = layer.step(h, log_dt_t, st)
            new_states.append(new_st)
        return self.final_norm(h), new_states


class FlowSSM(nn.Module):
    """Self-supervised continuous-time order-flow foundation model (SSM + MTPP + Market-JEPA)."""

    def __init__(self, config: FlowSSMConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = FlowSSMBackbone(config)

        # EMA target encoder for Market-JEPA multi-horizon latent prediction (no gradients)
        self.target_backbone = copy.deepcopy(self.backbone)
        for p in self.target_backbone.parameters():
            p.requires_grad_(False)

        self.mtpp_head = MTPPHead(
            d_model=config.d_model,
            n_time_components=config.n_time_components,
            n_size_components=config.n_size_components,
            max_price_ticks=config.max_price_ticks,
        )

        # Market-JEPA predictors: map h_t -> predicted target latent h_{t + H}
        self.jepa_predictors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.d_model, config.d_model),
                    nn.SiLU(),
                    nn.Linear(config.d_model, config.d_model),
                )
                for _ in config.jepa_horizons
            ]
        )

        # Self-supervised multi-horizon summary head: for each horizon H in jepa_horizons,
        # predict 5 purely self-supervised window statistics computed on the fly from the raw
        # event stream: [log1p(elapsed_sec), log1p(realized_vol_bps), arcsinh(net_ret_bps),
        # net_signed_flow, mean_log_size].
        self.summary_head = nn.Linear(config.d_model, 5 * len(config.jepa_horizons))

    @torch.no_grad()
    def update_ema(self) -> None:
        decay = self.config.ema_decay
        for p_online, p_target in zip(self.backbone.parameters(), self.target_backbone.parameters()):
            p_target.data.mul_(decay).add_(p_online.data, alpha=1.0 - decay)

    def encode(
        self,
        x: torch.Tensor,
        log_dt: torch.Tensor,
        states: list[SSMBlockState] | None = None,
    ) -> torch.Tensor:
        h, _ = self.backbone(x, log_dt, states=states)
        return h

    def encode_stateful(
        self,
        x: torch.Tensor,
        log_dt: torch.Tensor,
        states: list[SSMBlockState] | None = None,
    ) -> tuple[torch.Tensor, list[SSMBlockState]]:
        return self.backbone(x, log_dt, states=states)

    def init_states(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> list[SSMBlockState]:
        return self.backbone.init_states(batch_size, device, dtype)

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        log_dt_t: torch.Tensor,
        states: list[SSMBlockState],
    ) -> tuple[torch.Tensor, list[SSMBlockState]]:
        return self.backbone.step(x_t, log_dt_t, states)

    @staticmethod
    def _window_sum(prefix: torch.Tensor, horizon: int) -> torch.Tensor:
        """Compute sum_{j=t+1}^{t+H} val_j from prefix sum of shape (B, L+1)."""
        return prefix[:, horizon + 1 :] - prefix[:, 1 : -horizon]

    def compute_pretrain_loss(self, batch: dict[str, torch.Tensor]) -> PretrainLossBreakdown:
        x = batch["x"]                        # (B, L, 6)
        log_dt = batch["log_dt"]              # (B, L, 1)
        h, _ = self.backbone(x, log_dt)       # (B, L, d_model)

        # 1. Next-event MTPP loss
        mtpp = self.mtpp_head(
            h=h[:, :-1],
            next_dt_sec=batch["dt_sec"][:, 1:],
            next_log_dt=log_dt[:, 1:],
            next_side=batch["side"][:, 1:],
            next_z_log_size=batch["z_log_size"][:, 1:],
            next_dprice_ticks=batch["dprice_ticks"][:, 1:],
        )

        # 2. Multi-Horizon Market-JEPA latent predictive loss (cosine + smooth L1 in normalized space)
        with torch.no_grad():
            h_target, _ = self.target_backbone(x, log_dt)
            h_target = F.layer_norm(h_target, (h_target.shape[-1],))

        seq_len = x.shape[1]
        jepa_losses: list[torch.Tensor] = []
        summary_losses: list[torch.Tensor] = []

        # Build prefix sums for self-supervised multi-horizon raw-stream summaries
        zeros = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        pref_dt = torch.cat([zeros, torch.cumsum(batch["dt_sec"], dim=1)], dim=1)
        pref_sq_ret = torch.cat([zeros, torch.cumsum(batch["log_ret_bps"].pow(2), dim=1)], dim=1)
        pref_ret = torch.cat([zeros, torch.cumsum(batch["log_ret_bps"], dim=1)], dim=1)
        pref_side = torch.cat([zeros, torch.cumsum(batch["side"], dim=1)], dim=1)
        pref_lsize = torch.cat([zeros, torch.cumsum(batch["log_size"], dim=1)], dim=1)

        summary_preds = self.summary_head(h)  # (B, L, 5 * n_horizons)

        for idx, horizon in enumerate(self.config.jepa_horizons):
            if horizon >= seq_len:
                continue
            # JEPA: predict h_target[:, t + horizon] from h[:, t]
            pred_lat = self.jepa_predictors[idx](h[:, :-horizon])
            tgt_lat = h_target[:, horizon:]
            pred_norm = F.normalize(pred_lat, dim=-1)
            tgt_norm = F.normalize(tgt_lat, dim=-1)
            jepa_losses.append((1.0 - (pred_norm * tgt_norm).sum(dim=-1)).mean())

            # Self-supervised multi-horizon raw summary targets (no labels needed!)
            dt_win = self._window_sum(pref_dt, horizon).clamp_min(0.0)
            rv_win = torch.sqrt(self._window_sum(pref_sq_ret, horizon).clamp_min(0.0) + 1e-8)
            ret_win = self._window_sum(pref_ret, horizon)
            ofi_win = self._window_sum(pref_side, horizon) / float(horizon)
            lsize_win = self._window_sum(pref_lsize, horizon) / float(horizon)

            tgt_sum = torch.stack(
                [
                    torch.log1p(dt_win),
                    torch.log1p(rv_win),
                    torch.arcsinh(ret_win),
                    ofi_win,
                    lsize_win,
                ],
                dim=-1,
            )  # (B, L - horizon, 5)
            pred_sum = summary_preds[:, :-horizon, 5 * idx : 5 * (idx + 1)].contiguous()
            summary_losses.append(F.smooth_l1_loss(pred_sum, tgt_sum.contiguous()))

        jepa_loss = (
            torch.stack(jepa_losses).mean() if jepa_losses else torch.zeros((), device=x.device)
        )
        summary_loss = (
            torch.stack(summary_losses).mean() if summary_losses else torch.zeros((), device=x.device)
        )

        # 3. VICReg anti-collapse regularizer (variance + off-diagonal covariance) on h
        # Subsample every 4th token along time to keep covariance cost negligible.
        h_sub = h[:, ::4, :].reshape(-1, h.shape[-1]).float()
        h_centered = h_sub - h_sub.mean(dim=0, keepdim=True)
        std = torch.sqrt(h_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        cov = (h_centered.T @ h_centered) / max(h_sub.shape[0] - 1, 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(h.shape[-1])
        vicreg_loss = var_loss + 0.04 * cov_loss
        emb_std = std.mean().detach()

        total = (
            mtpp.total
            + self.config.jepa_weight * jepa_loss
            + self.config.summary_weight * summary_loss
            + self.config.vicreg_weight * vicreg_loss
        )
        return PretrainLossBreakdown(
            total=total,
            dt_nll=mtpp.dt_nll,
            side_bce=mtpp.side_bce,
            size_nll=mtpp.size_nll,
            dprice_ce=mtpp.dprice_ce,
            jepa_loss=jepa_loss,
            summary_loss=summary_loss,
            vicreg_loss=vicreg_loss,
            emb_std=emb_std,
        )


# Canonical aliases
TickSSM = FlowSSM
TickSSMConfig = FlowSSMConfig
