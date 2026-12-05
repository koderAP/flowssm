"""Parameter-matched Causal Event-Level Transformer baseline for FlowSSM.

Uses the EXACT same input representation (6 causal features), parameter count (~2.7M),
and self-supervised pretraining objective (MTPP + Market-JEPA + Multi-Horizon Summary + VICReg)
as FlowSSM v3, replacing the Δt-conditioned ZOH Selective SSM blocks with standard
causal Multi-Head Self-Attention blocks (PyTorch SDPA / FlashAttention).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tickssm.model import PretrainLossBreakdown
from tickssm.mtpp import MTPPHead
from tickssm.ssm import RMSNorm


@dataclass
class EventTransformerConfig:
    in_features: int = 6
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.05
    max_seq_len: int = 1024
    n_time_components: int = 8
    n_size_components: int = 4
    max_price_ticks: int = 10
    jepa_horizons: tuple[int, ...] = (16, 64, 192, 384)
    jepa_weight: float = 1.0
    summary_weight: float = 2.0
    vicreg_weight: float = 1.0
    ema_decay: float = 0.99

    def to_dict(self) -> dict:
        d = asdict(self)
        d["arch"] = "transformer"
        d["jepa_horizons"] = list(self.jepa_horizons)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> EventTransformerConfig:
        d = {k: v for k, v in d.items() if k != "arch"}
        if "jepa_horizons" in d:
            d["jepa_horizons"] = tuple(d["jepa_horizons"])
        return cls(**d)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * d_model, d_model, bias=False),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class EventTransformerBackbone(nn.Module):
    def __init__(self, config: EventTransformerConfig) -> None:
        super().__init__()
        self.max_seq_len = config.max_seq_len
        self.input_proj = nn.Sequential(
            nn.Linear(config.in_features, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.layers = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)

    def forward(self, x: torch.Tensor, log_dt: torch.Tensor | None = None) -> torch.Tensor:
        del log_dt  # standard Transformer receives log_dt only inside x, no continuous-time ZOH
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).clamp_max(self.max_seq_len - 1)
        h = self.input_proj(x) + self.pos_emb(pos).unsqueeze(0)
        for layer in self.layers:
            h = layer(h)
        return self.final_norm(h)


class EventTransformer(nn.Module):
    """Parameter-matched Causal Transformer trained with identical FlowSSM v3 objective."""

    def __init__(self, config: EventTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = EventTransformerBackbone(config)
        self.target_backbone = copy.deepcopy(self.backbone)
        for p in self.target_backbone.parameters():
            p.requires_grad_(False)

        self.mtpp_head = MTPPHead(
            d_model=config.d_model,
            n_time_components=config.n_time_components,
            n_size_components=config.n_size_components,
            max_price_ticks=config.max_price_ticks,
        )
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
        self.summary_head = nn.Linear(config.d_model, 5 * len(config.jepa_horizons))

    @torch.no_grad()
    def update_ema(self) -> None:
        decay = self.config.ema_decay
        for p_on, p_tg in zip(self.backbone.parameters(), self.target_backbone.parameters()):
            p_tg.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)

    def encode(self, x: torch.Tensor, log_dt: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone(x, log_dt)

    @staticmethod
    def _window_sum(prefix: torch.Tensor, horizon: int) -> torch.Tensor:
        return prefix[:, horizon + 1 :] - prefix[:, 1 : -horizon]

    def compute_pretrain_loss(self, batch: dict[str, torch.Tensor]) -> PretrainLossBreakdown:
        x = batch["x"]
        log_dt = batch["log_dt"]
        h = self.backbone(x, log_dt)

        mtpp = self.mtpp_head(
            h=h[:, :-1],
            next_dt_sec=batch["dt_sec"][:, 1:],
            next_log_dt=log_dt[:, 1:],
            next_side=batch["side"][:, 1:],
            next_z_log_size=batch["z_log_size"][:, 1:],
            next_dprice_ticks=batch["dprice_ticks"][:, 1:],
        )

        with torch.no_grad():
            h_target = self.target_backbone(x, log_dt)
            h_target = F.layer_norm(h_target, (h_target.shape[-1],))

        seq_len = x.shape[1]
        jepa_losses, summary_losses = [], []
        zeros = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        pref_dt = torch.cat([zeros, torch.cumsum(batch["dt_sec"], dim=1)], dim=1)
        pref_sq_ret = torch.cat([zeros, torch.cumsum(batch["log_ret_bps"].pow(2), dim=1)], dim=1)
        pref_ret = torch.cat([zeros, torch.cumsum(batch["log_ret_bps"], dim=1)], dim=1)
        pref_side = torch.cat([zeros, torch.cumsum(batch["side"], dim=1)], dim=1)
        pref_lsize = torch.cat([zeros, torch.cumsum(batch["log_size"], dim=1)], dim=1)
        summary_preds = self.summary_head(h)

        for idx, horizon in enumerate(self.config.jepa_horizons):
            if horizon >= seq_len:
                continue
            pred_lat = self.jepa_predictors[idx](h[:, :-horizon])
            tgt_lat = h_target[:, horizon:]
            jepa_losses.append(
                (1.0 - (F.normalize(pred_lat, dim=-1) * F.normalize(tgt_lat, dim=-1)).sum(dim=-1)).mean()
            )
            dt_win = self._window_sum(pref_dt, horizon).clamp_min(0.0)
            rv_win = torch.sqrt(self._window_sum(pref_sq_ret, horizon).clamp_min(0.0) + 1e-8)
            ret_win = self._window_sum(pref_ret, horizon)
            ofi_win = self._window_sum(pref_side, horizon) / float(horizon)
            lsize_win = self._window_sum(pref_lsize, horizon) / float(horizon)
            tgt_sum = torch.stack(
                [torch.log1p(dt_win), torch.log1p(rv_win), torch.arcsinh(ret_win), ofi_win, lsize_win],
                dim=-1,
            )
            pred_sum = summary_preds[:, :-horizon, 5 * idx : 5 * (idx + 1)].contiguous()
            summary_losses.append(F.smooth_l1_loss(pred_sum, tgt_sum.contiguous()))

        jepa_loss = torch.stack(jepa_losses).mean() if jepa_losses else torch.zeros((), device=x.device)
        summary_loss = torch.stack(summary_losses).mean() if summary_losses else torch.zeros((), device=x.device)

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
