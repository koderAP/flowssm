"""Continuous-Time Δt-Conditioned Selective State-Space Model (MPS / CUDA / CPU).

Supports three mathematically equivalent execution modes:
  1. Parallel associative scan (O(log L) depth) with optional initial state carry.
  2. Stateful chunked scan for unbounded-horizon inference without resetting memory.
  3. Exact O(1)-per-event recurrent `step()` for live C++/Python streaming.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_associative_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    h_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve linear recurrence h_t = a_t * h_{t-1} + b_t in O(log L) parallel steps.

    Args:
        a: Decay factors, shape (B, L, D, N)
        b: Inputs, shape (B, L, D, N)
        h_init: Optional initial hidden state h_{-1}, shape (B, D, N)

    Returns:
        h: Hidden states for all t in [0, L-1], shape (B, L, D, N)
    """
    orig_dtype = b.dtype
    a_cur = a.float()
    b_cur = b.float()
    if h_init is not None:
        h_init = h_init.float()

    seq_len = a_cur.shape[1]
    if seq_len > 1:
        stride = 1
        while stride < seq_len:
            a_shift = a_cur[:, :-stride]
            b_shift = b_cur[:, :-stride]
            a_cur_tail = a_cur[:, stride:]
            b_cur_tail = b_cur[:, stride:]

            b_new_tail = a_cur_tail * b_shift + b_cur_tail
            a_new_tail = a_cur_tail * a_shift

            b_cur = torch.cat([b_cur[:, :stride], b_new_tail], dim=1)
            a_cur = torch.cat([a_cur[:, :stride], a_new_tail], dim=1)
            stride *= 2

    out = a_cur * h_init.unsqueeze(1) + b_cur if h_init is not None else b_cur
    return out.to(orig_dtype)


@dataclass
class SSMBlockState:
    """Constant-size recurrent state for O(1) streaming & stateful chunked inference."""

    h: torch.Tensor        # (B, d_inner, d_state)
    conv_buf: torch.Tensor # (B, d_inner, d_conv - 1)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class ContinuousTimeSSMBlock(nn.Module):
    """Δt-conditioned Selective SSM block with multi-scale decay & stateful scan."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        a_min: float = 0.005,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # Causal depthwise 1D convolution (padding handled explicitly for stateful carry)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=0,
            bias=True,
        )

        # Selective projections for input-dependent Δ, B, C
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        # Explicit physical inter-arrival time conditioning: log1p(dt_sec / 1ms)
        self.time_proj = nn.Linear(1, self.d_inner, bias=False)
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)

        # Multi-scale decay rates A_log spanning ultra-slow regime modes (a_min) to fast tick modes (2.0)
        # v1 uses a_min=0.005; v2 extends down to a_min=1e-4 to survive 10-60s gaps on sparse venues.
        a_init = torch.exp(torch.linspace(math.log(a_min), math.log(2.0), d_state))
        a_init = a_init.unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))

        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            )
            inv_softplus = dt_init + torch.log(-torch.expm1(-dt_init))
            self.dt_proj.bias.copy_(inv_softplus)
            nn.init.uniform_(self.time_proj.weight, 0.02, 0.15)

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> SSMBlockState:
        return SSMBlockState(
            h=torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=dtype),
            conv_buf=torch.zeros(batch_size, self.d_inner, self.d_conv - 1, device=device, dtype=dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        log_dt: torch.Tensor,
        state: SSMBlockState | None = None,
    ) -> tuple[torch.Tensor, SSMBlockState]:
        """Parallel sequence forward pass with optional initial state carry.

        Args:
            x: (B, L, d_model)
            log_dt: (B, L, 1) physical log1p(dt_sec / 1e-3)
            state: optional SSMBlockState from previous chunk

        Returns:
            (out, new_state) where out is (B, L, d_model)
        """
        residual = x
        x_norm = self.norm(x)
        x_branch, z = self.in_proj(x_norm).chunk(2, dim=-1)  # (B, L, d_inner)

        # Stateful causal depthwise conv1d
        x_b_t = x_branch.transpose(1, 2)  # (B, D, L)
        if state is not None:
            conv_in = torch.cat([state.conv_buf, x_b_t], dim=-1)  # (B, D, d_conv - 1 + L)
            h_init = state.h
        else:
            pad = torch.zeros(
                x.shape[0], self.d_inner, self.d_conv - 1, device=x.device, dtype=x.dtype
            )
            conv_in = torch.cat([pad, x_b_t], dim=-1)
            h_init = None

        new_conv_buf = conv_in[:, :, -(self.d_conv - 1) :].detach()
        x_conv = F.silu(self.conv1d(conv_in).transpose(1, 2))  # (B, L, D)

        # Continuous-time selective ZOH discretization with exact unit DC gain:
        # h_t = a_t * h_{t-1} + (1 - a_t) * (x_conv_t ⊗ B_t)
        # Guarantees bounded hidden state norm over unbounded streaming horizons (100k+ ticks).
        dt_eff = F.softplus(self.dt_proj(x_conv) + self.time_proj(log_dt))  # (B, L, D)
        A = torch.exp(self.A_log)  # (D, N) > 0
        a = torch.exp(-dt_eff.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)

        B_t = self.B_proj(x_conv)  # (B, L, N)
        C_t = self.C_proj(x_conv)  # (B, L, N)
        b = (1.0 - a) * (x_conv.unsqueeze(-1) * B_t.unsqueeze(2))  # (B, L, D, N)

        h = parallel_associative_scan(a, b, h_init=h_init)  # (B, L, D, N)
        new_h = h[:, -1].detach()

        y = torch.einsum("bldn,bln->bld", h, C_t) + x_conv * self.D_skip.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z)
        out = residual + self.dropout(self.out_proj(y))
        return out, SSMBlockState(h=new_h, conv_buf=new_conv_buf)

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        log_dt_t: torch.Tensor,
        state: SSMBlockState,
    ) -> tuple[torch.Tensor, SSMBlockState]:
        """Exact O(1) single-event streaming step."""
        residual = x_t
        x_norm = self.norm(x_t)
        x_branch, z = self.in_proj(x_norm).chunk(2, dim=-1)  # (B, D)

        conv_window = torch.cat([state.conv_buf, x_branch.unsqueeze(-1)], dim=-1)  # (B, D, d_conv)
        new_conv_buf = conv_window[:, :, 1:]
        w = self.conv1d.weight.squeeze(1)  # (D, d_conv)
        x_conv = (conv_window * w.unsqueeze(0)).sum(dim=-1) + self.conv1d.bias.unsqueeze(0)
        x_conv = F.silu(x_conv)

        dt_eff = F.softplus(self.dt_proj(x_conv) + self.time_proj(log_dt_t))  # (B, D)
        A = torch.exp(self.A_log)  # (D, N)
        a_t = torch.exp(-dt_eff.unsqueeze(-1) * A.unsqueeze(0))  # (B, D, N)

        B_t = self.B_proj(x_conv)  # (B, N)
        C_t = self.C_proj(x_conv)  # (B, N)
        b_t = (1.0 - a_t) * (x_conv.unsqueeze(-1) * B_t.unsqueeze(1))  # (B, D, N)

        h_new = a_t * state.h + b_t  # (B, D, N)
        y = torch.einsum("bdn,bn->bd", h_new, C_t) + x_conv * self.D_skip.unsqueeze(0)
        y = y * F.silu(z)
        out = residual + self.out_proj(y)
        return out, SSMBlockState(h=h_new, conv_buf=new_conv_buf)
