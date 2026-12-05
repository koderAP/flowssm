"""HFT Hot-Path Streaming Latency & Memory Benchmark: FlowSSM O(1) vs KV-Cached Transformer.

Measures p50 / p95 / p99 per-tick latency (microseconds) and state memory as event history
length scales from L = 64 to L = 8,192 for matched-parameter models (~2.7M params).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tickssm.model import FlowSSM, FlowSSMConfig
from tickssm.ssm import RMSNorm


class KVCachedTransformerBlock(nn.Module):
    """Standard causal Transformer block with KV-cache for streaming per-tick inference."""

    def __init__(self, d_model: int = 192, n_heads: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        h = self.norm1(x_t)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, self.n_heads, 1, self.head_dim)
        k = k.view(B, self.n_heads, 1, self.head_dim)
        v = v.view(B, self.n_heads, 1, self.head_dim)

        k_cat = torch.cat([k_cache, k], dim=2)
        v_cat = torch.cat([v_cache, v], dim=2)

        attn_out = F.scaled_dot_product_attention(q, k_cat, v_cat)
        attn_out = attn_out.transpose(1, 2).reshape(B, self.d_model)
        x = x_t + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, k_cat, v_cat


class MatchedTransformer(nn.Module):
    def __init__(self, in_features: int = 6, d_model: int = 192, n_layers: int = 6, n_heads: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList([KVCachedTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        h = self.input_proj(x_t)
        new_caches = []
        for layer, (kc, vc) in zip(self.layers, kv_caches):
            h, nk, nv = layer.step(h, kc, vc)
            new_caches.append((nk, nv))
        return self.final_norm(h), new_caches


def benchmark_streaming(
    device_str: str = "cpu",
    d_model: int = 192,
    n_layers: int = 6,
    d_state: int = 16,
    history_lengths: tuple[int, ...] = (64, 256, 1024, 4096, 8192),
    n_iters: int = 100,
    out_json: Path | None = None,
) -> None:
    device = torch.device(device_str)
    cfg = FlowSSMConfig(d_model=d_model, n_layers=n_layers, d_state=d_state)
    ssm = FlowSSM(cfg).to(device).eval()
    tfm = MatchedTransformer(in_features=cfg.in_features, d_model=d_model, n_layers=n_layers).to(device).eval()

    ssm_params = sum(p.numel() for p in ssm.backbone.parameters())
    tfm_params = sum(p.numel() for p in tfm.parameters())
    print(f"Device: {device} | FlowSSM backbone params: {ssm_params:,} | Matched Transformer params: {tfm_params:,}\n")

    x_t = torch.randn(1, cfg.in_features, device=device)
    log_dt_t = torch.zeros(1, 1, device=device)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    # Warmup FlowSSM
    st = ssm.init_states(1, device=device)
    for _ in range(20):
        _, st = ssm.step(x_t, log_dt_t, st)
    _sync()

    ssm_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _, st = ssm.step(x_t, log_dt_t, st)
        _sync()
        ssm_times.append((time.perf_counter() - t0) * 1e6)
    ssm_arr = np.asarray(ssm_times)
    ssm_state_kb = sum((s.h.numel() + s.conv_buf.numel()) * 4 for s in st) / 1024.0

    results = {
        "device": device_str,
        "ssm_params": ssm_params,
        "transformer_params": tfm_params,
        "ssm_state_kb": ssm_state_kb,
        "ssm_us": {
            "p50": float(np.percentile(ssm_arr, 50)),
            "p95": float(np.percentile(ssm_arr, 95)),
            "p99": float(np.percentile(ssm_arr, 99)),
        },
        "transformer_by_len": {},
    }

    print(f"{'History L':>10s} | {'SSM p50(us)':>11s} | {'SSM p99(us)':>11s} | {'TFM p50(us)':>11s} | {'TFM p99(us)':>11s} | {'Speedup':>8s} | {'KV Mem(KB)':>10s}")
    print("-" * 88)

    for L in history_lengths:
        kv = [
            (
                torch.randn(1, tfm.n_heads, L, tfm.head_dim, device=device),
                torch.randn(1, tfm.n_heads, L, tfm.head_dim, device=device),
            )
            for _ in range(n_layers)
        ]
        # Warmup
        for _ in range(10):
            tfm.step(x_t, kv)
        _sync()

        tfm_times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            tfm.step(x_t, kv)
            _sync()
            tfm_times.append((time.perf_counter() - t0) * 1e6)
        t_arr = np.asarray(tfm_times)
        kv_kb = sum((k.numel() + v.numel()) * 4 for k, v in kv) / 1024.0
        p50_t = float(np.percentile(t_arr, 50))
        p99_t = float(np.percentile(t_arr, 99))
        speedup = p50_t / max(results["ssm_us"]["p50"], 1e-6)

        results["transformer_by_len"][str(L)] = {
            "p50": p50_t,
            "p95": float(np.percentile(t_arr, 95)),
            "p99": p99_t,
            "kv_cache_kb": kv_kb,
            "ssm_speedup_p50": speedup,
        }
        print(
            f"{L:10d} | {results['ssm_us']['p50']:11.1f} | {results['ssm_us']['p99']:11.1f} | "
            f"{p50_t:11.1f} | {p99_t:11.1f} | {speedup:7.2f}x | {kv_kb:10.1f}"
        )

    print(f"\nFlowSSM constant recurrent state size: {ssm_state_kb:.1f} KB (independent of history length L)")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2))
        print(f"Saved latency benchmark to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FlowSSM O(1) vs KV-Cached Transformer streaming latency.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--n-iters", type=int, default=80)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    benchmark_streaming(
        device_str=args.device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_state=args.d_state,
        n_iters=args.n_iters,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
