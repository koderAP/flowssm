"""Verification tests for FlowSSM:
1. Exact equivalence between parallel scan and O(1) streaming step().
2. Exact equivalence between stateful chunked scan and full-sequence scan.
3. MTPP + Market-JEPA loss finiteness + backward gradient flow + EMA update.
4. End-to-end C++ build_shards -> Python BinaryShard mmap -> FlowSSM forward/backward.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

from tickssm.data import BinaryShard, OrderFlowSequenceDataset
from tickssm.model import FlowSSM, FlowSSMConfig


def test_parallel_equals_recurrent_step() -> None:
    torch.manual_seed(0)
    cfg = FlowSSMConfig(d_model=32, n_layers=2, d_state=8, d_conv=4, dropout=0.0)
    model = FlowSSM(cfg).eval()

    B, L = 2, 65
    x = torch.randn(B, L, cfg.in_features)
    dt_sec = torch.exp(torch.randn(B, L, 1) * 1.5 - 3.0)
    log_dt = torch.log1p(dt_sec / 1e-3)

    with torch.no_grad():
        h_parallel = model.encode(x, log_dt)

        states = model.init_states(B, device=x.device, dtype=x.dtype)
        step_outputs = []
        for t in range(L):
            h_t, states = model.step(x[:, t], log_dt[:, t], states)
            step_outputs.append(h_t)
        h_recurrent = torch.stack(step_outputs, dim=1)

    max_diff = (h_parallel - h_recurrent).abs().max().item()
    assert max_diff < 1e-4, f"Parallel vs recurrent mismatch: max_diff={max_diff}"


def test_stateful_chunked_equals_full_scan() -> None:
    torch.manual_seed(1)
    cfg = FlowSSMConfig(d_model=32, n_layers=2, d_state=8, d_conv=4, dropout=0.0)
    model = FlowSSM(cfg).eval()

    B, L = 2, 100
    x = torch.randn(B, L, cfg.in_features)
    dt_sec = torch.exp(torch.randn(B, L, 1) * 1.5 - 3.0)
    log_dt = torch.log1p(dt_sec / 1e-3)

    with torch.no_grad():
        h_full = model.encode(x, log_dt)

        states = model.init_states(B, device=x.device, dtype=x.dtype)
        chunks = []
        for start in (0, 33, 70):
            end = {0: 33, 33: 70, 70: 100}[start]
            h_c, states = model.encode_stateful(x[:, start:end], log_dt[:, start:end], states=states)
            chunks.append(h_c)
        h_chunked = torch.cat(chunks, dim=1)

    max_diff = (h_full - h_chunked).abs().max().item()
    assert max_diff < 1e-4, f"Stateful chunked vs full scan mismatch: max_diff={max_diff}"


def test_mtpp_jepa_forward_backward() -> None:
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    torch.manual_seed(42)
    cfg = FlowSSMConfig(d_model=32, n_layers=2, d_state=8, dropout=0.0, jepa_horizons=(8, 24))
    model = FlowSSM(cfg).to(device)

    B, L = 4, 64
    dt_sec = torch.rand(B, L, device=device) * 0.5
    log_dt = torch.log1p(dt_sec / 1e-3).unsqueeze(-1)
    side = torch.where(torch.rand(B, L, device=device) > 0.5, 1.0, -1.0)
    log_size = torch.rand(B, L, device=device) * 2.0
    z_log_size = torch.randn(B, L, device=device)
    dprice_ticks = torch.randint(-3, 4, (B, L), device=device).float()
    log_ret_bps = torch.randn(B, L, device=device) * 0.5
    x = torch.randn(B, L, cfg.in_features, device=device)

    loss_bd = model.compute_pretrain_loss(
        {
            "x": x,
            "log_dt": log_dt,
            "dt_sec": dt_sec,
            "side": side,
            "log_size": log_size,
            "z_log_size": z_log_size,
            "dprice_ticks": dprice_ticks,
            "log_ret_bps": log_ret_bps,
        }
    )
    assert torch.isfinite(loss_bd.total)
    assert torch.isfinite(loss_bd.jepa_loss)
    assert torch.isfinite(loss_bd.summary_loss)
    loss_bd.total.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
    model.update_ema()


def test_cpp_sharder_end_to_end(tmp_path: Path) -> None:
    binary = Path(__file__).resolve().parents[1] / "cpp" / "build" / "build_shards"
    assert binary.exists(), "Compile C++ build_shards before running tests"

    rng = np.random.default_rng(7)
    csv_path = tmp_path / "SYNTH-aggTrades.csv"
    shard_dir = tmp_path / "shard_synth"

    ts_ms = 1735689600000
    price = 100000.0
    lines = ["agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"]
    for i in range(5000):
        ts_ms += int(rng.exponential(40.0))
        price += float(rng.choice([-0.01, 0.0, 0.0, 0.0, 0.01]))
        qty = float(rng.lognormal(-2.0, 1.0))
        is_buyer_maker = "true" if rng.random() < 0.5 else "false"
        lines.append(f"{i},{price:.2f},{qty:.6f},{i},{i},{ts_ms},{is_buyer_maker}\n")
    csv_path.write_text("".join(lines))

    res = subprocess.run(
        [str(binary), "--input", str(csv_path), "--out-dir", str(shard_dir), "--tick-size", "0.01"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Built shard" in res.stdout

    shard = BinaryShard(shard_dir)
    assert len(shard) == 5000
    assert np.all(np.diff(shard.events["timestamp_us"]) >= 0)
    assert np.all(np.isfinite(shard.features_matrix()))

    ds = OrderFlowSequenceDataset([shard_dir], seq_len=128, stride=64, split="train", embargo_events=128)
    assert len(ds) > 0
    sample = ds[0]
    assert sample["x"].shape == (128, 6)
