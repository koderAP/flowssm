"""Live Real-Time O(1) Streaming Inference Demo for FlowSSM on Binance USD-M Futures.

Streams live exchange aggTrades from Binance public API (zero API key required),
maintains strictly causal trailing normalization, runs FlowSSM.step() in exact O(1)
per-tick recurrent mode, and evaluates live predicted vs. realized volatility & latency.

Usage:
    .venv/bin/python scripts/live_stream.py --checkpoint checkpoints_a40_v3_final/flowssm_best.pt --symbol BTCUSDT --seconds 60
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from flowssm.baselines import purged_split_indices
from flowssm.data import BinaryShard
from flowssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model


def fetch_aggtrades(symbol: str, from_id: int | None = None, limit: int = 500) -> list[dict]:
    url = f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={symbol.upper()}&limit={limit}"
    if from_id is not None:
        url += f"&fromId={from_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "FlowSSM-Live/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fit_probes_from_shard(
    model: torch.nn.Module,
    shard_dir: Path,
    device: torch.device,
    max_events: int = 120_000,
) -> tuple[StandardScaler, Ridge, Ridge, Ridge]:
    """Fit lightweight frozen linear probes on a historical shard for live streaming readout."""
    shard = BinaryShard(shard_dir)
    n = min(len(shard), max_events)
    H = extract_frozen_embeddings_stateful(model, shard, device, max_events=n)
    targets = shard.targets[:n]
    tr, _, _ = purged_split_indices(n, np.asarray(targets["valid_mask"]), subsample=5)
    scaler = StandardScaler()
    H_tr = scaler.fit_transform(H[tr])

    probe_rv = Ridge(alpha=500.0).fit(H_tr, np.log1p(np.asarray(targets["fut_rv_60s_bps"][tr], dtype=np.float32)))
    probe_cnt = Ridge(alpha=500.0).fit(H_tr, np.asarray(targets["fut_log_count_5s"][tr], dtype=np.float32))
    probe_ret = Ridge(alpha=2000.0).fit(H_tr, np.asarray(targets["fut_ret_30s_bps"][tr], dtype=np.float32))
    return scaler, probe_rv, probe_cnt, probe_ret


def main() -> None:
    parser = argparse.ArgumentParser(description="Live O(1) FlowSSM streaming inference on Binance Futures.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe-shard", type=Path, default=Path("data/shards_oot/BTCUSDT_2025-01-16"))
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--tick-size", type=float, default=0.1)
    parser.add_argument("--seconds", type=int, default=45, help="Duration to stream live trades")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model, arch = load_pretrained_model(ckpt, device)
    assert arch == "ssm", "Live O(1) streaming requires FlowSSM checkpoint"

    print(f"[init] Loaded FlowSSM ({sum(p.numel() for p in model.backbone.parameters()):,} backbone params) on {device}")
    print(f"[init] Fitting frozen linear probes on {args.probe_shard.name} (Jan 2025) for live readout...", flush=True)
    scaler, probe_rv, probe_cnt, probe_ret = fit_probes_from_shard(model, args.probe_shard, device)

    # Warmup recurrent state on the latest 500 live trades right before streaming
    print(f"[live] Connecting to Binance USD-M Futures {args.symbol} aggTrades...", flush=True)
    seed_trades = fetch_aggtrades(args.symbol, limit=500)
    states = model.init_states(1, device=device, dtype=torch.float32)

    ewma_mean = math.log1p(float(seed_trades[0]["q"]))
    ewma_var = 1.0
    last_ts_ms = int(seed_trades[0]["T"])
    last_price = float(seed_trades[0]["p"])
    last_id = int(seed_trades[0]["a"])

    def _process_trade(tr: dict) -> tuple[np.ndarray, float, float, int]:
        nonlocal ewma_mean, ewma_var, last_ts_ms, last_price, last_id, states
        ts_ms = max(int(tr["T"]), last_ts_ms)
        dt_sec = (ts_ms - last_ts_ms) * 1e-3
        price = float(tr["p"])
        qty = float(tr["q"])
        side = -1.0 if bool(tr["m"]) else 1.0

        log_size = math.log1p(qty)
        z_log_size = max(-10.0, min(10.0, (log_size - ewma_mean) / math.sqrt(max(ewma_var, 1e-4))))
        diff = log_size - ewma_mean
        ewma_mean += 1e-3 * diff
        ewma_var = (1.0 - 1e-3) * (ewma_var + 1e-3 * diff * diff)

        dprice_ticks = max(-50.0, min(50.0, (price - last_price) / args.tick_size))
        log_ret_bps = 1e4 * math.log(price / max(last_price, 1e-12))
        log_dt = math.log1p(dt_sec / 1e-3)

        x_t = torch.tensor(
            [[log_dt, side, log_size, z_log_size, math.asinh(dprice_ticks), math.asinh(log_ret_bps)]],
            dtype=torch.float32,
            device=device,
        )
        dt_t = torch.tensor([[log_dt]], dtype=torch.float32, device=device)

        t0 = time.perf_counter()
        h_t, states = model.step(x_t, dt_t, states)
        lat_us = (time.perf_counter() - t0) * 1e6

        last_ts_ms = ts_ms
        last_price = price
        last_id = int(tr["a"])
        return h_t.squeeze(0).cpu().numpy(), lat_us, log_ret_bps, ts_ms

    for tr in seed_trades[1:]:
        _process_trade(tr)
    print(f"[live] Warmed up SSM state on {len(seed_trades)} live trades (last price=${last_price:,.2f}). Streaming for {args.seconds}s...\n", flush=True)

    start_wall = time.perf_counter()
    latencies_us: list[float] = []
    # Track live (ts_ms, price, pred_rv_60s, pred_cnt_5s, pred_ret_30s) to score live realized accuracy
    history: list[tuple[int, float, float, float, float, float]] = []
    last_print = 0.0

    print(f"{'Elapsed':>7s} | {'Price':>10s} | {'Ticks':>6s} | {'Step(us)':>8s} | {'PredRV60':>8s} | {'PredCnt5':>8s} | {'PredRet30':>9s}")
    print("-" * 74)

    while (time.perf_counter() - start_wall) < args.seconds:
        try:
            batch = fetch_aggtrades(args.symbol, from_id=last_id + 1, limit=500)
        except Exception as exc:
            print(f"[warn] poll error: {exc}", flush=True)
            time.sleep(0.5)
            continue

        for tr in batch:
            if int(tr["a"]) <= last_id:
                continue
            h_np, lat_us, ret_bps, ts_ms = _process_trade(tr)
            latencies_us.append(lat_us)
            h_s = scaler.transform(h_np[None, :])
            pred_rv = float(np.expm1(np.clip(probe_rv.predict(h_s)[0], 0.0, 10.0)))
            pred_cnt = float(np.expm1(max(0.0, probe_cnt.predict(h_s)[0])))
            pred_ret = float(probe_ret.predict(h_s)[0])
            history.append((ts_ms, last_price, ret_bps, pred_rv, pred_cnt, pred_ret))

        now = time.perf_counter() - start_wall
        if history and (now - last_print >= 5.0):
            _, px, _, prv, pcnt, pret = history[-1]
            p50_us = float(np.median(latencies_us[-200:]))
            print(f"{now:6.1f}s | {px:10.2f} | {len(history):6d} | {p50_us:8.1f} | {prv:8.2f} | {pcnt:8.1f} | {pret:+9.3f}", flush=True)
            last_print = now

        time.sleep(0.4)

    # Evaluate live realized vs predicted 5s trade count & 10s volatility over the captured live stream
    lat_arr = np.asarray(latencies_us)
    print(f"\n=== Live Session Summary ({args.symbol}, {len(history):,} live trades in {args.seconds}s) ===")
    print(f"O(1) FlowSSM.step() CPU latency: p50={np.percentile(lat_arr, 50):.1f} us | p95={np.percentile(lat_arr, 95):.1f} us | p99={np.percentile(lat_arr, 99):.1f} us")

    if len(history) > 50:
        ts_arr = np.array([h[0] for h in history], dtype=np.int64)
        ret_arr = np.array([h[2] for h in history], dtype=np.float64)
        prv_arr = np.array([h[3] for h in history], dtype=np.float64)
        pcnt_arr = np.array([h[4] for h in history], dtype=np.float64)

        # Compute actual next-5s trade count for every live event with >= 5s remaining
        valid_5s = ts_arr + 5000 <= ts_arr[-1]
        idx_5s = np.searchsorted(ts_arr, ts_arr + 5000, side="right") - 1
        actual_cnt_5s = np.maximum(0, idx_5s - np.arange(len(ts_arr)))
        if valid_5s.sum() > 20 and np.std(actual_cnt_5s[valid_5s]) > 1e-6:
            ic_cnt = float(np.corrcoef(np.log1p(pcnt_arr[valid_5s]), np.log1p(actual_cnt_5s[valid_5s]))[0, 1])
            print(f"Live 5s Trade Count IC (Jan-2025 frozen model on LIVE Dec-2026 trades!): {ic_cnt:+.4f} (n={valid_5s.sum()})")

        valid_10s = ts_arr + 10000 <= ts_arr[-1]
        idx_10s = np.searchsorted(ts_arr, ts_arr + 10000, side="right") - 1
        pref_sq = np.concatenate([[0.0], np.cumsum(ret_arr**2)])
        actual_rv_10s = np.sqrt(np.maximum(0.0, pref_sq[idx_10s + 1] - pref_sq[1 : len(ts_arr) + 1]))
        if valid_10s.sum() > 20 and np.std(actual_rv_10s[valid_10s]) > 1e-6:
            ic_rv = float(np.corrcoef(prv_arr[valid_10s], actual_rv_10s[valid_10s])[0, 1])
            print(f"Live 10s Volatility IC (Jan-2025 frozen model on LIVE Dec-2026 trades!): {ic_rv:+.4f} (n={valid_10s.sum()})")


if __name__ == "__main__":
    main()
