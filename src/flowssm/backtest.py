"""HFT-grade strategy backtester, markout analysis, and latency-decay evaluator.

Evaluates strictly out-of-sample trading strategies driven by:
  1. Frozen pretrained FlowSSM + Ridge return/vol signals
  2. LightGBM (20 causal microstructure features)
  3. Trivial OFI-5s momentum baseline

Implements realistic HFT diagnostics:
  - Hysteresis deadband threshold trading (gross + net across fee tiers: 0, 0.5, 1, 2 bps)
  - Explicit execution latency simulation (0ms, 5ms, 50ms, 250ms, 1000ms)
  - Non-overlapping 1-minute bucket Annualized Sharpe, Sortino, Max Drawdown, Calmar
  - Edge per trade (breakeven fee in bps), Turnover, Hit Rate, Profit Factor
  - Signal markout / alpha decay curve (+1s, +5s, +10s, +30s, +60s)
  - Block-bootstrap p-value for Sharpe > 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from flowssm.baselines import purged_split_indices
from flowssm.data import BinaryShard
from flowssm.eval_probes import extract_frozen_embeddings_stateful
from flowssm.model import FlowSSM, FlowSSMConfig
from flowssm.train import resolve_device


@dataclass
class BacktestReport:
    strategy: str
    latency_ms: float
    threshold_z: float
    n_trades: int
    turnover: float
    avg_hold_sec: float
    gross_pnl_bps: float
    edge_per_trade_bps: float
    net_pnl_0p5bps: float
    net_pnl_1p0bps: float
    net_pnl_2p0bps: float
    sharpe_gross_1m: float
    sharpe_net_0p5_1m: float
    sortino_gross_1m: float
    max_dd_gross_bps: float
    hit_rate_trades: float
    profit_factor: float
    bootstrap_pvalue: float


def simulate_hft_strategy(
    timestamps_us: np.ndarray,
    prices: np.ndarray,
    signal: np.ndarray,
    train_signal_std: float,
    strategy_name: str,
    threshold_z: float = 1.0,
    exit_z: float = 0.25,
    latency_ms: float = 0.0,
) -> BacktestReport:
    """Event-driven HFT backtest with execution latency and fee sweep.

    Position q_t in {-1, 0, +1}:
      - Enter +1 when z_t > +threshold_z, -1 when z_t < -threshold_z
      - Exit to 0 when |z_t| < exit_z (hysteresis prevents micro-chatter)
      - Execution occurs at first trade price with ts >= t_signal + latency_ms
    """
    n = len(prices)
    z = signal / max(train_signal_std, 1e-8)
    lat_us = int(latency_ms * 1000.0)

    # Precompute execution price index for each event under latency_ms via searchsorted
    if lat_us > 0:
        exec_idx = np.searchsorted(timestamps_us, timestamps_us + lat_us, side="left")
        exec_idx = np.minimum(exec_idx, n - 1)
    else:
        exec_idx = np.arange(n)

    pos = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(n):
        zi = z[i]
        if cur == 0:
            if zi > threshold_z:
                cur = 1
            elif zi < -threshold_z:
                cur = -1
        elif cur == 1:
            if zi < -threshold_z:
                cur = -1
            elif zi < exit_z:
                cur = 0
        else:  # cur == -1
            if zi > threshold_z:
                cur = 1
            elif zi > -exit_z:
                cur = 0
        pos[i] = cur
    pos[-1] = 0  # flatten at end of test window

    # Extract trade transitions and compute exact realized trade PnL at latency-shifted prices
    dpos = np.diff(pos, prepend=0)
    trade_indices = np.nonzero(dpos)[0]
    turnover = float(np.abs(dpos).sum())

    # Exact O(N) forward-fill of latency-shifted target positions
    exec_pos = np.zeros(n, dtype=np.int8)
    if len(trade_indices) > 0:
        e_idx = exec_idx[trade_indices]
        e_val = pos[trade_indices]
        # Keep last target position if multiple signals map to same execution tick
        cur_p = 0
        j = 0
        m = len(e_idx)
        for i in range(n):
            while j < m and e_idx[j] == i:
                cur_p = int(e_val[j])
                j += 1
            exec_pos[i] = cur_p

    log_ret_bps = np.zeros(n, dtype=np.float64)
    log_ret_bps[1:] = 1e4 * np.log(prices[1:] / np.maximum(prices[:-1], 1e-12))

    # Position held during interval (i-1, i] earns log_ret_bps[i]
    held_pos = np.zeros(n, dtype=np.float64)
    held_pos[1:] = exec_pos[:-1]
    event_gross_pnl = held_pos * log_ret_bps

    # Transaction cost charged at each execution tick proportional to |Δexec_pos|
    exec_dpos = np.abs(np.diff(exec_pos, prepend=0)).astype(np.float64)
    actual_turnover = float(exec_dpos.sum())
    n_trades = int(np.count_nonzero(exec_dpos))

    gross_pnl = float(event_gross_pnl.sum())
    edge_per_trade = gross_pnl / max(actual_turnover, 1.0)

    # Round-trip trade statistics (hit rate, profit factor, avg hold time)
    rt_pnls: list[float] = []
    rt_holds: list[float] = []
    in_trade = False
    entry_price = 0.0
    entry_ts = 0
    entry_dir = 0
    for i in range(n):
        p_now = int(exec_pos[i])
        if not in_trade and p_now != 0:
            in_trade = True
            entry_price = float(prices[i])
            entry_ts = int(timestamps_us[i])
            entry_dir = p_now
        elif in_trade and p_now != entry_dir:
            pnl_rt = entry_dir * 1e4 * np.log(float(prices[i]) / max(entry_price, 1e-12))
            rt_pnls.append(float(pnl_rt))
            rt_holds.append((int(timestamps_us[i]) - entry_ts) * 1e-6)
            if p_now != 0:
                entry_price = float(prices[i])
                entry_ts = int(timestamps_us[i])
                entry_dir = p_now
            else:
                in_trade = False

    rt_arr = np.asarray(rt_pnls, dtype=np.float64)
    hit_rate = float((rt_arr > 0).mean()) if len(rt_arr) > 0 else 0.0
    gains = float(rt_arr[rt_arr > 0].sum()) if len(rt_arr) > 0 else 0.0
    losses = float(-rt_arr[rt_arr < 0].sum()) if len(rt_arr) > 0 else 0.0
    profit_factor = gains / max(losses, 1e-8)
    avg_hold_sec = float(np.mean(rt_holds)) if len(rt_holds) > 0 else 0.0

    # Aggregate into non-overlapping 1-minute buckets for honest annualized Sharpe/Sortino
    bucket_id = (timestamps_us - timestamps_us[0]) // 60_000_000
    n_buckets = int(bucket_id[-1]) + 1
    gross_1m = np.bincount(bucket_id, weights=event_gross_pnl, minlength=n_buckets)
    net05_1m = np.bincount(bucket_id, weights=event_gross_pnl - 0.5 * exec_dpos, minlength=n_buckets)

    ann_factor = np.sqrt(525_600.0)  # crypto trades 24/7 (525,600 minutes/year)
    sharpe_gross = float(gross_1m.mean() / (gross_1m.std() + 1e-12) * ann_factor) if n_buckets > 2 else 0.0
    sharpe_net05 = float(net05_1m.mean() / (net05_1m.std() + 1e-12) * ann_factor) if n_buckets > 2 else 0.0
    downside = gross_1m[gross_1m < 0]
    down_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 1e-12
    sortino_gross = float(gross_1m.mean() / (down_std + 1e-12) * ann_factor) if n_buckets > 2 else 0.0

    cum_eq = np.cumsum(gross_1m)
    peak = np.maximum.accumulate(np.insert(cum_eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum_eq)) if len(cum_eq) > 0 else 0.0

    # Block bootstrap (5-minute blocks, 1,000 resamples) p-value for H0: mean 1m PnL <= 0
    rng = np.random.default_rng(42)
    block_len = min(5, max(1, n_buckets // 4))
    n_blocks = max(1, n_buckets // block_len)
    if n_buckets >= 10:
        boot_means = np.empty(1000, dtype=np.float64)
        for b in range(1000):
            starts = rng.integers(0, max(1, n_buckets - block_len + 1), size=n_blocks)
            sample = np.concatenate([gross_1m[s : s + block_len] for s in starts])
            boot_means[b] = sample.mean()
        p_val = float((boot_means <= 0.0).mean())
    else:
        p_val = 1.0

    return BacktestReport(
        strategy=strategy_name,
        latency_ms=latency_ms,
        threshold_z=threshold_z,
        n_trades=n_trades,
        turnover=actual_turnover,
        avg_hold_sec=avg_hold_sec,
        gross_pnl_bps=gross_pnl,
        edge_per_trade_bps=edge_per_trade,
        net_pnl_0p5bps=gross_pnl - 0.5 * actual_turnover,
        net_pnl_1p0bps=gross_pnl - 1.0 * actual_turnover,
        net_pnl_2p0bps=gross_pnl - 2.0 * actual_turnover,
        sharpe_gross_1m=sharpe_gross,
        sharpe_net_0p5_1m=sharpe_net05,
        sortino_gross_1m=sortino_gross,
        max_dd_gross_bps=max_dd,
        hit_rate_trades=hit_rate,
        profit_factor=profit_factor,
        bootstrap_pvalue=p_val,
    )


def compute_markout_curve(
    timestamps_us: np.ndarray,
    prices: np.ndarray,
    signal: np.ndarray,
    horizons_sec: tuple[float, ...] = (1.0, 5.0, 10.0, 30.0, 60.0),
) -> dict[str, dict[str, float]]:
    """Compute directional alpha markout (bps) and IC across future horizons."""
    n = len(prices)
    sig_std = float(np.std(signal)) + 1e-12
    z = signal / sig_std
    strong_mask = np.abs(z) > 1.0
    sign_z = np.sign(z[strong_mask])

    out: dict[str, dict[str, float]] = {}
    for h in horizons_sec:
        h_us = int(h * 1_000_000)
        fut_idx = np.searchsorted(timestamps_us, timestamps_us + h_us, side="right") - 1
        fut_idx = np.clip(fut_idx, 0, n - 1)
        valid = timestamps_us + h_us <= timestamps_us[-1]
        fut_ret = 1e4 * np.log(prices[fut_idx] / np.maximum(prices, 1e-12))

        ic = float(np.corrcoef(signal[valid], fut_ret[valid])[0, 1]) if valid.sum() > 10 else 0.0
        sm = strong_mask & valid
        markout_bps = float(np.mean(np.sign(z[sm]) * fut_ret[sm])) if sm.sum() > 0 else 0.0
        out[f"{int(h)}s"] = {"ic": ic, "top_decile_markout_bps": markout_bps, "n_signals": int(sm.sum())}
    return out


def causal_ema_smooth(timestamps_us: np.ndarray, signal: np.ndarray, tau_sec: float = 5.0) -> np.ndarray:
    """Strictly causal continuous-time exponential moving average of signal."""
    if tau_sec <= 0.0:
        return signal.astype(np.float64, copy=True)
    n = len(signal)
    out = np.empty(n, dtype=np.float64)
    out[0] = float(signal[0])
    inv_tau = 1.0 / (tau_sec * 1e6)
    for i in range(1, n):
        dt_us = max(0, int(timestamps_us[i] - timestamps_us[i - 1]))
        decay = float(np.exp(-dt_us * inv_tau))
        out[i] = decay * out[i - 1] + (1.0 - decay) * float(signal[i])
    return out


def print_report_table(reports: list[BacktestReport]) -> None:
    header = (
        f"{'Strategy':<24s} | {'Lat':>5s} | {'Trades':>6s} | {'Hold(s)':>7s} | "
        f"{'Gross':>8s} | {'Edge':>6s} | {'Net0.5':>8s} | {'Net1.0':>8s} | "
        f"{'ShrpG':>6s} | {'MaxDD':>7s} | {'Hit%':>5s} | {'p-val':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.strategy:<24s} | {r.latency_ms:4.0f}ms | {r.n_trades:6d} | {r.avg_hold_sec:7.1f} | "
            f"{r.gross_pnl_bps:+8.1f} | {r.edge_per_trade_bps:+6.2f} | "
            f"{r.net_pnl_0p5bps:+8.1f} | {r.net_pnl_1p0bps:+8.1f} | "
            f"{r.sharpe_gross_1m:+6.2f} | {r.max_dd_gross_bps:7.1f} | "
            f"{100.0*r.hit_rate_trades:5.1f} | {r.bootstrap_pvalue:5.3f}"
        )


def run_backtest_suite(
    checkpoint: Path,
    shard_dir: Path,
    device_str: str = "auto",
    max_events: int = 0,
    threshold_z: float = 1.25,
    out_json: Path | None = None,
) -> None:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = FlowSSMConfig.from_dict(ckpt["config"])
    model = FlowSSM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    shard = BinaryShard(shard_dir)
    n = min(len(shard), max_events) if max_events > 0 else len(shard)
    print(f"Running HFT Backtest Suite on {shard_dir.name} (n={n:,}, device={device})...", flush=True)

    H = extract_frozen_embeddings_stateful(model, shard, device, max_events=n)
    X_base = shard.features_matrix(0, n)
    targets = shard.targets[:n]
    valid_mask = np.asarray(targets["valid_mask"])

    # Fit signals strictly on purged train split; evaluate on contiguous held-out test tail
    tr_sub, _, _ = purged_split_indices(n, valid_mask, subsample=5)
    t_end = int(n * 0.70)
    v_end = int(n * 0.85)
    te_start = min(n - 1, v_end + 2048)

    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)

    scaler = StandardScaler()
    H_tr = scaler.fit_transform(H[tr_sub])
    H_te = scaler.transform(H[te_start:n])

    # 1. FlowSSM + Ridge signal
    probe_ssm = Ridge(alpha=2000.0).fit(H_tr, y_ret[tr_sub])
    sig_ssm_tr = probe_ssm.predict(H_tr)
    sig_ssm_te = probe_ssm.predict(H_te)

    # 2. LightGBM (20 causal features) signal
    lgb_base = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1)
    lgb_base.fit(X_base[tr_sub], y_ret[tr_sub])
    sig_lgb_tr = lgb_base.predict(X_base[tr_sub])
    sig_lgb_te = lgb_base.predict(X_base[te_start:n])

    # 3. Stacked LightGBM (Causal + FlowSSM) signal
    X_stack_tr = np.hstack([X_base[tr_sub], H[tr_sub]])
    X_stack_te = np.hstack([X_base[te_start:n], H[te_start:n]])
    lgb_stack = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1)
    lgb_stack.fit(X_stack_tr, y_ret[tr_sub])
    sig_stk_tr = lgb_stack.predict(X_stack_tr)
    sig_stk_te = lgb_stack.predict(X_stack_te)

    # 4. Simple OFI-5s signal
    sig_ofi_tr = np.asarray(shard.features["ofi_5s"][tr_sub], dtype=np.float64)
    sig_ofi_te = np.asarray(shard.features["ofi_5s"][te_start:n], dtype=np.float64)

    ts_te = np.asarray(shard.events["timestamp_us"][te_start:n], dtype=np.int64)
    px_te = np.asarray(shard.events["price"][te_start:n], dtype=np.float64)
    ts_tr = np.asarray(shard.events["timestamp_us"][tr_sub], dtype=np.int64)
    dur_min = (ts_te[-1] - ts_te[0]) / 60_000_000.0
    print(f"Held-out contiguous test window: {len(ts_te):,} events spanning {dur_min:.1f} minutes\n")

    # Causal 5-second EMA smoothed FlowSSM signal (eliminates sub-second tick chatter)
    sig_ssm_ema_tr = causal_ema_smooth(ts_tr, sig_ssm_tr, tau_sec=5.0)
    sig_ssm_ema_te = causal_ema_smooth(ts_te, sig_ssm_te, tau_sec=5.0)

    print("=== [1] Strategy PnL & Risk Tearsheet (latency=5ms, deadband=1.25 sigma) ===")
    main_reports = [
        simulate_hft_strategy(ts_te, px_te, sig_ofi_te, float(np.std(sig_ofi_tr)), "OFI-5s (Trivial)", threshold_z=threshold_z, latency_ms=5.0),
        simulate_hft_strategy(ts_te, px_te, sig_lgb_te, float(np.std(sig_lgb_tr)), "LightGBM (20 causal)", threshold_z=threshold_z, latency_ms=5.0),
        simulate_hft_strategy(ts_te, px_te, sig_ssm_te, float(np.std(sig_ssm_tr)), "FlowSSM+Ridge (raw)", threshold_z=threshold_z, latency_ms=5.0),
        simulate_hft_strategy(ts_te, px_te, sig_ssm_ema_te, float(np.std(sig_ssm_ema_tr)), "FlowSSM+Ridge (EMA5s)", threshold_z=threshold_z, latency_ms=5.0),
        simulate_hft_strategy(ts_te, px_te, sig_stk_te, float(np.std(sig_stk_tr)), "LGB (Causal+FlowSSM)", threshold_z=threshold_z, latency_ms=5.0),
    ]
    print_report_table(main_reports)

    print("\n=== [2] Execution Latency Decay Curve (FlowSSM + Ridge EMA5s) ===")
    lat_reports = [
        simulate_hft_strategy(ts_te, px_te, sig_ssm_ema_te, float(np.std(sig_ssm_ema_tr)), "FlowSSM+Ridge (EMA5s)", threshold_z=threshold_z, latency_ms=lat)
        for lat in (0.0, 5.0, 50.0, 250.0, 1000.0)
    ]
    print_report_table(lat_reports)

    print("\n=== [3] Alpha Markout / Decay Profile (|z| > 1.0, bps) ===")
    markouts = {
        "OFI-5s": compute_markout_curve(ts_te, px_te, sig_ofi_te),
        "LightGBM": compute_markout_curve(ts_te, px_te, sig_lgb_te),
        "FlowSSM+Ridge": compute_markout_curve(ts_te, px_te, sig_ssm_ema_te),
        "LGB+FlowSSM": compute_markout_curve(ts_te, px_te, sig_stk_te),
    }
    print(f"{'Model':<16s} | {'1s':>12s} | {'5s':>12s} | {'10s':>12s} | {'30s':>12s} | {'60s':>12s}")
    print("-" * 88)
    for name, mk in markouts.items():
        cols = [f"{mk[h]['top_decile_markout_bps']:+5.2f}({mk[h]['ic']:+.2f})" for h in ("1s", "5s", "10s", "30s", "60s")]
        print(f"{name:<16s} | " + " | ".join(f"{c:>12s}" for c in cols))

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "shard": shard_dir.name,
            "n_events": n,
            "test_events": int(len(ts_te)),
            "test_minutes": float(dur_min),
            "main_reports": [asdict(r) for r in main_reports],
            "latency_decay": [asdict(r) for r in lat_reports],
            "markouts": markouts,
        }
        out_json.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved full JSON tearsheet to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="HFT strategy backtest & markout tearsheet.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--threshold-z", type=float, default=1.25)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    run_backtest_suite(
        args.checkpoint,
        args.shard_dir,
        device_str=args.device,
        max_events=args.max_events,
        threshold_z=args.threshold_z,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
