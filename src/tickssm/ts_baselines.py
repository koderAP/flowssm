"""Standard fixed-clock time-series baselines on 1-second resampled bars (strictly causal).

Compares FlowSSM against standard time-series models on the exact same held-out test splits:
  1. HAR-RV / Multi-scale AR (Corsi 2009 econometric benchmark on 1s/5s/30s/300s bars)
  2. DLinear / Fixed-Clock Linear Patch (60 x 1-second bar history -> linear forecast)
  3. Fixed-Clock GRU (2-layer PyTorch GRU trained on 60 x 1-second bar sequences)

All bars are strictly causal: event at timestamp t_i only observes completed bars <= floor(t_i).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard


def build_causal_1s_bars(shard: BinaryShard) -> tuple[np.ndarray, np.ndarray]:
    """Resample raw trades into strictly causal 1-second bars.

    Returns:
        bars: (T_sec, 5) float32 array of [ret_bps, rv_1s_bps, log_count_1s, ofi_1s, log_vol_1s]
        ev_bar_idx: (N_events,) int64 index of the LAST COMPLETED bar strictly before event t_i
    """
    ev = shard.events
    ts_us = np.asarray(ev["timestamp_us"], dtype=np.int64)
    sec_id = (ts_us - ts_us[0]) // 1_000_000
    n_bars = int(sec_id[-1]) + 1

    ret_bps = np.asarray(ev["log_return_bps"], dtype=np.float64)
    side = np.asarray(ev["side"], dtype=np.float64)
    qty = np.expm1(np.asarray(ev["log_size"], dtype=np.float64))

    bar_ret = np.bincount(sec_id, weights=ret_bps, minlength=n_bars)
    bar_sq_ret = np.bincount(sec_id, weights=ret_bps**2, minlength=n_bars)
    bar_rv = np.sqrt(np.maximum(bar_sq_ret, 0.0))
    bar_cnt = np.bincount(sec_id, minlength=n_bars).astype(np.float64)
    bar_log_cnt = np.log1p(bar_cnt)
    bar_svol = np.bincount(sec_id, weights=side * qty, minlength=n_bars)
    bar_tvol = np.bincount(sec_id, weights=qty, minlength=n_bars)
    bar_ofi = bar_svol / (bar_tvol + 1e-8)
    bar_lvol = np.log1p(np.maximum(bar_tvol, 0.0))

    bars = np.column_stack([bar_ret, bar_rv, bar_log_cnt, bar_ofi, bar_lvol]).astype(np.float32)
    # Strictly causal: event in second s can only see completed bars up to s - 1
    ev_bar_idx = np.maximum(sec_id - 1, 0)
    return bars, ev_bar_idx


def build_har_features(bars: np.ndarray) -> np.ndarray:
    """Corsi (2009) HAR multi-horizon rolling averages over 1s, 5s, 30s, 300s bars."""
    T, C = bars.shape
    cs = np.vstack([np.zeros((1, C), dtype=np.float64), np.cumsum(bars, axis=0, dtype=np.float64)])
    feats = []
    for w in (1, 5, 30, 300):
        idx = np.arange(T)
        lo = np.maximum(0, idx + 1 - w)
        denom = (idx + 1 - lo)[:, None]
        feats.append((cs[idx + 1] - cs[lo]) / denom)
    return np.hstack(feats).astype(np.float32)


def make_bar_windows(bars: np.ndarray, bar_indices: np.ndarray, lookback: int = 60) -> np.ndarray:
    """Gather (M, lookback, C) causal bar windows ending at each bar_index."""
    padded = np.vstack([np.zeros((lookback - 1, bars.shape[1]), dtype=np.float32), bars])
    offsets = np.arange(lookback, dtype=np.int64)[None, :]
    gather_idx = bar_indices[:, None] + offsets
    return padded[gather_idx]


class FixedClockGRU(nn.Module):
    def __init__(self, in_dim: int = 5, hidden_dim: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def train_eval_gru(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    device: torch.device,
    log_target: bool = False,
    epochs: int = 8,
    batch_size: int = 256,
) -> tuple[float, float, float, np.ndarray]:
    # Standardize bar channels strictly on train
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (X_tr - mean) / std
    Xte = (X_te - mean) / std

    yt_tr = np.log1p(np.maximum(y_tr, 0.0)) if log_target else y_tr
    torch.manual_seed(42)
    model = FixedClockGRU(in_dim=Xtr.shape[-1], hidden_dim=64, n_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss()

    n_tr = len(Xtr)
    model.train()
    for _ in range(epochs):
        perm = np.random.default_rng(42).permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(yt_tr[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(Xte), 512):
            xb = torch.from_numpy(Xte[s : s + 512]).to(device)
            preds.append(model(xb).cpu().numpy())
    raw_pred = np.concatenate(preds, axis=0)
    pred = np.expm1(np.clip(raw_pred, 0.0, 10.0)) if log_target else raw_pred

    r2 = float(r2_score(y_te, pred))
    ic = float(np.corrcoef(y_te, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_te - pred) ** 2)))
    return r2, ic, rmse, pred


def run_ts_baselines(
    shard_dir: Path,
    subsample: int = 10,
    device_str: str = "auto",
    out_json: Path | None = None,
) -> dict:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(device_str)

    shard = BinaryShard(shard_dir)
    bars, ev_bar_idx = build_causal_1s_bars(shard)
    har_bars = build_har_features(bars)
    targets = shard.targets
    valid_mask = np.asarray(targets["valid_mask"])
    tr, _, te = purged_split_indices(len(shard), valid_mask, subsample=subsample)

    # Cap GRU train rows to 35k uniformly subsampled for fast, fair training
    tr_gru = tr[:: max(1, len(tr) // 35000)]

    X_har_tr = har_bars[ev_bar_idx[tr]]
    X_har_te = har_bars[ev_bar_idx[te]]
    sc_har = StandardScaler()
    X_har_tr_s = sc_har.fit_transform(X_har_tr)
    X_har_te_s = sc_har.transform(X_har_te)

    # 60-second lookback windows for DLinear & GRU
    W_tr = make_bar_windows(bars, ev_bar_idx[tr_gru], lookback=60)
    W_te = make_bar_windows(bars, ev_bar_idx[te], lookback=60)
    X_dlin_tr = W_tr.reshape(len(W_tr), -1)
    X_dlin_te = W_te.reshape(len(W_te), -1)
    sc_dl = StandardScaler()
    X_dlin_tr_s = sc_dl.fit_transform(X_dlin_tr)
    X_dlin_te_s = sc_dl.transform(X_dlin_te)

    results = {"shard": shard_dir.name, "n_bars_1s": int(len(bars)), "tasks": {}}
    print(f"=== Fixed-Clock 1s-Bar Time-Series Baselines on {shard_dir.name} ({len(bars):,} 1s bars, device={device}) ===")

    task_specs = [
        ("vol_60s", "fut_rv_60s_bps", True),
        ("count_5s", "fut_log_count_5s", False),
        ("ret_30s", "fut_ret_30s_bps", False),
    ]

    for tname, col, is_log in task_specs:
        y = np.asarray(targets[col], dtype=np.float32)
        y_tr_all, y_tr_gru, y_te = y[tr], y[tr_gru], y[te]
        print(f"\n[{tname}]")

        # 1. HAR-RV / Multi-scale AR
        yt_har = np.log1p(np.maximum(y_tr_all, 0.0)) if is_log else y_tr_all
        m_har = Ridge(alpha=500.0).fit(X_har_tr_s, yt_har)
        p_har = m_har.predict(X_har_te_s)
        if is_log:
            p_har = np.expm1(np.clip(p_har, 0.0, 10.0))
        r2_h, ic_h, rmse_h = float(r2_score(y_te, p_har)), float(np.corrcoef(y_te, p_har)[0, 1]), float(np.sqrt(np.mean((y_te - p_har) ** 2)))
        print(f"  {'HAR (1s/5s/30s/300s bars)':<28s} | R2: {r2_h:+.5f} | IC: {ic_h:+.5f} | RMSE: {rmse_h:.4f}")

        # 2. DLinear (60s flat bar window + Ridge)
        yt_dl = np.log1p(np.maximum(y_tr_gru, 0.0)) if is_log else y_tr_gru
        m_dl = Ridge(alpha=2000.0).fit(X_dlin_tr_s, yt_dl)
        p_dl = m_dl.predict(X_dlin_te_s)
        if is_log:
            p_dl = np.expm1(np.clip(p_dl, 0.0, 10.0))
        r2_d, ic_d, rmse_d = float(r2_score(y_te, p_dl)), float(np.corrcoef(y_te, p_dl)[0, 1]), float(np.sqrt(np.mean((y_te - p_dl) ** 2)))
        print(f"  {'DLinear (60x1s bar window)':<28s} | R2: {r2_d:+.5f} | IC: {ic_d:+.5f} | RMSE: {rmse_d:.4f}")

        # 3. Fixed-Clock 2-layer GRU on 60x1s bar sequences
        r2_g, ic_g, rmse_g, _ = train_eval_gru(W_tr, y_tr_gru, W_te, y_te, device=device, log_target=is_log)
        print(f"  {'Fixed-Clock GRU (60x1s)':<28s} | R2: {r2_g:+.5f} | IC: {ic_g:+.5f} | RMSE: {rmse_g:.4f}")

        results["tasks"][tname] = {
            "har": {"r2": r2_h, "ic": ic_h, "rmse": rmse_h},
            "dlinear": {"r2": r2_d, "ic": ic_d, "rmse": rmse_d},
            "gru_1s": {"r2": r2_g, "ic": ic_g, "rmse": rmse_g},
        }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved TS baseline results to {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-clock 1s-bar time-series baselines.")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--subsample", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    run_ts_baselines(args.shard_dir, subsample=args.subsample, device_str=args.device, out_json=args.out_json)


if __name__ == "__main__":
    main()
