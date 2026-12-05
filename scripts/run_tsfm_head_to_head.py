"""Direct Head-to-Head Benchmark: FlowSSM vs. Open-Source Foundation Models (Kronos-small & Chronos-Bolt-Small).

Evaluates all models apples-to-apples on the EXACT same held-out test timestamps (purged last 15% of each shard):
  - BTCUSDT_2025-01-16 (OOT)
  - SUIUSDT_2025-01-16 (Zero-Shot Unseen)
  - SOLUSDT_2025-01-16 (Zero-Shot Unseen)
  - BTCUSDT_2026-12-01 (23-Month OOT)

Models compared on 60s Realized Volatility (IC & R2), 30s Return (IC), and GPU latency per forecast:
  1. Chronos-Bolt-Small (48M, zero-shot on 5s bars)
  2. Kronos-small (24.7M, zero-shot on 5s OHLCVA K-lines, Eq. 12 RV)
  3. Fixed-Clock HAR (1s bars)
  4. EventTransformer (3.24M, frozen Ridge)
  5. FlowSSM (2.73M, frozen Ridge)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features

sys.path.insert(0, "/mnt/bigdisk/netgen/Kronos")
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402
from chronos import BaseChronosPipeline  # noqa: E402

ROOT = Path("/mnt/bigdisk/netgen/flowssm")

SHARDS = [
    ("BTCUSDT (Jan25 OOT)", ROOT / "data" / "shards_oot" / "BTCUSDT_2025-01-16"),
    ("SUIUSDT (Unseen)", ROOT / "data" / "shards_unseen" / "SUIUSDT_2025-01-16"),
    ("SOLUSDT (Unseen)", ROOT / "data" / "shards_unseen" / "SOLUSDT_2025-01-16"),
    ("BTCUSDT (Dec26 23mo)", ROOT / "data" / "shards_oot" / "BTCUSDT_2026-12-01"),
]


def build_causal_5s_klines(shard: BinaryShard) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Aggregate raw trade stream strictly causally into 5-second OHLCVA K-lines + 5s RV."""
    ts_us = np.asarray(shard.events["timestamp_us"], dtype=np.int64)
    price = np.asarray(shard.events["price"], dtype=np.float64)
    qty = np.expm1(np.asarray(shard.events["log_size"], dtype=np.float64))
    ret_bps = np.asarray(shard.events["log_return_bps"], dtype=np.float64)

    t0_sec = ts_us[0] // 1_000_000
    bar_id = ((ts_us // 1_000_000) - t0_sec) // 5
    n_bars = int(bar_id[-1]) + 1

    o = np.full(n_bars, np.nan)
    h = np.full(n_bars, -np.inf)
    l = np.full(n_bars, np.inf)
    c = np.full(n_bars, np.nan)
    v = np.zeros(n_bars, dtype=np.float64)
    amt = np.zeros(n_bars, dtype=np.float64)
    sq_ret = np.zeros(n_bars, dtype=np.float64)
    last_ev = np.full(n_bars, -1, dtype=np.int64)

    # Vectorized aggregation over bar_id
    # First event per bar for open
    _, first_idx = np.unique(bar_id, return_index=True)
    o[bar_id[first_idx]] = price[first_idx]
    # Last event per bar for close & event index alignment
    rev_bar = bar_id[::-1]
    _, rev_first = np.unique(rev_bar, return_index=True)
    last_idx = len(bar_id) - 1 - rev_first
    c[bar_id[last_idx]] = price[last_idx]
    last_ev[bar_id[last_idx]] = last_idx

    np.maximum.at(h, bar_id, price)
    np.minimum.at(l, bar_id, price)
    np.add.at(v, bar_id, qty)
    np.add.at(amt, bar_id, qty * price)
    np.add.at(sq_ret, bar_id, ret_bps * ret_bps)

    # Forward-fill empty 5s bars causally
    for b in range(n_bars):
        if np.isnan(c[b]):
            prev_c = c[b - 1] if b > 0 else price[0]
            o[b] = h[b] = l[b] = c[b] = prev_c
            last_ev[b] = last_ev[b - 1] if b > 0 else 0

    rv_5s = np.sqrt(np.maximum(sq_ret, 0.0))
    ts_pd = pd.to_datetime((t0_sec + np.arange(n_bars) * 5) * 1_000_000_000, unit="ns")
    df = pd.DataFrame(
        {
            "timestamps": ts_pd,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "amount": amt,
        }
    )
    return df, rv_5s, last_ev


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "ic": ic, "rmse": rmse}


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(14.0 / 48.0, device=0)

    print("[load] FlowSSM & EventTransformer...", flush=True)
    ssm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False), device)
    tfm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_tfm_15k" / "flowssm_best.pt", map_location=device, weights_only=False), device)

    print("[load] Kronos-small (24.7M) & Tokenizer...", flush=True)
    k_tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    k_mod = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    kronos_pred = KronosPredictor(k_mod, k_tok, device=str(device), max_context=512)

    print("[load] Chronos-Bolt-Small (48M)...", flush=True)
    chronos_pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small",
        device_map=str(device),
        dtype=torch.bfloat16,
    )

    lookback = 120  # 120 x 5s = 10 minutes
    pred_len = 12   # 12 x 5s = 60 seconds
    n_windows = 160  # evenly spaced test windows per shard (640 total across 4 shards)

    all_results = []
    for label, shard_dir in SHARDS:
        print(f"\n[eval] {label} ({shard_dir.name})", flush=True)
        shard = BinaryShard(shard_dir)
        n = len(shard)
        targets = shard.targets
        valid = np.asarray(targets["valid_mask"])
        subsample = 8 if n > 700_000 else 4
        tr, _, te = purged_split_indices(n, valid, subsample=subsample)

        # Build 5s K-lines & map to purged test split
        df_5s, rv_5s, bar_last_ev = build_causal_5s_klines(shard)
        te_min_ev, te_max_ev = int(te[0]), int(te[-1])

        cand_bars = np.where(
            (bar_last_ev >= te_min_ev)
            & (bar_last_ev <= te_max_ev)
            & (np.arange(len(df_5s)) >= lookback)
            & (np.arange(len(df_5s)) + pred_len < len(df_5s))
        )[0]
        sel_bars = cand_bars[np.linspace(0, len(cand_bars) - 1, min(n_windows, len(cand_bars)), dtype=int)]
        sel_evs = bar_last_ev[sel_bars]

        y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
        y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
        y_rv_eval = y_rv[sel_evs]
        y_ret_eval = y_ret[sel_evs]

        # 1. FlowSSM & EventTransformer & HAR predictions on exact same sel_evs
        t0 = time.perf_counter()
        H_ssm = extract_frozen_embeddings_stateful(ssm_model, shard, device)
        ssm_extract_ms = (time.perf_counter() - t0) * 1000.0 / n  # ms per event
        H_tfm = extract_frozen_embeddings_stateful(tfm_model, shard, device)

        sc_ssm = StandardScaler()
        Hs_tr, Hs_eval = sc_ssm.fit_transform(H_ssm[tr]), sc_ssm.transform(H_ssm[sel_evs])
        sc_tfm = StandardScaler()
        Ht_tr, Ht_eval = sc_tfm.fit_transform(H_tfm[tr]), sc_tfm.transform(H_tfm[sel_evs])

        bars_1s, ev_bar_1s = build_causal_1s_bars(shard)
        har_feats = build_har_features(bars_1s)
        sc_har = StandardScaler()
        Xhar_tr = sc_har.fit_transform(har_feats[ev_bar_1s[tr]])
        Xhar_eval = sc_har.transform(har_feats[ev_bar_1s[sel_evs]])

        p_ssm_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Hs_tr, np.log1p(y_rv[tr])).predict(Hs_eval), 0.0, 10.0))
        p_tfm_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Ht_tr, np.log1p(y_rv[tr])).predict(Ht_eval), 0.0, 10.0))
        p_har_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Xhar_tr, np.log1p(y_rv[tr])).predict(Xhar_eval), 0.0, 10.0))

        p_ssm_ret = Ridge(alpha=2000.0).fit(Hs_tr, y_ret[tr]).predict(Hs_eval)
        p_tfm_ret = Ridge(alpha=2000.0).fit(Ht_tr, y_ret[tr]).predict(Ht_eval)
        p_har_ret = Ridge(alpha=2000.0).fit(Xhar_tr, y_ret[tr]).predict(Xhar_eval)

        # 2. Chronos-Bolt-Small (48M, zero-shot): forecast 12x5s RV directly + 12x5s close prices
        rv_contexts = torch.tensor(np.stack([rv_5s[b - lookback : b] for b in sel_bars]), dtype=torch.float32)
        c_arr = df_5s["close"].to_numpy(dtype=np.float64)
        c_contexts = torch.tensor(np.stack([c_arr[b - lookback : b] for b in sel_bars]), dtype=torch.float32)

        t0 = time.perf_counter()
        rv_q, rv_mean = chronos_pipe.predict_quantiles(rv_contexts, prediction_length=pred_len, quantile_levels=[0.5])
        chronos_ms_per_win = (time.perf_counter() - t0) * 1000.0 / len(sel_bars)
        rv_pred_5s = np.maximum(rv_mean.cpu().numpy(), 0.0)
        p_chronos_rv = np.sqrt(np.sum(rv_pred_5s ** 2, axis=1))

        _, c_mean = chronos_pipe.predict_quantiles(c_contexts, prediction_length=pred_len, quantile_levels=[0.5])
        c_pred_5s = c_mean.cpu().numpy()
        p_chronos_ret = 1e4 * np.log(np.maximum(c_pred_5s[:, 5], 1e-8) / np.maximum(c_arr[sel_bars - 1], 1e-8))

        # 3. Kronos-small (24.7M, zero-shot): batched OHLCVA K-line forecasting
        df_list = [df_5s.iloc[b - lookback : b][["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True) for b in sel_bars]
        x_ts_list = [df_5s.iloc[b - lookback : b]["timestamps"].reset_index(drop=True) for b in sel_bars]
        y_ts_list = [df_5s.iloc[b : b + pred_len]["timestamps"].reset_index(drop=True) for b in sel_bars]

        t0 = time.perf_counter()
        # Predict in batches of 32 for clean VRAM & speed
        k_preds = []
        for i0 in range(0, len(df_list), 32):
            batch_out = kronos_pred.predict_batch(
                df_list[i0 : i0 + 32],
                x_ts_list[i0 : i0 + 32],
                y_ts_list[i0 : i0 + 32],
                pred_len=pred_len,
                T=0.9,
                top_p=0.9,
                sample_count=1,
                verbose=False,
            )
            k_preds.extend(batch_out)
        kronos_ms_per_win = (time.perf_counter() - t0) * 1000.0 / len(sel_bars)

        p_kronos_rv = np.zeros(len(sel_bars), dtype=np.float64)
        p_kronos_ret = np.zeros(len(sel_bars), dtype=np.float64)
        for i, pdf in enumerate(k_preds):
            pc = np.maximum(pdf["close"].to_numpy(dtype=np.float64), 1e-8)
            c0 = max(c_arr[sel_bars[i] - 1], 1e-8)
            # Kronos Eq. 12: realized volatility from predicted close path (including first step from c0)
            path = np.concatenate([[c0], pc])
            log_rets = 1e4 * np.diff(np.log(path))
            p_kronos_rv[i] = float(np.sqrt(np.sum(log_rets ** 2)))
            p_kronos_ret[i] = float(1e4 * np.log(pc[5] / c0))

        row = {
            "label": label,
            "shard": shard_dir.name,
            "n_windows": int(len(sel_bars)),
            "latency_ms_per_forecast": {
                "kronos_small_gpu": kronos_ms_per_win,
                "chronos_bolt_small_gpu": chronos_ms_per_win,
                "flowssm_per_event_gpu": ssm_extract_ms,
            },
            "vol_60s": {
                "kronos_small": _metrics(y_rv_eval, p_kronos_rv),
                "chronos_bolt_small": _metrics(y_rv_eval, p_chronos_rv),
                "har_1s": _metrics(y_rv_eval, p_har_rv),
                "event_transformer": _metrics(y_rv_eval, p_tfm_rv),
                "flowssm": _metrics(y_rv_eval, p_ssm_rv),
            },
            "ret_30s": {
                "kronos_small": _metrics(y_ret_eval, p_kronos_ret),
                "chronos_bolt_small": _metrics(y_ret_eval, p_chronos_ret),
                "har_1s": _metrics(y_ret_eval, p_har_ret),
                "event_transformer": _metrics(y_ret_eval, p_tfm_ret),
                "flowssm": _metrics(y_ret_eval, p_ssm_ret),
            },
        }
        all_results.append(row)
        v = row["vol_60s"]
        r = row["ret_30s"]
        print(
            f"  Vol-60s IC: FlowSSM={v['flowssm']['ic']:+.3f} (R2={v['flowssm']['r2']:+.2f}) | "
            f"Tfm={v['event_transformer']['ic']:+.3f} | HAR={v['har_1s']['ic']:+.3f} | "
            f"Chronos={v['chronos_bolt_small']['ic']:+.3f} (R2={v['chronos_bolt_small']['r2']:+.2f}) | "
            f"Kronos={v['kronos_small']['ic']:+.3f} (R2={v['kronos_small']['r2']:+.2f})",
            flush=True,
        )
        print(
            f"  Ret-30s IC: FlowSSM={r['flowssm']['ic']:+.3f} | Tfm={r['event_transformer']['ic']:+.3f} | "
            f"Chronos={r['chronos_bolt_small']['ic']:+.3f} | Kronos={r['kronos_small']['ic']:+.3f} | "
            f"Latency(ms/win): Kronos={kronos_ms_per_win:.1f}ms, Chronos={chronos_ms_per_win:.1f}ms",
            flush=True,
        )

    out_path = ROOT / "results" / "tsfm_head_to_head.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
