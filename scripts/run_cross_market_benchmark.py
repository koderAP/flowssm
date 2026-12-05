"""Cross-Market Zero-Shot Transfer Benchmark (4 Asset Classes / Venues, Zero Retraining).

Evaluates FlowSSM (2.73M, pretrained ONLY on 8 Binance USD-M crypto perpetuals) zero-shot on:
  1. US Equities (NASDAQ TotalView-ITCH via LOBSTER, 2012-06-21): AAPL, MSFT, INTC, GOOG, AMZN
  2. Spot Crypto (Binance Spot, 2025-01-16): BTCUSDT_SPOT, ETHUSDT_SPOT
  3. Spot FX (EUR/USDT, 2025-01-16..20): EURUSDT_FX
  4. Spot Gold Commodity (PAXG/USDT, 2025-01-16..20): PAXGUSDT_GOLD

All raw feeds are converted into identical strictly causal C++20 binary shards via `build_shards`.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from flowssm.baselines import purged_split_indices
from flowssm.data import BinaryShard
from flowssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from flowssm.ts_baselines import build_causal_1s_bars, build_har_features

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
RAW = ROOT / "data" / "cross_market_raw"
SHARD_ROOT = ROOT / "data" / "shards_cross_market"
SHARDER = ROOT / "cpp" / "build" / "build_shards"


def convert_lobster_to_aggtrades(msg_csv: Path, out_csv: Path) -> int:
    """Convert LOBSTER message CSV (EventType 4=visible exec, 5=hidden exec) to Binance aggTrades format."""
    base_us = 1_340_236_800_000_000  # 2012-06-21 00:00:00 UTC in microseconds
    count = 0
    last_ts = 0
    with msg_csv.open("r") as fin, out_csv.open("w", newline="") as fout:
        writer = csv.writer(fout)
        for row in csv.reader(fin):
            if len(row) < 6:
                continue
            ev_type = int(row[1])
            if ev_type not in (4, 5):
                continue
            t_sec = float(row[0])
            ts_us = base_us + int(round(t_sec * 1e6))
            if ts_us < last_ts:
                ts_us = last_ts
            last_ts = ts_us
            qty = float(row[3])
            price = float(row[4]) / 10000.0
            if price <= 0.0 or qty <= 0.0:
                continue
            direction = int(row[5])
            # LOBSTER: direction=+1 means buy limit order hit by seller (is_buyer_maker=true, side=-1)
            # direction=-1 means sell limit order hit by buyer (is_buyer_maker=false, side=+1)
            is_buyer_maker = "true" if direction == 1 else "false"
            count += 1
            writer.writerow([count, f"{price:.4f}", f"{qty:.4f}", count, count, ts_us, is_buyer_maker])
    return count


def concat_spot_csvs(csv_paths: list[Path], out_csv: Path) -> int:
    count = 0
    with out_csv.open("w") as fout:
        for p in sorted(csv_paths):
            with p.open("r") as fin:
                for line in fin:
                    if line.strip():
                        fout.write(line)
                        count += 1
    return count


def build_all_cross_market_shards() -> list[tuple[str, str, Path]]:
    SHARD_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_csv_dir = RAW / "converted_csv"
    tmp_csv_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, str, Path]] = []

    # 1. US Equities (NASDAQ LOBSTER 2012-06-21)
    for sym in ["AAPL", "MSFT", "INTC", "GOOG", "AMZN"]:
        out_dir = SHARD_ROOT / f"NASDAQ_{sym}_2012-06-21"
        if not (out_dir / "meta.json").exists():
            msg_csv = RAW / "lobster_hf" / f"LOBSTER_SampleFile_{sym}_2012-06-21_1" / f"{sym}_2012-06-21_34200000_57600000_message_1.csv"
            conv_csv = tmp_csv_dir / f"NASDAQ_{sym}.csv"
            n = convert_lobster_to_aggtrades(msg_csv, conv_csv)
            print(f"[convert] NASDAQ {sym}: {n:,} executions", flush=True)
            subprocess.run(
                [str(SHARDER), "--input", str(conv_csv), "--out-dir", str(out_dir), "--tick-size", "0.01"],
                check=True,
            )
            conv_csv.unlink(missing_ok=True)
        specs.append(("US Equities (NASDAQ)", sym, out_dir))

    # 2. Binance Spot Crypto (2025-01-16)
    for sym, tick in [("BTCUSDT", "0.01"), ("ETHUSDT", "0.01")]:
        out_dir = SHARD_ROOT / f"SPOT_{sym}_2025-01-16"
        if not (out_dir / "meta.json").exists():
            in_csv = RAW / f"spot_{sym}" / f"{sym}-aggTrades-2025-01-16.csv"
            subprocess.run(
                [str(SHARDER), "--input", str(in_csv), "--out-dir", str(out_dir), "--tick-size", tick],
                check=True,
            )
        specs.append(("Spot Crypto (Binance)", f"{sym}_SPOT", out_dir))

    # 3. Spot FX (EURUSDT 5 days concatenated)
    out_eur = SHARD_ROOT / "FX_EURUSDT_5d"
    if not (out_eur / "meta.json").exists():
        conv_csv = tmp_csv_dir / "FX_EURUSDT_5d.csv"
        n = concat_spot_csvs(list((RAW / "spot_EURUSDT").glob("*.csv")), conv_csv)
        print(f"[concat] FX EURUSDT: {n:,} trades", flush=True)
        subprocess.run(
            [str(SHARDER), "--input", str(conv_csv), "--out-dir", str(out_eur), "--tick-size", "0.0001"],
            check=True,
        )
        conv_csv.unlink(missing_ok=True)
    specs.append(("Spot FX (EUR/USD)", "EURUSDT_FX", out_eur))

    # 4. Spot Gold Commodity (PAXGUSDT 5 days concatenated)
    out_gold = SHARD_ROOT / "GOLD_PAXGUSDT_5d"
    if not (out_gold / "meta.json").exists():
        conv_csv = tmp_csv_dir / "GOLD_PAXGUSDT_5d.csv"
        n = concat_spot_csvs(list((RAW / "spot_PAXGUSDT").glob("*.csv")), conv_csv)
        print(f"[concat] Gold PAXGUSDT: {n:,} trades", flush=True)
        subprocess.run(
            [str(SHARDER), "--input", str(conv_csv), "--out-dir", str(out_gold), "--tick-size", "0.1"],
            check=True,
        )
        conv_csv.unlink(missing_ok=True)
    specs.append(("Commodity (Gold PAXG)", "PAXGUSDT_GOLD", out_gold))

    return specs


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "ic": ic, "rmse": rmse}


def evaluate_shard(
    market: str,
    symbol: str,
    shard_dir: Path,
    ssm_model: torch.nn.Module,
    tfm_model: torch.nn.Module,
    device: torch.device,
) -> dict:
    shard = BinaryShard(shard_dir)
    n = len(shard)
    subsample = 1 if n < 100_000 else (4 if n < 700_000 else 8)
    embargo = min(2048, max(200, int(0.02 * n)))

    X_base = shard.features_matrix()
    targets = shard.targets
    valid = np.asarray(targets["valid_mask"])
    tr, _, te = purged_split_indices(n, valid, embargo=embargo, subsample=subsample)

    # Fixed-clock 1s bars
    bars, ev_bar_idx = build_causal_1s_bars(shard)
    har_feats = build_har_features(bars)
    sc_har = StandardScaler()
    X_har_tr = sc_har.fit_transform(har_feats[ev_bar_idx[tr]])
    X_har_te = sc_har.transform(har_feats[ev_bar_idx[te]])

    # Frozen embeddings (zero retraining!)
    H_ssm = extract_frozen_embeddings_stateful(ssm_model, shard, device)
    H_tfm = extract_frozen_embeddings_stateful(tfm_model, shard, device)

    sc_ssm = StandardScaler()
    Hs_tr, Hs_te = sc_ssm.fit_transform(H_ssm[tr]), sc_ssm.transform(H_ssm[te])
    sc_tfm = StandardScaler()
    Ht_tr, Ht_te = sc_tfm.fit_transform(H_tfm[tr]), sc_tfm.transform(H_tfm[te])

    X_stk_tr = np.hstack([X_base[tr], H_ssm[tr]])
    X_stk_te = np.hstack([X_base[te], H_ssm[te]])

    res: dict = {
        "market": market,
        "symbol": symbol,
        "shard": shard_dir.name,
        "n_events": n,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "embargo": embargo,
        "tasks": {},
    }

    # Task 1: Vol-60s
    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
    ewma_col = np.asarray(shard.features["vol_300s"], dtype=np.float32)
    s_e, b_e = np.polyfit(ewma_col[tr], y_rv[tr], 1)
    p_ewma_rv = s_e * ewma_col[te] + b_e
    p_har_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(X_har_tr, np.log1p(y_rv[tr])).predict(X_har_te), 0.0, 10.0))
    p_lgb_rv = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_rv[tr]).predict(X_base[te])
    p_tfm_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Ht_tr, np.log1p(y_rv[tr])).predict(Ht_te), 0.0, 10.0))
    p_ssm_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Hs_tr, np.log1p(y_rv[tr])).predict(Hs_te), 0.0, 10.0))
    p_stk_rv = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_rv[tr]).predict(X_stk_te)

    res["tasks"]["vol_60s"] = {
        "ewma": _metrics(y_rv[te], p_ewma_rv),
        "har_1s": _metrics(y_rv[te], p_har_rv),
        "lightgbm": _metrics(y_rv[te], p_lgb_rv),
        "transformer": _metrics(y_rv[te], p_tfm_rv),
        "flowssm": _metrics(y_rv[te], p_ssm_rv),
        "lgb_flowssm": _metrics(y_rv[te], p_stk_rv),
    }

    # Task 2: Count-5s
    y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
    ewma_r = np.log1p(np.maximum(np.asarray(shard.features["rate_5s"], dtype=np.float32) * 5.0, 0.0))
    s_c, b_c = np.polyfit(ewma_r[tr], y_cnt[tr], 1)
    p_ewma_cnt = s_c * ewma_r[te] + b_c
    p_har_cnt = Ridge(alpha=500.0).fit(X_har_tr, y_cnt[tr]).predict(X_har_te)
    p_lgb_cnt = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_cnt[tr]).predict(X_base[te])
    p_tfm_cnt = Ridge(alpha=500.0).fit(Ht_tr, y_cnt[tr]).predict(Ht_te)
    p_ssm_cnt = Ridge(alpha=500.0).fit(Hs_tr, y_cnt[tr]).predict(Hs_te)
    p_stk_cnt = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_cnt[tr]).predict(X_stk_te)

    res["tasks"]["count_5s"] = {
        "ewma": _metrics(y_cnt[te], p_ewma_cnt),
        "har_1s": _metrics(y_cnt[te], p_har_cnt),
        "lightgbm": _metrics(y_cnt[te], p_lgb_cnt),
        "transformer": _metrics(y_cnt[te], p_tfm_cnt),
        "flowssm": _metrics(y_cnt[te], p_ssm_cnt),
        "lgb_flowssm": _metrics(y_cnt[te], p_stk_cnt),
    }

    # Task 3: Ret-30s
    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    p_har_ret = Ridge(alpha=2000.0).fit(X_har_tr, y_ret[tr]).predict(X_har_te)
    p_lgb_ret = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_ret[tr]).predict(X_base[te])
    p_tfm_ret = Ridge(alpha=2000.0).fit(Ht_tr, y_ret[tr]).predict(Ht_te)
    p_ssm_ret = Ridge(alpha=2000.0).fit(Hs_tr, y_ret[tr]).predict(Hs_te)
    p_stk_ret = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_ret[tr]).predict(X_stk_te)

    res["tasks"]["ret_30s"] = {
        "har_1s": _metrics(y_ret[te], p_har_ret),
        "lightgbm": _metrics(y_ret[te], p_lgb_ret),
        "transformer": _metrics(y_ret[te], p_tfm_ret),
        "flowssm": _metrics(y_ret[te], p_ssm_ret),
        "lgb_flowssm": _metrics(y_ret[te], p_stk_ret),
    }

    return res


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(14.0 / 48.0, device=0)

    specs = build_all_cross_market_shards()
    ssm_ckpt = torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False)
    tfm_ckpt = torch.load(ROOT / "checkpoints_tfm_15k" / "flowssm_best.pt", map_location=device, weights_only=False)
    ssm_model, _ = load_pretrained_model(ssm_ckpt, device)
    tfm_model, _ = load_pretrained_model(tfm_ckpt, device)

    results = []
    for market, sym, shard_dir in specs:
        print(f"[eval] {market} | {sym} ({shard_dir.name})", flush=True)
        r = evaluate_shard(market, sym, shard_dir, ssm_model, tfm_model, device)
        v = r["tasks"]["vol_60s"]
        c = r["tasks"]["count_5s"]
        print(
            f"  -> n={r['n_events']:,} | Vol-60s IC: FlowSSM={v['flowssm']['ic']:+.3f} (R2={v['flowssm']['r2']:+.2f}) "
            f"Tfm={v['transformer']['ic']:+.3f} LGB={v['lightgbm']['ic']:+.3f} HAR={v['har_1s']['ic']:+.3f} | "
            f"Cnt-5s IC: FlowSSM={c['flowssm']['ic']:+.3f} Tfm={c['transformer']['ic']:+.3f} LGB={c['lightgbm']['ic']:+.3f} Stk={c['lgb_flowssm']['ic']:+.3f}",
            flush=True,
        )
        results.append(r)

    out_path = ROOT / "results" / "cross_market_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
