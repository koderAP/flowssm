"""Non-Crypto Pretraining Experiment: FlowSSM vs. Matched EventTransformer on 100% Non-Crypto Data.

Pretrains BOTH FlowSSM (2.73M) and EventTransformer (3.24M) from scratch on a 100% non-crypto corpus:
  - 3 NASDAQ US Equities (INTC, GOOG, AMZN; 2012-06-21)
  - 10 days of Spot FX (EUR/USD; Jan 6-15, 2025)
  - 10 days of Spot Gold (PAXG/USD; Jan 6-15, 2025)

Evaluates zero-shot / out-of-time on strictly disjoint non-crypto held-out instruments:
  - Unseen NASDAQ US Equities: AAPL, MSFT (and SPY if available)
  - Out-of-Time Spot FX: EURUSDT (Jan 16-20, 2025)
  - Out-of-Time Spot Gold: PAXGUSDT (Jan 16-20, 2025)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
PY = Path("/mnt/bigdisk/netgen/.venv/bin/python")
RAW = ROOT / "data" / "cross_market_raw"
SHARDER = ROOT / "cpp" / "build" / "build_shards"
TRAIN_SHARD_DIR = ROOT / "data" / "shards_noncrypto_train"
CM_SHARD_DIR = ROOT / "data" / "shards_cross_market"


def convert_lobster_to_aggtrades(msg_csv: Path, out_csv: Path) -> int:
    base_us = 1_340_236_800_000_000
    count = 0
    last_ts = 0
    with msg_csv.open("r") as fin, out_csv.open("w", newline="") as fout:
        writer = csv.writer(fout)
        for row in csv.reader(fin):
            if len(row) < 6:
                continue
            if int(row[1]) not in (4, 5):
                continue
            ts_us = base_us + int(round(float(row[0]) * 1e6))
            if ts_us < last_ts:
                ts_us = last_ts
            last_ts = ts_us
            qty = float(row[3])
            price = float(row[4]) / 10000.0
            if price <= 0.0 or qty <= 0.0:
                continue
            is_buyer_maker = "true" if int(row[5]) == 1 else "false"
            count += 1
            writer.writerow([count, f"{price:.4f}", f"{qty:.4f}", count, count, ts_us, is_buyer_maker])
    return count


def prepare_noncrypto_shards() -> list[tuple[str, str, Path]]:
    TRAIN_SHARD_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy 3 NASDAQ training stocks (INTC, GOOG, AMZN) into TRAIN_SHARD_DIR
    for sym in ["INTC", "GOOG", "AMZN"]:
        src = CM_SHARD_DIR / f"NASDAQ_{sym}_2012-06-21"
        dst = TRAIN_SHARD_DIR / f"NASDAQ_{sym}_2012-06-21"
        if not dst.exists():
            shutil.copytree(src, dst)

    # 2. Build 10 pretraining days (Jan 6-15, 2025) for FX (EURUSDT) & Gold (PAXGUSDT)
    train_raw = RAW / "noncrypto_train_raw"
    for sym, tick in [("EURUSDT", "0.0001"), ("PAXGUSDT", "0.1")]:
        for csv_path in sorted(train_raw.glob(f"{sym}-aggTrades-*.csv")):
            dt = csv_path.stem.split("-aggTrades-")[-1]
            out_dir = TRAIN_SHARD_DIR / f"{sym}_{dt}"
            if not (out_dir / "meta.json").exists():
                subprocess.run(
                    [str(SHARDER), "--input", str(csv_path), "--out-dir", str(out_dir), "--tick-size", tick],
                    check=True,
                )

    # 3. Also build SPY test shard if downloaded
    test_specs: list[tuple[str, str, Path]] = [
        ("US Equities (Unseen NASDAQ)", "AAPL", CM_SHARD_DIR / "NASDAQ_AAPL_2012-06-21"),
        ("US Equities (Unseen NASDAQ)", "MSFT", CM_SHARD_DIR / "NASDAQ_MSFT_2012-06-21"),
    ]
    spy_csvs = list((RAW / "lobster_hf").glob("*SPY*/*message*.csv"))
    if spy_csvs:
        spy_out = CM_SHARD_DIR / "NASDAQ_SPY_2012-06-21"
        if not (spy_out / "meta.json").exists():
            tmp_csv = RAW / "converted_csv" / "NASDAQ_SPY.csv"
            tmp_csv.parent.mkdir(parents=True, exist_ok=True)
            n_spy = convert_lobster_to_aggtrades(spy_csvs[0], tmp_csv)
            print(f"[convert] NASDAQ SPY: {n_spy:,} executions", flush=True)
            if n_spy >= 2000:
                subprocess.run(
                    [str(SHARDER), "--input", str(tmp_csv), "--out-dir", str(spy_out), "--tick-size", "0.01"],
                    check=True,
                )
            tmp_csv.unlink(missing_ok=True)
        if (spy_out / "meta.json").exists():
            test_specs.append(("US Equities (Unseen ETF)", "SPY", spy_out))

    test_specs.extend([
        ("Spot FX (OOT EUR/USD)", "EURUSDT_FX", CM_SHARD_DIR / "FX_EURUSDT_5d"),
        ("Commodity (OOT Gold)", "PAXGUSDT_GOLD", CM_SHARD_DIR / "GOLD_PAXGUSDT_5d"),
    ])
    return test_specs


def pretrain_noncrypto_models() -> tuple[Path, Path]:
    ssm_dir = ROOT / "checkpoints_noncrypto_ssm"
    tfm_dir = ROOT / "checkpoints_noncrypto_tfm"

    for arch, out_dir in [("ssm", ssm_dir), ("transformer", tfm_dir)]:
        ckpt = out_dir / "flowssm_best.pt"
        if ckpt.exists():
            print(f"[skip] {arch} non-crypto checkpoint already exists: {ckpt}", flush=True)
            continue
        print(f"\n[pretrain] Training {arch} on 100% non-crypto corpus ({TRAIN_SHARD_DIR})...", flush=True)
        cmd = [
            str(PY), "-m", "tickssm.train",
            "--data-dir", str(TRAIN_SHARD_DIR),
            "--out-dir", str(out_dir),
            "--arch", arch,
            "--epochs", "10",
            "--max-total-steps", "610",
            "--lr-decay-steps", "610",
            "--val-every", "300",
            "--batch-size", "32",
            "--seq-len", "512",
            "--lr", "1e-3",
            "--bf16",
            "--grad-checkpoint",
            "--num-workers", "0",
            "--max-vram-gb", "12",
        ]
        env = dict(os.environ, PYTHONPATH="src", PYTHONUNBUFFERED="1")
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    return ssm_dir / "flowssm_best.pt", tfm_dir / "flowssm_best.pt"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "ic": ic}


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(14.0 / 48.0, device=0)

    test_specs = prepare_noncrypto_shards()
    ssm_nc_path, tfm_nc_path = pretrain_noncrypto_models()

    # Load all 4 neural models (2 crypto-pretrained + 2 non-crypto-pretrained)
    models = {
        "ssm_crypto": load_pretrained_model(torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False), device)[0],
        "tfm_crypto": load_pretrained_model(torch.load(ROOT / "checkpoints_tfm_15k" / "flowssm_best.pt", map_location=device, weights_only=False), device)[0],
        "ssm_noncrypto": load_pretrained_model(torch.load(ssm_nc_path, map_location=device, weights_only=False), device)[0],
        "tfm_noncrypto": load_pretrained_model(torch.load(tfm_nc_path, map_location=device, weights_only=False), device)[0],
    }

    results = []
    for market, sym, shard_dir in test_specs:
        shard = BinaryShard(shard_dir)
        n = len(shard)
        subsample = 1 if n < 100_000 else 4
        embargo = min(2048, max(200, int(0.02 * n)))
        X_base = shard.features_matrix()
        targets = shard.targets
        valid = np.asarray(targets["valid_mask"])
        tr, _, te = purged_split_indices(n, valid, embargo=embargo, subsample=subsample)

        bars, ev_bar_idx = build_causal_1s_bars(shard)
        har_feats = build_har_features(bars)
        sc_har = StandardScaler()
        Xhar_tr, Xhar_te = sc_har.fit_transform(har_feats[ev_bar_idx[tr]]), sc_har.transform(har_feats[ev_bar_idx[te]])

        y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
        y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)

        row: dict = {"market": market, "symbol": sym, "n_events": n, "vol_60s": {}, "count_5s": {}}

        # Baselines
        row["vol_60s"]["har_1s"] = _metrics(y_rv[te], np.expm1(np.clip(Ridge(alpha=500.0).fit(Xhar_tr, np.log1p(y_rv[tr])).predict(Xhar_te), 0.0, 10.0)))
        row["vol_60s"]["lightgbm"] = _metrics(y_rv[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_rv[tr]).predict(X_base[te]))
        row["count_5s"]["har_1s"] = _metrics(y_cnt[te], Ridge(alpha=500.0).fit(Xhar_tr, y_cnt[tr]).predict(Xhar_te))
        row["count_5s"]["lightgbm"] = _metrics(y_cnt[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_cnt[tr]).predict(X_base[te]))

        # Neural frozen probes
        for mname, mod in models.items():
            H = extract_frozen_embeddings_stateful(mod, shard, device)
            sc = StandardScaler()
            H_tr, H_te = sc.fit_transform(H[tr]), sc.transform(H[te])
            p_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(H_tr, np.log1p(y_rv[tr])).predict(H_te), 0.0, 10.0))
            p_cnt = Ridge(alpha=500.0).fit(H_tr, y_cnt[tr]).predict(H_te)
            row["vol_60s"][mname] = _metrics(y_rv[te], p_rv)
            row["count_5s"][mname] = _metrics(y_cnt[te], p_cnt)

        v, c = row["vol_60s"], row["count_5s"]
        print(
            f"[{sym:13s}] Vol-60s IC: HAR={v['har_1s']['ic']:+.3f} LGB={v['lightgbm']['ic']:+.3f} | "
            f"Crypto(Tfm={v['tfm_crypto']['ic']:+.3f}, SSM={v['ssm_crypto']['ic']:+.3f}) | "
            f"NonCrypto(Tfm={v['tfm_noncrypto']['ic']:+.3f}, SSM={v['ssm_noncrypto']['ic']:+.3f})",
            flush=True,
        )
        print(
            f"               Cnt-5s  IC: HAR={c['har_1s']['ic']:+.3f} LGB={c['lightgbm']['ic']:+.3f} | "
            f"Crypto(Tfm={c['tfm_crypto']['ic']:+.3f}, SSM={c['ssm_crypto']['ic']:+.3f}) | "
            f"NonCrypto(Tfm={c['tfm_noncrypto']['ic']:+.3f}, SSM={c['ssm_noncrypto']['ic']:+.3f})",
            flush=True,
        )
        results.append(row)

    out_path = ROOT / "results" / "noncrypto_pretrain_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
