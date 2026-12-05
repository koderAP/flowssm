"""5-Day Multi-Day Evaluation (2025-01-16..20, ~15M events) + Matched Transformer + Passive MM.

Runs on prithvi A40 across 5 held-out days x 3 symbols (BTCUSDT, unseen SUIUSDT, unseen SOLUSDT):
  1. Downloads & C++ shards any missing days in 2025-01-16..20 (deleting raw CSVs immediately).
  2. Evaluates all models apples-to-apples per day:
       - Trivial (EWMA / Zero)
       - Fixed-Clock HAR (1s/5s/30s/300s bars)
       - Fixed-Clock DLinear (60x1s bars)
       - LightGBM (20 causal features)
       - Matched EventTransformer (15k steps) + Ridge
       - FlowSSM v3 (8h) + Ridge
       - Stacked LGB (Causal + FlowSSM v3)
     Reports 5-day Mean +/- Std across days!
  3. Runs the 5-day Passive Market-Making Adverse-Selection Avoidance benchmark
     (comparing Naive MM, EWMA, LightGBM, EventTransformer, and FlowSSM v3 guards).
"""

from __future__ import annotations

import json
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
from tickssm.passive_mm import evaluate_passive_mm_guard, metrics_to_dicts
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features, make_bar_windows

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
PY = Path("/mnt/bigdisk/netgen/.venv/bin/python")
SHARDER = ROOT / "cpp" / "build" / "build_shards"

TICKS = {"BTCUSDT": "0.1", "SUIUSDT": "0.0001", "SOLUSDT": "0.01"}
DATES = [
    "2025-01-16", "2025-01-17", "2025-01-18", "2025-01-19", "2025-01-20",
    "2026-12-01", "2026-12-02", "2026-12-03",  # 23-month out-of-time regime shift ("last week")!
]


def ensure_shards() -> dict[str, list[Path]]:
    shard_map: dict[str, list[Path]] = {s: [] for s in TICKS}
    for sym, tick in TICKS.items():
        bucket = "shards_oot" if sym == "BTCUSDT" else "shards_unseen"
        for dt in DATES:
            out_dir = ROOT / "data" / bucket / f"{sym}_{dt}"
            if not (out_dir / "meta.json").exists():
                print(f"[fetch+shard] {sym} {dt}", flush=True)
                subprocess.run(
                    [str(PY), str(ROOT / "scripts/download_binance.py"), "--symbols", sym, "--dates", dt, "--market", "um", "--out-dir", str(ROOT / "data/raw")],
                    check=True,
                )
                csv_path = ROOT / "data/raw" / f"{sym}-aggTrades-{dt}.csv"
                subprocess.run(
                    [str(SHARDER), "--input", str(csv_path), "--out-dir", str(out_dir), "--tick-size", tick],
                    check=True,
                )
                csv_path.unlink(missing_ok=True)
            shard_map[sym].append(out_dir)
    return shard_map


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "ic": ic, "rmse": rmse}


def evaluate_single_day(
    shard_dir: Path,
    ssm_model: torch.nn.Module,
    tfm_model: torch.nn.Module,
    device: torch.device,
    subsample: int,
) -> dict:
    shard = BinaryShard(shard_dir)
    n = len(shard)
    X_base = shard.features_matrix()
    targets = shard.targets
    valid = np.asarray(targets["valid_mask"])
    tr, _, te = purged_split_indices(n, valid, subsample=subsample)

    # Fixed-clock 1s bars
    bars, ev_bar_idx = build_causal_1s_bars(shard)
    har_feats = build_har_features(bars)
    sc_har = StandardScaler()
    X_har_tr = sc_har.fit_transform(har_feats[ev_bar_idx[tr]])
    X_har_te = sc_har.transform(har_feats[ev_bar_idx[te]])

    # Frozen embeddings
    H_ssm = extract_frozen_embeddings_stateful(ssm_model, shard, device)
    H_tfm = extract_frozen_embeddings_stateful(tfm_model, shard, device)

    sc_ssm = StandardScaler()
    Hs_tr, Hs_te = sc_ssm.fit_transform(H_ssm[tr]), sc_ssm.transform(H_ssm[te])
    sc_tfm = StandardScaler()
    Ht_tr, Ht_te = sc_tfm.fit_transform(H_tfm[tr]), sc_tfm.transform(H_tfm[te])

    X_stk_tr = np.hstack([X_base[tr], H_ssm[tr]])
    X_stk_te = np.hstack([X_base[te], H_ssm[te]])

    day_res: dict = {"shard": shard_dir.name, "n_events": n, "tasks": {}, "passive_mm": {}}

    # Task 1: Vol-60s
    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
    ewma_col = np.asarray(shard.features["vol_300s"], dtype=np.float32)
    s_e, b_e = np.polyfit(ewma_col[tr], y_rv[tr], 1)
    p_ewma_rv = s_e * ewma_col[te] + b_e
    p_har_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(X_har_tr, np.log1p(y_rv[tr])).predict(X_har_te), 0.0, 10.0))
    lgb_rv = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_rv[tr])
    p_lgb_rv = lgb_rv.predict(X_base[te])
    p_tfm_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(Ht_tr, np.log1p(y_rv[tr])).predict(Ht_te), 0.0, 10.0))
    ssm_rv_probe = Ridge(alpha=500.0).fit(Hs_tr, np.log1p(y_rv[tr]))
    p_ssm_rv = np.expm1(np.clip(ssm_rv_probe.predict(Hs_te), 0.0, 10.0))
    p_stk_rv = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_rv[tr]).predict(X_stk_te)

    day_res["tasks"]["vol_60s"] = {
        "ewma": _metrics(y_rv[te], p_ewma_rv),
        "har_1s": _metrics(y_rv[te], p_har_rv),
        "lightgbm": _metrics(y_rv[te], p_lgb_rv),
        "transformer": _metrics(y_rv[te], p_tfm_rv),
        "flowssm": _metrics(y_rv[te], p_ssm_rv),
        "lgb_flowssm": _metrics(y_rv[te], p_stk_rv),
    }

    # Task 2: Count-5s
    y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
    rate_col = np.log1p(5.0 * np.asarray(shard.features["rate_5s"], dtype=np.float32))
    s_c, b_c = np.polyfit(rate_col[tr], y_cnt[tr], 1)
    p_ewma_c = s_c * rate_col[te] + b_c
    p_har_c = Ridge(alpha=500.0).fit(X_har_tr, y_cnt[tr]).predict(X_har_te)
    p_lgb_c = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_cnt[tr]).predict(X_base[te])
    p_tfm_c = Ridge(alpha=500.0).fit(Ht_tr, y_cnt[tr]).predict(Ht_te)
    p_ssm_c = Ridge(alpha=500.0).fit(Hs_tr, y_cnt[tr]).predict(Hs_te)
    p_stk_c = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_cnt[tr]).predict(X_stk_te)

    day_res["tasks"]["count_5s"] = {
        "ewma": _metrics(y_cnt[te], p_ewma_c),
        "har_1s": _metrics(y_cnt[te], p_har_c),
        "lightgbm": _metrics(y_cnt[te], p_lgb_c),
        "transformer": _metrics(y_cnt[te], p_tfm_c),
        "flowssm": _metrics(y_cnt[te], p_ssm_c),
        "lgb_flowssm": _metrics(y_cnt[te], p_stk_c),
    }

    # Task 3: Ret-30s
    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    p_har_r = Ridge(alpha=500.0).fit(X_har_tr, y_ret[tr]).predict(X_har_te)
    lgb_r = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_ret[tr])
    p_lgb_r_tr, p_lgb_r_te = lgb_r.predict(X_base[tr]), lgb_r.predict(X_base[te])
    tfm_r = Ridge(alpha=2000.0).fit(Ht_tr, y_ret[tr])
    p_tfm_r_tr, p_tfm_r_te = tfm_r.predict(Ht_tr), tfm_r.predict(Ht_te)
    ssm_r = Ridge(alpha=2000.0).fit(Hs_tr, y_ret[tr])
    p_ssm_r_tr, p_ssm_r_te = ssm_r.predict(Hs_tr), ssm_r.predict(Hs_te)
    p_stk_r_te = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_ret[tr]).predict(X_stk_te)

    day_res["tasks"]["ret_30s"] = {
        "har_1s": _metrics(y_ret[te], p_har_r),
        "lightgbm": _metrics(y_ret[te], p_lgb_r_te),
        "transformer": _metrics(y_ret[te], p_tfm_r_te),
        "flowssm": _metrics(y_ret[te], p_ssm_r_te),
        "lgb_flowssm": _metrics(y_ret[te], p_stk_r_te),
    }

    # Passive Market-Making Adverse-Selection Avoidance (toxicity = aggressor_side * pred_ret)
    ts_te = np.asarray(shard.events["timestamp_us"][te], dtype=np.int64)
    side_tr = np.asarray(shard.events["side"][tr], dtype=np.float64)
    side_te = np.asarray(shard.events["side"][te], dtype=np.float64)

    guards = {
        "ewma_vol": (ewma_col[tr], ewma_col[te]),
        "lightgbm": (side_tr * p_lgb_r_tr, side_te * p_lgb_r_te),
        "transformer": (side_tr * p_tfm_r_tr, side_te * p_tfm_r_te),
        "flowssm": (side_tr * p_ssm_r_tr, side_te * p_ssm_r_te),
    }
    for gname, (tox_tr, tox_te) in guards.items():
        day_res["passive_mm"][gname] = metrics_to_dicts(
            evaluate_passive_mm_guard(ts_te, side_te, y_ret[te], tox_tr, tox_te, gname)
        )

    return day_res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_map = ensure_shards()

    ssm_ckpt = torch.load(ROOT / "checkpoints_a40_v3/flowssm_best.pt", map_location=device, weights_only=False)
    tfm_ckpt = torch.load(ROOT / "checkpoints_tfm_15k/flowssm_best.pt", map_location=device, weights_only=False)
    ssm_model, _ = load_pretrained_model(ssm_ckpt, device)
    tfm_model, _ = load_pretrained_model(tfm_ckpt, device)

    all_results: dict[str, list[dict]] = {}
    for sym, dirs in shard_map.items():
        sub = 10 if sym == "BTCUSDT" else 5
        all_results[sym] = []
        for d in dirs:
            print(f"[eval 5-day] {d.name}...", flush=True)
            res = evaluate_single_day(d, ssm_model, tfm_model, device, subsample=sub)
            all_results[sym].append(res)
            v = res["tasks"]["vol_60s"]
            c = res["tasks"]["count_5s"]
            print(
                f"  Vol IC: HAR={v['har_1s']['ic']:+.3f} LGB={v['lightgbm']['ic']:+.3f} "
                f"TFM={v['transformer']['ic']:+.3f} SSM={v['flowssm']['ic']:+.3f} | "
                f"Cnt IC: LGB={c['lightgbm']['ic']:+.3f} TFM={c['transformer']['ic']:+.3f} SSM={c['flowssm']['ic']:+.3f}",
                flush=True,
            )

    out_path = ROOT / "results/multiday_5d_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved 5-day multi-model + passive MM results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
