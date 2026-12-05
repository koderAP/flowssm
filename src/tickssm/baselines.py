"""Honest quant baselines: Trivial (zero-return / EWMA) and LightGBM on causal features.

Always run this FIRST on identical purged temporal splits before claiming any neural gain.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

from tickssm.data import BinaryShard


def purged_split_indices(
    n: int,
    valid_mask: np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo: int = 2048,
    subsample: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_end = int(n * train_frac)
    v_start = min(n, t_end + embargo)
    v_end = min(n, int(n * (train_frac + val_frac)))
    te_start = min(n, v_end + embargo)

    def _idx(s: int, e: int) -> np.ndarray:
        idx = np.arange(s, e, subsample)
        return idx[valid_mask[idx] == 1]

    return _idx(0, t_end), _idx(v_start, v_end), _idx(te_start, n)


def eval_regression(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    print(f"  {name:<26s} | R2: {r2:+.5f} | IC: {corr:+.5f} | RMSE: {rmse:.4f}")
    return {"r2": r2, "ic": corr, "rmse": rmse}


def run_baselines(shard_dir: Path, subsample: int = 10, max_events: int = 0) -> None:
    shard = BinaryShard(shard_dir)
    n = min(len(shard), max_events) if max_events > 0 else len(shard)
    X = shard.features_matrix(0, n)
    targets = shard.targets[:n]
    valid_mask = np.asarray(targets["valid_mask"])

    tr, va, te = purged_split_indices(n, valid_mask, subsample=subsample)
    print(f"Shard: {shard_dir} (n={n:,}) | train={len(tr)}, val={len(va)}, test={len(te)} (subsample={subsample})")

    # 1. Realized Volatility (60s)
    print("\n[Task 1] Future Realized Volatility (60s, bps)")
    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
    # Trivial EWMA persistence baseline: linear rescaling of causal vol_300s fit on train
    ewma_col = np.asarray(shard.features["vol_300s"][:n], dtype=np.float32)
    slope, intercept = np.polyfit(ewma_col[tr], y_rv[tr], 1)
    eval_regression("Trivial (EWMA vol_300s)", y_rv[te], slope * ewma_col[te] + intercept)

    reg_rv = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
    reg_rv.fit(X[tr], y_rv[tr])
    eval_regression("LightGBM (20 causal feats)", y_rv[te], reg_rv.predict(X[te]))

    # 2. Short-Horizon Return (30s)
    print("\n[Task 2] Future Log Return (30s, bps)")
    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    eval_regression("Trivial (Zero-return)", y_ret[te], np.zeros_like(y_ret[te]))

    reg_ret = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1)
    reg_ret.fit(X[tr], y_ret[tr])
    eval_regression("LightGBM (20 causal feats)", y_ret[te], reg_ret.predict(X[te]))

    # 3. Arrival Intensity / Burst (5s log count)
    print("\n[Task 3] Future Trade Count (5s, log1p)")
    y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
    rate_col = np.log1p(5.0 * np.asarray(shard.features["rate_5s"][:n], dtype=np.float32))
    s_c, b_c = np.polyfit(rate_col[tr], y_cnt[tr], 1)
    eval_regression("Trivial (EWMA rate_5s)", y_cnt[te], s_c * rate_col[te] + b_c)

    reg_cnt = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
    reg_cnt.fit(X[tr], y_cnt[tr])
    eval_regression("LightGBM (20 causal feats)", y_cnt[te], reg_cnt.predict(X[te]))

    # 4. Tail / Jump Risk (30s)
    print("\n[Task 4] Tail Jump Risk (|ret_30s| > 3*vol_300s)")
    y_jmp = np.asarray(targets["fut_jump_30s"], dtype=np.int32)
    pos_rate = float(y_jmp[te].mean())
    print(f"  Test positive rate: {pos_rate:.4%}")
    if len(np.unique(y_jmp[tr])) > 1 and len(np.unique(y_jmp[te])) > 1:
        ewma_auc = roc_auc_score(y_jmp[te], ewma_col[te])
        print(f"  {'Trivial (EWMA vol_300s)':<26s} | ROC-AUC: {ewma_auc:.5f}")
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
        clf.fit(X[tr], y_jmp[tr])
        lgb_auc = roc_auc_score(y_jmp[te], clf.predict_proba(X[te])[:, 1])
        print(f"  {'LightGBM (20 causal feats)':<26s} | ROC-AUC: {lgb_auc:.5f}")
    else:
        print("  Skipped AUC (single class in split)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trivial & LightGBM baselines on a shard.")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--subsample", type=int, default=10, help="Evaluate every k-th event for speed")
    parser.add_argument("--max-events", type=int, default=0, help="Optional cap on events evaluated (0 = full)")
    args = parser.parse_args()
    run_baselines(args.shard_dir, subsample=args.subsample, max_events=args.max_events)


if __name__ == "__main__":
    main()
