"""Export publication-grade scaling curves, actual-vs-predicted traces, decile calibration,
and minute-by-minute equity curves on prithvi A40.

Outputs to results/:
  - scaling_curve.json: IC & R2 vs pretraining steps (0 -> 2k -> 4k -> ... -> 14k -> best)
    on unseen SUIUSDT & OOT BTCUSDT
  - vol_overlay_and_calibration.json: 2-hour actual vs predicted 60s volatility trace +
    decile calibration bins (mean actual +/- 1 SE) for FlowSSM v3, LightGBM, HAR, EWMA
  - equity_curves.json: 1-minute cumulative PnL & drawdown underwater series for BTC & SOL
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from flowssm.backtest import causal_ema_smooth
from flowssm.baselines import purged_split_indices
from flowssm.data import BinaryShard
from flowssm.eval_probes import extract_frozen_embeddings_stateful
from flowssm.model import FlowSSM, FlowSSMConfig
from flowssm.ts_baselines import build_causal_1s_bars, build_har_features


def eval_checkpoint_on_shard(
    ckpt_path: Path,
    shard: BinaryShard,
    device: torch.device,
    subsample: int,
    random_init: bool = False,
) -> dict[str, dict[str, float]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = FlowSSMConfig.from_dict(ckpt["config"])
    torch.manual_seed(0)
    model = FlowSSM(cfg).to(device)
    if not random_init:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    H = extract_frozen_embeddings_stateful(model, shard, device)
    targets = shard.targets
    tr, _, te = purged_split_indices(len(shard), np.asarray(targets["valid_mask"]), subsample=subsample)
    sc = StandardScaler()
    H_tr = sc.fit_transform(H[tr])
    H_te = sc.transform(H[te])

    out: dict[str, dict[str, float]] = {}
    # Vol 60s
    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
    p_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(H_tr, np.log1p(y_rv[tr])).predict(H_te), 0.0, 10.0))
    out["vol_60s"] = {"r2": float(r2_score(y_rv[te], p_rv)), "ic": float(np.corrcoef(y_rv[te], p_rv)[0, 1])}

    # Count 5s
    y_c = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
    p_c = Ridge(alpha=500.0).fit(H_tr, y_c[tr]).predict(H_te)
    out["count_5s"] = {"r2": float(r2_score(y_c[te], p_c)), "ic": float(np.corrcoef(y_c[te], p_c)[0, 1])}
    return out


def compute_deciles(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]:
    qs = np.quantile(y_pred, np.linspace(0.0, 1.0, n_bins + 1))
    pred_means, true_means, true_ses = [], [], []
    for k in range(n_bins):
        mask = (y_pred >= qs[k]) & (y_pred <= qs[k + 1] if k == n_bins - 1 else y_pred < qs[k + 1])
        if mask.sum() == 0:
            pred_means.append(0.0)
            true_means.append(0.0)
            true_ses.append(0.0)
        else:
            pred_means.append(float(y_pred[mask].mean()))
            true_means.append(float(y_true[mask].mean()))
            true_ses.append(float(y_true[mask].std() / np.sqrt(mask.sum())))
    return {"pred_mean": pred_means, "true_mean": true_means, "true_se": true_ses}


def export_vol_overlay_and_calibration(
    ckpt_path: Path,
    shard_dir: Path,
    subsample: int,
    device: torch.device,
) -> dict:
    shard = BinaryShard(shard_dir)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = FlowSSMConfig.from_dict(ckpt["config"])
    model = FlowSSM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    H = extract_frozen_embeddings_stateful(model, shard, device)
    X_base = shard.features_matrix()
    bars, ev_bar_idx = build_causal_1s_bars(shard)
    har = build_har_features(bars)
    targets = shard.targets
    tr, _, te = purged_split_indices(len(shard), np.asarray(targets["valid_mask"]), subsample=subsample)

    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)

    # FlowSSM v3 + Ridge
    sc = StandardScaler()
    H_tr, H_te = sc.fit_transform(H[tr]), sc.transform(H[te])
    p_ssm = np.expm1(np.clip(Ridge(alpha=500.0).fit(H_tr, np.log1p(y_rv[tr])).predict(H_te), 0.0, 10.0))

    # LightGBM
    p_lgb = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_rv[tr]).predict(X_base[te])

    # HAR 1s-bar
    sc_h = StandardScaler()
    p_har = np.expm1(np.clip(Ridge(alpha=500.0).fit(sc_h.fit_transform(har[ev_bar_idx[tr]]), np.log1p(y_rv[tr])).predict(sc_h.transform(har[ev_bar_idx[te]])), 0.0, 10.0))

    # EWMA
    ewma_col = np.asarray(shard.features["vol_300s"], dtype=np.float32)
    s_e, b_e = np.polyfit(ewma_col[tr], y_rv[tr], 1)
    p_ewma = s_e * ewma_col[te] + b_e

    # Aggregate test predictions into 1-minute buckets for clean time-series overlay plot
    ts_te = np.asarray(shard.events["timestamp_us"][te], dtype=np.int64)
    b_id = (ts_te - ts_te[0]) // 60_000_000
    n_b = int(b_id[-1]) + 1
    cnt = np.maximum(np.bincount(b_id, minlength=n_b), 1)
    def _agg(arr: np.ndarray) -> list[float]:
        return (np.bincount(b_id, weights=arr, minlength=n_b) / cnt).tolist()

    return {
        "shard": shard_dir.name,
        "minutes": list(range(n_b)),
        "ts_1m": {
            "actual": _agg(y_rv[te]),
            "flowssm": _agg(p_ssm),
            "lightgbm": _agg(p_lgb),
            "har_1s": _agg(p_har),
            "ewma": _agg(p_ewma),
        },
        "deciles": {
            "flowssm": compute_deciles(y_rv[te], p_ssm),
            "lightgbm": compute_deciles(y_rv[te], p_lgb),
            "har_1s": compute_deciles(y_rv[te], p_har),
            "ewma": compute_deciles(y_rv[te], p_ewma),
        },
    }


def export_equity_curve(
    ckpt_path: Path,
    shard_dir: Path,
    device: torch.device,
) -> dict:
    shard = BinaryShard(shard_dir)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = FlowSSMConfig.from_dict(ckpt["config"])
    model = FlowSSM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    n = len(shard)
    H = extract_frozen_embeddings_stateful(model, shard, device)
    X_base = shard.features_matrix()
    targets = shard.targets
    tr_sub, _, _ = purged_split_indices(n, np.asarray(targets["valid_mask"]), subsample=5)
    te_start = min(n - 1, int(n * 0.85) + 2048)

    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    sc = StandardScaler()
    H_tr = sc.fit_transform(H[tr_sub])
    H_te = sc.transform(H[te_start:n])

    probe = Ridge(alpha=2000.0).fit(H_tr, y_ret[tr_sub])
    sig_ssm_tr = probe.predict(H_tr)
    sig_ssm_te = probe.predict(H_te)

    lgb_m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr_sub], y_ret[tr_sub])
    sig_lgb_tr = lgb_m.predict(X_base[tr_sub])
    sig_lgb_te = lgb_m.predict(X_base[te_start:n])

    sig_ofi_tr = np.asarray(shard.features["ofi_5s"][tr_sub], dtype=np.float64)
    sig_ofi_te = np.asarray(shard.features["ofi_5s"][te_start:n], dtype=np.float64)

    ts_tr = np.asarray(shard.events["timestamp_us"][tr_sub], dtype=np.int64)
    ts_te = np.asarray(shard.events["timestamp_us"][te_start:n], dtype=np.int64)
    px_te = np.asarray(shard.events["price"][te_start:n], dtype=np.float64)

    sig_ema_tr = causal_ema_smooth(ts_tr, sig_ssm_tr, tau_sec=5.0)
    sig_ema_te = causal_ema_smooth(ts_te, sig_ssm_te, tau_sec=5.0)

    def _run_1m_curve(sig: np.ndarray, std: float, lat_ms: float = 5.0) -> dict[str, list[float]]:
        m = len(px_te)
        z = sig / max(std, 1e-8)
        exec_idx = np.minimum(np.searchsorted(ts_te, ts_te + int(lat_ms * 1000), side="left"), m - 1)
        pos = np.zeros(m, dtype=np.int8)
        cur = 0
        for i in range(m):
            zi = z[i]
            if cur == 0:
                if zi > 1.25: cur = 1
                elif zi < -1.25: cur = -1
            elif cur == 1:
                if zi < -1.25: cur = -1
                elif zi < 0.25: cur = 0
            else:
                if zi > 1.25: cur = 1
                elif zi > -0.25: cur = 0
            pos[i] = cur
        pos[-1] = 0
        dpos = np.diff(pos, prepend=0)
        ti = np.nonzero(dpos)[0]
        exec_pos = np.zeros(m, dtype=np.int8)
        if len(ti) > 0:
            e_idx = exec_idx[ti]
            e_val = pos[ti]
            cp, j, k = 0, 0, len(e_idx)
            for i in range(m):
                while j < k and e_idx[j] == i:
                    cp = int(e_val[j])
                    j += 1
                exec_pos[i] = cp
        ret = np.zeros(m, dtype=np.float64)
        ret[1:] = 1e4 * np.log(px_te[1:] / np.maximum(px_te[:-1], 1e-12))
        held = np.zeros(m, dtype=np.float64)
        held[1:] = exec_pos[:-1]
        ev_gross = held * ret
        ev_turn = np.abs(np.diff(exec_pos, prepend=0)).astype(np.float64)

        b_id = (ts_te - ts_te[0]) // 60_000_000
        n_b = int(b_id[-1]) + 1
        g_1m = np.bincount(b_id, weights=ev_gross, minlength=n_b)
        n05_1m = np.bincount(b_id, weights=ev_gross - 0.5 * ev_turn, minlength=n_b)
        cum_g = np.cumsum(g_1m)
        dd_g = cum_g - np.maximum.accumulate(np.insert(cum_g, 0, 0.0))[1:]
        return {
            "minutes": list(range(n_b)),
            "cum_gross_bps": cum_g.tolist(),
            "cum_net05_bps": np.cumsum(n05_1m).tolist(),
            "drawdown_gross_bps": dd_g.tolist(),
        }

    return {
        "shard": shard_dir.name,
        "flowssm_ema5s": _run_1m_curve(sig_ema_te, float(np.std(sig_ema_tr))),
        "lightgbm": _run_1m_curve(sig_lgb_te, float(np.std(sig_lgb_tr))),
        "ofi_5s": _run_1m_curve(sig_ofi_te, float(np.std(sig_ofi_tr))),
    }


def main() -> None:
    root = Path("/mnt/bigdisk/netgen/flowssm")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pretraining Scaling Curve (step 0 -> 2k -> 4k -> 6k -> 8k -> 10k -> 12k -> 14k)
    print("=== [1/3] Computing Pretraining Scaling Curve on unseen SUIUSDT & OOT BTCUSDT ===", flush=True)
    sui_shard = BinaryShard(root / "data/shards_unseen/SUIUSDT_2025-01-16")
    btc_shard = BinaryShard(root / "data/shards_oot/BTCUSDT_2025-01-16")
    ckpt_dir = root / "checkpoints_a40_v3"

    milestones = [
        (0, ckpt_dir / "flowssm_step2000.pt", True),
        (2000, ckpt_dir / "flowssm_step2000.pt", False),
        (4000, ckpt_dir / "flowssm_step4000.pt", False),
        (6000, ckpt_dir / "flowssm_step6000.pt", False),
        (8000, ckpt_dir / "flowssm_step8000.pt", False),
        (10000, ckpt_dir / "flowssm_step10000.pt", False),
        (12000, ckpt_dir / "flowssm_step12000.pt", False),
        (14000, ckpt_dir / "flowssm_step14000.pt", False),
    ]
    scaling = {"steps": [], "sui_unseen": [], "btc_oot": []}
    for step, path, is_rand in milestones:
        if not path.exists():
            continue
        r_sui = eval_checkpoint_on_shard(path, sui_shard, device, subsample=5, random_init=is_rand)
        r_btc = eval_checkpoint_on_shard(path, btc_shard, device, subsample=10, random_init=is_rand)
        scaling["steps"].append(step)
        scaling["sui_unseen"].append(r_sui)
        scaling["btc_oot"].append(r_btc)
        print(
            f"  step={step:5d} | SUI Vol IC={r_sui['vol_60s']['ic']:+.4f} (R2={r_sui['vol_60s']['r2']:+.3f}) | "
            f"BTC Vol IC={r_btc['vol_60s']['ic']:+.4f} (R2={r_btc['vol_60s']['r2']:+.3f})",
            flush=True,
        )
    (out_dir / "scaling_curve.json").write_text(json.dumps(scaling, indent=2))

    # 2. Volatility Overlay & Decile Calibration
    print("=== [2/3] Exporting Vol Overlay & Decile Calibration (BTC & unseen SUI) ===", flush=True)
    best_ckpt = ckpt_dir / "flowssm_best.pt"
    vol_cal = {
        "btc": export_vol_overlay_and_calibration(best_ckpt, root / "data/shards_oot/BTCUSDT_2025-01-16", 10, device),
        "sui": export_vol_overlay_and_calibration(best_ckpt, root / "data/shards_unseen/SUIUSDT_2025-01-16", 5, device),
    }
    (out_dir / "vol_overlay_and_calibration.json").write_text(json.dumps(vol_cal, indent=2))

    # 3. Minute-by-Minute Equity Curves & Drawdowns
    print("=== [3/3] Exporting 1-Minute Equity Curves & Drawdowns (BTC & unseen SOL) ===", flush=True)
    eq = {
        "btc": export_equity_curve(best_ckpt, root / "data/shards_oot/BTCUSDT_2025-01-16", device),
        "sol": export_equity_curve(best_ckpt, root / "data/shards_unseen/SOLUSDT_2025-01-16", device),
    }
    (out_dir / "equity_curves.json").write_text(json.dumps(eq, indent=2))
    print("=== ALL EXPORTS DONE ===", flush=True)


if __name__ == "__main__":
    main()
