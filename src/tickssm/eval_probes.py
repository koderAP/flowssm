"""Stateful frozen-representation multi-task probing + LightGBM stacking evaluation.

Carries exact continuous SSM state across chunks (zero memory reset!) across the entire
order-flow stream, then evaluates:
  1. Standalone Frozen FlowSSM + Ridge/Logistic probe (tests pure representation quality).
  2. Stacked LightGBM on [20 causal features + Frozen FlowSSM embeddings] (tests whether
     FlowSSM captures orthogonal signal missed by hand-crafted multi-scale EWMAs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import eval_regression, purged_split_indices
from tickssm.data import BinaryShard, build_event_inputs
from tickssm.model import FlowSSM, FlowSSMConfig
from tickssm.train import resolve_device
from tickssm.transformer_model import EventTransformer, EventTransformerConfig


def load_pretrained_model(
    ckpt: dict,
    device: torch.device,
    random_init: bool = False,
) -> tuple[torch.nn.Module, str]:
    arch = ckpt["config"].get("arch", "ssm")
    torch.manual_seed(0)
    if arch == "transformer":
        cfg = EventTransformerConfig.from_dict(ckpt["config"])
        model: torch.nn.Module = EventTransformer(cfg).to(device)
    else:
        cfg = FlowSSMConfig.from_dict(ckpt["config"])
        model = FlowSSM(cfg).to(device)
    if not random_init:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, arch


@torch.no_grad()
def extract_frozen_embeddings_stateful(
    model: torch.nn.Module,
    shard: BinaryShard,
    device: torch.device,
    chunk_len: int = 512,
    max_events: int = 0,
) -> np.ndarray:
    """Extract causal h_t across the shard (stateful carry for SSM, chunked windows for Transformer)."""
    model.eval()
    n = min(len(shard), max_events) if max_events > 0 else len(shard)
    d_model = model.config.d_model
    out = np.zeros((n, d_model), dtype=np.float32)

    is_ssm = isinstance(model, FlowSSM)
    use_v2 = getattr(model.config, "in_features", 6) == 9
    states = model.init_states(batch_size=1, device=device, dtype=torch.float32) if is_ssm else None
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        feat = shard.features[start:end] if use_v2 else None
        inp = build_event_inputs(shard.events[start:end], feat=feat, use_v2_features=use_v2)
        x = inp["x"].unsqueeze(0).to(device)
        log_dt = inp["log_dt"].unsqueeze(0).to(device)
        if is_ssm:
            h, states = model.encode_stateful(x, log_dt, states=states)
        else:
            h = model.encode(x, log_dt)
        out[start:end] = h.squeeze(0).cpu().numpy()
    return out


def run_probes(
    checkpoint: Path,
    shard_dir: Path,
    device_str: str = "auto",
    subsample: int = 10,
    random_init: bool = False,
    with_stacking: bool = True,
    max_events: int = 0,
) -> None:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model, arch = load_pretrained_model(ckpt, device, random_init=random_init)
    name = "EventTransformer" if arch == "transformer" else "FlowSSM"
    tag = f"Random-Init {name}" if random_init else f"Pretrained {name}"
    shard = BinaryShard(shard_dir)
    n = min(len(shard), max_events) if max_events > 0 else len(shard)
    print(f"[{tag}] Stateful frozen extraction on {shard_dir} (n={n:,}) using {device}...", flush=True)
    H = extract_frozen_embeddings_stateful(model, shard, device, max_events=n)

    X_base = shard.features_matrix(0, n)
    targets = shard.targets[:n]
    valid_mask = np.asarray(targets["valid_mask"])
    tr, _, te = purged_split_indices(n, valid_mask, subsample=subsample)

    scaler = StandardScaler()
    H_tr = scaler.fit_transform(H[tr])
    H_te = scaler.transform(H[te])

    X_stack_tr = np.hstack([X_base[tr], H[tr]])
    X_stack_te = np.hstack([X_base[te], H[te]])

    print("\n[Task 1] Future Realized Volatility (60s, bps)")
    y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
    # Fit Ridge on log1p(vol) then invert so intraday level shift doesn't blow up raw linear extrapolation
    probe_rv = Ridge(alpha=500.0).fit(H_tr, np.log1p(y_rv[tr]))
    pred_rv = np.expm1(np.clip(probe_rv.predict(H_te), 0.0, 10.0))
    eval_regression(f"{tag} + Ridge", y_rv[te], pred_rv)
    if with_stacking:
        lgb_s = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
        lgb_s.fit(X_stack_tr, y_rv[tr])
        eval_regression("LGB (Causal + FlowSSM)", y_rv[te], lgb_s.predict(X_stack_te))

    print("\n[Task 2] Future Log Return (30s, bps)")
    y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    probe_ret = Ridge(alpha=2000.0).fit(H_tr, y_ret[tr])
    eval_regression(f"{tag} + Ridge", y_ret[te], probe_ret.predict(H_te))
    if with_stacking:
        lgb_ret = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, n_jobs=1, random_state=42, verbose=-1)
        lgb_ret.fit(X_stack_tr, y_ret[tr])
        eval_regression("LGB (Causal + FlowSSM)", y_ret[te], lgb_ret.predict(X_stack_te))

    print("\n[Task 3] Future Trade Count (5s, log1p)")
    y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
    probe_cnt = Ridge(alpha=500.0).fit(H_tr, y_cnt[tr])
    eval_regression(f"{tag} + Ridge", y_cnt[te], probe_cnt.predict(H_te))
    if with_stacking:
        lgb_cnt = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
        lgb_cnt.fit(X_stack_tr, y_cnt[tr])
        eval_regression("LGB (Causal + FlowSSM)", y_cnt[te], lgb_cnt.predict(X_stack_te))

    print("\n[Task 4] Tail Jump Risk (|ret_30s| > 3*vol_300s)")
    y_jmp = np.asarray(targets["fut_jump_30s"], dtype=np.int32)
    if len(np.unique(y_jmp[tr])) > 1 and len(np.unique(y_jmp[te])) > 1:
        clf = LogisticRegression(C=0.1, max_iter=500).fit(H_tr, y_jmp[tr])
        auc = roc_auc_score(y_jmp[te], clf.predict_proba(H_te)[:, 1])
        print(f"  {f'{tag} + LogReg':<26s} | ROC-AUC: {auc:.5f}")
        if with_stacking:
            lgb_j = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
            lgb_j.fit(X_stack_tr, y_jmp[tr])
            auc_s = roc_auc_score(y_jmp[te], lgb_j.predict_proba(X_stack_te)[:, 1])
            print(f"  {'LGB (Causal + FlowSSM)':<26s} | ROC-AUC: {auc_s:.5f}")
    else:
        print("  Skipped AUC (single class in split)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate stateful frozen FlowSSM representations.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--subsample", type=int, default=10)
    parser.add_argument("--random-init", action="store_true", help="Ablation: evaluate untrained random weights")
    parser.add_argument("--no-stacking", action="store_true", help="Skip LightGBM stacking evaluation")
    parser.add_argument("--max-events", type=int, default=0, help="Optional cap on events evaluated (0 = full)")
    args = parser.parse_args()
    run_probes(
        args.checkpoint,
        args.shard_dir,
        device_str=args.device,
        subsample=args.subsample,
        random_init=args.random_init,
        with_stacking=not args.no_stacking,
        max_events=args.max_events,
    )


if __name__ == "__main__":
    main()
