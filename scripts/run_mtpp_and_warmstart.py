"""Held-Out MTPP Likelihood Benchmark (24 Shards) + Warm-Start Equity Adaptation.

Part A: Evaluates held-out Marked Temporal Point Process (MTPP) density estimation
  (inter-arrival dt_nll, aggressor side_bce, trade size_nll, tick move dprice_ce)
  for TickSSM (2.73M) vs. matched EventTransformer (3.24M) across all 24 held-out
  daily shards (purged last 15% test split).

Part B: Tests warm-start adaptation of the 40M-event TickSSM backbone on 3 NASDAQ
  equities (INTC, GOOG, AMZN; 200 steps, lr=2e-4) and evaluates zero-shot on unseen
  AAPL, MSFT, and SPY (with & without 2-dim intraday session phase in the linear probe).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard, OrderFlowSequenceDataset, build_event_inputs
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
DATES = [
    "2025-01-16", "2025-01-17", "2025-01-18", "2025-01-19", "2025-01-20",
    "2026-12-01", "2026-12-02", "2026-12-03",
]


@torch.no_grad()
def eval_mtpp_on_shard(
    model: torch.nn.Module,
    shard: BinaryShard,
    device: torch.device,
    seq_len: int = 512,
    n_windows: int = 64,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    n = len(shard)
    te_start = int(0.85 * n)
    max_start = n - seq_len - 2
    if max_start <= te_start:
        te_start = max(0, max_start - seq_len * n_windows)
    starts = np.linspace(te_start, max_start, n_windows, dtype=np.int64)

    totals = {"dt_nll": 0.0, "side_bce": 0.0, "size_nll": 0.0, "dprice_ce": 0.0, "mtpp_total": 0.0}
    count = 0
    for i0 in range(0, len(starts), batch_size):
        batch_starts = starts[i0 : i0 + batch_size]
        items = [build_event_inputs(shard.events[int(s) : int(s) + seq_len]) for s in batch_starts]
        batch = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bd = model.compute_pretrain_loss(batch)
        bs = len(batch_starts)
        dt = float(bd.dt_nll.item())
        sd = float(bd.side_bce.item())
        sz = float(bd.size_nll.item())
        dp = float(bd.dprice_ce.item())
        totals["dt_nll"] += dt * bs
        totals["side_bce"] += sd * bs
        totals["size_nll"] += sz * bs
        totals["dprice_ce"] += dp * bs
        totals["mtpp_total"] += (dt + sd + sz + dp) * bs
        count += bs
    return {k: v / max(count, 1) for k, v in totals.items()}


def run_part_a_mtpp(ssm_model: torch.nn.Module, tfm_model: torch.nn.Module, device: torch.device) -> dict:
    per_shard = []
    for sym in ["BTCUSDT", "SUIUSDT", "SOLUSDT"]:
        bucket = "shards_oot" if sym == "BTCUSDT" else "shards_unseen"
        for dt in DATES:
            shard_dir = ROOT / "data" / bucket / f"{sym}_{dt}"
            shard = BinaryShard(shard_dir)
            r_ssm = eval_mtpp_on_shard(ssm_model, shard, device)
            r_tfm = eval_mtpp_on_shard(tfm_model, shard, device)
            per_shard.append({"symbol": sym, "date": dt, "tickssm": r_ssm, "transformer": r_tfm})
            print(
                f"[MTPP {sym:7s} {dt}] Total NLL: TickSSM={r_ssm['mtpp_total']:.3f} vs Tfm={r_tfm['mtpp_total']:.3f} "
                f"(dt: {r_ssm['dt_nll']:.3f} vs {r_tfm['dt_nll']:.3f}, side: {r_ssm['side_bce']:.3f} vs {r_tfm['side_bce']:.3f})",
                flush=True,
            )

    summary: dict = {"per_shard": per_shard, "aggregate": {}}
    for key in ["mtpp_total", "dt_nll", "side_bce", "size_nll", "dprice_ce"]:
        s_vals = np.array([r["tickssm"][key] for r in per_shard])
        t_vals = np.array([r["transformer"][key] for r in per_shard])
        diff = s_vals - t_vals  # negative means TickSSM is better (lower NLL)
        wins = int(np.sum(s_vals < t_vals))
        _, p_t = stats.ttest_rel(s_vals, t_vals)
        _, p_w = stats.wilcoxon(diff)
        summary["aggregate"][key] = {
            "tickssm_mean": float(s_vals.mean()),
            "tickssm_sd": float(s_vals.std()),
            "transformer_mean": float(t_vals.mean()),
            "transformer_sd": float(t_vals.std()),
            "mean_diff": float(diff.mean()),
            "tickssm_wins": wins,
            "n_shards": len(per_shard),
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w),
        }
        print(
            f"[MTPP AGG {key:10s}] TickSSM={s_vals.mean():.3f}±{s_vals.std():.3f} vs Tfm={t_vals.mean():.3f}±{t_vals.std():.3f} "
            f"| Wins={wins}/24 | Wilcoxon p={p_w:.2e}",
            flush=True,
        )
    return summary


def run_part_b_warmstart_equity(device: torch.device) -> list[dict]:
    print("\n[Part B] Warm-start fine-tuning TickSSM (40M backbone) on INTC/GOOG/AMZN (200 steps)...", flush=True)
    ckpt = torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False)
    model, _ = load_pretrained_model(ckpt, device)
    model.train()

    cm_dir = ROOT / "data" / "shards_cross_market"
    train_dirs = [cm_dir / f"NASDAQ_{s}_2012-06-21" for s in ["INTC", "GOOG", "AMZN"]]
    ds = OrderFlowSequenceDataset(train_dirs, seq_len=512, stride=128, split="all")
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    step = 0
    while step < 200:
        for batch in loader:
            if step >= 200:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bd = model.compute_pretrain_loss(batch)
            bd.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
            step += 1
            if step % 50 == 0:
                print(f"  [warmstart step {step}/200] loss={bd.total.item():.3f} (dt={bd.dt_nll.item():.3f})", flush=True)

    model.eval()
    results = []
    for sym in ["AAPL", "MSFT", "SPY"]:
        shard = BinaryShard(cm_dir / f"NASDAQ_{sym}_2012-06-21")
        n = len(shard)
        embargo = min(2048, max(200, int(0.02 * n)))
        valid = np.asarray(shard.targets["valid_mask"])
        tr, _, te = purged_split_indices(n, valid, embargo=embargo, subsample=1)
        y_rv = np.asarray(shard.targets["fut_rv_60s_bps"], dtype=np.float32)
        y_cnt = np.asarray(shard.targets["fut_log_count_5s"], dtype=np.float32)

        H = extract_frozen_embeddings_stateful(model, shard, device)
        sc = StandardScaler()
        H_tr, H_te = sc.fit_transform(H[tr]), sc.transform(H[te])

        p_rv = np.expm1(np.clip(Ridge(alpha=500.0).fit(H_tr, np.log1p(y_rv[tr])).predict(H_te), 0.0, 10.0))
        p_cnt = Ridge(alpha=500.0).fit(H_tr, y_cnt[tr]).predict(H_te)

        # Also test adding 2-dim normalized intraday session phase [sin, cos] to linear probe
        ts = np.asarray(shard.events["timestamp_us"], dtype=np.float64)
        phase = (ts - ts[0]) / max(ts[-1] - ts[0], 1.0)
        tod = np.stack([np.sin(np.pi * phase), np.cos(np.pi * phase)], axis=1)
        Hp_tr = np.hstack([H_tr, tod[tr]])
        Hp_te = np.hstack([H_te, tod[te]])
        p_rv_tod = np.expm1(np.clip(Ridge(alpha=500.0).fit(Hp_tr, np.log1p(y_rv[tr])).predict(Hp_te), 0.0, 10.0))

        row = {
            "symbol": sym,
            "warmstart_vol_ic": float(np.corrcoef(y_rv[te], p_rv)[0, 1]),
            "warmstart_vol_r2": float(r2_score(y_rv[te], p_rv)),
            "warmstart_vol_tod_ic": float(np.corrcoef(y_rv[te], p_rv_tod)[0, 1]),
            "warmstart_cnt_ic": float(np.corrcoef(y_cnt[te], p_cnt)[0, 1]),
        }
        results.append(row)
        print(
            f"  [WarmStart {sym:4s}] Vol-60s IC={row['warmstart_vol_ic']:+.3f} (with session phase: {row['warmstart_vol_tod_ic']:+.3f}) | "
            f"Cnt-5s IC={row['warmstart_cnt_ic']:+.3f}",
            flush=True,
        )
    return results


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(14.0 / 48.0, device=0)

    ssm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False), device)
    tfm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_tfm_15k" / "flowssm_best.pt", map_location=device, weights_only=False), device)

    mtpp_res = run_part_a_mtpp(ssm_model, tfm_model, device)
    ws_res = run_part_b_warmstart_equity(device)

    out = {"mtpp_24shards": mtpp_res, "warmstart_equity": ws_res}
    out_path = ROOT / "results" / "mtpp_and_warmstart.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
