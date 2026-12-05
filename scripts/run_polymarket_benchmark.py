"""Polymarket Prediction-Market Zero-Shot Order-Flow Benchmark.

Fetches real trade-by-trade CLOB executions from Polymarket's public Data API v2
(`https://data-api.polymarket.com/v2/trades`) across the highest-volume active
prediction markets, converts them into strictly causal C++20 binary shards via
`build_shards`, and evaluates TickSSM (2.73M, pretrained purely on 2025 Binance
crypto perpetuals) zero-shot against HAR, LightGBM, and EventTransformer (3.24M).
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard, build_event_inputs
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
SHARD_ROOT = ROOT / "data" / "shards_polymarket"
SHARDER = ROOT / "cpp" / "build" / "build_shards"


def http_get_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_market_trades(condition_id: str, max_trades: int = 8000) -> list[dict]:
    """Fetch historical trades for a single Polymarket condition_id via v2 cursor pagination."""
    trades: list[dict] = []
    cursor = None
    for _ in range(max_trades // 500 + 2):
        params = {"condition_id": condition_id, "limit": "500"}
        if cursor:
            params["cursor"] = cursor
        url = "https://data-api.polymarket.com/v2/trades?" + urllib.parse.urlencode(params)
        try:
            resp = http_get_json(url)
        except Exception as exc:
            print(f"  [warn] fetch error at {len(trades)} trades: {exc}", flush=True)
            break
        batch = resp.get("data", []) if isinstance(resp, dict) else []
        if not batch:
            break
        trades.extend(batch)
        if len(trades) >= max_trades:
            break
        pag = resp.get("pagination", {}) if isinstance(resp, dict) else {}
        if not pag.get("has_more") or not pag.get("next_cursor"):
            break
        cursor = pag["next_cursor"]
        time.sleep(0.08)
    return trades


def build_polymarket_shards(n_markets: int = 4, min_trades: int = 2500) -> list[tuple[str, str, Path]]:
    SHARD_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_dir = SHARD_ROOT / "raw_csv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Pull top 25 active markets by 24h volume
    markets = http_get_json(
        "https://gamma-api.polymarket.com/markets?active=true&closed=false&order=volume24hr&ascending=false&limit=25"
    )
    specs: list[tuple[str, str, Path]] = []
    seen_slugs: set[str] = set()

    for m in markets:
        if len(specs) >= n_markets:
            break
        cid = m.get("conditionId")
        slug = (m.get("slug") or cid[:12]).replace("/", "_")[:48]
        question = m.get("question", slug)
        if not cid or slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        out_dir = SHARD_ROOT / f"POLY_{slug}"
        if (out_dir / "meta.json").exists():
            specs.append((slug, question, out_dir))
            continue

        print(f"[fetch] {slug} (vol24h=${float(m.get('volume24hr', 0)):,.0f})...", flush=True)
        raw_trades = fetch_market_trades(cid, max_trades=10000)
        if len(raw_trades) < min_trades:
            print(f"  -> only {len(raw_trades)} trades, skipping", flush=True)
            continue

        # Keep the dominant single binary token_id so price is one consistent YES/NO probability curve
        tok_counts = Counter(t.get("token_id") for t in raw_trades if t.get("token_id"))
        dom_tok, dom_cnt = tok_counts.most_common(1)[0]
        tok_trades = [t for t in raw_trades if t.get("token_id") == dom_tok]
        if len(tok_trades) < min_trades:
            print(f"  -> dominant token only {len(tok_trades)} trades, skipping", flush=True)
            continue

        # Sort chronologically (oldest -> newest)
        tok_trades.sort(key=lambda t: int(t["timestamp"]))

        csv_path = tmp_dir / f"{slug}.csv"
        written = 0
        last_ts_us = 0
        with csv_path.open("w", newline="") as fout:
            w = csv.writer(fout)
            for t in tok_trades:
                price = float(t.get("price", 0.0))
                size = float(t.get("size", 0.0))
                ts_sec = int(t.get("timestamp", 0))
                if price <= 0.0 or size <= 0.0 or ts_sec <= 0:
                    continue
                ts_us = ts_sec * 1_000_000
                if ts_us < last_ts_us:
                    ts_us = last_ts_us
                last_ts_us = ts_us
                side_str = str(t.get("side", "BUY")).upper()
                is_buyer_maker = "true" if side_str == "SELL" else "false"
                written += 1
                w.writerow([written, f"{price:.4f}", f"{size:.4f}", written, written, ts_us, is_buyer_maker])

        if written < min_trades:
            csv_path.unlink(missing_ok=True)
            continue

        print(f"  -> sharding {written:,} trades for {slug}", flush=True)
        subprocess.run(
            [str(SHARDER), "--input", str(csv_path), "--out-dir", str(out_dir), "--tick-size", "0.01"],
            check=True,
        )
        csv_path.unlink(missing_ok=True)
        specs.append((slug, question, out_dir))

    return specs


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "ic": ic}


@torch.no_grad()
def eval_mtpp(model: torch.nn.Module, shard: BinaryShard, device: torch.device, seq_len: int = 512) -> float:
    model.eval()
    n = len(shard)
    te_start = int(0.80 * n)
    max_start = n - seq_len - 2
    if max_start <= te_start:
        return float("nan")
    starts = np.linspace(te_start, max_start, min(16, max(1, (max_start - te_start) // 64)), dtype=np.int64)
    items = [build_event_inputs(shard.events[int(s) : int(s) + seq_len]) for s in starts]
    batch = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bd = model.compute_pretrain_loss(batch)
    return float((bd.dt_nll + bd.side_bce + bd.size_nll + bd.dprice_ce).item())


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(14.0 / 48.0, device=0)

    specs = build_polymarket_shards(n_markets=4, min_trades=2500)
    print(f"\n[ready] {len(specs)} Polymarket shards built.", flush=True)
    if not specs:
        return

    ssm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_a40_v3" / "flowssm_best.pt", map_location=device, weights_only=False), device)
    tfm_model, _ = load_pretrained_model(torch.load(ROOT / "checkpoints_tfm_15k" / "flowssm_best.pt", map_location=device, weights_only=False), device)

    results = []
    for slug, question, shard_dir in specs:
        shard = BinaryShard(shard_dir)
        n = len(shard)
        embargo = min(1024, max(100, int(0.02 * n)))
        X_base = shard.features_matrix()
        targets = shard.targets
        valid = np.asarray(targets["valid_mask"])
        tr, _, te = purged_split_indices(n, valid, embargo=embargo, subsample=1)
        if len(te) < 100 or len(tr) < 200:
            print(f"[skip] {slug}: too few valid targets (tr={len(tr)}, te={len(te)})", flush=True)
            continue

        bars, ev_bar_idx = build_causal_1s_bars(shard)
        har_feats = build_har_features(bars)
        sc_har = StandardScaler()
        Xhar_tr, Xhar_te = sc_har.fit_transform(har_feats[ev_bar_idx[tr]]), sc_har.transform(har_feats[ev_bar_idx[te]])

        H_ssm = extract_frozen_embeddings_stateful(ssm_model, shard, device)
        H_tfm = extract_frozen_embeddings_stateful(tfm_model, shard, device)
        sc_ssm = StandardScaler()
        Hs_tr, Hs_te = sc_ssm.fit_transform(H_ssm[tr]), sc_ssm.transform(H_ssm[te])
        sc_tfm = StandardScaler()
        Ht_tr, Ht_te = sc_tfm.fit_transform(H_tfm[tr]), sc_tfm.transform(H_tfm[te])

        X_stk_tr = np.hstack([X_base[tr], H_ssm[tr]])
        X_stk_te = np.hstack([X_base[te], H_ssm[te]])

        y_rv = np.asarray(targets["fut_rv_60s_bps"], dtype=np.float32)
        y_cnt = np.asarray(targets["fut_log_count_5s"], dtype=np.float32)
        y_ret = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)

        vol = {
            "har_1s": _metrics(y_rv[te], np.expm1(np.clip(Ridge(alpha=500.0).fit(Xhar_tr, np.log1p(y_rv[tr])).predict(Xhar_te), 0.0, 10.0))),
            "lightgbm": _metrics(y_rv[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_rv[tr]).predict(X_base[te])),
            "transformer": _metrics(y_rv[te], np.expm1(np.clip(Ridge(alpha=500.0).fit(Ht_tr, np.log1p(y_rv[tr])).predict(Ht_te), 0.0, 10.0))),
            "tickssm": _metrics(y_rv[te], np.expm1(np.clip(Ridge(alpha=500.0).fit(Hs_tr, np.log1p(y_rv[tr])).predict(Hs_te), 0.0, 10.0))),
            "lgb_tickssm": _metrics(y_rv[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_rv[tr]).predict(X_stk_te)),
        }
        cnt = {
            "har_1s": _metrics(y_cnt[te], Ridge(alpha=500.0).fit(Xhar_tr, y_cnt[tr]).predict(Xhar_te)),
            "lightgbm": _metrics(y_cnt[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_cnt[tr]).predict(X_base[te])),
            "transformer": _metrics(y_cnt[te], Ridge(alpha=500.0).fit(Ht_tr, y_cnt[tr]).predict(Ht_te)),
            "tickssm": _metrics(y_cnt[te], Ridge(alpha=500.0).fit(Hs_tr, y_cnt[tr]).predict(Hs_te)),
            "lgb_tickssm": _metrics(y_cnt[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_stk_tr, y_cnt[tr]).predict(X_stk_te)),
        }
        ret = {
            "har_1s": _metrics(y_ret[te], Ridge(alpha=2000.0).fit(Xhar_tr, y_ret[tr]).predict(Xhar_te)),
            "lightgbm": _metrics(y_ret[te], lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1).fit(X_base[tr], y_ret[tr]).predict(X_base[te])),
            "transformer": _metrics(y_ret[te], Ridge(alpha=2000.0).fit(Ht_tr, y_ret[tr]).predict(Ht_te)),
            "tickssm": _metrics(y_ret[te], Ridge(alpha=2000.0).fit(Hs_tr, y_ret[tr]).predict(Hs_te)),
        }
        mtpp_ssm = eval_mtpp(ssm_model, shard, device)
        mtpp_tfm = eval_mtpp(tfm_model, shard, device)

        row = {
            "slug": slug,
            "question": question,
            "n_events": n,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "vol_60s": vol,
            "count_5s": cnt,
            "ret_30s": ret,
            "mtpp_nll": {"tickssm": mtpp_ssm, "transformer": mtpp_tfm},
        }
        results.append(row)
        print(
            f"[POLY {slug[:34]:34s}] n={n:,} | Vol IC: SSM={vol['tickssm']['ic']:+.3f} Tfm={vol['transformer']['ic']:+.3f} LGB={vol['lightgbm']['ic']:+.3f} HAR={vol['har_1s']['ic']:+.3f} | "
            f"Cnt IC: SSM={cnt['tickssm']['ic']:+.3f} Tfm={cnt['transformer']['ic']:+.3f} LGB={cnt['lightgbm']['ic']:+.3f} | MTPP: SSM={mtpp_ssm:.3f} vs Tfm={mtpp_tfm:.3f}",
            flush=True,
        )

    out_path = ROOT / "results" / "polymarket_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
