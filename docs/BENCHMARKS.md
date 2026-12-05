# FlowSSM — HFT Internal & arXiv Publication Benchmark Suite

This document tracks every benchmark required both for **internal HFT research review** (HRT / Jane Street / Citadel Securities / IMC) and for an **arXiv / open-source paper release**.

## 1. Predictive & Transfer Benchmarks (`flowssm.baselines` & `flowssm.eval_probes`)
- **Strict temporal embargo:** 6-day gap between pretraining (`2025-01-06..10`) and test (`2025-01-16`), plus 2,048-event purged embargo between probe train/val/test splits.
- **Zero-shot unseen-symbol transfer:** Pretrained on 8 symbols without `symbol_id`; evaluated zero-shot on unseen `SOLUSDT`, `SUIUSDT`, `LTCUSDT`.
- **Mandatory baselines:** Trivial (Zero-return, EWMA `vol_300s`, EWMA `rate_5s`), LightGBM on 20 C++ causal continuous-time features, Random-Init SSM ablation, and Stacked `LGB(Causal + FlowSSM)`.

## 2. HFT Strategy & Execution Benchmarks (`flowssm.backtest`)
- **Hysteresis deadband strategy:** $|z_t| > 1.25$ entry, $|z_t| < 0.25$ exit, flattened at window end.
- **Latency decay curve:** Explicit fill-price shift at `0ms, 5ms, 50ms, 250ms, 1000ms`.
- **Fee sweep & breakeven edge:** Gross PnL, Edge per trade (bps/turnover), Net PnL at `0.5 / 1.0 / 2.0 bps`.
- **Honest risk metrics:** Non-overlapping 1-minute bucket annualized Sharpe & Sortino, Max Drawdown (bps), Hit Rate, Profit Factor, and 5-minute block-bootstrap $p$-value ($H_0: \mu \le 0$).
- **Alpha markout profile:** Directional markout (bps) and IC at `+1s, +5s, +10s, +30s, +60s`.

## 3. Systems / Hot-Path Latency Benchmarks (`flowssm.bench_latency`)
- **FlowSSM $O(1)$ `step()` vs. Matched-Parameter KV-Cached Transformer** from $L = 64 \to 8,192$ events.
- Verified on Apple Silicon CPU: **constant 171.0 KB state** and **4.46x p50 / 7.30x p99 speedup** ($431\times$ smaller state) at $L = 8,192$.

## 4. Open-Source & arXiv Release Checklist
- [x] C++20 zero-dependency binary shard & causal feature builder (`cpp/src/build_shards.cpp`)
- [x] Exact unit-DC-gain ZOH Selective SSM + parallel==recurrent==stateful unit tests (`tests/test_flowssm.py`)
- [x] HFT strategy backtester, latency decay, markout, and bootstrap $p$-values (`src/flowssm/backtest.py`)
- [x] Streaming latency & KV-cache memory benchmark (`src/flowssm/bench_latency.py`)
- [x] arXiv LaTeX manuscript (`paper/flowssm_arxiv.tex`)
- [ ] Populate final 8-hour full-day A40 tables from `prithvi:/mnt/bigdisk/netgen/flowssm/eval_8h_v3_results.txt`
- [ ] Add `LICENSE` (Apache-2.0 / MIT) and matplotlib figure generator for paper plots
