# FlowSSM — Continuous-Time Selective State-Space Foundation Model for High-Frequency Order Flow

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/flowssm_arxiv.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**FlowSSM** is a self-supervised continuous-time order-flow foundation model built on a $\Delta t$-conditioned **Selective State-Space Model (SSM)** with exact **unit-DC-gain Zero-Order Hold (ZOH)** discretization, pretrained jointly with an intensity-free **Marked Temporal Point Process (MTPP)**, multi-horizon **Market-JEPA**, label-free multi-horizon stream summaries, and **VICReg** variance–covariance regularization.

---

## Key Results (3.02M Full-Day Held-Out Events, Strict 6-Day Gap)

Pretrained for 8 hours on an NVIDIA A40 (`4.58 GB` peak VRAM, `2.73M` params) across 8 Binance USD-M futures pairs (`BTC, ETH, BNB, XRP, DOGE, ADA, LINK, AVAX`; 2025-01-06 to 2025-01-10) **without symbol identifiers**, and evaluated zero-shot on full-day 2025-01-16 data:

| Symbol | Model | Vol-60s ($R^2$ / IC) | Count-5s ($R^2$ / IC) | Ret-30s (IC) |
|---|---|---:|---:|---:|
| **`BTCUSDT`** (OOT, 1.65M) | HAR (1s/5s/30s/300s bars) | `+0.045` / `+0.296` | `+0.201` / `+0.463` | `-0.013` |
| | DLinear (60×1s bars) | `+0.045` / `+0.298` | `+0.199` / `+0.460` | `+0.044` |
| | Fixed-Clock GRU (60×1s) | `-0.605` / `+0.071` | `+0.169` / `+0.450` | `-0.092` |
| | LightGBM (20 causal feats) | `-2.202` / `+0.282` | `+0.430` / `+0.657` | `+0.072` |
| | **FlowSSM v3 (8h) + Ridge** | **`+0.089` / `+0.469`** | `+0.443` / `+0.672` | `+0.070` |
| | **LGB (Causal + FlowSSM)** | `-2.151` / `+0.309` | **`+0.457` / `+0.677`** | **`+0.101`** |
| **`SUIUSDT`** (Unseen, 874k) | HAR (1s/5s/30s/300s bars) | `+0.035` / `+0.305` | `+0.211` / `+0.471` | `+0.018` |
| | Fixed-Clock GRU (60×1s) | `-0.021` / `+0.236` | `+0.216` / `+0.491` | `-0.018` |
| | LightGBM (20 causal feats) | `-0.188` / `+0.272` | `+0.438` / `+0.665` | `+0.150` |
| | **FlowSSM v3 (8h) + Ridge** | **`+0.192` / `+0.446`** | `+0.422` / `+0.677` | `+0.039` |
| | **LGB (Causal + FlowSSM)** | `-0.143` / `+0.285` | **`+0.462` / `+0.682`** | `+0.143` |
| **`SOLUSDT`** (Unseen, 505k) | HAR (1s/5s/30s/300s bars) | `+0.022` / `+0.211` | `+0.221` / `+0.486` | `+0.051` |
| | Fixed-Clock GRU (60×1s) | `+0.068` / `+0.291` | `+0.174` / `+0.508` | `+0.013` |
| | LightGBM (20 causal feats) | **`+0.138`** / `+0.379` | `+0.392` / `+0.636` | `-0.031` |
| | **FlowSSM v3 (8h) + Ridge** | `+0.114` / `+0.363` | `+0.322` / `+0.608` | **`+0.037`** |
| | **LGB (Causal + FlowSSM)** | `+0.136` / **`+0.383`** | **`+0.402` / `+0.643`** | `-0.026` |

* **34.4× RankMe Effective-Rank Jump:** Exact ZOH + VICReg lifts zero-shot effective rank on unseen `SOLUSDT` from **`1.4 / 192`** (collapsed v2) to **`48.2 / 192`**.
* **Hot-Path $O(1)$ Streaming Latency:** Constant **`1,102.9 µs` p50** and **`171.0 KB`** state footprint independent of history length $L$ — **`4.46×` faster p50 (`7.30×` p99)** and **`431×` smaller state** than a parameter-matched KV-cached Transformer at $L = 8,192$.

---

## Diagnostic Figures

| Pretraining Scaling Law | Volatility Trace & Decile Calibration |
| :---: | :---: |
| ![Scaling Law](paper/figures/fig_scaling_law.png) | ![Vol Calibration](paper/figures/fig_vol_overlay_calibration.png) |

| Representation Geometry (RankMe) | Hot-Path Streaming Latency |
| :---: | :---: |
| ![Representation Diagnostics](paper/figures/fig4_representation_diagnostics.png) | ![Streaming Latency](paper/figures/fig1_latency_scaling.png) |

---

## Repository Structure

```text
├── cpp/                        # Zero-dependency C++20 aggTrades -> mmap binary sharder & causal feature engine
├── src/flowssm/
│   ├── ssm.py                  # Exact unit-DC-gain ZOH Δt-conditioned Selective SSM (parallel, stateful, O(1) step)
│   ├── mtpp.py                 # Intensity-free Log-Normal Mixture TPP + causal mark heads
│   ├── model.py                # FlowSSM (MTPP + Market-JEPA + Multi-Horizon Summary + VICReg)
│   ├── data.py                 # Zero-copy mmap dataset with purged temporal splits
│   ├── train.py                # Multi-GPU / A40 BF16 / Mac MPS pretraining loop with VRAM cap & cosine schedule
│   ├── baselines.py            # Trivial (EWMA/Zero) & LightGBM baselines
│   ├── ts_baselines.py         # Fixed-clock 1-second bar time-series baselines (HAR, DLinear, GRU)
│   ├── eval_probes.py          # Stateful frozen linear probes + LightGBM stacking evaluation
│   ├── backtest.py             # HFT latency-aware backtester, causal EMA smoother, markout & bootstrap p-values
│   └── bench_latency.py        # O(1) FlowSSM vs KV-cached Transformer hot-path latency & memory benchmark
├── scripts/                    # Binance downloader, 8h A40 runner, scaling-curve exporter, figure generators
├── results/                    # Reproducible JSON benchmark outputs & full-day logs
├── paper/                      # LaTeX manuscript (flowssm_arxiv.tex), compiled PDF, and vector figures
└── tests/                      # Unit tests verifying parallel == stateful == O(1) step equivalence & C++ pipeline
```

## Quickstart

```bash
# 1. Build C++20 binary sharder
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# 2. Install Python package & run unit tests
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v

# 3. Download free Binance aggTrades & build causal binary shards
.venv/bin/python scripts/download_binance.py --symbols BTCUSDT ETHUSDT SOLUSDT --dates 2025-01-15 2025-01-16 --market um
./cpp/build/build_shards --input data/raw/BTCUSDT-aggTrades-2025-01-15.csv --out-dir data/shards_train/BTCUSDT_2025-01-15 --tick-size 0.1

# 4. Run baselines, pretrain FlowSSM, evaluate probes & HFT backtest
.venv/bin/python -m flowssm.baselines --shard-dir data/shards_oot/BTCUSDT_2025-01-16
.venv/bin/python -m flowssm.ts_baselines --shard-dir data/shards_oot/BTCUSDT_2025-01-16
.venv/bin/python -m flowssm.train --data-dir data/shards_train --device auto --bf16 --grad-checkpoint
.venv/bin/python -m flowssm.eval_probes --checkpoint checkpoints/flowssm_best.pt --shard-dir data/shards_oot/BTCUSDT_2025-01-16
.venv/bin/python -m flowssm.backtest --checkpoint checkpoints/flowssm_best.pt --shard-dir data/shards_oot/BTCUSDT_2025-01-16
```
