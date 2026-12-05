# TickSSM: Continuous-Time Selective State-Space Foundation Model for High-Frequency Order Flow

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/tickssm_arxiv.pdf)
[![HuggingFace Weights](https://img.shields.io/badge/HuggingFace-TickSSM--2.7M-ffcc00.svg)](https://huggingface.co/koderAP/TickSSM-2.7M)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TickSSM** is a self-supervised continuous-time order-flow foundation model built on a $\Delta t$-conditioned **Selective State-Space Model (SSM)** with exact **unit-DC-gain Zero-Order Hold (ZOH)** discretization, pretrained jointly with an intensity-free **Marked Temporal Point Process (MTPP)**, multi-horizon **Market-JEPA**, label-free multi-horizon stream summaries, and **VICReg** variance-covariance regularization.

![TickSSM Architecture](paper/figures/fig0_architecture.png)

---

## Key Results (40.97M Held-Out Events across 24 Full-Day Shards)

Pretrained for 8 hours on an NVIDIA A40 (`4.58 GB` peak VRAM, `2.73M` params) across 8 Binance USD-M futures pairs (`BTC, ETH, BNB, XRP, DOGE, ADA, LINK, AVAX`; Jan 6 to 10, 2025) **without symbol identifiers**, and evaluated across **8 full days** (5 days Jan 2025 + **3 days Dec 2026 (23 months out-of-time, zero retraining)**) on `BTCUSDT` and zero-shot unseen `SUIUSDT` & `SOLUSDT`:

| Symbol (8 Days) | Model | Vol-60s IC (Mean ± SD) | Vol $R^2$ | Count-5s IC | Dec-2026 Vol IC (23mo OOT) |
|---|---|---:|---:|---:|---:|
| **`BTCUSDT`** (26.4M) | HAR (1s/5s/30s/300s bars) | `+0.376 ± 0.169` | `-0.00` | `+0.613` | `+0.368` |
| | LightGBM (20 causal feats) | `+0.311 ± 0.213` | `-3.84` | `+0.708` | `+0.377` |
| | EventTransformer (3.24M, 15k) | `+0.482 ± 0.092` | `-0.10` | `+0.673` | `+0.522` |
| | **TickSSM (2.73M, Ours)** | **`+0.512 ± 0.093`** | **`+0.11`** | `+0.720` | **`+0.528`** |
| | **LGB (Causal + TickSSM)** | `+0.312 ± 0.211` | `-3.24` | **`+0.726`** | `+0.374` |
| **`SUIUSDT`** (Unseen, 6.2M) | HAR (1s/5s/30s/300s bars) | `+0.512 ± 0.181` | `+0.23` | `+0.679` | `+0.652` |
| | LightGBM (20 causal feats) | `+0.430 ± 0.304` | `-0.19` | `+0.758` | `+0.674` |
| | EventTransformer (3.24M, 15k) | `+0.563 ± 0.139` | `+0.24` | `+0.749` | `+0.691` |
| | **TickSSM (2.73M, Ours)** | **`+0.600 ± 0.131`** | **`+0.30`** | `+0.765` | **`+0.721`** |
| | **LGB (Causal + TickSSM)** | `+0.450 ± 0.298` | `-0.16` | **`+0.767`** | `+0.696` |
| **`SOLUSDT`** (Unseen, 8.4M) | HAR (1s/5s/30s/300s bars) | `+0.472 ± 0.162` | `+0.20` | `+0.713` | `+0.569` |
| | LightGBM (20 causal feats) | `+0.484 ± 0.127` | `+0.19` | `+0.794` | `+0.575` |
| | EventTransformer (3.24M, 15k) | `+0.517 ± 0.128` | `+0.18` | `+0.766` | **`+0.658`** |
| | **TickSSM (2.73M, Ours)** | **`+0.568 ± 0.113`** | **`+0.26`** | `+0.783` | `+0.655` |
| | **LGB (Causal + TickSSM)** | `+0.491 ± 0.132` | `+0.20` | **`+0.801`** | `+0.585` |

* **34.4× RankMe Effective-Rank Jump:** Exact ZOH + VICReg lifts zero-shot effective rank on unseen `SOLUSDT` from **`1.4 / 192`** (ablated Euler w/o VICReg) to **`48.2 / 192`**.
* **Passive Market-Making Adverse-Selection Avoidance (24 Shards):** Cuts 30s adverse selection by **80%** (`+0.509 -> +0.103 bps/fill`, boosting net edge from `+0.491 -> +0.897 bps/fill` at 1 bps half-spread).
* **Hot-Path $O(1)$ Streaming & Live Binance Futures Demo:** Flat **`1,103 µs` p50** and **`171 KB`** constant state (**`4.46×` p50 / `7.30×` p99 speedup** and **`431×` smaller state** than matched KV-cached Transformer at $L=8,192$). Includes [scripts/live_stream.py](scripts/live_stream.py) for real-time Binance USD-M Futures streaming.

---

## Diagnostic Figures

| 40.97M-Event 8-Day & 23-Month OOT Comparison | Scaling Law & Decile Calibration |
| :---: | :---: |
| ![Multiday 8d](paper/figures/fig_multiday_8d.png) | ![Scaling & Calibration](paper/figures/fig_scaling_and_volcal.png) |

| Passive Market-Making & Latency Decay | Hot-Path $O(1)$ Streaming Latency |
| :---: | :---: |
| ![Passive MM](paper/figures/fig_passive_mm_and_decay.png) | ![Streaming Latency](paper/figures/fig_latency_final.png) |

---

## Quickstart

```bash
# 1. Build C++20 binary sharder
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j

# 2. Install & verify unit tests (parallel == stateful == O(1) step equivalence)
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pytest -v

# 3. Live real-time O(1) streaming on Binance USD-M Futures (no API key required)
.venv/bin/python scripts/live_stream.py --checkpoint checkpoints_a40_v3_final/flowssm_best.pt --symbol BTCUSDT --seconds 60
```
