"""Generate the final publication-grade figure suite (NeurIPS/ICML visual polish)
designed specifically for a compact 2-column arXiv layout (6.9in double-column width).

Figures saved to paper/figures/ (both vector PDF and 240-DPI PNG):
  1. fig_multiday_8d: 40.97M-event 8-day Vol-60s IC (Mean +/- 1 SD) + 23-month OOT stability
  2. fig_scaling_and_volcal: Pretraining scaling law (0->14k) + Decile reliability calibration
  3. fig_repr_final: RankMe effective rank (1.4 -> 48.2), per-dim std, streaming norm stability
  4. fig_passive_mm_and_latency_decay: 24-shard Passive MM adverse-selection frontier + latency decay
  5. fig_latency_final: Hot-path O(1) TickSSM vs KV-cached Transformer latency & state footprint
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito publication palette
C_SSM = "#0072B2"   # TickSSM (deep royal blue)
C_TFM = "#D55E00"   # EventTransformer (vermilion)
C_LGB = "#009E73"   # LightGBM (emerald teal)
C_HAR = "#CC79A7"   # Fixed-clock HAR (muted purple)
C_EWMA = "#7F7F7F"  # EWMA (neutral gray)
C_STK = "#E69F00"   # Stacked LGB+TickSSM (amber)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E0E0E0",
        "legend.framealpha": 0.92,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#DCDCDC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.7,
        "figure.dpi": 180,
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / stem}.pdf & .png")


def plot_fig1_multiday_8d() -> None:
    data = json.loads((RES / "multiday_8d_results.json").read_text())
    syms = ["BTCUSDT", "SUIUSDT", "SOLUSDT"]
    sym_labels = ["BTCUSDT\n(OOT, 26.4M)", "SUIUSDT\n(Unseen, 6.2M)", "SOLUSDT\n(Unseen, 8.4M)"]
    models = [
        ("ewma", "EWMA", C_EWMA),
        ("har_1s", "HAR (1s bars)", C_HAR),
        ("lightgbm", "LightGBM", C_LGB),
        ("transformer", "EventTransformer", C_TFM),
        ("flowssm", "TickSSM (Ours)", C_SSM),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: 8-day Mean +/- 1 SD Vol-60s IC across all 3 symbols
    x = np.arange(len(syms))
    w = 0.155
    for i, (mkey, label, col) in enumerate(models):
        means, sds = [], []
        for s in syms:
            vals = [r["tasks"]["vol_60s"][mkey]["ic"] for r in data[s]]
            means.append(np.mean(vals))
            sds.append(np.std(vals))
        offset = (i - 2) * w
        bars = ax1.bar(
            x + offset, means, w, yerr=sds, capsize=2.0,
            color=col, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#333333", lw=0.75),
            label=label,
        )
        if mkey == "flowssm":
            for b, m, s in zip(bars, means, sds):
                ax1.text(b.get_x() + b.get_width() / 2, m + s + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_SSM)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sym_labels)
    ax1.set_ylabel("60s Volatility Pearson IC")
    ax1.set_ylim(0.0, 0.90)
    ax1.set_title("(a) 8-Day Mean $\\pm$ 1 SD (40.97M Events)")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.5, handlelength=1.1, columnspacing=0.7)

    # Right: Jan-2025 (6-10d OOT) vs Dec-2026 (23-Month OOT) regime stability
    regimes = ["Jan 2025\n(6-10d OOT)", "Dec 2026\n(23-Mo OOT)"]
    xr = np.arange(2)
    for mkey, label, col, marker in [
        ("flowssm", "TickSSM", C_SSM, "o"),
        ("transformer", "EventTransformer", C_TFM, "s"),
        ("har_1s", "HAR (1s bars)", C_HAR, "^"),
        ("lightgbm", "LightGBM", C_LGB, "D"),
    ]:
        jan_vals = [r["tasks"]["vol_60s"][mkey]["ic"] for s in syms for r in data[s] if "2025-01" in r["shard"]]
        dec_vals = [r["tasks"]["vol_60s"][mkey]["ic"] for s in syms for r in data[s] if "2026-12" in r["shard"]]
        ax2.plot(xr, [np.mean(jan_vals), np.mean(dec_vals)], marker=marker, color=col, lw=2.0, ms=5.5, label=label)

    ax2.set_xticks(xr)
    ax2.set_xticklabels(regimes)
    ax2.set_xlim(-0.25, 1.25)
    ax2.set_ylim(0.28, 0.68)
    ax2.set_ylabel("Mean Vol-60s IC (3 Symbols)")
    ax2.set_title("(b) 23-Month Out-of-Time Stability")
    ax2.legend(loc="lower right", fontsize=6.8)

    save_fig(fig, "fig_multiday_8d")


def plot_fig2_scaling_and_volcal() -> None:
    sc = json.loads((RES / "scaling_curve.json").read_text())
    vc = json.loads((RES / "vol_overlay_and_calibration.json").read_text())
    ts_sui = json.loads((RES / "ts_baselines_sui.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Left: Scaling law on unseen SUIUSDT & OOT BTCUSDT
    steps = np.array(sc["steps"]) / 1000.0
    sui_ic = [r["vol_60s"]["ic"] for r in sc["sui_unseen"]]
    btc_ic = [r["vol_60s"]["ic"] for r in sc["btc_oot"]]

    ax1.plot(steps, btc_ic, "o-", color=C_SSM, lw=2.0, ms=4.5, label="TickSSM : BTC (OOT)")
    ax1.plot(steps, sui_ic, "s-", color="#56B4E9", lw=2.0, ms=4.5, label="TickSSM : SUI (Unseen)")
    ax1.axhline(ts_sui["tasks"]["vol_60s"]["har"]["ic"], color=C_HAR, ls="--", lw=1.2, label="Fixed-Clock HAR (SUI)")
    ax1.axhline(0.2815, color=C_LGB, ls=":", lw=1.5, label="LightGBM 20 feats (BTC)")
    ax1.set_xlabel("Self-Supervised Pretraining Steps ($\\times 10^3$)")
    ax1.set_ylabel("Frozen-Probe Vol-60s IC")
    ax1.set_ylim(0.24, 0.50)
    ax1.set_title("(a) Pretraining Scaling Law")
    ax1.legend(loc="lower right", fontsize=6.8)

    # Right: Decile Calibration Reliability on unseen SUIUSDT
    dec = vc["sui"]["deciles"]
    for key, label, col, fmt in [
        ("flowssm", "TickSSM (Ours)", C_SSM, "o-"),
        ("lightgbm", "LightGBM", C_LGB, "s--"),
        ("har_1s", "HAR (1s bars)", C_HAR, "^-."),
        ("ewma", "EWMA", C_EWMA, "d:"),
    ]:
        pm = np.array(dec[key]["pred_mean"])
        tm = np.array(dec[key]["true_mean"])
        se = np.array(dec[key]["true_se"])
        ax2.errorbar(pm, tm, yerr=se, fmt=fmt, color=col, lw=1.5, capsize=2.0, ms=3.8, label=label)

    hi = max(dec["flowssm"]["pred_mean"][-1], dec["flowssm"]["true_mean"][-1]) * 1.08
    ax2.plot([0, hi], [0, hi], color="#222222", ls="--", lw=0.9, alpha=0.65, label="Ideal ($y=x$)")
    ax2.set_xlim(0, hi)
    ax2.set_ylim(0, hi)
    ax2.set_xlabel("Predicted Vol-60s Decile Mean (bps)")
    ax2.set_ylabel("Realized Vol-60s $\\pm 1$ SE (bps)")
    ax2.set_title("(b) Decile Calibration (Unseen SUI)")
    ax2.legend(loc="upper left", fontsize=6.7)

    save_fig(fig, "fig_scaling_and_volcal")


def plot_fig4_passive_mm_and_decay() -> None:
    data = json.loads((RES / "multiday_8d_results.json").read_text())
    btc_bt = json.loads((RES / "backtest_btc_8h_fullday.json").read_text())
    sol_bt = json.loads((RES / "backtest_sol_8h_fullday.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Left: 24-Shard Passive MM Adverse-Selection vs Fill-Rate Frontier
    frs = [100, 80, 60, 40]
    for gkey, label, col, fmt in [
        ("flowssm", "TickSSM Guard", C_SSM, "o-"),
        ("transformer", "EventTransformer Guard", C_TFM, "s--"),
        ("lightgbm", "LightGBM Guard", C_LGB, "^-."),
        ("ewma_vol", "EWMA Vol Guard", C_EWMA, "d:"),
    ]:
        adv_means = [
            float(np.mean([r["passive_mm"][gkey][idx]["adverse_selection_30s_bps"] for syms in data.values() for r in syms]))
            for idx in range(4)
        ]
        ax1.plot(frs, adv_means, fmt, color=col, lw=1.9, ms=4.8, label=label)

    ax1.axhline(0.0, color="#222222", ls=":", lw=0.8)
    ax1.invert_xaxis()
    ax1.set_xticks(frs)
    ax1.set_xlabel("Passive Quote Fill Rate (%)")
    ax1.set_ylabel("30s Adverse Selection (bps / fill)")
    ax1.set_title("(a) Passive MM Toxicity Frontier (24 Shards)")
    ax1.legend(loc="upper right", fontsize=6.8)

    # Right: Full-day execution latency decay
    lats = [r["latency_ms"] for r in btc_bt["latency_decay"]]
    btc_g = [r["gross_pnl_bps"] for r in btc_bt["latency_decay"]]
    sol_g = [r["gross_pnl_bps"] for r in sol_bt["latency_decay"]]
    ax2.plot(lats, btc_g, "o-", color=C_SSM, lw=2.0, ms=4.8, label="BTCUSDT (OOT, 281m)")
    ax2.plot(lats, sol_g, "s-", color=C_STK, lw=2.0, ms=4.8, label="SOLUSDT (Unseen, 348m)")
    ax2.set_xscale("symlog", linthresh=5.0)
    ax2.set_xlabel("Execution Latency $\\delta$ (ms)")
    ax2.set_ylabel("Gross PnL (bps, EMA5s)")
    ax2.set_title("(b) HFT Execution Latency Decay")
    ax2.legend(loc="upper right", fontsize=7.0)

    save_fig(fig, "fig_passive_mm_and_decay")


def plot_fig5_latency_clean() -> None:
    data = json.loads((RES / "latency_cpu.json").read_text())
    lens = [int(k) for k in data["transformer_by_len"].keys()]
    ssm_p50 = [data["ssm_us"]["p50"]] * len(lens)
    ssm_p99 = [data["ssm_us"]["p99"]] * len(lens)
    tfm_p50 = [data["transformer_by_len"][str(L)]["p50"] for L in lens]
    tfm_p99 = [data["transformer_by_len"][str(L)]["p99"] for L in lens]
    ssm_mem = [data["ssm_state_kb"]] * len(lens)
    tfm_mem = [data["transformer_by_len"][str(L)]["kv_cache_kb"] for L in lens]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

    ax1.plot(lens, ssm_p50, "o-", color=C_SSM, lw=2.0, ms=4.5, label="TickSSM p50 ($O(1)$)")
    ax1.plot(lens, ssm_p99, "o--", color=C_SSM, lw=1.1, ms=3.0, alpha=0.6, label="TickSSM p99")
    ax1.plot(lens, tfm_p50, "s-", color=C_TFM, lw=2.0, ms=4.5, label="Transformer p50")
    ax1.plot(lens, tfm_p99, "s--", color=C_TFM, lw=1.1, ms=3.0, alpha=0.6, label="Transformer p99")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Event History Length $L$")
    ax1.set_ylabel("CPU Per-Tick Latency ($\\mu$s)")
    ax1.set_title("(a) Hot-Path Streaming Latency")
    ax1.annotate("4.46$\\times$ p50\n7.30$\\times$ p99", xy=(8192, tfm_p50[-1]), xytext=(900, 3800),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9), fontsize=7.2, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=6.6)

    ax2.plot(lens, ssm_mem, "o-", color=C_SSM, lw=2.0, ms=4.5, label="TickSSM State (171 KB)")
    ax2.plot(lens, tfm_mem, "s-", color=C_TFM, lw=2.0, ms=4.5, label="Transformer KV-Cache")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Event History Length $L$")
    ax2.set_ylabel("Streaming State Memory (KB)")
    ax2.set_title("(b) State Footprint vs. KV-Cache")
    ax2.annotate("431$\\times$ smaller\n(171 KB vs 73.7 MB)", xy=(8192, tfm_mem[-1]), xytext=(650, 700),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9), fontsize=7.2, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.8)

    save_fig(fig, "fig_latency_final")


def plot_fig6_vol_showcase() -> None:
    vc = json.loads((RES / "vol_overlay_and_calibration.json").read_text())
    sui = vc["sui"]
    mins = np.array(sui["minutes"])
    ts = sui["ts_1m"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: full held-out window on zero-shot unseen SUIUSDT
    ax1.plot(mins, ts["actual"], color="#222222", lw=1.1, alpha=0.85, label="Actual 60s RV")
    ax1.plot(mins, ts["flowssm"], color=C_SSM, lw=1.35, label="TickSSM (Ours)")
    ax1.plot(mins, ts["lightgbm"], color=C_LGB, lw=0.95, alpha=0.7, ls="--", label="LightGBM")
    ax1.plot(mins, ts["har_1s"], color=C_HAR, lw=0.95, alpha=0.75, ls=":", label="HAR (1s bars)")
    ymax = min(55.0, float(np.percentile(ts["actual"], 99)) * 1.35)
    ax1.set_ylim(0, ymax)
    ax1.set_xlabel("Held-Out Wall-Clock Time (Minutes, Unseen SUIUSDT)")
    ax1.set_ylabel("60s Realized Volatility (bps)")
    ax1.set_title("(a) Full Held-Out Session Trace (Zero-Shot Unseen SUI)")
    ax1.legend(loc="upper right", fontsize=6.5, ncol=2)

    # Right: zoomed focus window around peak volatility burst
    peak_idx = int(np.argmax(ts["actual"]))
    lo = max(0, peak_idx - 25)
    hi = min(len(mins), peak_idx + 35)
    ax1.axvspan(mins[lo], mins[hi - 1], color="#FFF3CD", alpha=0.55, zorder=0)

    ax2.plot(mins[lo:hi], ts["actual"][lo:hi], color="#222222", lw=1.25, alpha=0.9, label="Actual 60s RV")
    ax2.plot(mins[lo:hi], ts["flowssm"][lo:hi], color=C_SSM, lw=1.6, label="TickSSM (Ours)")
    ax2.plot(mins[lo:hi], ts["lightgbm"][lo:hi], color=C_LGB, lw=1.05, ls="--", alpha=0.75, label="LightGBM")
    ax2.plot(mins[lo:hi], ts["har_1s"][lo:hi], color=C_HAR, lw=1.05, ls=":", alpha=0.8, label="HAR (1s bars)")
    ax2.set_ylim(0, ymax)
    ax2.set_xlabel("Wall-Clock Time (Minutes, Zoomed Burst)")
    ax2.set_ylabel("60s Realized Volatility (bps)")
    ax2.set_title("(b) Zoomed Volatility Regime Spike")

    save_fig(fig, "fig_vol_showcase")


def plot_fig7_cross_market_and_tsfm() -> None:
    cm = json.loads((RES / "cross_market_results.json").read_text())
    poly = json.loads((RES / "polymarket_results.json").read_text())
    tsfm = json.loads((RES / "tsfm_head_to_head.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Panel (a): Cross-market zero-shot arrival intensity (Count-5s IC) across 5 asset classes
    markets = [
        ("US Equities (NASDAQ)", "NASDAQ\n(5 stocks)"),
        ("Spot Crypto (Binance)", "Spot\nCrypto"),
        ("Spot FX (EUR/USD)", "Spot FX\n(EUR/USD)"),
        ("Commodity (Gold PAXG)", "Gold\n(PAXG)"),
        ("POLYMARKET", "Polymarket\n(4 CLOB)"),
    ]
    x = np.arange(len(markets))
    w = 0.19
    for i, (mkey, pkey, label, col) in enumerate([
        ("har_1s", "har_1s", "HAR (1s)", C_HAR),
        ("lightgbm", "lightgbm", "LightGBM", C_LGB),
        ("transformer", "transformer", "EventTransformer", C_TFM),
        ("flowssm", "tickssm", "TickSSM (Ours)", C_SSM),
    ]):
        vals = []
        for mk, _ in markets:
            if mk == "POLYMARKET":
                rows = [r["count_5s"][pkey]["ic"] for r in poly]
            else:
                rows = [r["tasks"]["count_5s"][mkey]["ic"] for r in cm if r["market"] == mk]
            vals.append(float(np.mean(rows)))
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, color=col, edgecolor="white", lw=0.5, label=label)
        if mkey == "flowssm":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_SSM)

    ax1.axhline(0.0, color="#333333", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in markets], fontsize=7.0)
    ax1.set_ylabel("5s Arrival Intensity IC (Zero-Shot)")
    ax1.set_ylim(-0.12, 0.94)
    ax1.set_title("(a) Cross-Market Transfer (5 Markets, 3.51M)")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.2, handlelength=1.1, columnspacing=0.6)

    # Panel (b): Head-to-head vs Kronos-small (24.7M) & Chronos-Bolt-Small (48M) on 640 5s windows
    models_b = [
        ("kronos_small", "Kronos\n(24.7M)", "#E69F00"),
        ("chronos_bolt_small", "Chronos-Bolt\n(48M)", "#7F7F7F"),
        ("flowssm", "TickSSM\n(2.73M)", C_SSM),
        ("event_transformer", "EventTfm\n(3.24M)", C_TFM),
    ]
    xb = np.arange(len(models_b))
    vol_means = [float(np.mean([r["vol_60s"][k]["ic"] for r in tsfm])) for k, _, _ in models_b]
    colors_b = [c for _, _, c in models_b]
    bars_b = ax2.bar(xb, vol_means, width=0.55, color=colors_b, edgecolor="white", lw=0.6)
    for b, v in zip(bars_b, vol_means):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.006, f"+{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _ in models_b], fontsize=7.2)
    ax2.set_ylabel("Mean Vol-60s IC (640 5s Windows)")
    ax2.set_ylim(0.0, 0.22)
    ax2.set_title("(b) vs. Open-Source TSFMs (4 Shards)")

    save_fig(fig, "fig_cross_market_and_tsfm")


def main() -> None:
    plot_fig1_multiday_8d()
    plot_fig2_scaling_and_volcal()
    plot_fig4_passive_mm_and_decay()
    plot_fig5_latency_clean()
    plot_fig6_vol_showcase()
    plot_fig7_cross_market_and_tsfm()


if __name__ == "__main__":
    main()
