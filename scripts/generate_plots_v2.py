"""Generate the upgraded, publication-grade FlowSSM figure suite (v2).

Produces the 3 brand-new diagnostic & financial plots (alongside existing fig1_latency_scaling
and fig4_representation_diagnostics):
  - fig_scaling_law: Pretraining Scaling Law (step 0 -> 14k) vs Fixed-Clock HAR, DLinear, GRU, LightGBM
  - fig_vol_overlay_calibration: 1-min Actual vs Predicted 60s Vol overlay + Decile Calibration (+/- 1 SE)
  - fig_equity_drawdown: Cumulative PnL Equity Curves + Shaded Drawdown Underwater (BTC & unseen SOL)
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

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / stem}.pdf & .png")


def plot_scaling_law() -> None:
    sc = json.loads((RES / "scaling_curve.json").read_text())
    ts_btc = json.loads((RES / "ts_baselines_btc.json").read_text())
    ts_sui = json.loads((RES / "ts_baselines_sui.json").read_text())

    steps = np.array(sc["steps"]) / 1000.0  # in thousands
    sui_vol_ic = [r["vol_60s"]["ic"] for r in sc["sui_unseen"]]
    btc_vol_ic = [r["vol_60s"]["ic"] for r in sc["btc_oot"]]
    sui_cnt_ic = [r["count_5s"]["ic"] for r in sc["sui_unseen"]]
    btc_cnt_ic = [r["count_5s"]["ic"] for r in sc["btc_oot"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Zero-shot unseen SUIUSDT Vol-60s IC scaling law
    ax1.plot(steps, sui_vol_ic, "o-", color="#1f77b4", lw=2.4, ms=6, label="FlowSSM v3 (Frozen Ridge)")
    ax1.axhline(ts_sui["tasks"]["vol_60s"]["har"]["ic"], color="#ff7f0e", ls="--", lw=1.6, label=f"Fixed-Clock HAR ({ts_sui['tasks']['vol_60s']['har']['ic']:.3f})")
    ax1.axhline(ts_sui["tasks"]["vol_60s"]["gru_1s"]["ic"], color="#9467bd", ls="-.", lw=1.6, label=f"Fixed-Clock GRU ({ts_sui['tasks']['vol_60s']['gru_1s']['ic']:.3f})")
    ax1.axhline(0.2716, color="#2ca02c", ls=":", lw=1.8, label="LightGBM 20 feats (0.272)")
    ax1.set_xlabel("Self-Supervised Pretraining Steps ($\\times 10^3$)")
    ax1.set_ylabel("Out-of-Sample Pearson IC (Vol-60s)")
    ax1.set_title("(a) Zero-Shot Unseen SUIUSDT — Scaling Law")
    ax1.set_ylim(0.20, 0.50)
    ax1.legend(loc="lower right")

    # Right: OOT BTCUSDT Vol-60s IC scaling law
    ax2.plot(steps, btc_vol_ic, "o-", color="#1f77b4", lw=2.4, ms=6, label="FlowSSM v3 (Frozen Ridge)")
    ax2.axhline(ts_btc["tasks"]["vol_60s"]["dlinear"]["ic"], color="#ff7f0e", ls="--", lw=1.6, label=f"Fixed-Clock DLinear ({ts_btc['tasks']['vol_60s']['dlinear']['ic']:.3f})")
    ax2.axhline(0.2815, color="#2ca02c", ls=":", lw=1.8, label="LightGBM 20 feats (0.282)")
    ax2.axhline(0.2571, color="#7f7f7f", ls="-.", lw=1.4, label="EWMA vol_300s (0.257)")
    ax2.set_xlabel("Self-Supervised Pretraining Steps ($\\times 10^3$)")
    ax2.set_ylabel("Out-of-Sample Pearson IC (Vol-60s)")
    ax2.set_title("(b) Out-of-Time BTCUSDT — Scaling Law")
    ax2.set_ylim(0.20, 0.52)
    ax2.legend(loc="lower right")

    save_fig(fig, "fig_scaling_law")


def plot_vol_overlay_and_calibration() -> None:
    vc = json.loads((RES / "vol_overlay_and_calibration.json").read_text())
    sui = vc["sui"]
    mins = np.array(sui["minutes"])
    ts = sui["ts_1m"]
    dec = sui["deciles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # Left: 1-minute time-series overlay over full held-out window of unseen SUIUSDT
    ax1.plot(mins, ts["actual"], color="#111111", lw=1.5, alpha=0.85, label="Actual 60s RV (bps)")
    ax1.plot(mins, ts["flowssm"], color="#1f77b4", lw=1.8, label="FlowSSM v3 (R²=+0.19, IC=+0.45)")
    ax1.plot(mins, ts["lightgbm"], color="#2ca02c", lw=1.3, alpha=0.75, label="LightGBM (R²=-0.19, IC=+0.27)")
    ax1.plot(mins, ts["har_1s"], color="#ff7f0e", lw=1.2, ls="--", alpha=0.8, label="Fixed-Clock HAR (IC=+0.30)")
    ax1.set_xlabel("Held-Out Wall-Clock Time (Minutes, Unseen SUIUSDT)")
    ax1.set_ylabel("60s Realized Volatility (bps)")
    ax1.set_title("(a) Actual vs. Predicted Volatility Trace (Unseen SUIUSDT)")
    ax1.set_ylim(0, min(65, float(np.percentile(ts["actual"], 99)) * 1.4))
    ax1.legend(loc="upper right", fontsize=7.8)

    # Right: Decile Calibration / Reliability Curve with +/- 1 SE error bars
    for name, label, col, fmt in [
        ("flowssm", "FlowSSM v3 (8h)", "#1f77b4", "o-"),
        ("lightgbm", "LightGBM (20 feats)", "#2ca02c", "s--"),
        ("har_1s", "Fixed-Clock HAR", "#ff7f0e", "^-."),
        ("ewma", "EWMA vol_300s", "#7f7f7f", "d:"),
    ]:
        pm = np.array(dec[name]["pred_mean"])
        tm = np.array(dec[name]["true_mean"])
        se = np.array(dec[name]["true_se"])
        ax2.errorbar(pm, tm, yerr=se, fmt=fmt, color=col, lw=1.8, capsize=3, ms=5, label=label)

    lo = 0.0
    hi = max(dec["flowssm"]["pred_mean"][-1], dec["flowssm"]["true_mean"][-1]) * 1.1
    ax2.plot([lo, hi], [lo, hi], color="#333333", ls="--", lw=1.0, alpha=0.7, label="Perfect Calibration ($y=x$)")
    ax2.set_xlabel("Predicted 60s Volatility Decile Mean (bps)")
    ax2.set_ylabel("Realized 60s Volatility Mean $\\pm 1$ SE (bps)")
    ax2.set_title("(b) Decile Calibration Reliability (Unseen SUIUSDT)")
    ax2.set_xlim(0, hi)
    ax2.set_ylim(0, hi)
    ax2.legend(loc="upper left", fontsize=8.0)

    save_fig(fig, "fig_vol_overlay_calibration")


def plot_equity_and_drawdown() -> None:
    eq = json.loads((RES / "equity_curves.json").read_text())

    fig, axes = plt.subplots(
        2, 2, figsize=(11.6, 5.6),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        sharex="col",
    )

    for col_idx, (key, title) in enumerate([
        ("btc", "Out-of-Time BTCUSDT (280.7 min)"),
        ("sol", "Zero-Shot Unseen SOLUSDT (348.1 min)"),
    ]):
        d = eq[key]
        ax_eq = axes[0, col_idx]
        ax_dd = axes[1, col_idx]

        for strat, label, color, ls in [
            ("flowssm_ema5s", "FlowSSM v3 + Ridge (EMA5s)", "#1f77b4", "-"),
            ("lightgbm", "LightGBM (20 causal feats)", "#2ca02c", "--"),
        ]:
            m = d[strat]["minutes"]
            cg = d[strat]["cum_gross_bps"]
            dd = d[strat]["drawdown_gross_bps"]
            ax_eq.plot(m, cg, color=color, ls=ls, lw=2.0, label=label)
            ax_dd.fill_between(m, dd, 0.0, color=color, alpha=0.22)
            ax_dd.plot(m, dd, color=color, ls=ls, lw=1.3)

        ax_eq.axhline(0.0, color="#333333", lw=0.8, ls=":")
        ax_eq.set_title(title)
        ax_eq.set_ylabel("Cumulative Gross PnL (bps)")
        ax_eq.legend(loc="upper left")

        ax_dd.set_xlabel("Held-Out Wall-Clock Time (Minutes)")
        ax_dd.set_ylabel("Drawdown (bps)")

    save_fig(fig, "fig_equity_drawdown")


def main() -> None:
    plot_scaling_law()
    plot_vol_overlay_and_calibration()
    plot_equity_and_drawdown()


if __name__ == "__main__":
    main()
