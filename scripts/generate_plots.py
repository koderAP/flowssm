"""Generate publication-grade figures for the TickSSM arXiv paper & diagnostics.

Produces 4 dual/triple-panel figures (both PDF and PNG) in paper/figures/:
  1. fig1_latency_scaling: Streaming p50/p99 latency & state memory (TickSSM vs Transformer)
  2. fig2_hft_decay_markout: HFT execution latency decay + multi-horizon alpha markout curves
  3. fig3_training_ablation: TickSSM v3 training/emb_std trajectory + IC ablation bar chart
  4. fig4_representation_diagnostics: Per-dim std distribution, singular-value effective rank
     (RankMe), and 25k-tick continuous streaming state-norm stability (v2 Euler vs v3 ZOH+VICReg)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from tickssm.data import BinaryShard, build_event_inputs
from tickssm.model import FlowSSM, FlowSSMConfig
from tickssm.ssm import parallel_associative_scan

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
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


def plot_fig1_latency() -> None:
    data = json.loads((ROOT / "results" / "latency_cpu.json").read_text())
    lens = [int(k) for k in data["transformer_by_len"].keys()]
    ssm_p50 = [data["ssm_us"]["p50"]] * len(lens)
    ssm_p99 = [data["ssm_us"]["p99"]] * len(lens)
    tfm_p50 = [data["transformer_by_len"][str(L)]["p50"] for L in lens]
    tfm_p99 = [data["transformer_by_len"][str(L)]["p99"] for L in lens]
    ssm_mem = [data["ssm_state_kb"]] * len(lens)
    tfm_mem = [data["transformer_by_len"][str(L)]["kv_cache_kb"] for L in lens]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.plot(lens, ssm_p50, "o-", color="#1f77b4", lw=2.2, label="TickSSM p50 (O(1))")
    ax1.plot(lens, ssm_p99, "o--", color="#1f77b4", lw=1.4, alpha=0.7, label="TickSSM p99")
    ax1.plot(lens, tfm_p50, "s-", color="#d62728", lw=2.2, label="Transformer p50 (KV-cache)")
    ax1.plot(lens, tfm_p99, "s--", color="#d62728", lw=1.4, alpha=0.7, label="Transformer p99")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Event History Length $L$")
    ax1.set_ylabel("Per-Tick CPU Latency ($\\mu$s)")
    ax1.set_title("Hot-Path Streaming Latency vs. History Length")
    ax1.annotate(
        "4.46$\\times$ faster p50\n7.30$\\times$ faster p99",
        xy=(8192, tfm_p50[-1]),
        xytext=(1200, 4200),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=8.5,
        fontweight="bold",
    )
    ax1.legend(loc="upper left")

    ax2.plot(lens, ssm_mem, "o-", color="#1f77b4", lw=2.2, label="TickSSM State (171 KB flat)")
    ax2.plot(lens, tfm_mem, "s-", color="#d62728", lw=2.2, label="Transformer KV-Cache (O(L))")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Event History Length $L$")
    ax2.set_ylabel("Streaming State Memory (KB)")
    ax2.set_title("Recurrent State vs. KV-Cache Footprint")
    ax2.annotate(
        "431$\\times$ smaller state\n(171 KB vs 73.7 MB)",
        xy=(8192, tfm_mem[-1]),
        xytext=(512, 22000),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.legend(loc="upper left")

    save_fig(fig, "fig1_latency_scaling")


def plot_fig2_hft_decay_markout() -> None:
    btc = json.loads((ROOT / "results" / "backtest_btc_8h_fullday.json").read_text())
    sol = json.loads((ROOT / "results" / "backtest_sol_8h_fullday.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))

    # Left: Execution latency decay (full-day EMA5s smoothed TickSSM)
    lats = [r["latency_ms"] for r in btc["latency_decay"]]
    btc_gross = [r["gross_pnl_bps"] for r in btc["latency_decay"]]
    sol_gross = [r["gross_pnl_bps"] for r in sol["latency_decay"]]

    ax1.plot(lats, btc_gross, "o-", color="#1f77b4", lw=2.2, label="BTCUSDT (OOT, 280.7m)")
    ax1.plot(lats, sol_gross, "s-", color="#ff7f0e", lw=2.2, label="SOLUSDT (Unseen, 348.1m)")
    ax1.set_xscale("symlog", linthresh=5.0)
    ax1.set_xlabel("Execution Latency $\\delta$ (ms)")
    ax1.set_ylabel("Gross PnL (bps)")
    ax1.set_title("Full-Day HFT Latency Decay (TickSSM v3 EMA5s)")
    ax1.legend()

    # Right: Full-day alpha markout curve on unseen SOLUSDT
    horizons = ["1s", "5s", "10s", "30s", "60s"]
    x_h = [1, 5, 10, 30, 60]
    styles = {
        "OFI-5s": ("^--", "#7f7f7f"),
        "LightGBM": ("s-", "#2ca02c"),
        "TickSSM+Ridge": ("o-", "#1f77b4"),
        "LGB+TickSSM": ("D-", "#9467bd"),
    }
    for name, (fmt, col) in styles.items():
        vals = [sol["markouts"][name][h]["top_decile_markout_bps"] for h in horizons]
        ax2.plot(x_h, vals, fmt, color=col, lw=2.0, label=name)
    ax2.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax2.set_xscale("log")
    ax2.set_xticks(x_h)
    ax2.set_xticklabels(horizons)
    ax2.set_xlabel("Forward Horizon")
    ax2.set_ylabel("Directional Markout (bps, $|z|>1$)")
    ax2.set_title("Full-Day Zero-Shot Alpha Markout (Unseen SOLUSDT)")
    ax2.legend(loc="lower left")

    save_fig(fig, "fig2_hft_decay_markout")


def plot_fig3_training_ablation() -> None:
    log_text = (ROOT / "results" / "train_8h_v3.log").read_text()
    train_steps, train_loss, train_std = [], [], []
    val_steps, val_total, val_std = [], [], []

    for line in log_text.splitlines():
        m = re.search(r"step (\d+) \([0-9.]+h\) \| loss=([0-9.]+).*std=([0-9.]+)", line)
        if m:
            train_steps.append(int(m.group(1)))
            train_loss.append(float(m.group(2)))
            train_std.append(float(m.group(3)))
        mv = re.search(r"\[Val @ step (\d+)\] val_total=([0-9.]+).*std=([0-9.]+)", line)
        if mv:
            val_steps.append(int(mv.group(1)))
            val_total.append(float(mv.group(2)))
            val_std.append(float(mv.group(3)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # Left: Training & Val loss + emb_std twin axis
    ax1.plot(train_steps, train_loss, color="#1f77b4", lw=1.8, alpha=0.85, label="Train Total Loss")
    ax1.plot(val_steps, val_total, "o-", color="#d62728", lw=1.8, ms=4, label="Val Total Loss")
    ax1.set_xlabel("Optimizer Step (A40 BF16)")
    ax1.set_ylabel("Total Loss (MTPP + JEPA + Sum + VICReg)")
    ax1.set_ylim(2.5, 16.0)
    ax1.set_title("TickSSM v3 Training Curve & Embedding Std")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(train_steps, train_std, color="#2ca02c", lw=1.4, ls="--", alpha=0.8, label="Train emb_std")
    ax1b.plot(val_steps, val_std, "^--", color="#2ca02c", lw=1.5, ms=4, label="Val emb_std")
    ax1b.set_ylabel("Mean Per-Dim Embedding Std ($\\sigma_d$)", color="#2ca02c")
    ax1b.set_ylim(0.0, 1.15)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.5)

    # Right: Full-day 3.02M-event IC comparison (Trivial vs LightGBM vs TickSSM v3 8h vs Stacked)
    tasks = ["BTC\nVol-60s", "BTC\nCnt-5s", "SUI (Unseen)\nVol-60s", "SUI (Unseen)\nCnt-5s", "SOL (Unseen)\nVol-60s", "SOL (Unseen)\nCnt-5s"]
    ic_trivial = [0.2571, 0.5869, 0.2662, 0.6053, 0.1595, 0.5560]
    ic_lgb = [0.2815, 0.6566, 0.2716, 0.6649, 0.3794, 0.6358]
    ic_v3 = [0.4690, 0.6719, 0.4461, 0.6766, 0.3635, 0.6081]
    ic_stk = [0.3090, 0.6773, 0.2854, 0.6816, 0.3829, 0.6426]

    x = np.arange(len(tasks))
    w = 0.20
    ax2.bar(x - 1.5 * w, ic_trivial, w, label="Trivial EWMA", color="#999999")
    ax2.bar(x - 0.5 * w, ic_lgb, w, label="LightGBM (20 causal)", color="#2ca02c")
    ax2.bar(x + 0.5 * w, ic_v3, w, label="TickSSM v3 8h + Ridge", color="#1f77b4")
    ax2.bar(x + 1.5 * w, ic_stk, w, label="LGB (Causal+TickSSM)", color="#9467bd")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, fontsize=8)
    ax2.set_ylabel("Full-Day Out-of-Sample Pearson IC")
    ax2.set_title("Full-Day (3.02M Events) OOT & Zero-Shot IC")
    ax2.legend(loc="upper left", fontsize=7.5)

    save_fig(fig, "fig3_training_ablation")


@torch.no_grad()
def _extract_backbone_trajectory(
    ckpt_path: Path,
    shard: BinaryShard,
    n_events: int,
    use_zoh: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run stateful backbone extraction returning embeddings (n, D) and layer-0 state norm (n,)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = FlowSSMConfig.from_dict(ckpt["config"])
    model = FlowSSM(cfg).to(device).eval()
    # Load backbone weights only (handles v2 vs v3 summary head shape difference cleanly)
    bb_state = {k.replace("backbone.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("backbone.")}
    model.backbone.load_state_dict(bb_state, strict=True)

    d_model = cfg.d_model
    H = np.zeros((n_events, d_model), dtype=np.float32)
    state_norms = np.zeros(n_events, dtype=np.float32)

    chunk_len = 512
    states = model.init_states(1, device=device, dtype=torch.float32)

    for start in range(0, n_events, chunk_len):
        end = min(n_events, start + chunk_len)
        inp = build_event_inputs(shard.events[start:end])
        x = inp["x"].unsqueeze(0).to(device)
        log_dt = inp["log_dt"].unsqueeze(0).to(device)

        h = model.backbone.input_proj(x)
        new_states = []
        for idx, (layer, st) in enumerate(zip(model.backbone.layers, states)):
            if use_zoh:
                h, nst = layer(h, log_dt, state=st)
                if idx == 0:
                    # Measure post-layer hidden activation L2 norm across time
                    state_norms[start:end] = h.squeeze(0).norm(dim=-1).cpu().numpy()
                new_states.append(nst)
            else:
                # Replicate v2 naive Euler discretization (b = dt_eff * x_conv * B_t)
                residual = h
                x_norm = layer.norm(h)
                x_branch, z = layer.in_proj(x_norm).chunk(2, dim=-1)
                conv_in = torch.cat([st.conv_buf, x_branch.transpose(1, 2)], dim=-1)
                new_conv_buf = conv_in[:, :, -(layer.d_conv - 1) :].detach()
                x_conv = F.silu(layer.conv1d(conv_in).transpose(1, 2))
                dt_eff = F.softplus(layer.dt_proj(x_conv) + layer.time_proj(log_dt))
                A = torch.exp(layer.A_log)
                a = torch.exp(-dt_eff.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
                B_t = layer.B_proj(x_conv)
                C_t = layer.C_proj(x_conv)
                b = (dt_eff * x_conv).unsqueeze(-1) * B_t.unsqueeze(2)
                h_scan = parallel_associative_scan(a, b, h_init=st.h)
                y = torch.einsum("bldn,bln->bld", h_scan, C_t) + x_conv * layer.D_skip.unsqueeze(0).unsqueeze(0)
                y = y * F.silu(z)
                h = residual + layer.out_proj(y)
                if idx == 0:
                    state_norms[start:end] = h.squeeze(0).norm(dim=-1).cpu().numpy()
                new_states.append(type(st)(h=h_scan[:, -1].detach(), conv_buf=new_conv_buf))
        states = new_states
        H[start:end] = model.backbone.final_norm(h).squeeze(0).cpu().numpy()

    return H, state_norms


def rankme_effective_rank(H: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute RankMe effective rank exp(H(p)) and normalized singular values."""
    Hc = H - H.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Hc, full_matrices=False)
    p = (s**2) / (np.sum(s**2) + 1e-12)
    ent = -np.sum(p * np.log(p + 1e-12))
    return float(np.exp(ent)), s / (s[0] + 1e-12)


def plot_fig4_representation_diagnostics() -> None:
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    shard = BinaryShard(ROOT / "data" / "shards_unseen" / "SOLUSDT_2025-01-16")
    n_events = 25_000

    ckpt_v2 = ROOT / "checkpoints_a40_mid" / "flowssm_best_latest.pt"
    ckpt_v3 = ROOT / "checkpoints_a40_v3_final" / "flowssm_best.pt"

    H_v2, norm_v2 = _extract_backbone_trajectory(ckpt_v2, shard, n_events, use_zoh=False, device=device)
    H_v3, norm_v3 = _extract_backbone_trajectory(ckpt_v3, shard, n_events, use_zoh=True, device=device)

    std_v2 = np.sort(H_v2.std(axis=0))[::-1]
    std_v3 = np.sort(H_v3.std(axis=0))[::-1]
    erank_v2, sv_v2 = rankme_effective_rank(H_v2[::5])
    erank_v3, sv_v3 = rankme_effective_rank(H_v3[::5])

    print(f"Representation Diagnostics on unseen SOLUSDT (n={n_events:,}):")
    print(f"  v2 (Euler, no VICReg) -> mean std={std_v2.mean():.3f}, min std={std_v2.min():.3f}, EffRank={erank_v2:.1f}/192, max_norm={norm_v2.max():.1f}")
    print(f"  v3 (ZOH + VICReg)     -> mean std={std_v3.mean():.3f}, min std={std_v3.min():.3f}, EffRank={erank_v3:.1f}/192, max_norm={norm_v3.max():.1f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel A: Sorted Per-Dimension Std Deviation across all 192 embedding dimensions
    dims = np.arange(1, len(std_v3) + 1)
    ax1.plot(dims, std_v2, color="#D55E00", lw=2.0, label=f"Ablated Euler (mean={std_v2.mean():.2f})")
    ax1.plot(dims, std_v3, color="#0072B2", lw=2.0, label=f"TickSSM ZOH+VICReg (mean={std_v3.mean():.2f})")
    ax1.set_xlabel("Embedding Dimension (sorted by $\\sigma_d$)")
    ax1.set_ylabel("Per-Dimension Std Dev ($\\sigma_d$)")
    ax1.set_title("(a) Embedding Std Deviation Spectrum")
    ax1.legend(fontsize=8.2)

    # Panel B: Normalized Singular Value Spectrum (RankMe Effective Rank)
    ax2.plot(dims, sv_v2, color="#D55E00", lw=2.0, label=f"Ablated Euler (EffRank = {erank_v2:.1f}/192)")
    ax2.plot(dims, sv_v3, color="#0072B2", lw=2.0, label=f"TickSSM (EffRank = {erank_v3:.1f}/192)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Singular Value Index $k$")
    ax2.set_ylabel("Normalized Singular Value $\\sigma_k / \\sigma_1$")
    ax2.set_title("(b) Covariance Spectrum & Effective Rank")
    ax2.legend(fontsize=8.2)

    # Panel C: Continuous Streaming Activation Norm over 25k ticks (Proposition 1)
    t_idx = np.arange(0, n_events, 50)
    ax3.plot(t_idx / 1000.0, norm_v2[::50], color="#D55E00", lw=1.4, alpha=0.85, label="Ablated Naive Euler")
    ax3.plot(t_idx / 1000.0, norm_v3[::50], color="#0072B2", lw=1.6, label="TickSSM Unit-DC-Gain ZOH")
    ax3.set_xlabel("Continuous Streaming Ticks ($\\times 10^3$)")
    ax3.set_ylabel("Layer-1 Hidden State $\\|h_t\\|_2$")
    ax3.set_title("(c) Streaming State Stability (Prop. 1)")
    ax3.legend(fontsize=8.2)

    save_fig(fig, "fig4_representation_diagnostics")


def main() -> None:
    plot_fig1_latency()
    plot_fig2_hft_decay_markout()
    plot_fig3_training_ablation()
    plot_fig4_representation_diagnostics()


if __name__ == "__main__":
    main()
