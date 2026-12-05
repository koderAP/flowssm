"""Generate a publication-grade Kronos-style vector architecture diagram for TickSSM.

Left panel:  Continuous-Time Unit-DC-Gain ZOH Selective SSM Block (with irregular trade arrivals).
Right panel: Self-Supervised Multi-Horizon Pretraining (MTPP + Market-JEPA + Summary + VICReg).
Outputs both vector PDF and high-DPI PNG to paper/figures/fig0_architecture.{pdf,png}.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
    }
)


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    lw: float = 1.4,
    fontsize: float = 9.0,
    bold: bool = False,
    rounding: float = 0.14,
    ls: str = "-",
    zorder: int = 3,
    text_color: str = "#111111",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color,
            zorder=zorder + 1,
            linespacing=1.18,
        )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#222222",
    lw: float = 1.3,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)


def draw_irregular_trades(ax: plt.Axes, x0: float, y0: float, width: float, height: float) -> None:
    """Mini irregular trade-arrival impulse chart (green=buy, red=sell) like Kronos K-line icon."""
    ax.plot([x0, x0 + width], [y0 + height * 0.48, y0 + height * 0.48], color="#333333", lw=1.0, zorder=3)
    # Irregularly spaced bursts + lulls
    xs = np.array([0.04, 0.09, 0.13, 0.17, 0.30, 0.35, 0.39, 0.56, 0.60, 0.63, 0.67, 0.71, 0.85, 0.93])
    heights = np.array([0.38, 0.25, -0.32, 0.44, -0.22, -0.38, 0.28, 0.46, 0.34, -0.40, 0.30, 0.22, -0.35, 0.26])
    base = y0 + height * 0.48
    for frac, hval in zip(xs, heights):
        col = "#2E9E46" if hval > 0 else "#D63636"
        bx = x0 + frac * width
        bh = hval * height * 0.95
        ax.bar(
            bx,
            bh,
            width=width * 0.032,
            bottom=base,
            color=col,
            edgecolor="#222222",
            linewidth=0.45,
            zorder=4,
        )


def build_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.set_xlim(0.0, 13.2)
    ax.set_ylim(0.0, 5.6)
    ax.axis("off")

    # =========================================================================
    # VERTICAL DASHED DIVIDER (Kronos style)
    # =========================================================================
    ax.plot([4.35, 4.35], [0.2, 5.35], color="#222222", lw=1.8, ls=(0, (6, 4)), zorder=2)

    # Panel headers
    ax.text(2.15, 5.32, "Continuous-Time ZOH SSM Block", ha="center", va="center", fontsize=12.5, fontweight="bold")
    ax.text(8.85, 5.32, "Self-Supervised Multi-Horizon Pretraining", ha="center", va="center", fontsize=12.5, fontweight="bold")

    # =========================================================================
    # LEFT PANEL: Continuous-Time Unit-DC-Gain ZOH Selective SSM Block
    # =========================================================================
    # Top: Irregular order-flow icon
    draw_irregular_trades(ax, 0.55, 4.40, 3.20, 0.65)
    ax.text(2.15, 4.25, r"Irregular Trade Stream $e_i = (\Delta t_i, s_i, q_i, \Delta p_i, r_i)$", ha="center", va="center", fontsize=8.3, color="#333333")
    arrow(ax, 2.15, 4.12, 2.15, 3.84, lw=1.5)

    # Outer block container
    box(ax, 0.35, 0.72, 3.60, 3.12, "", fc="#F9FBFF", ec="#4A6FA5", lw=1.2, rounding=0.18, zorder=1)

    # Step 1: RMSNorm + Gated Linear + Conv1D
    box(ax, 0.60, 3.18, 3.10, 0.52, "RMSNorm  +  Gated Linear  +  Causal Conv1D", fc="#FCE8D5", ec="#B86B2B", fontsize=8.5, bold=True)
    arrow(ax, 1.55, 3.16, 1.55, 2.86)
    arrow(ax, 3.25, 3.16, 3.25, 1.38, color="#666666", ls="--")
    ax.text(3.52, 2.30, r"Gate $z_i$", ha="center", va="center", fontsize=7.8, color="#555555", rotation=90)

    # Step 2: Physical Δt-conditioned Discretization
    box(ax, 0.55, 2.26, 2.45, 0.58, r"$\Delta_i^{\mathrm{eff}} = \mathrm{softplus}(W_\Delta \tilde{x}_i + w_t \log(1{+}\Delta t_i/\tau_0))$" + "\n" + r"$a_i = \exp(-\Delta_i^{\mathrm{eff}} \odot e^{A_{\log}})$", fc="#D6F5F0", ec="#2B8A7E", fontsize=7.6)
    arrow(ax, 1.77, 2.24, 1.77, 1.96)

    # Step 3: Exact Unit-DC-Gain ZOH Recurrence
    box(ax, 0.55, 1.36, 2.45, 0.58, "Unit-DC-Gain ZOH Recurrence\n" + r"$h_i = a_i \odot h_{i-1} + (1 - a_i) \odot (\tilde{x}_i \otimes B_i)$", fc="#DCF2D4", ec="#3C8D3E", fontsize=7.9, bold=True)
    arrow(ax, 1.77, 1.34, 1.77, 1.08)

    # Step 4: Output projection + Gating
    box(ax, 0.60, 0.80, 2.95, 0.34, r"$y_i = (C_i h_i + D \odot \tilde{x}_i) \odot \mathrm{SiLU}(z_i) + x_i$", fc="#E7EBF8", ec="#4A6FA5", fontsize=8.0)

    # Bottom dual-mode badges
    box(ax, 0.35, 0.14, 1.72, 0.42, "Train: Parallel Scan\n" + r"$O(\log L)$ depth (fp32)", fc="#FFF3CC", ec="#B8860B", fontsize=7.7, rounding=0.10)
    box(ax, 2.23, 0.14, 1.72, 0.42, "Infer: Streaming Step\n" + r"$O(1)$ / tick (171 KB)", fc="#D9ECFF", ec="#1D6FA5", fontsize=7.7, rounding=0.10)
    arrow(ax, 1.21, 0.72, 1.21, 0.58, color="#8A6D0B", lw=1.1)
    arrow(ax, 3.09, 0.72, 3.09, 0.58, color="#1D6FA5", lw=1.1)

    # =========================================================================
    # RIGHT PANEL: Self-Supervised Multi-Horizon Pretraining
    # =========================================================================
    # Legend box in top-right (Kronos dashed teal style)
    box(ax, 9.65, 3.76, 3.30, 1.26, "", fc="#F9FDFC", ec="#1F7A70", lw=1.3, ls=(0, (5, 3)), rounding=0.16, zorder=2)
    box(ax, 9.82, 4.62, 0.40, 0.28, "", fc="#C9F3EE", ec="#2B8A7E", lw=1.1, rounding=0.06)
    box(ax, 10.28, 4.62, 0.40, 0.28, "", fc="#FFF1B8", ec="#C29B2B", lw=1.1, rounding=0.06)
    ax.text(10.82, 4.76, r"Event $e_i = (\Delta t_i, m_i)$", ha="left", va="center", fontsize=8.4)
    box(ax, 9.82, 4.24, 0.40, 0.28, "", fc="#C9F3EE", ec="#2B8A7E", lw=1.1, rounding=0.06)
    ax.text(10.38, 4.38, r"Physical $\Delta t_i$ (continuous)", ha="left", va="center", fontsize=8.2)
    box(ax, 9.82, 3.86, 0.40, 0.28, "", fc="#FFF1B8", ec="#C29B2B", lw=1.1, rounding=0.06)
    ax.text(10.38, 4.00, r"Causal Marks $(s_i, q_i, \Delta p_i, r_i)$", ha="left", va="center", fontsize=8.2)

    # Bottom row: Irregular event paired tokens e_1, e_2, ..., e_t, ..., e_{t+H}
    token_xs = [4.95, 6.75, 9.35, 11.45]
    token_labels = [
        (r"$\Delta t_1$", r"$m_1$"),
        (r"$\Delta t_2$", r"$m_2$"),
        (r"$\Delta t_t$", r"$m_t$"),
        (r"$\Delta t_{t+H}$", r"$m_{t+H}$"),
    ]
    for tx, (lt, lm) in zip(token_xs, token_labels):
        box(ax, tx - 0.06, 0.14, 1.18, 0.46, "", fc="#FFFFFF", ec="#888888", lw=0.9, rounding=0.10, zorder=2)
        box(ax, tx, 0.20, 0.50, 0.34, lt, fc="#C9F3EE", ec="#2B8A7E", lw=1.0, fontsize=8.0, rounding=0.07)
        box(ax, tx + 0.56, 0.20, 0.50, 0.34, lm, fc="#FFF1B8", ec="#C29B2B", lw=1.0, fontsize=8.0, rounding=0.07)
        arrow(ax, tx + 0.53, 0.62, tx + 0.53, 0.88)
        # Input projection linear box
        box(ax, tx - 0.04, 0.90, 1.14, 0.36, "Linear + SiLU", fc="#FCE4CF", ec="#B86B2B", lw=1.1, fontsize=8.0, rounding=0.08)
        arrow(ax, tx + 0.53, 1.28, tx + 0.53, 1.54)

    # Dots between tokens
    ax.text(8.58, 0.37, r"$\bullet\;\bullet\;\bullet$", ha="center", va="center", fontsize=11, color="#333333")
    ax.text(8.58, 1.08, r"$\bullet\;\bullet\;\bullet$", ha="center", va="center", fontsize=11, color="#333333")

    # Wide TickSSM Backbone bar (exact Kronos wide Causal Transformer Block style!)
    box(
        ax,
        4.70,
        1.56,
        8.25,
        0.54,
        r"TickSSM Backbone  (Continuous-Time ZOH Selective SSM  $\times\,6$)",
        fc="#FFFDF9",
        ec="#8C4A1E",
        lw=1.8,
        fontsize=10.2,
        bold=True,
        rounding=0.14,
    )
    ax.text(12.55, 1.67, r"no symbol_id", ha="right", va="center", fontsize=7.4, style="italic", color="#7A4420")

    # =========================================================================
    # FOUR SELF-SUPERVISED HEADS ABOVE THE BACKBONE
    # =========================================================================
    # 1. MTPP Head (Left-most, over e_1 / e_2, Kronos Intra-Block style)
    box(ax, 4.72, 2.50, 2.80, 2.45, "", fc="#F6F9FF", ec="#3F5D99", lw=1.2, rounding=0.16, zorder=1)
    ax.text(6.48, 2.66, "MTPP Head (Next Event)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#2B4270")
    box(ax, 4.90, 4.26, 1.10, 0.50, "Log-Normal\nMix (K=8)", fc="#FAD4DC", ec="#B84B63", lw=1.1, fontsize=7.8, bold=True)
    box(ax, 6.26, 4.26, 1.10, 0.50, "Mark Heads\n" + r"$(s, q, \Delta p)$", fc="#FAD4DC", ec="#B84B63", lw=1.1, fontsize=7.8, bold=True)
    box(ax, 5.78, 3.28, 1.54, 0.50, "Causal Mark\nFusion MLP", fc="#DCF2D4", ec="#3C8D3E", lw=1.1, fontsize=7.8)
    box(ax, 4.98, 2.86, 0.52, 0.42, r"$h_t$", fc="#D5D8DC", ec="#555555", lw=1.0, fontsize=8.5, bold=True, rounding=0.08)

    arrow(ax, 5.24, 2.12, 5.24, 2.84)
    arrow(ax, 5.24, 3.30, 5.24, 4.24)
    # Crisp 90-degree orthogonal elbow from h_t into bottom-center of Causal Mark Fusion MLP
    ax.plot([5.50, 6.55], [3.07, 3.07], color="#222222", lw=1.25, zorder=4)
    arrow(ax, 6.55, 3.06, 6.55, 3.27, lw=1.25)
    # Crisp vertical arrow from Causal Mark Fusion MLP straight up into Mark Heads
    arrow(ax, 6.81, 3.80, 6.81, 4.24, lw=1.25)
    # Dashed conditioning arrow from predicted Δt_{t+1} into mark fusion
    arrow(ax, 6.02, 4.44, 6.26, 3.80, color="#333333", ls="--", lw=1.1, rad=-0.20)
    ax.text(6.42, 4.04, r"$\Delta t_{t+1}$", ha="center", va="center", fontsize=7.6)

    # 2. Multi-Horizon Market-JEPA + EMA Target (Middle)
    box(ax, 7.70, 2.50, 2.50, 1.02, "Market-JEPA Predictor\n" + r"$\hat{h}_{t+H} \approx h^{\mathrm{EMA}}_{t+H}$" + "\n" + r"$H \in \{16, 64, 192, 384\}$", fc="#E3E8FA", ec="#4A5FA5", lw=1.2, fontsize=7.5)
    box(ax, 7.70, 3.82, 1.78, 0.58, "EMA Target Backbone\n" + r"($\tau{=}0.99$, stop-grad)", fc="#ECEFF1", ec="#607D8B", lw=1.1, ls="--", fontsize=7.5)
    arrow(ax, 8.95, 2.12, 8.95, 2.48)
    arrow(ax, 8.60, 3.54, 8.60, 3.80, color="#4A5FA5", ls="--")

    # 3. Multi-Horizon Raw-Stream Summary Head + VICReg (Right, side-by-side cleanly!)
    box(ax, 10.38, 2.50, 1.44, 1.02, "Multi-Horizon\nSummary\n" + r"$(\Delta t, \mathrm{RV}, r,$" + "\n" + r"$\mathrm{OFI}, q)$", fc="#DCF2D4", ec="#3C8D3E", lw=1.2, fontsize=7.3)
    box(ax, 11.96, 2.50, 1.00, 1.02, "VICReg\n" + r"$\mathrm{std}(h)\geq 1$" + "\n+ Cov.\nDecorrel.", fc="#FFF1C2", ec="#B8860B", lw=1.2, fontsize=7.3, bold=True)
    arrow(ax, 11.10, 2.12, 11.10, 2.48)
    arrow(ax, 12.46, 2.12, 12.46, 2.48)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig0_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig0_architecture.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / 'fig0_architecture.pdf'} & .png")


if __name__ == "__main__":
    build_architecture_figure()
