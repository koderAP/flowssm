"""HFT Passive Market-Making & Adverse-Selection Avoidance Simulator.

Models a passive liquidity provider quoting around mid-price and earning half-spread s/2
minus post-fill adverse selection (markout at horizon H = 5s / 30s):
    PnL_fill(i) = half_spread_bps - aggressor_side_i * fut_ret_H_bps(i)

Compares toxicity-guarded quoting filters driven by:
  - Unfiltered Naive MM (100% fill rate)
  - EWMA vol_300s guard
  - LightGBM (20 causal features) guard
  - EventTransformer (matched 15k) guard
  - FlowSSM v3 (8h) guard

Evaluates the full Adverse-Selection vs. Fill-Rate frontier (100%, 80%, 60%, 40% fill rates).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class PassiveMMMetrics:
    guard_name: str
    target_fill_rate: float
    actual_fill_rate: float
    n_fills: int
    adverse_selection_30s_bps: float
    net_edge_s0p5_bps: float
    net_edge_s1p0_bps: float
    total_pnl_s0p5_bps: float
    total_pnl_s1p0_bps: float
    sharpe_1m_s1p0: float


def evaluate_passive_mm_guard(
    timestamps_us: np.ndarray,
    aggressor_side: np.ndarray,
    fut_ret_30s_bps: np.ndarray,
    toxicity_score_tr: np.ndarray,
    toxicity_score_te: np.ndarray,
    guard_name: str,
    fill_rates: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4),
) -> list[PassiveMMMetrics]:
    """Evaluate passive market-making PnL & adverse selection across fill-rate budgets.

    Higher `toxicity_score` means higher predicted adverse selection risk (either directional
    toxicity `aggressor_side * pred_ret` or predicted volatility `pred_vol`).
    The market-maker quotes passively whenever `toxicity_score <= threshold(fill_rate)`,
    where the threshold is calibrated strictly on the training split.
    """
    # Adverse selection experienced by a passive maker hit by aggressor_side:
    # If buyer hits our resting ask (+1), we are short -> adverse selection = +fut_ret_30s_bps
    adv_sel = aggressor_side.astype(np.float64) * fut_ret_30s_bps.astype(np.float64)
    bucket_id = (timestamps_us - timestamps_us[0]) // 60_000_000
    n_buckets = int(bucket_id[-1]) + 1
    ann_factor = np.sqrt(525_600.0)

    results: list[PassiveMMMetrics] = []
    for fr in fill_rates:
        if fr >= 0.999:
            mask = np.ones(len(adv_sel), dtype=bool)
        else:
            thresh = float(np.quantile(toxicity_score_tr, fr))
            mask = toxicity_score_te <= thresh

        n_fills = int(mask.sum())
        actual_fr = float(mask.mean())
        mean_adv = float(adv_sel[mask].mean()) if n_fills > 0 else 0.0

        # Realized per-fill net edge for half-spread = 0.5 bps and 1.0 bps
        edge_0p5 = 0.5 - mean_adv
        edge_1p0 = 1.0 - mean_adv
        tot_0p5 = float((0.5 - adv_sel[mask]).sum()) if n_fills > 0 else 0.0
        tot_1p0 = float((1.0 - adv_sel[mask]).sum()) if n_fills > 0 else 0.0

        pnl_1p0_ev = np.where(mask, 1.0 - adv_sel, 0.0)
        pnl_1m = np.bincount(bucket_id, weights=pnl_1p0_ev, minlength=n_buckets)
        sharpe_1m = float(pnl_1m.mean() / (pnl_1m.std() + 1e-12) * ann_factor) if n_buckets > 2 else 0.0

        results.append(
            PassiveMMMetrics(
                guard_name=guard_name,
                target_fill_rate=fr,
                actual_fill_rate=actual_fr,
                n_fills=n_fills,
                adverse_selection_30s_bps=mean_adv,
                net_edge_s0p5_bps=edge_0p5,
                net_edge_s1p0_bps=edge_1p0,
                total_pnl_s0p5_bps=tot_0p5,
                total_pnl_s1p0_bps=tot_1p0,
                sharpe_1m_s1p0=sharpe_1m,
            )
        )
    return results


def metrics_to_dicts(items: list[PassiveMMMetrics]) -> list[dict]:
    return [asdict(x) for x in items]
