#pragma once

#include <cstdint>

namespace flowssm {

inline constexpr uint32_t kShardMagic = 0x4653534Du;  // "FSSM"
inline constexpr uint32_t kShardVersion = 1;

// Fixed-size packed binary record for zero-copy mmap loading in Python/C++.
// Strictly causal: all normalized fields use trailing-only statistics.
struct alignas(8) TradeEventRecord {
    int64_t timestamp_us;      // Exchange timestamp in microseconds (strictly non-decreasing)
    float dt_sec;              // Physical inter-arrival time (seconds), >= 0
    float log_dt;              // log1p(dt_sec / 1e-3f)
    float side;                // +1.0f = buyer-initiated (taker buy), -1.0f = seller-initiated
    float log_size;            // log1p(quantity)
    float z_log_size;          // Causal trailing EWMA z-score of log_size (zero lookahead)
    float dprice_ticks;        // (price_t - price_{t-1}) / tick_size, clipped to [-50, 50]
    float log_return_bps;      // 1e4 * log(price_t / price_{t-1})
    float price;               // Raw trade price (for label construction only, never fed raw to model)
};

static_assert(sizeof(TradeEventRecord) == 40, "TradeEventRecord must be 40 bytes");

// Aligned causal multi-scale microstructure features for tabular GBDT baselines
// and trivial EWMA baselines (realized vol, OFI, arrival intensity, volume imbalance).
// Computed strictly from events <= t (zero lookahead).
struct alignas(8) CausalFeatureRow {
    // 4 timescales: 1s, 5s, 30s, 300s (exponentially decayed in physical continuous time)
    float ofi_1s;              // Signed volume imbalance (sum(side * qty) / (sum(qty) + eps))
    float ofi_5s;
    float ofi_30s;
    float ofi_300s;

    float rate_1s;             // Causal EWMA trade arrival rate (events/sec)
    float rate_5s;
    float rate_30s;
    float rate_300s;

    float vol_1s;              // Causal EWMA realized volatility (bps / sqrt(event) proxy)
    float vol_5s;
    float vol_30s;
    float vol_300s;

    float vol_sum_1s;          // Log decayed total volume over horizon
    float vol_sum_5s;
    float vol_sum_30s;
    float vol_sum_300s;

    float ret_1s;              // Causal decayed signed return (bps)
    float ret_5s;
    float ret_30s;
    float ret_300s;
};

static_assert(sizeof(CausalFeatureRow) == 80, "CausalFeatureRow must be 80 bytes");

// Downstream supervision targets computed strictly from future events (t, t + H].
// Stored in a separate binary file so training/inference never accidentally reads labels.
struct alignas(8) TargetRow {
    float fut_ret_5s_bps;      // Future log return over (t, t + 5s] in bps
    float fut_ret_30s_bps;     // Future log return over (t, t + 30s] in bps
    float fut_rv_10s_bps;      // Future realized volatility (sqrt(sum r_j^2)) over (t, t + 10s]
    float fut_rv_60s_bps;      // Future realized volatility over (t, t + 60s]
    float fut_log_count_5s;    // log1p(number of trades in (t, t + 5s])
    float fut_ofi_5s;          // Future signed order-flow imbalance in (t, t + 5s]
    uint8_t fut_jump_30s;      // 1 if |fut_ret_30s_bps| > 3 * max(causal_vol_300s, 1.0), else 0
    uint8_t valid_mask;        // Bitmask: 1 if all horizons <= last_timestamp (no right-censoring)
    uint8_t pad[6];
};

static_assert(sizeof(TargetRow) == 32, "TargetRow must be 32 bytes");

}  // namespace flowssm
