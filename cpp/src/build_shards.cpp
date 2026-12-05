#include "event_format.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct RawTrade {
    int64_t ts_us;
    double price;
    double qty;
    float side;  // +1 taker buy, -1 taker sell
};

bool parse_bool_field(std::string_view sv) {
    return !sv.empty() && (sv[0] == 't' || sv[0] == 'T' || sv[0] == '1');
}

bool parse_aggtrade_line(std::string_view line, RawTrade& out) {
    // Binance aggTrades CSV format:
    // 0: agg_trade_id, 1: price, 2: qty, 3: first_id, 4: last_id, 5: transact_time, 6: is_buyer_maker [, 7: is_best_match]
    if (line.empty()) return false;
    // Skip header line if present
    if (line[0] < '0' || line[0] > '9') return false;

    std::array<std::string_view, 7> cols{};
    size_t start = 0;
    size_t col = 0;
    while (col < 7 && start <= line.size()) {
        size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            cols[col++] = line.substr(start);
            break;
        }
        cols[col++] = line.substr(start, comma - start);
        start = comma + 1;
    }
    if (col < 7) return false;

    double price = 0.0;
    double qty = 0.0;
    int64_t ts = 0;

    // Parse price & qty with strtod (portable across Apple clang where from_chars<double> may vary)
    char buf[64];
    auto parse_double = [&](std::string_view sv, double& dst) -> bool {
        if (sv.empty() || sv.size() >= sizeof(buf)) return false;
        std::copy(sv.begin(), sv.end(), buf);
        buf[sv.size()] = '\0';
        char* end = nullptr;
        dst = std::strtod(buf, &end);
        return end != buf && std::isfinite(dst);
    };

    if (!parse_double(cols[1], price) || price <= 0.0) return false;
    if (!parse_double(cols[2], qty) || qty <= 0.0) return false;

    auto [ptr, ec] = std::from_chars(cols[5].data(), cols[5].data() + cols[5].size(), ts);
    if (ec != std::errc{}) return false;

    // Normalize ms (13 digits, ~1.7e12) vs us (16 digits, ~1.7e15) to microseconds
    if (ts < 100'000'000'000'000LL) {
        ts *= 1000LL;
    }

    const bool is_buyer_maker = parse_bool_field(cols[6]);
    out.ts_us = ts;
    out.price = price;
    out.qty = qty;
    out.side = is_buyer_maker ? -1.0f : 1.0f;
    return true;
}

struct MultiScaleState {
    static constexpr std::array<double, 4> kHorizonsSec = {1.0, 5.0, 30.0, 300.0};
    std::array<double, 4> signed_vol{};
    std::array<double, 4> total_vol{};
    std::array<double, 4> event_mass{};
    std::array<double, 4> sq_ret{};
    std::array<double, 4> ret_sum{};

    void update(double dt_sec, double side, double qty, double ret_bps) {
        for (size_t k = 0; k < 4; ++k) {
            const double decay = std::exp(-dt_sec / kHorizonsSec[k]);
            signed_vol[k] = signed_vol[k] * decay + side * qty;
            total_vol[k] = total_vol[k] * decay + qty;
            event_mass[k] = event_mass[k] * decay + 1.0;
            sq_ret[k] = sq_ret[k] * decay + ret_bps * ret_bps;
            ret_sum[k] = ret_sum[k] * decay + ret_bps;
        }
    }

    flowssm::CausalFeatureRow snapshot() const {
        flowssm::CausalFeatureRow row{};
        constexpr double eps = 1e-8;
        auto ofi = [&](size_t k) {
            return static_cast<float>(signed_vol[k] / (total_vol[k] + eps));
        };
        auto rate = [&](size_t k) {
            return static_cast<float>(event_mass[k] / kHorizonsSec[k]);
        };
        auto vol = [&](size_t k) {
            return static_cast<float>(std::sqrt(std::max(0.0, sq_ret[k])));
        };
        auto vsum = [&](size_t k) {
            return static_cast<float>(std::log1p(std::max(0.0, total_vol[k])));
        };
        auto rsum = [&](size_t k) {
            return static_cast<float>(ret_sum[k]);
        };

        row.ofi_1s = ofi(0);
        row.ofi_5s = ofi(1);
        row.ofi_30s = ofi(2);
        row.ofi_300s = ofi(3);

        row.rate_1s = rate(0);
        row.rate_5s = rate(1);
        row.rate_30s = rate(2);
        row.rate_300s = rate(3);

        row.vol_1s = vol(0);
        row.vol_5s = vol(1);
        row.vol_30s = vol(2);
        row.vol_300s = vol(3);

        row.vol_sum_1s = vsum(0);
        row.vol_sum_5s = vsum(1);
        row.vol_sum_30s = vsum(2);
        row.vol_sum_300s = vsum(3);

        row.ret_1s = rsum(0);
        row.ret_5s = rsum(1);
        row.ret_30s = rsum(2);
        row.ret_300s = rsum(3);
        return row;
    }
};

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --input <aggTrades.csv> --out-dir <dir> [--tick-size 0.01] [--max-events 0]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string out_dir;
    double tick_size = 0.01;
    size_t max_events = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--tick-size" && i + 1 < argc) {
            tick_size = std::stod(argv[++i]);
        } else if (arg == "--max-events" && i + 1 < argc) {
            max_events = static_cast<size_t>(std::stoull(argv[++i]));
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || out_dir.empty() || tick_size <= 0.0) {
        print_usage(argv[0]);
        return 1;
    }

    std::ifstream in(input_path);
    if (!in) {
        std::cerr << "Error: cannot open input file: " << input_path << "\n";
        return 1;
    }

    std::vector<RawTrade> raw;
    raw.reserve(1'000'000);
    std::string line;
    size_t skipped = 0;
    size_t out_of_order = 0;
    int64_t last_ts = -1;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        RawTrade tr{};
        if (!parse_aggtrade_line(line, tr)) {
            ++skipped;
            continue;
        }
        if (last_ts >= 0 && tr.ts_us < last_ts) {
            ++out_of_order;
            tr.ts_us = last_ts;  // enforce monotonic non-decreasing stream
        }
        last_ts = tr.ts_us;
        raw.push_back(tr);
        if (max_events > 0 && raw.size() >= max_events) break;
    }

    const size_t n = raw.size();
    if (n < 10) {
        std::cerr << "Error: too few valid trades parsed (" << n << ")\n";
        return 1;
    }

    std::vector<flowssm::TradeEventRecord> events(n);
    std::vector<flowssm::CausalFeatureRow> features(n);

    // Prefix sums for O(1) future-horizon target computation
    std::vector<double> pref_sq_ret(n + 1, 0.0);
    std::vector<double> pref_signed_qty(n + 1, 0.0);
    std::vector<double> pref_qty(n + 1, 0.0);

    // Causal trailing EWMA for log_size normalization (alpha = 1e-3, zero lookahead)
    double ewma_mean = std::log1p(raw[0].qty);
    double ewma_var = 1.0;
    constexpr double kSizeAlpha = 1e-3;

    MultiScaleState ms_state;

    for (size_t i = 0; i < n; ++i) {
        const double dt_sec = (i == 0) ? 0.0 : static_cast<double>(raw[i].ts_us - raw[i - 1].ts_us) * 1e-6;
        const double log_size = std::log1p(raw[i].qty);

        // Compute causal z-score BEFORE updating trailing stats (or with trailing stats)
        const double z_log_size = (log_size - ewma_mean) / std::sqrt(std::max(ewma_var, 1e-4));
        const double diff = log_size - ewma_mean;
        ewma_mean += kSizeAlpha * diff;
        ewma_var = (1.0 - kSizeAlpha) * (ewma_var + kSizeAlpha * diff * diff);

        const double dprice_ticks = (i == 0) ? 0.0 : std::clamp((raw[i].price - raw[i - 1].price) / tick_size, -50.0, 50.0);
        const double log_ret_bps = (i == 0) ? 0.0 : 1e4 * std::log(raw[i].price / raw[i - 1].price);

        events[i].timestamp_us = raw[i].ts_us;
        events[i].dt_sec = static_cast<float>(dt_sec);
        events[i].log_dt = static_cast<float>(std::log1p(dt_sec / 1e-3));
        events[i].side = raw[i].side;
        events[i].log_size = static_cast<float>(log_size);
        events[i].z_log_size = static_cast<float>(std::clamp(z_log_size, -10.0, 10.0));
        events[i].dprice_ticks = static_cast<float>(dprice_ticks);
        events[i].log_return_bps = static_cast<float>(log_ret_bps);
        events[i].price = static_cast<float>(raw[i].price);

        ms_state.update(dt_sec, static_cast<double>(raw[i].side), raw[i].qty, log_ret_bps);
        features[i] = ms_state.snapshot();

        pref_sq_ret[i + 1] = pref_sq_ret[i] + log_ret_bps * log_ret_bps;
        pref_signed_qty[i + 1] = pref_signed_qty[i] + static_cast<double>(raw[i].side) * raw[i].qty;
        pref_qty[i + 1] = pref_qty[i] + raw[i].qty;
    }

    // Build future targets strictly from (t_i, t_i + H] using O(N) two-pointers
    std::vector<flowssm::TargetRow> targets(n);
    const int64_t max_ts = raw.back().ts_us;
    size_t p5 = 0, p10 = 0, p30 = 0, p60 = 0;

    auto advance = [&](size_t& ptr, int64_t limit_ts) {
        while (ptr + 1 < n && raw[ptr + 1].ts_us <= limit_ts) {
            ++ptr;
        }
    };

    size_t valid_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (p5 < i) p5 = i;
        if (p10 < i) p10 = i;
        if (p30 < i) p30 = i;
        if (p60 < i) p60 = i;

        const int64_t t = raw[i].ts_us;
        advance(p5, t + 5'000'000LL);
        advance(p10, t + 10'000'000LL);
        advance(p30, t + 30'000'000LL);
        advance(p60, t + 60'000'000LL);

        const bool valid = (t + 60'000'000LL <= max_ts);
        if (valid) ++valid_count;

        const double ret_5s = 1e4 * std::log(raw[p5].price / raw[i].price);
        const double ret_30s = 1e4 * std::log(raw[p30].price / raw[i].price);
        const double rv_10s = std::sqrt(std::max(0.0, pref_sq_ret[p10 + 1] - pref_sq_ret[i + 1]));
        const double rv_60s = std::sqrt(std::max(0.0, pref_sq_ret[p60 + 1] - pref_sq_ret[i + 1]));
        const double cnt_5s = static_cast<double>(p5 - i);
        const double s_qty_5s = pref_signed_qty[p5 + 1] - pref_signed_qty[i + 1];
        const double t_qty_5s = pref_qty[p5 + 1] - pref_qty[i + 1];
        const double ofi_5s = (t_qty_5s > 0.0) ? (s_qty_5s / t_qty_5s) : 0.0;

        // Causal jump threshold based strictly on past 300s realized vol
        const double vol_scale = std::max(static_cast<double>(features[i].vol_300s), 1.0);
        const uint8_t is_jump = (std::abs(ret_30s) > 3.0 * vol_scale) ? 1 : 0;

        targets[i].fut_ret_5s_bps = static_cast<float>(ret_5s);
        targets[i].fut_ret_30s_bps = static_cast<float>(ret_30s);
        targets[i].fut_rv_10s_bps = static_cast<float>(rv_10s);
        targets[i].fut_rv_60s_bps = static_cast<float>(rv_60s);
        targets[i].fut_log_count_5s = static_cast<float>(std::log1p(cnt_5s));
        targets[i].fut_ofi_5s = static_cast<float>(ofi_5s);
        targets[i].fut_jump_30s = is_jump;
        targets[i].valid_mask = valid ? 1 : 0;
    }

    fs::create_directories(out_dir);

    auto write_bin = [&](const fs::path& path, const void* data, size_t bytes) -> bool {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        return static_cast<bool>(out);
    };

    if (!write_bin(fs::path(out_dir) / "events.bin", events.data(), events.size() * sizeof(flowssm::TradeEventRecord)) ||
        !write_bin(fs::path(out_dir) / "features.bin", features.data(), features.size() * sizeof(flowssm::CausalFeatureRow)) ||
        !write_bin(fs::path(out_dir) / "targets.bin", targets.data(), targets.size() * sizeof(flowssm::TargetRow))) {
        std::cerr << "Error: failed writing binary shard files to " << out_dir << "\n";
        return 1;
    }

    // Write meta.json
    std::ofstream meta(fs::path(out_dir) / "meta.json");
    meta << "{\n"
         << "  \"version\": " << flowssm::kShardVersion << ",\n"
         << "  \"num_events\": " << n << ",\n"
         << "  \"valid_target_events\": " << valid_count << ",\n"
         << "  \"skipped_lines\": " << skipped << ",\n"
         << "  \"out_of_order_clamped\": " << out_of_order << ",\n"
         << "  \"tick_size\": " << tick_size << ",\n"
         << "  \"start_ts_us\": " << raw.front().ts_us << ",\n"
         << "  \"end_ts_us\": " << raw.back().ts_us << "\n"
         << "}\n";

    std::cout << "Built shard in " << out_dir << ": " << n << " events ("
              << valid_count << " valid targets, " << out_of_order << " clamped out-of-order)\n";
    return 0;
}
