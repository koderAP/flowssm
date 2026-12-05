"""Zero-copy memory-mapped dataset over C++20 binary order-flow shards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Must match cpp/include/event_format.hpp exactly
TRADE_EVENT_DTYPE = np.dtype(
    [
        ("timestamp_us", "<i8"),
        ("dt_sec", "<f4"),
        ("log_dt", "<f4"),
        ("side", "<f4"),
        ("log_size", "<f4"),
        ("z_log_size", "<f4"),
        ("dprice_ticks", "<f4"),
        ("log_return_bps", "<f4"),
        ("price", "<f4"),
    ],
    align=False,
)
assert TRADE_EVENT_DTYPE.itemsize == 40

CAUSAL_FEATURE_NAMES = [
    "ofi_1s", "ofi_5s", "ofi_30s", "ofi_300s",
    "rate_1s", "rate_5s", "rate_30s", "rate_300s",
    "vol_1s", "vol_5s", "vol_30s", "vol_300s",
    "vol_sum_1s", "vol_sum_5s", "vol_sum_30s", "vol_sum_300s",
    "ret_1s", "ret_5s", "ret_30s", "ret_300s",
]
CAUSAL_FEATURE_DTYPE = np.dtype([(name, "<f4") for name in CAUSAL_FEATURE_NAMES], align=False)
assert CAUSAL_FEATURE_DTYPE.itemsize == 80

TARGET_DTYPE = np.dtype(
    [
        ("fut_ret_5s_bps", "<f4"),
        ("fut_ret_30s_bps", "<f4"),
        ("fut_rv_10s_bps", "<f4"),
        ("fut_rv_60s_bps", "<f4"),
        ("fut_log_count_5s", "<f4"),
        ("fut_ofi_5s", "<f4"),
        ("fut_jump_30s", "u1"),
        ("valid_mask", "u1"),
        ("pad", "V6"),
    ],
    align=False,
)
assert TARGET_DTYPE.itemsize == 32


class BinaryShard:
    """Memory-mapped view of a single C++-generated shard directory."""

    def __init__(self, shard_dir: Path | str) -> None:
        self.shard_dir = Path(shard_dir)
        self.meta = json.loads((self.shard_dir / "meta.json").read_text())
        self.events = np.memmap(self.shard_dir / "events.bin", dtype=TRADE_EVENT_DTYPE, mode="r")
        self.features = np.memmap(self.shard_dir / "features.bin", dtype=CAUSAL_FEATURE_DTYPE, mode="r")
        self.targets = np.memmap(self.shard_dir / "targets.bin", dtype=TARGET_DTYPE, mode="r")
        assert len(self.events) == len(self.features) == len(self.targets) == self.meta["num_events"]

    def __len__(self) -> int:
        return len(self.events)

    def features_matrix(self, start: int = 0, end: int | None = None) -> np.ndarray:
        """Return (N, 20) float32 feature matrix for LightGBM / linear baselines."""
        sl = self.features[start:end]
        return np.column_stack([sl[name] for name in CAUSAL_FEATURE_NAMES]).astype(np.float32, copy=False)


def build_event_inputs(
    ev: np.ndarray,
    feat: np.ndarray | None = None,
    use_v2_features: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert a slice of TradeEventRecord (+ optional CausalFeatureRow for v2) into model inputs."""
    log_dt = np.asarray(ev["log_dt"], dtype=np.float32)
    side = np.asarray(ev["side"], dtype=np.float32)
    log_size = np.asarray(ev["log_size"], dtype=np.float32)
    z_log_size = np.asarray(ev["z_log_size"], dtype=np.float32)
    dprice_ticks = np.asarray(ev["dprice_ticks"], dtype=np.float32)
    log_ret_bps = np.asarray(ev["log_return_bps"], dtype=np.float32)

    cols = [
        log_dt,
        side,
        log_size,
        z_log_size,
        np.arcsinh(dprice_ticks),
        np.arcsinh(log_ret_bps),
    ]
    if use_v2_features:
        if feat is None:
            raise ValueError("use_v2_features=True requires CausalFeatureRow slice `feat`")
        vol_30s = np.maximum(np.asarray(feat["vol_30s"], dtype=np.float32), 0.0)
        vol_300s = np.maximum(np.asarray(feat["vol_300s"], dtype=np.float32), 0.0)
        norm_ret = np.arcsinh(log_ret_bps / (vol_300s + 1.0))
        cols.extend([norm_ret, np.log1p(vol_30s), np.log1p(vol_300s)])

    x = np.stack(cols, axis=-1)
    return {
        "x": torch.from_numpy(x),
        "log_dt": torch.from_numpy(log_dt[:, None].copy()),
        "dt_sec": torch.from_numpy(np.asarray(ev["dt_sec"], dtype=np.float32).copy()),
        "side": torch.from_numpy(side.copy()),
        "log_size": torch.from_numpy(log_size.copy()),
        "z_log_size": torch.from_numpy(z_log_size.copy()),
        "dprice_ticks": torch.from_numpy(dprice_ticks.copy()),
        "log_ret_bps": torch.from_numpy(log_ret_bps.copy()),
    }


class OrderFlowSequenceDataset(Dataset):
    """Fixed-length contiguous event windows across one or more binary shards."""

    def __init__(
        self,
        shard_dirs: list[Path | str],
        seq_len: int = 512,
        stride: int = 256,
        split: str = "train",
        train_frac: float = 0.7,
        val_frac: float = 0.15,
        embargo_events: int = 2048,
        use_v2_features: bool = False,
    ) -> None:
        self.shards = [BinaryShard(d) for d in shard_dirs]
        self.seq_len = seq_len
        self.use_v2_features = use_v2_features
        self.index: list[tuple[int, int]] = []
        self.shard_window_counts: list[int] = [0] * len(self.shards)

        for shard_idx, shard in enumerate(self.shards):
            n = len(shard)
            emb = min(embargo_events, max(100, int(0.02 * n)))
            t_end = int(n * train_frac)
            v_start = min(n, t_end + emb)
            v_end = min(n, int(n * (train_frac + val_frac)))
            te_start = min(n, v_end + emb)

            if split == "train":
                start, end = 0, t_end
            elif split == "val":
                start, end = v_start, v_end
            elif split == "test":
                start, end = te_start, n
            elif split == "all":
                start, end = 0, n
            else:
                raise ValueError(f"Unknown split: {split}")

            for pos in range(start, max(start, end - seq_len), stride):
                self.index.append((shard_idx, pos))
                self.shard_window_counts[shard_idx] += 1

    def sample_weights(self, power: float = 0.5) -> torch.DoubleTensor:
        """Inverse-sqrt shard-size weights so smaller markets (equities/Gold/FX) get balanced gradient share."""
        weights = [1.0 / (max(self.shard_window_counts[s_idx], 1) ** power) for s_idx, _ in self.index]
        return torch.tensor(weights, dtype=torch.double)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_idx, pos = self.index[idx]
        shard = self.shards[shard_idx]
        ev = shard.events[pos : pos + self.seq_len]
        feat = shard.features[pos : pos + self.seq_len] if self.use_v2_features else None
        return build_event_inputs(ev, feat=feat, use_v2_features=self.use_v2_features)
