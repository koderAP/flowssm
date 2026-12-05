#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/bigdisk/netgen/flowssm"
PY="/mnt/bigdisk/netgen/.venv/bin/python"
SHARDER="${ROOT}/cpp/build/build_shards"

cd "${ROOT}"
mkdir -p data/raw data/shards_train data/shards_oot data/shards_unseen checkpoints_a40_8h

echo "=== [1/4] Downloading & C++ sharding 8-symbol pretraining universe (2025-01-06..10) ==="
declare -A TICKS=(
  ["BTCUSDT"]="0.1"
  ["ETHUSDT"]="0.01"
  ["BNBUSDT"]="0.01"
  ["XRPUSDT"]="0.0001"
  ["DOGEUSDT"]="0.00001"
  ["ADAUSDT"]="0.0001"
  ["LINKUSDT"]="0.001"
  ["AVAXUSDT"]="0.001"
  ["SOLUSDT"]="0.01"
  ["SUIUSDT"]="0.0001"
  ["LTCUSDT"]="0.01"
)

TRAIN_SYMS=(BTCUSDT ETHUSDT BNBUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT AVAXUSDT)
TRAIN_DATES=(2025-01-06 2025-01-07 2025-01-08 2025-01-09 2025-01-10)

for sym in "${TRAIN_SYMS[@]}"; do
  for dt in "${TRAIN_DATES[@]}"; do
    out_dir="data/shards_train/${sym}_${dt}"
    if [[ -f "${out_dir}/meta.json" ]]; then
      echo "[skip shard] ${out_dir}"
      continue
    fi
    "${PY}" scripts/download_binance.py --symbols "${sym}" --dates "${dt}" --market um --out-dir data/raw
    csv="data/raw/${sym}-aggTrades-${dt}.csv"
    "${SHARDER}" --input "${csv}" --out-dir "${out_dir}" --tick-size "${TICKS[$sym]}"
    rm -f "${csv}"
  done
done

echo "=== [2/4] Downloading & C++ sharding held-out OOT & unseen symbols (2025-01-16) ==="
for sym in BTCUSDT ETHUSDT; do
  out_dir="data/shards_oot/${sym}_2025-01-16"
  if [[ ! -f "${out_dir}/meta.json" ]]; then
    "${PY}" scripts/download_binance.py --symbols "${sym}" --dates 2025-01-16 --market um --out-dir data/raw
    csv="data/raw/${sym}-aggTrades-2025-01-16.csv"
    "${SHARDER}" --input "${csv}" --out-dir "${out_dir}" --tick-size "${TICKS[$sym]}"
    rm -f "${csv}"
  fi
done

for sym in SOLUSDT SUIUSDT LTCUSDT; do
  out_dir="data/shards_unseen/${sym}_2025-01-16"
  if [[ ! -f "${out_dir}/meta.json" ]]; then
    "${PY}" scripts/download_binance.py --symbols "${sym}" --dates 2025-01-16 --market um --out-dir data/raw
    csv="data/raw/${sym}-aggTrades-2025-01-16.csv"
    "${SHARDER}" --input "${csv}" --out-dir "${out_dir}" --tick-size "${TICKS[$sym]}"
    rm -f "${csv}"
  fi
done

echo "=== [3/4] Starting 8-hour FlowSSM v3 (ZOH + VICReg) Pretraining on A40 (VRAM <= 14GB) ==="
PYTHONUNBUFFERED=1 "${PY}" -m flowssm.train \
  --data-dir data/shards_train \
  --out-dir checkpoints_a40_v3 \
  --device cuda \
  --bf16 \
  --grad-checkpoint \
  --max-vram-gb 14.0 \
  --max-hours 8.0 \
  --d-model 192 \
  --n-layers 6 \
  --d-state 16 \
  --seq-len 512 \
  --stride 256 \
  --batch-size 16 \
  --epochs 100 \
  --lr 1e-3 \
  --lr-decay-steps 18000 \
  --num-workers 0 \
  --log-every 25 \
  --val-every 200 \
  --save-every 2000

echo "=== [4/4] Running final Baselines + Stateful Frozen Probes + Stacking ==="
{
  echo "=== OOT BTCUSDT_2025-01-16 BASELINES ==="
  "${PY}" -m flowssm.baselines --shard-dir data/shards_oot/BTCUSDT_2025-01-16 --subsample 10
  echo "=== OOT BTCUSDT_2025-01-16 FLOWSSM v3 A40 8H ==="
  "${PY}" -m flowssm.eval_probes --checkpoint checkpoints_a40_v3/flowssm_best.pt --shard-dir data/shards_oot/BTCUSDT_2025-01-16 --device cuda --subsample 10

  echo "=== UNSEEN SOLUSDT_2025-01-16 BASELINES ==="
  "${PY}" -m flowssm.baselines --shard-dir data/shards_unseen/SOLUSDT_2025-01-16 --subsample 5
  echo "=== UNSEEN SOLUSDT_2025-01-16 FLOWSSM v3 A40 8H ==="
  "${PY}" -m flowssm.eval_probes --checkpoint checkpoints_a40_v3/flowssm_best.pt --shard-dir data/shards_unseen/SOLUSDT_2025-01-16 --device cuda --subsample 5

  echo "=== UNSEEN SUIUSDT_2025-01-16 BASELINES ==="
  "${PY}" -m flowssm.baselines --shard-dir data/shards_unseen/SUIUSDT_2025-01-16 --subsample 5
  echo "=== UNSEEN SUIUSDT_2025-01-16 FLOWSSM v3 A40 8H ==="
  "${PY}" -m flowssm.eval_probes --checkpoint checkpoints_a40_v3/flowssm_best.pt --shard-dir data/shards_unseen/SUIUSDT_2025-01-16 --device cuda --subsample 5
} | tee eval_8h_v3_results.txt

echo "=== ALL DONE ==="
