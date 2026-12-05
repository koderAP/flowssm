"""Upload pretrained TickSSM-2.7M weights and Model Card to HuggingFace Hub."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi


MODEL_CARD = """---
license: mit
tags:
  - state-space-model
  - mamba
  - time-series
  - finance
  - quantitative-finance
  - order-flow
  - temporal-point-process
  - jepa
  - pytorch
library_name: pytorch
---

# TickSSM-2.7M

**TickSSM** is a continuous-time order-flow foundation model built on a $\\Delta t$-conditioned Selective State-Space Model (SSM) with exact unit-DC-gain Zero-Order Hold (ZOH) discretization.

- **Paper:** [TickSSM: Continuous-Time Selective State-Space Foundation Models for High-Frequency Order Flow](https://github.com/koderAP/tickssm/blob/main/paper/tickssm_arxiv.pdf)
- **Code:** [github.com/koderAP/tickssm](https://github.com/koderAP/tickssm)
- **Parameters:** 2,729,358 (6 layers, $d_{\\text{model}} = 192$, $N = 16$, $d_{\\text{conv}} = 4$)
- **Streaming State:** 171 KB constant, exact $O(1)$ per tick

## Pretraining Corpus & Objective
Pretrained purely self-supervised across 40 daily shards of 8 Binance USD-M perpetual futures pairs (`BTC`, `ETH`, `BNB`, `XRP`, `DOGE`, `ADA`, `LINK`, `AVAX`; Jan 6 to 10, 2025) with **no symbol identifiers**, jointly optimizing:
1. Intensity-free 8-component Log-Normal Mixture MTPP + causal mark heads
2. Multi-horizon Market-JEPA ($H \\in \\{16, 64, 192, 384\\}$) with EMA target encoder
3. Label-free multi-horizon raw-stream summaries
4. VICReg variance-covariance anti-collapse regularization (RankMe effective rank `48.2 / 192`)

## Quickstart
```python
import torch
from huggingface_hub import hf_hub_download
from tickssm import TickSSM, TickSSMConfig

ckpt_path = hf_hub_download(repo_id="{repo_id}", filename="tickssm_2.7m.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = TickSSM(TickSSMConfig.from_dict(ckpt["config"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Exact O(1) streaming inference (171 KB state)
states = model.backbone.init_state(batch_size=1, device="cpu")
x_t = torch.zeros(1, 6)       # [log(1+dt/1e-3), side, log(1+q), z_q, arcsinh(dp), arcsinh(r)]
log_dt = torch.zeros(1, 1)
emb, states = model.backbone.step(x_t, log_dt, states)
```
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()
    username = me["name"]
    repo_id = f"{username}/TickSSM-2.7M"
    print(f"Authenticated as HuggingFace user: {username} -> target repo: {repo_id}")

    ckpt_path = Path("checkpoints_a40_v3_final/flowssm_best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Strip optimizer state for a clean, lightweight inference checkpoint
    clean_ckpt = {
        "config": ckpt["config"],
        "model_state_dict": ckpt["model_state_dict"],
        "global_step": ckpt.get("global_step"),
        "epoch": ckpt.get("epoch"),
    }

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "config.json").write_text(json.dumps(ckpt["config"], indent=2))
        torch.save(clean_ckpt, tmp_dir / "tickssm_2.7m.pt")
        (tmp_dir / "README.md").write_text(MODEL_CARD.replace("{repo_id}", repo_id))
        api.upload_folder(
            folder_path=str(tmp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload TickSSM-2.7M pretrained weights and model card",
        )
    print(f"Uploaded successfully to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
