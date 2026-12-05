"""Pretraining loop for FlowSSM on CUDA (A40/A100 with BF16 + VRAM cap), Apple MPS, or CPU."""

from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tickssm.data import OrderFlowSequenceDataset
from tickssm.model import FlowSSM, FlowSSMConfig
from tickssm.transformer_model import EventTransformer, EventTransformerConfig


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


@torch.no_grad()
def evaluate_val(
    model: FlowSSM,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = False,
    max_batches: int = 50,
) -> dict[str, float]:
    model.eval()
    totals = {
        "total": 0.0,
        "dt_nll": 0.0,
        "side_bce": 0.0,
        "size_nll": 0.0,
        "dprice_ce": 0.0,
        "jepa": 0.0,
        "summary": 0.0,
        "vicreg": 0.0,
        "emb_std": 0.0,
    }
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else nullcontext()
    )
    n = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with amp_ctx:
            loss = model.compute_pretrain_loss(batch)
        totals["total"] += float(loss.total.item())
        totals["dt_nll"] += float(loss.dt_nll.item())
        totals["side_bce"] += float(loss.side_bce.item())
        totals["size_nll"] += float(loss.size_nll.item())
        totals["dprice_ce"] += float(loss.dprice_ce.item())
        totals["jepa"] += float(loss.jepa_loss.item())
        totals["summary"] += float(loss.summary_loss.item())
        totals["vicreg"] += float(loss.vicreg_loss.item())
        totals["emb_std"] += float(loss.emb_std.item())
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in totals.items()}


def discover_shards(data_dir: Path) -> list[Path]:
    shards = sorted(p.parent for p in data_dir.rglob("meta.json"))
    if not shards:
        raise FileNotFoundError(f"No shard directories with meta.json found under {data_dir}")
    return shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain FlowSSM on order-flow shards.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--arch", type=str, default="ssm", choices=["ssm", "transformer"])
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--jepa-horizons", type=int, nargs="+", default=[16, 64, 192, 384])
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap on steps per epoch (0 = full)")
    parser.add_argument("--max-total-steps", type=int, default=0, help="Hard cap on total global optimizer steps (0 = unlimited)")
    parser.add_argument("--max-hours", type=float, default=0.0, help="Wall-clock training limit in hours (0 = unlimited)")
    parser.add_argument("--max-vram-gb", type=float, default=0.0, help="Hard CUDA VRAM cap in GB (0 = no cap)")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 AMP on CUDA")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Checkpoint SSM blocks to slash VRAM")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=500, help="Run validation + checkpoint every N global steps")
    parser.add_argument("--save-every", type=int, default=0, help="Save milestone checkpoint every N steps (0 = off)")
    parser.add_argument("--lr-decay-steps", type=int, default=0, help="Cosine LR decay horizon in steps (0 = epochs * steps_per_epoch)")
    parser.add_argument("--v2", action="store_true", help="Enable TickSSM v2: 9-dim vol-normalized inputs + ultra-slow decay a_min=1e-4")
    parser.add_argument("--balanced-shards", action="store_true", help="Use inverse-sqrt shard-balanced sampling for multi-market pretraining")
    args = parser.parse_args()

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.max_vram_gb > 0:
            dev_idx = device.index if device.index is not None else 0
            total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)
            frac = min(0.95, args.max_vram_gb / total_gb)
            torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
            print(f"CUDA VRAM cap set to {args.max_vram_gb:.1f} GB ({frac:.3f} of {total_gb:.1f} GB)", flush=True)

    shards = discover_shards(args.data_dir)
    print(f"Using device={device} (bf16={args.bf16}) | found {len(shards)} shard(s)", flush=True)

    train_ds = OrderFlowSequenceDataset(shards, seq_len=args.seq_len, stride=args.stride, split="train", use_v2_features=args.v2)
    val_ds = OrderFlowSequenceDataset(shards, seq_len=args.seq_len, stride=args.stride, split="val", use_v2_features=args.v2)
    print(f"Windows: train={len(train_ds):,}, val={len(val_ds):,} (v2={args.v2}, balanced={args.balanced_shards})", flush=True)

    pin = device.type == "cuda"
    sampler = None
    if args.balanced_shards:
        from torch.utils.data import WeightedRandomSampler
        weights = train_ds.sample_weights(power=0.5)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=pin,
    )

    horizons = tuple(h for h in args.jepa_horizons if h < args.seq_len)
    in_feats = 9 if args.v2 else 6
    if args.arch == "transformer":
        cfg = EventTransformerConfig(
            in_features=in_feats,
            d_model=args.d_model,
            n_layers=args.n_layers,
            max_seq_len=max(args.seq_len, 1024),
            jepa_horizons=horizons,
        )
        model = EventTransformer(cfg).to(device)
    else:
        cfg = FlowSSMConfig(
            in_features=in_feats,
            d_model=args.d_model,
            n_layers=args.n_layers,
            d_state=args.d_state,
            jepa_horizons=horizons,
            grad_checkpoint=args.grad_checkpoint,
            a_min=1e-4 if args.v2 else 0.005,
        )
        model = FlowSSM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.arch}] trainable parameters: {n_params:,} | JEPA horizons: {horizons}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = args.max_steps if args.max_steps > 0 else max(len(train_loader), 1)
    total_steps = args.lr_decay_steps if args.lr_decay_steps > 0 else (args.epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        warmup = min(500, max(50, total_steps // 20))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, (step - warmup) / float(max(total_steps - warmup, 1)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (args.bf16 and device.type == "cuda")
        else nullcontext()
    )

    train_start = time.perf_counter()
    max_sec = args.max_hours * 3600.0 if args.max_hours > 0 else float("inf")
    global_step = 0
    best_val = float("inf")
    stop_early = False

    def save_checkpoint(epoch: int, val_metrics: dict[str, float], milestone: bool = False) -> None:
        nonlocal best_val
        ckpt = {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "val_metrics": val_metrics,
            "elapsed_sec": time.perf_counter() - train_start,
        }
        torch.save(ckpt, args.out_dir / "flowssm_latest.pt")
        if milestone:
            torch.save(ckpt, args.out_dir / f"flowssm_step{global_step}.pt")
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save(ckpt, args.out_dir / "flowssm_best.pt")

    for epoch in range(1, args.epochs + 1):
        if stop_early:
            break
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        steps_in_epoch = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if args.max_steps > 0 and step_idx > args.max_steps:
                break
            if args.max_total_steps > 0 and global_step >= args.max_total_steps:
                print(f"[Global step limit reached: {args.max_total_steps}]", flush=True)
                stop_early = True
                break
            if (time.perf_counter() - train_start) >= max_sec:
                print(f"[Time limit reached: {args.max_hours:.2f}h at step {global_step}]", flush=True)
                stop_early = True
                break

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                loss_bd = model.compute_pretrain_loss(batch)
            loss_bd.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.update_ema()
            scheduler.step()

            running += float(loss_bd.total.item())
            steps_in_epoch += 1
            global_step += 1

            if step_idx % args.log_every == 0:
                dt = time.perf_counter() - t0
                elapsed_h = (time.perf_counter() - train_start) / 3600.0
                vram_str = ""
                if device.type == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    vram_str = f" | peak_vram={peak_gb:.2f}GB"
                print(
                    f"ep {epoch} step {global_step} ({elapsed_h:.2f}h) | "
                    f"loss={running/steps_in_epoch:.4f} "
                    f"(dt={loss_bd.dt_nll.item():.3f} side={loss_bd.side_bce.item():.3f} "
                    f"jepa={loss_bd.jepa_loss.item():.3f} sum={loss_bd.summary_loss.item():.3f} "
                    f"vic={loss_bd.vicreg_loss.item():.3f} std={loss_bd.emb_std.item():.2f}) "
                    f"| {steps_in_epoch/dt:.1f} it/s{vram_str}",
                    flush=True,
                )

            if args.val_every > 0 and global_step % args.val_every == 0:
                val_metrics = evaluate_val(model, val_loader, device, use_bf16=args.bf16, max_batches=30)
                print(
                    f"[Val @ step {global_step}] val_total={val_metrics['total']:.4f} "
                    f"(dt={val_metrics['dt_nll']:.3f}, side={val_metrics['side_bce']:.3f}, "
                    f"jepa={val_metrics['jepa']:.3f}, sum={val_metrics['summary']:.3f}, "
                    f"vic={val_metrics['vicreg']:.3f}, std={val_metrics['emb_std']:.2f})",
                    flush=True,
                )
                is_ms = args.save_every > 0 and global_step % args.save_every == 0
                save_checkpoint(epoch, val_metrics, milestone=is_ms)

        val_metrics = evaluate_val(model, val_loader, device, use_bf16=args.bf16, max_batches=30)
        print(
            f"[Epoch {epoch} done | step {global_step}] train_loss={running/max(steps_in_epoch,1):.4f} | "
            f"val_total={val_metrics['total']:.4f} "
            f"(dt={val_metrics['dt_nll']:.3f}, side={val_metrics['side_bce']:.3f}, "
            f"jepa={val_metrics['jepa']:.3f}, sum={val_metrics['summary']:.3f})",
            flush=True,
        )
        save_checkpoint(epoch, val_metrics)


if __name__ == "__main__":
    main()
