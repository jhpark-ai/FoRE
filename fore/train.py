"""Train the FoRE modulator on a frozen backbone.

    torchrun --nproc_per_node=2 -m fore.train --data /path/to/images \
        --backbone dinov3_vitl16 --backbone-repo /path/to/dinov3 \
        --backbone-weights /path/to/dinov3_vitl16.pth --out runs/fore_dinov3

The objective is the zoom loss, one minus the cosine between the student and
the stop-gradient zoom teacher over the teacher patches inside the query
support. Defaults follow the paper: AdamW with learning rate 1e-4 and weight
decay 0.05, 1,000 warmup steps followed by cosine decay, batch size 8 per GPU on
two GPUs, and 24,000 steps (the backbone-generality runs use 12,000).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .backbones import VIEW_SIZE, FrozenBackbone
from .data import ZoomDataset
from .model import FoREModulator


def zoom_loss(fine, teacher, support):
    cos = F.cosine_similarity(fine, teacher, dim=-1)
    m = support.squeeze(-1)
    mean_cos = (cos * m).sum() / m.sum().clamp_min(1e-6)
    return 1.0 - mean_cos, mean_cos


@torch.no_grad()
def encode(backbone, images):
    """[..., 3, H, W] -> [..., H/p, W/p, D] under bf16 autocast."""
    lead = images.shape[:-3]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = backbone(images.reshape(-1, *images.shape[-3:]))
    return f.reshape(*lead, *f.shape[1:])


def save(path: Path, module: FoREModulator, backbone: FrozenBackbone, step: int) -> None:
    torch.save({"model": module.state_dict(), "step": step,
                "meta": {"backbone": backbone.name, "view_size": backbone.view_size,
                         "kappa": module.k, "beta": module.margin}}, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder of unlabeled images (searched recursively)")
    ap.add_argument("--backbone", default="dinov3_vitl16", choices=sorted(VIEW_SIZE))
    ap.add_argument("--backbone-repo", required=True, help="local clone of the backbone repository")
    ap.add_argument("--backbone-weights", default=None, help="pretrained backbone checkpoint")
    ap.add_argument("--out", default="runs/fore")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    distributed = "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    out = Path(args.out)
    if rank == 0:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    backbone = FrozenBackbone(args.backbone, args.backbone_repo, args.backbone_weights).to(device)
    module = FoREModulator(backbone_dim=backbone.embed_dim).to(device)
    if rank == 0:
        print(f"trainable parameters {sum(p.numel() for p in module.parameters()):,}")
    model = DDP(module, device_ids=[local_rank]) if distributed else module

    dataset = ZoomDataset(args.data, view_size=backbone.view_size)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None,
                        sampler=sampler, num_workers=args.workers, pin_memory=True,
                        drop_last=True, persistent_workers=True)
    params = list(module.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_lambda(s: int) -> float:
        if s < args.warmup:
            return s / args.warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - args.warmup) / (args.steps - args.warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    grid = (backbone.view_size // backbone.patch_size,) * 2

    step, epoch = 0, 0
    model.train()
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if step >= args.steps:
                break
            feats = encode(backbone, batch["global_img"].to(device, non_blocking=True))
            teacher = encode(backbone, batch["zoom_imgs"].to(device, non_blocking=True))
            pred = model(feats, batch["queries"].to(device),
                         batch["view_imgs"].to(device, non_blocking=True), grid)
            loss, cos = zoom_loss(pred["fine"], teacher, pred["support"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step == 0:
                assert all(p.grad is None for p in backbone.parameters()), "backbone got gradients"
            if rank == 0 and step % 20 == 0:
                print(f"step {step}/{args.steps}  loss {loss.item():.4f}  cos {cos.item():.4f}",
                      flush=True)
            step += 1
            if rank == 0 and (step % 2000 == 0 or step == args.steps):
                save(out / "checkpoints" / "last.pth", module, backbone, step)
        epoch += 1
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
