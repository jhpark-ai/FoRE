"""Coordinates.

Every image is center-cropped to a square canonical frame, and all normalized
coordinates (x, y) in [0, 1]^2 refer to it (x rightward, y downward). A query
q = (x, y, r) has its radius r as a fraction of the frame side. The queried box
has center (x, y) and half-side (1 + beta) r, and box-local coordinates
u in [0, 1]^2 map to canonical ones through (c - half) + 2 * half * u. The
center of patch (i, j) of an n x n grid sits at ((j + 0.5) / n, (i + 0.5) / n).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def patch_grid_coords(n_h: int, n_w: int, device=None, dtype=torch.float32) -> Tensor:
    """Normalized patch centers -> [n_h, n_w, 2] as (x, y)."""
    ys = (torch.arange(n_h, device=device, dtype=dtype) + 0.5) / n_h
    xs = (torch.arange(n_w, device=device, dtype=dtype) + 0.5) / n_w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def box_grid_coords(n_h: int, n_w: int, center: Tensor, half_side: Tensor) -> Tensor:
    """Canonical coordinates of the patch grid of each queried box.

    center [B, 2], half_side [B, 1] -> [B, n_h, n_w, 2].
    """
    u = patch_grid_coords(n_h, n_w, device=center.device, dtype=center.dtype).unsqueeze(0)
    c, h = center[:, None, None, :], half_side[:, None, None, :]
    return (c - h) + u * (2.0 * h)


def sample_grid(feat: Tensor, xy: Tensor) -> Tensor:
    """Bilinearly sample a channel-last map at normalized coordinates.

    feat [B, H, W, C], xy [B, ..., 2] with one or two spatial dims -> [B, ..., C].
    """
    squeeze = xy.dim() == 3
    grid = 2.0 * (xy.unsqueeze(2) if squeeze else xy) - 1.0
    out = F.grid_sample(feat.permute(0, 3, 1, 2), grid.to(feat.dtype), mode="bilinear",
                        padding_mode="border", align_corners=False).permute(0, 2, 3, 1)
    return out.squeeze(2) if squeeze else out
