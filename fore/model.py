"""The FoRE modulator.

With the frozen backbone f and the global view I^g, per image
    F = f(I^g)                      coarse map [B, Hf, Wf, D], no gradient
    H = ContextEncoder(F)           strictly local context map [B, Hf, Wf, d]
and per query q = (c, r), with the hard gate s_i = 1[||x_i - c|| / r <= kappa],
    H~  = SpatialFiLM(H, q, s)
    M   = F + s * xi(H~)                                  modulated map (Equation 6)
    Y_j = M(x_j) + s_j * psi(N(j), x_j, q, I^v)           fine decoder (Equation 7)
on the patch grid of the queried box, where I^v is that box cut from the global
view. Every head that writes into the backbone space is zero-initialized, so an
untrained modulator returns the bilinearly interpolated coarse map exactly, and
the gates keep the coarse map exactly frozen outside the disc.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .geometry import box_grid_coords, patch_grid_coords, sample_grid


def fourier_encode(x: Tensor, num_freqs: int) -> Tensor:
    freqs = 2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype) * math.pi
    ang = x.unsqueeze(-1) * freqs
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)


class PointQueryEncoder(nn.Module):
    """Per coarse patch: offset (x_i - c) / r, distance, Gaussian focus weight,
    hard gate s_i, log r and Fourier features of the clamped offset."""

    def __init__(self, num_freqs: int = 8, sigma: float = 0.7, kappa: float = 1.10,
                 out_dim: int = 64) -> None:
        super().__init__()
        self.num_freqs, self.sigma, self.k = num_freqs, sigma, kappa
        self.proj = nn.Sequential(nn.Linear(6 + 4 * num_freqs, out_dim), nn.GELU(),
                                  nn.Linear(out_dim, out_dim))

    def forward(self, hw: tuple[int, int], center: Tensor, radius: Tensor):
        grid = patch_grid_coords(*hw, device=center.device, dtype=center.dtype)
        delta = (grid.unsqueeze(0) - center[:, None, None, :]) / radius[:, None, None, :]
        dist = delta.norm(dim=-1, keepdim=True)
        focus = torch.exp(-dist.pow(2) / (2.0 * self.sigma ** 2))
        gate = (dist <= self.k).to(grid.dtype)
        logr = torch.log(radius)[:, None, None, :].expand(-1, *hw, -1)
        d = delta.clamp(-self.k - 0.5, self.k + 0.5)
        raw = torch.cat([d, dist.clamp(max=self.k + 0.5), focus, gate, logr,
                         fourier_encode(d, self.num_freqs)], dim=-1)
        return self.proj(raw), gate


class LocalBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.gamma = nn.Parameter(1e-4 * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x + self.gamma * self.mlp(self.norm(y))


class ContextEncoder(nn.Module):
    def __init__(self, in_dim: int, dim: int = 256, num_blocks: int = 3):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList(LocalBlock(dim) for _ in range(num_blocks))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj_in(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class SpatialFiLM(nn.Module):
    """H~_i = LN(H_i + s_i * tanh(alpha_i) * (gamma_i * H_i + beta_i))."""

    def __init__(self, dim: int, query_dim: int):
        super().__init__()
        self.gen = nn.Sequential(nn.Linear(dim + query_dim, dim), nn.GELU(),
                                 nn.Linear(dim, 2 * dim + 1))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: Tensor, q: Tensor, gate: Tensor) -> Tensor:
        d = h.shape[-1]
        p = self.gen(torch.cat([h, q], dim=-1))
        return self.norm(h + gate * torch.tanh(p[..., 2 * d:]) * (p[..., :d] * h + p[..., d:2 * d]))


def _res_block(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                         nn.Conv2d(dim, dim, 1), nn.GELU())


class ViewCropEncoder(nn.Module):
    """[N, 3, Z, Z] view crop -> [N, 64, 64, dim] map in the box frame."""

    def __init__(self, dim: int = 96, input_size: int = 256) -> None:
        super().__init__()
        self.input_size = input_size
        self.stem = nn.Sequential(nn.Conv2d(3, dim // 2, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(dim // 2, dim, 3, stride=2, padding=1), nn.GELU())
        self.blocks = nn.ModuleList([_res_block(dim) for _ in range(2)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, rgb: Tensor) -> Tensor:
        if rgb.shape[-1] != self.input_size:
            rgb = F.interpolate(rgb, self.input_size, mode="bilinear", align_corners=False,
                                antialias=True)
        x = self.stem(rgb)
        for blk in self.blocks:
            x = x + blk(x)
        return self.norm(x.permute(0, 2, 3, 1))


class FineDecoder(nn.Module):
    """psi of Equation 7: a per-patch MLP on the 3x3 context neighborhood, the
    Fourier-encoded box coordinate, the pooled query embedding, log r and the
    view-crop features."""

    def __init__(self, dim: int = 256, out_dim: int = 1024, num_freqs: int = 8,
                 query_dim: int = 64, rgb_dim: int = 96, mlp_dim: int = 1024,
                 num_layers: int = 4) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        in_dim = 9 * dim + (4 * num_freqs + 2) + query_dim + 1 + rgb_dim
        layers: list[nn.Module] = [nn.Linear(in_dim, mlp_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(mlp_dim, mlp_dim), nn.GELU()]
        layers.append(nn.Linear(mlp_dim, out_dim))
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h_mod, z_mod, xy, u, query_embed, log_r, support, rgb_feat):
        b, hz, wz, _ = xy.shape
        hf, wf = h_mod.shape[1:3]
        offs = torch.tensor([(dx / wf, dy / hf) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                            device=xy.device, dtype=xy.dtype)
        parts = [torch.cat([sample_grid(h_mod, xy + o) for o in offs], dim=-1),
                 u, fourier_encode(u, self.num_freqs),
                 query_embed[:, None, None, :].expand(b, hz, wz, -1),
                 log_r[:, None, None, :].expand(b, hz, wz, -1),
                 sample_grid(rgb_feat, u)]
        return sample_grid(z_mod, xy) + support * self.mlp(torch.cat(parts, dim=-1))


class FoREModulator(nn.Module):
    def __init__(self, backbone_dim: int = 1024, dim: int = 256, query_dim: int = 64,
                 num_freqs: int = 8, sigma: float = 0.7, kappa: float = 1.10,
                 beta: float = 0.15, rgb_dim: int = 96, decoder_mlp_dim: int = 1024,
                 decoder_layers: int = 4) -> None:
        super().__init__()
        assert kappa <= 1.0 + beta, "every modulated location must lie inside the teacher crop"
        self.k, self.margin = kappa, beta
        self.point_encoder = PointQueryEncoder(num_freqs, sigma, kappa, query_dim)
        self.context = ContextEncoder(backbone_dim, dim)
        self.film = SpatialFiLM(dim, query_dim)
        self.out_proj = nn.Linear(dim, backbone_dim)  # xi of Equation 6
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.rgb_encoder = ViewCropEncoder(rgb_dim)
        self.decoder = FineDecoder(dim, backbone_dim, num_freqs, query_dim, rgb_dim,
                                   decoder_mlp_dim, decoder_layers)
        self.query_pool = nn.Sequential(nn.Linear(dim + 1, query_dim), nn.GELU(),
                                        nn.Linear(query_dim, query_dim))

    def forward(self, feats: Tensor, queries: Tensor, view_crops: Tensor,
                grid_hw: tuple[int, int] = (32, 32)) -> dict:
        """feats [B, Hf, Wf, D] coarse map, queries [B, Q, 3] as (x, y, r),
        view_crops [B, Q, 3, Z, Z] -> fine features [B, Q, Hz, Wz, D] on the
        patch grid of each queried box, with their support mask and coordinates."""
        b, hf, wf, d = feats.shape
        nq = queries.shape[1]
        rep = lambda t: t.unsqueeze(1).expand(-1, nq, *t.shape[1:]).flatten(0, 1)  # noqa: E731
        f, h = rep(feats), rep(self.context(feats))
        center, radius = queries[..., :2].flatten(0, 1), queries[..., 2:].flatten(0, 1)

        qf, gate = self.point_encoder((hf, wf), center, radius)
        h_mod = self.film(h, qf, gate)
        z_mod = f + gate * self.out_proj(h_mod)

        xy = box_grid_coords(*grid_hw, center, (1.0 + self.margin) * radius)
        u = patch_grid_coords(*grid_hw, device=xy.device, dtype=xy.dtype).expand(b * nq, -1, -1, -1)
        dist = ((xy - center[:, None, None, :]) / radius[:, None, None, :]).norm(dim=-1, keepdim=True)
        support = (dist <= self.k).to(xy.dtype)
        log_r = torch.log(radius)
        qe = self.query_pool(torch.cat([sample_grid(h_mod, center.unsqueeze(1)).squeeze(1),
                                        log_r], dim=-1))
        fine = self.decoder(h_mod, z_mod, xy, u, qe, log_r, support,
                            self.rgb_encoder(view_crops.flatten(0, 1)))
        unflat = lambda t: t.reshape(b, nq, *t.shape[1:])  # noqa: E731
        return {"fine": unflat(fine), "support": unflat(support), "coords": unflat(xy)}
