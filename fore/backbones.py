"""Frozen backbones.

Each backbone is loaded from a local clone of its official repository through
``torch.hub.load(..., source="local")`` and returns the L2-normalized patch
features of its last block, [B, H/p, W/p, D], with class and register tokens
removed. The view size of each backbone gives a 32 x 32 coarse grid.

| name           | family        | patch | view |
|----------------|---------------|-------|------|
| dinov3_vitl16  | DINOv3 ViT-L  | 16    | 512  |
| dinov2_vitl14  | DINOv2 ViT-L  | 14    | 448  |
| franca_vitl14  | Franca ViT-L  | 14    | 448  |
| radio_v2.5-l   | RADIO v2.5 L  | 16    | 512  |
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIEW_SIZE = {"dinov3_vitl16": 512, "dinov2_vitl14": 448, "franca_vitl14": 448,
             "radio_v2.5-l": 512}


class FrozenBackbone(nn.Module):
    def __init__(self, name: str, repository_path: str, checkpoint_path: str | None = None) -> None:
        super().__init__()
        if name not in VIEW_SIZE:
            raise ValueError(f"unknown backbone {name}; choose from {sorted(VIEW_SIZE)}")
        self.name = name
        if name.startswith("dinov3"):
            self.model = torch.hub.load(repository_path, name, source="local",
                                        weights=checkpoint_path)
        elif name.startswith("dinov2"):
            self.model = torch.hub.load(repository_path, name, source="local", pretrained=False)
            self.model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                                  weights_only=True))
        elif name.startswith("franca"):
            self.model = torch.hub.load(repository_path, name, source="local", pretrained=True,
                                        weights="LAION", local_state_dict=checkpoint_path,
                                        img_size=518)
        else:
            # RADIO takes images in [0, 1] and applies its own input conditioner
            self.model = torch.hub.load(repository_path, "radio_model", source="local",
                                        version=name, progress=False, skip_validation=True)
            self.register_buffer("_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer("_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
                                 persistent=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.patch_size = int(self.model.patch_size)
        self.embed_dim = int(self.model.embed_dim)
        self.view_size = VIEW_SIZE[name]

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        """x [B, 3, H, W] ImageNet-normalized -> [B, H/p, W/p, D]."""
        if self.name.startswith("radio"):
            img = (x * self._std.to(x.dtype) + self._mean.to(x.dtype)).clamp(0.0, 1.0)
            _, tokens = self.model(img)
            f = tokens.reshape(x.shape[0], x.shape[-2] // self.patch_size,
                               x.shape[-1] // self.patch_size, -1)
        else:
            f = self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[-1]
            f = f.permute(0, 2, 3, 1)
        return F.normalize(f, dim=-1).float()
