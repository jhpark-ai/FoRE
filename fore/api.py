"""Python interface.

    from fore import load_fore
    fore = load_fore("checkpoints/fore_dinov3_vitl16.pth", "/path/to/dinov3",
                     "/path/to/dinov3_vitl16.pth")
    view = fore.encode(image)                    # one backbone pass for the global view
    out = fore.glance(view, [(0.3, 0.4, 0.12)])  # any number of queries, modulator only

``out["fine"]`` [Q, 32, 32, D] holds the predicted features on the patch grid of
each queried box, ``out["support"]`` [Q, 32, 32] the disc they are valid in, and
``out["coords"]`` [Q, 32, 32, 2] their canonical coordinates. Outside the disc the
prediction is the bilinearly interpolated coarse map.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from torch import Tensor

from .backbones import FrozenBackbone
from .data import center_square, crop_box, to_tensor
from .model import FoREModulator


@dataclass
class EncodedView:
    view: Image.Image   # the global view I^g
    coarse: Tensor      # coarse map [Hf, Wf, D]


class FoRE:
    def __init__(self, backbone: FrozenBackbone, modulator: FoREModulator, device):
        self.backbone, self.modulator, self.device = backbone, modulator.eval(), device
        self.view_size = backbone.view_size

    @torch.no_grad()
    def encode(self, image: Image.Image) -> EncodedView:
        view = center_square(image.convert("RGB")).resize((self.view_size,) * 2, Image.BICUBIC)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            coarse = self.backbone(to_tensor(view).unsqueeze(0).to(self.device))
        return EncodedView(view, coarse[0])

    @torch.no_grad()
    def glance(self, encoded: EncodedView, queries: list[tuple[float, float, float]]) -> dict:
        beta = self.modulator.margin
        for x, y, r in queries:
            b = (1.0 + beta) * r
            if not (b <= x <= 1 - b and b <= y <= 1 - b):
                raise ValueError(f"the box of query {(x, y, r)} leaves the image")
        crops = torch.stack([to_tensor(crop_box(encoded.view, *q, beta, self.view_size))
                             for q in queries])
        q = torch.tensor(queries, dtype=torch.float32, device=self.device).unsqueeze(0)
        grid = (self.view_size // self.backbone.patch_size,) * 2
        out = self.modulator(encoded.coarse.unsqueeze(0), q, crops.unsqueeze(0).to(self.device), grid)
        return {"coarse": encoded.coarse, "fine": out["fine"][0],
                "support": out["support"][0, ..., 0] > 0.5, "coords": out["coords"][0]}

    def __call__(self, image: Image.Image, queries) -> dict:
        return self.glance(self.encode(image), queries)


def load_fore(checkpoint: str, backbone_repo: str, backbone_weights: str | None = None,
              device: str = "cuda") -> FoRE:
    ckpt = torch.load(checkpoint, map_location="cpu")
    meta = ckpt["meta"]
    backbone = FrozenBackbone(meta["backbone"], backbone_repo, backbone_weights).to(device)
    modulator = FoREModulator(backbone_dim=backbone.embed_dim, kappa=meta["kappa"],
                              beta=meta["beta"]).to(device)
    modulator.load_state_dict(ckpt["model"])
    return FoRE(backbone, modulator, torch.device(device))
