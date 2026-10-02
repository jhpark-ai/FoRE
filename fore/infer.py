"""Foveate a frozen backbone on one image.

    python -m fore.infer --image scene.png --checkpoint checkpoints/fore_dinov3_vitl16.pth \
        --backbone-repo /path/to/dinov3 --backbone-weights /path/to/dinov3_vitl16.pth \
        --queries "0.30,0.40,0.12;0.70,0.65,0.20" --out features.pt --teacher

The backbone named in the checkpoint encodes the global view once, and each
query (x, y, r), in coordinates normalized to the image's center square with r
in [0.10, 0.25], is then served by the modulator alone. The output file holds the
coarse map and, per query, the predicted features on the 32 x 32 patch grid of
the queried box with their support mask. With --teacher the script also
re-encodes each box at native resolution and prints the patch cosine to that
zoom teacher inside the support, for the prediction and for the bilinearly
interpolated coarse map.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from PIL import Image

from .api import load_fore
from .data import center_square, crop_box, to_tensor
from .geometry import sample_grid


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--backbone-repo", required=True)
    ap.add_argument("--backbone-weights", default=None)
    ap.add_argument("--queries", required=True, help='"x,y,r;x,y,r;..." with r in [0.10, 0.25]')
    ap.add_argument("--out", default="features.pt")
    ap.add_argument("--teacher", action="store_true")
    args = ap.parse_args()

    fore = load_fore(args.checkpoint, args.backbone_repo, args.backbone_weights)
    queries = [tuple(float(v) for v in q.split(",")) for q in args.queries.split(";")]
    image = Image.open(args.image).convert("RGB")
    out = fore(image, queries)
    torch.save({"queries": queries, "coarse": out["coarse"].cpu(), "fine": out["fine"].cpu(),
                "support": out["support"].cpu()}, args.out)
    print(f"saved {len(queries)} foveated maps of shape {tuple(out['fine'].shape[1:])} to {args.out}")

    if args.teacher:
        size, beta = fore.view_size, fore.modulator.margin
        canonical = center_square(image)
        zoom = torch.stack([to_tensor(crop_box(canonical, *q, beta, size)) for q in queries])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            teacher = fore.backbone(zoom.to(fore.device))
        base = sample_grid(out["coarse"].unsqueeze(0).expand(len(queries), -1, -1, -1),
                           out["coords"])
        for i, q in enumerate(queries):
            m = out["support"][i]
            cs = F.cosine_similarity(out["fine"][i], teacher[i], dim=-1)[m].mean()
            cb = F.cosine_similarity(base[i], teacher[i], dim=-1)[m].mean()
            print(f"query {q}: cosine to the zoom teacher {cs:.4f} (bilinear {cb:.4f})")


if __name__ == "__main__":
    main()
