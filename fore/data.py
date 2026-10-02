"""Unlabeled image folder -> global view, teacher inputs and view crops.

For every image the canonical frame is its center square. The global view I^g
is that frame resized to the view size of the backbone (512^2 or 448^2). Two
queries are sampled with log-uniform radii in [0.10, 0.25], each placed so that
its box (half-side (1 + beta) r) lies inside the frame and the two supports are
disjoint. For each query the teacher input
I^z is the box cut from the canonical image, and the view crop I^v is the same
box cut from the global view; both are resized to the view size. Only photometric
augmentation is applied, so the grids stay exactly aligned.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

Image.MAX_IMAGE_PIXELS = None
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def to_tensor(img: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(img), MEAN, STD)


def crop_box(img: Image.Image, x: float, y: float, r: float, beta: float, size: int) -> Image.Image:
    """The queried box of a square image, resized to size x size."""
    s, c = img.size[0], (1.0 + beta) * r
    left, top, side = (x - c) * s, (y - c) * s, 2.0 * c * s
    return img.resize((size, size), Image.BICUBIC, box=(left, top, left + side, top + side))


class Photometric:
    def __init__(self):
        self.jitter = T.ColorJitter(0.4, 0.4, 0.2, 0.1)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.8:
            img = self.jitter(img)
        if random.random() < 0.2:
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.5)))
        if random.random() < 0.1:
            img = TF.solarize(img, threshold=200)
        return img


def sample_queries(rng: random.Random, n: int = 2, r_min: float = 0.10, r_max: float = 0.25,
                   beta: float = 0.15, kappa: float = 1.10, gap: float = 0.05, tries: int = 50):
    def radius():
        return math.exp(math.log(r_min) + rng.random() * (math.log(r_max) - math.log(r_min)))

    def point(r):
        b = (1.0 + beta) * r
        return rng.uniform(b, 1.0 - b), rng.uniform(b, 1.0 - b)

    def separated(pts, radii):
        return all(math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                   >= kappa * (radii[i] + radii[j]) + gap
                   for i in range(n) for j in range(i + 1, n))

    radii = [radius() for _ in range(n)]
    for attempt in range(tries):
        pts = [point(r) for r in radii]
        if separated(pts, radii):
            return [(*p, r) for p, r in zip(pts, radii)]
        if attempt > 0 and attempt % 10 == 0:
            radii = [max(r_min, r * 0.8) for r in radii]
    radii = [r_min] * n
    for _ in range(tries):
        pts = [point(r) for r in radii]
        if separated(pts, radii):
            break
    return [(*p, r) for p, r in zip(pts, radii)]


class ZoomDataset(Dataset):
    def __init__(self, root: str, view_size: int = 512, beta: float = 0.15,
                 kappa: float = 1.10) -> None:
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not self.files:
            raise FileNotFoundError(f"no images under {root}")
        self.view_size, self.beta, self.kappa = view_size, beta, kappa
        self.aug_view, self.aug_zoom = Photometric(), Photometric()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        canonical = center_square(Image.open(self.files[idx]).convert("RGB"))
        queries = sample_queries(random.Random(), beta=self.beta, kappa=self.kappa)
        view = canonical.resize((self.view_size,) * 2, Image.BICUBIC)
        zoom = [to_tensor(self.aug_zoom(crop_box(canonical, *q, self.beta, self.view_size)))
                for q in queries]
        crops = [to_tensor(crop_box(view, *q, self.beta, self.view_size)) for q in queries]
        return {"global_img": to_tensor(self.aug_view(view)), "zoom_imgs": torch.stack(zoom),
                "view_imgs": torch.stack(crops),
                "queries": torch.tensor(queries, dtype=torch.float32)}
