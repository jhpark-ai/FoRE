# Foveal Re-Encoding for Frozen Backbones

**[ICLR 2027]**

Official PyTorch implementation of

> **Foveal Re-Encoding for Frozen Backbones**
>
> Junghwan Park

### Abstract
*Human vision is foveated, resolving detail only around the point of gaze and moving it wherever the task needs acuity, whereas a vision foundation model encodes one global view into a low-resolution grid and can look closer only by pushing a crop through the backbone again. Feature upsamplers do not change this, since they are trained to reproduce the backbone’s encoding of the same field of view sampled more finely, which leaves the scale of analysis where the single global pass put it. We give a frozen DINOv3 a fovea. Conditioned on a point query, foveal re-encoding (FoRE) runs a lightweight modulator on the coarse map and the queried box of that same global view, predicting the features the backbone would produce by re-encoding the box at native resolution, in 2.8 milliseconds per query and almost six times more cheaply. It reads no pixel outside the view an image-guided upsampler receives, and what it learns is a remapping of that view’s encoding rather than a reconstruction from pixels, so it differs from an upsampler in what it predicts rather than in what it reads. Distillation against the backbone’s own re-encodings needs no labels or backbone updates. Across 25 datasets, more than fifteen readouts, and three domains, the predicted features are the strongest source apart from the teacher almost everywhere and lead every upsampling baseline by wide margins under in-context matching, with the largest gains where one wide-field encoding collapses most structure. On per-patch readouts they surpass even the re-encoding they were distilled from, an effect we trace to variance reduction and summarize in an averaging law for when it appears and reverses.*

### Summary figure

<p align="center">
<img src="assets/figure2.png" alt="Figure 2" width="100%"/>
</p>

Method overview. The frozen backbone encodes the global view once, and a lightweight modulator, conditioned on the point query and the queried box of that view, turns the coarse map into a prediction of the zoom teacher, the features the backbone would produce by re-encoding the crop at native resolution. The strip shows joint PCA of the coarse map, our prediction, and the teacher for three queries. Our outputs are discs because feature change is confined to the query support.

## Code

### Install dependencies

```bash
conda create -n fore python=3.10 -y
conda activate fore
pip install -r requirements.txt
pip install -e .
```

Each backbone is loaded from a local clone of its official repository through `torch.hub.load(..., source="local")`, so clone the repository of the backbone you use and download its pretrained checkpoint from there: [DINOv3](https://github.com/facebookresearch/dinov3) (`dinov3_vitl16_pretrain_lvd1689m`), [DINOv2](https://github.com/facebookresearch/dinov2) (`dinov2_vitl14_pretrain.pth`), [Franca](https://github.com/valeoai/Franca) (`franca_vitl14_Laion600M.pth`) or [RADIO](https://github.com/NVlabs/RADIO) (RADIO v2.5-L, fetched by its hub entry point).

### Inference

`fore.infer` encodes the global view of one image once, serves every query `(x, y, r)` with the modulator alone, and saves the coarse map and the predicted features. `--teacher` also re-encodes each queried box with the backbone and prints the patch cosine of the prediction and of the bilinearly interpolated coarse map to it:

```bash
python -m fore.infer --image scene.png --checkpoint checkpoints/fore_dinov3_vitl16.pth \
    --backbone-repo /path/to/dinov3 --backbone-weights /path/to/dinov3_vitl16.pth \
    --queries "0.30,0.40,0.12;0.70,0.65,0.20" --out features.pt --teacher
```

Coordinates are normalized to the center square of the image, and the radius, a fraction of its side, lies in the trained range [0.10, 0.25]. The queried box has half-side 1.15 r and must fit inside the image.

The same in Python, where one encoding of the view serves any number of glances:

```python
from PIL import Image
from fore import load_fore

fore = load_fore("checkpoints/fore_dinov3_vitl16.pth",
                 backbone_repo="/path/to/dinov3",
                 backbone_weights="/path/to/dinov3_vitl16.pth")
view = fore.encode(Image.open("scene.png"))                     # one backbone pass
out = fore.glance(view, [(0.30, 0.40, 0.12), (0.70, 0.65, 0.20)])  # modulator only
out["fine"]      # [Q, 32, 32, D] features on the patch grid of each queried box
out["support"]   # [Q, 32, 32] the disc of radius 1.1 r they are re-encoded in
out["coarse"]    # [32, 32, D] coarse map of the global view
```

Outside the support the prediction equals the bilinearly interpolated coarse map.

### Training

`fore.train` distills the modulator from the backbone's own re-encodings on a folder of unlabeled images, searched recursively:

```bash
torchrun --nproc_per_node=2 -m fore.train --data /path/to/images \
    --backbone dinov3_vitl16 --backbone-repo /path/to/dinov3 \
    --backbone-weights /path/to/dinov3_vitl16.pth --out runs/fore_dinov3
```

Backbones are `dinov3_vitl16`, `dinov2_vitl14`, `franca_vitl14` and `radio_v2.5-l`, and the view size follows from the backbone (512² for patch 16, 448² for patch 14, a 32 × 32 grid either way). The defaults follow the paper: two queries per image with radii drawn log-uniformly from [0.10, 0.25], AdamW with learning rate 1e-4 and weight decay 0.05, 1,000 warmup steps followed by cosine decay, batch size 8 per GPU on two GPUs, and 24,000 steps (`--steps 12000` matches the DINOv2, Franca and RADIO models). The result is written to `runs/fore_dinov3/checkpoints/last.pth` and loads with `load_fore` like the released checkpoints.

### Checkpoints

The modulators evaluated in the paper (9.2M parameters each) are attached to the [v1.0 release](https://github.com/jhpark-ai/FoRE/releases/tag/v1.0):

| Checkpoint | Backbone | View | Steps |
|---|---|---|---|
| [`fore_dinov3_vitl16.pth`](https://github.com/jhpark-ai/FoRE/releases/download/v1.0/fore_dinov3_vitl16.pth) | DINOv3 ViT-L/16 | 512² | 24k |
| [`fore_dinov2_vitl14.pth`](https://github.com/jhpark-ai/FoRE/releases/download/v1.0/fore_dinov2_vitl14.pth) | DINOv2 ViT-L/14 | 448² | 12k |
| [`fore_franca_vitl14.pth`](https://github.com/jhpark-ai/FoRE/releases/download/v1.0/fore_franca_vitl14.pth) | Franca ViT-L/14 | 448² | 12k |
| [`fore_radio_vitl16.pth`](https://github.com/jhpark-ai/FoRE/releases/download/v1.0/fore_radio_vitl16.pth) | RADIO v2.5 ViT-L/16 | 512² | 12k |

To place all four in `checkpoints/` and verify them:

```bash
mkdir -p checkpoints && cd checkpoints
for f in fore_dinov3_vitl16 fore_dinov2_vitl14 fore_franca_vitl14 fore_radio_vitl16; do
  wget https://github.com/jhpark-ai/FoRE/releases/download/v1.0/$f.pth
done
wget https://github.com/jhpark-ai/FoRE/releases/download/v1.0/SHA256SUMS
sha256sum -c SHA256SUMS
```

### License

The code is released under the MIT License. The checkpoints are modulators trained on the features of third-party backbones and also follow the license of each backbone (the DINOv3 License for DINOv3, Apache 2.0 for DINOv2, the Franca RESEARCH-ONLY RAIL-AMS model license for Franca, and the NVIDIA Source Code License-NC for RADIO).

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{park2027fore,
  title={Foveal Re-Encoding for Frozen Backbones},
  author={Park, Junghwan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  note={arXiv:2612.36428}
}
```
