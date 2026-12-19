# Dense-Iso-ViT

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/Sathya77/Dense-Iso-ViT-SR)
## Constant-Resolution Hierarchical Vision Transformer for ×4 Image Super-Resolution

---

## What is Dense-Iso-ViT?

Dense-Iso-ViT is a pure Vision Transformer built from scratch for ×4 image
super-resolution. The core design idea: keep the spatial token grid constant
throughout all transformer stages — no patch merging, no spatial compression —
and connect all stage outputs directly to the reconstruction head using
DenseNet-style dense concatenation.

The name captures the two central ideas:
- **Dense** — dense inter-stage feature aggregation (DenseNet principle applied
  to transformers)
- **Iso** — isotropic spatial resolution, constant 16×16 token grid across all
  4 stages

---

## Architecture

### How it works

```
Input [B, 3, 64, 64]
  → PatchEmbedding (patch=4) → [B, 256, 192]   (16×16 grid, fixed throughout)

  → Stage 1: 3× TransformerBlock(embed=192, heads=6, GDFN) → h1 [B, 256, 192]
  → Linear(192→256)

  → Stage 2: 3× TransformerBlock(embed=256, heads=8, GDFN) → h2 [B, 256, 256]
  → Linear(256→288)

  → Stage 3: 3× TransformerBlock(embed=288, heads=6, GDFN) → h3 [B, 256, 288]
  → Linear(288→384)

  → Stage 4: 3× TransformerBlock(embed=384, heads=8, GDFN) → h4 [B, 256, 384]

  → Dense concat: cat([h1, h2, h3, h4]) → [B, 256, 1120] → [B, 1120, 16, 16]
  → SR Head: fusion conv → 4× PixelShuffle → [B, 3, 256, 256]
  → + F.interpolate(lr_img, 256×256) bicubic skip
  → Output [B, 3, 256, 256]
```

### Design decisions and reasoning

**Isotropic token grid — constant 16×16 spatial resolution**

All 4 transformer stages operate on the same 256 tokens (16×16 grid). No patch
merging, no token downsampling at any point. Every token maps to the same 4×4
pixel region from input through to reconstruction — spatial coordinates are
preserved exactly throughout the network.

**Hierarchical embed dims [192, 256, 288, 384]**

Representational capacity increases with depth. Early stages learn local edges
and textures — 192 dimensions is sufficient. Deep stages reason about global
scene structure and semantics — 384 dimensions gives more capacity where the
task is genuinely harder. Linear projections between stages change the channel
dimension without affecting spatial resolution.

**Dense inter-stage concatenation**

Outputs from all 4 stages are concatenated before the reconstruction head:
`cat([h1, h2, h3, h4]) → [B, 256, 1120]`. The head receives low-level edge
information (stage 1) and high-level semantic context (stage 4) simultaneously,
without early-stage features being filtered through subsequent blocks.
Inspired by DenseNet's feature reuse principle, applied across transformer stages.

**Gated Depthwise Feed-Forward Network (GDFN)**

Standard transformer MLPs process each token independently — no spatial
awareness in the feed-forward step. GDFN replaces this with gated depthwise
3×3 convolutions, giving each token access to its 8 spatial neighbors during
the feed-forward computation. Local spatial context injected at every attention
layer, at almost no extra parameter cost.

```python
# GDFN — replaces standard Linear → SiLU → Linear
g_proj   = Linear(embed_dim, 2 * hidden)
path_1   = Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
path_2   = Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
out_proj = Linear(hidden, embed_dim)

# gate: path1 × GELU(path2)
x = out_proj(path_1(x) * F.gelu(path_2(x)))
```

**Bicubic skip connection**

`output = F.interpolate(lr, 256×256) + vit_residual`

The model learns a residual correction on top of a bicubic upscale of the
input — not full reconstruction from scratch. Faster convergence, more stable
training.

### Summary

| Component | Choice |
|-----------|--------|
| Attention | Global self-attention, O(N²), N=256 |
| Spatial resolution | Constant 16×16 throughout |
| Embed dims | [192, 256, 288, 384] |
| Heads | [6, 8, 6, 8] |
| Depths | [3, 3, 3, 3] — 12 blocks total |
| Feed-forward | GDFN (gated depthwise conv) |
| Feature routing | Dense concat all 4 stages |
| Skip | Bicubic upscale + residual |
| Parameters | 23.8M |
| Model size | 90.99 MB (fp32) |

---

## Results

`python evaluate.py path/to/images/` shrinks each image ×4, upscales it back and compares whole images in RGB. On the
100 DIV2K validation pictures in their ×4-reduced version (about 510 pixels wide):

| Method | PSNR | SSIM |
|---|---|---|
| **Dense-Iso-ViT** | **24.86 dB** | **0.8334** |
| Bicubic | 23.64 dB | 0.7624 |

Per-image scores are in [results/div2k_valid_x4.csv](results/div2k_valid_x4.csv). These pictures are smaller and more
detailed than the full-size DIV2K images, so do not compare these numbers with published full-size results.

From the original training and evaluation runs:

| Benchmark | PSNR | SSIM |
|-----------|------|------|
| DIV2K validation | 25.20 dB | 0.8298 |
| LSDIR (validation, best epoch) | 24.11 dB | – |

---

## Keywords

encoder-only vision transformer super-resolution ·
DenseNet-style skip connections and feature propagation ·
constant spatial resolution across 4 hierarchical stages ·
isotropic token grid no patch merging ·
gated depthwise feed-forward network GDFN ·
×4 sub-pixel convolution upscale shuffling ·
dense inter-stage feature aggregation ·
pure ViT image restoration ·
Dense-Iso-ViT

---

## Example inputs

The demo ships with six 512×512 test images in `examples/`:

| urban | aerial | architecture |
|---|---|---|
| ![urban](examples/urban.png) | ![aerial](examples/aerial.png) | ![architecture](examples/architecture.png) |
| **nature** | **portrait** | **texture** |
| ![nature](examples/nature.png) | ![portrait](examples/portrait.png) | ![texture](examples/texture.png) |

## Run the demo locally

```bash
pip install -r requirements.txt
python app.py
```

The trained checkpoint (`sr_best_v4_resumed.pt`, 287 MB) is downloaded automatically from the
[Hugging Face Space](https://huggingface.co/spaces/Sathya77/Dense-Iso-ViT-SR) on first start.

### With Docker

```bash
docker build -t dense-iso-vit .
docker run -p 7860:7860 dense-iso-vit
```

### Upscale a whole image from the command line

```bash
python upscale.py photo.png photo_x4.png
```

The image is cut into 64×64 tiles that overlap by 16 pixels, each tile is upscaled ×4, and the tiles are blended where
they meet so that no seams show. `--overlap 0` is faster.

## Repository

| File | What it is |
|---|---|
| `app.py` | Gradio demo (the same app as the live Space) |
| `upscale.py` | Upscale an image file of any size |
| `evaluate.py` | PSNR and SSIM on a folder of images, next to bicubic |
| `dense_iso_vit/` | Model, checkpoint loading, tiling and metrics, with tests in `tests/` |
| `results/` | Measured per-image scores |

## Development history

Built over 4 architecture versions (786K → 23.8M parameters). Along the way: diagnosed a spatial-compression
bottleneck (which led to the constant 16×16 token grid) and slow CPU-to-GPU data loading. No pretrained weights.
