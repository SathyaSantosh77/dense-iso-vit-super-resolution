"""×4 upscaling of a whole image: the network works on 64×64 tiles, so the image is cut into tiles,
each tile is upscaled, and the results are stitched back together."""
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

TILE = 64
SCALE = 4


@torch.no_grad()
def upscale_image(model, img: Image.Image, device: str = "cpu", batch_size: int = 16) -> Image.Image:
    """Upscale an RGB image ×4 with `model` (input 64×64 → output 256×256 per tile)."""
    x = TF.to_tensor(img.convert("RGB")).unsqueeze(0)
    _, _, h, w = x.shape
    pad_h, pad_w = (-h) % TILE, (-w) % TILE
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    rows, cols = x.shape[2] // TILE, x.shape[3] // TILE
    tiles = x.unfold(2, TILE, TILE).unfold(3, TILE, TILE)          # [1, 3, rows, cols, 64, 64]
    tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, TILE, TILE)
    outputs = [model(tiles[i:i + batch_size].to(device)).float().clamp(0, 1).cpu()
               for i in range(0, tiles.shape[0], batch_size)]
    out = torch.cat(outputs)                                         # [rows*cols, 3, 256, 256]
    size = TILE * SCALE
    out = out.reshape(rows, cols, 3, size, size).permute(2, 0, 3, 1, 4).reshape(3, rows * size, cols * size)
    out = out[:, : h * SCALE, : w * SCALE]
    return TF.to_pil_image(out)
