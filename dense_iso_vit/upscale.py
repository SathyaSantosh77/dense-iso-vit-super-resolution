"""×4 upscaling of a whole image: the network works on 64×64 tiles, so the image is cut into overlapping
tiles, each tile is upscaled, and the results are blended where they overlap."""
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

TILE = 64
SCALE = 4


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Where tiles of size `tile` start so that they cover `length` pixels and overlap by at least `overlap`."""
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def blend_window(size: int, overlap: int) -> torch.Tensor:
    """[size, size] weights: 1 in the middle, falling towards the edges over `overlap` pixels, never 0."""
    ramp = torch.ones(size)
    if overlap:
        edge = (torch.arange(overlap) + 1) / (overlap + 1)
        ramp[:overlap] = edge
        ramp[-overlap:] = edge.flip(0)
    return ramp[:, None] * ramp[None, :]


@torch.no_grad()
def upscale_image(model, img: Image.Image, device: str = "cpu", batch_size: int = 16,
                  overlap: int = 16) -> Image.Image:
    """Upscale an RGB image ×4 with `model` (input 64×64 → output 256×256 per tile). Neighbouring tiles overlap by
    `overlap` input pixels and are blended where they meet, which hides the seams; overlap=0 is faster."""
    if not 0 <= overlap <= TILE // 2:
        raise ValueError(f"overlap must be between 0 and {TILE // 2}, not {overlap}")
    x = TF.to_tensor(img.convert("RGB")).unsqueeze(0)
    h, w = x.shape[-2:]
    # only an image smaller than one tile needs padding: the last tile is moved back to end at the border
    x = F.pad(x, (0, max(0, TILE - w), 0, max(0, TILE - h)), mode="replicate")
    corners = [(top, left) for top in tile_starts(x.shape[2], TILE, overlap)
               for left in tile_starts(x.shape[3], TILE, overlap)]
    size = TILE * SCALE
    window = blend_window(size, overlap * SCALE)
    total = torch.zeros(3, x.shape[2] * SCALE, x.shape[3] * SCALE)
    weight = torch.zeros(total.shape[1:])
    for i in range(0, len(corners), batch_size):
        batch = corners[i:i + batch_size]
        tiles = torch.cat([x[:, :, top:top + TILE, left:left + TILE] for top, left in batch]).to(device)
        outputs = model(tiles)
        for (top, left), output in zip(batch, outputs.float().clamp(0, 1).cpu()):
            area = slice(top * SCALE, top * SCALE + size), slice(left * SCALE, left * SCALE + size)
            total[(slice(None), *area)] += output * window
            weight[area] += window
    result = (total / weight)[:, :h * SCALE, :w * SCALE]
    return TF.to_pil_image((result * 255).round().to(torch.uint8))      # to_pil_image alone would round down
