import torch
from PIL import Image

from dense_iso_vit.model import ImageSRTransformer
from dense_iso_vit.upscale import upscale_image


def test_any_size_is_upscaled_exactly_four_times():
    model = ImageSRTransformer().eval()
    out = upscale_image(model, Image.new("RGB", (70, 50), "blue"))
    assert out.size == (280, 200)


class Nearest(torch.nn.Module):
    """Stand-in model: nearest-neighbour ×4, so tile placement can be checked exactly."""
    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")


def test_tiles_are_stitched_in_the_right_places():
    img = Image.new("RGB", (128, 64))
    img.paste((255, 0, 0), (0, 0, 64, 64))       # left tile red, right tile black
    out = upscale_image(Nearest(), img)
    assert out.getpixel((10, 10)) == (255, 0, 0)
    assert out.getpixel((300, 10)) == (0, 0, 0)
