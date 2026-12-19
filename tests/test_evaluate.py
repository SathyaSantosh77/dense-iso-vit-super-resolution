import torch
from PIL import Image

from evaluate import evaluate_image, shrink


class Bicubic(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)


def test_the_original_is_cropped_to_a_multiple_of_four():
    small, original = shrink(Image.new("RGB", (510, 339)))
    assert original.size == (508, 336) and small.size == (127, 84)


def test_a_flat_image_is_restored_perfectly_by_both_methods():
    scores = evaluate_image(Bicubic(), Image.new("RGB", (300, 280), (90, 120, 30)))
    assert scores["model_psnr"] > 60 and scores["bicubic_psnr"] > 60
    assert scores["model_ssim"] > 0.999
