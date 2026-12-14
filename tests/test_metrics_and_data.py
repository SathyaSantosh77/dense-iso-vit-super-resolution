import torch
from PIL import Image

from dense_iso_vit.data import make_lr_hr_pair
from dense_iso_vit.metrics import psnr, ssim


def test_identical_images_have_ssim_one_and_high_psnr():
    x = torch.rand(1, 3, 32, 32)
    assert abs(ssim(x, x) - 1.0) < 1e-4
    assert psnr(x, x) > 70


def test_more_noise_means_lower_psnr():
    x = torch.rand(1, 3, 32, 32)
    assert psnr(x + 0.01, x) > psnr(x + 0.1, x)


def test_pair_from_a_large_image():
    lr, gt = make_lr_hr_pair(Image.new("RGB", (500, 400), "red"))
    assert gt.size == (256, 256) and lr.size == (64, 64)


def test_small_image_is_upscaled_before_cropping():
    lr, gt = make_lr_hr_pair(Image.new("L", (100, 60)))
    assert gt.size == (256, 256) and lr.size == (64, 64) and gt.mode == "RGB"
