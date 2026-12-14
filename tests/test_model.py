import torch

from dense_iso_vit.model import ImageSRTransformer


def test_output_is_four_times_the_input():
    model = ImageSRTransformer().eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 3, 256, 256)


def test_parameter_count_matches_the_readme():
    params = sum(p.numel() for p in ImageSRTransformer().parameters())
    assert 23.5e6 < params < 24.1e6          # README: 23.8M
