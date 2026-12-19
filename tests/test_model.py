import pytest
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


def test_other_input_sizes_work():
    """The gated feed-forward layers used to assume a 16×16 token grid whatever img_size was."""
    model = ImageSRTransformer(embed_dims=(24, 32), num_heads=(2, 2), depths=(1, 1), img_size=32).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 3, 32, 32)).shape == (1, 3, 128, 128)


def test_a_patch_size_the_head_cannot_undo_is_refused():
    with pytest.raises(ValueError, match="patch_size must be 4"):
        ImageSRTransformer(patch_size=8)
