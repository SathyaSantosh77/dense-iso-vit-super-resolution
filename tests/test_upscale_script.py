import torch
from PIL import Image

import upscale


class Nearest(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")


def test_a_rotated_phone_photo_comes_out_upright(tmp_path, monkeypatch):
    monkeypatch.setattr(upscale, "load_model", lambda device: (Nearest(), {}))
    exif = Image.Exif()
    exif[0x0112] = 6                                  # "rotate 90° to display"
    Image.new("RGB", (80, 64)).save(tmp_path / "photo.jpg", exif=exif)
    upscale.main([str(tmp_path / "photo.jpg"), str(tmp_path / "out.png"), "--device", "cpu"])
    assert Image.open(tmp_path / "out.png").size == (64 * 4, 80 * 4)
