"""Turning any input picture into the (low-resolution, ground-truth) pair the demo evaluates on."""
from PIL import Image

HR_SIZE = 256   # ground-truth crop the model is evaluated against
SCALE = 4       # super-resolution factor; the model input is HR_SIZE // SCALE = 64 pixels


def make_lr_hr_pair(img: Image.Image, hr_size: int = HR_SIZE, scale: int = SCALE):
    """Return (lr, gt): gt is the centre hr_size×hr_size crop (the image is upscaled first if it is smaller),
    lr is gt downscaled bicubically by `scale`. Both are RGB PIL images."""
    img = img.convert("RGB")
    w, h = img.size
    if w < hr_size or h < hr_size:
        factor = max(hr_size / w, hr_size / h)
        img = img.resize((max(hr_size, round(w * factor)), max(hr_size, round(h * factor))), Image.BICUBIC)
        w, h = img.size
    left, top = (w - hr_size) // 2, (h - hr_size) // 2
    gt = img.crop((left, top, left + hr_size, top + hr_size))
    lr = gt.resize((hr_size // scale, hr_size // scale), Image.BICUBIC)
    return lr, gt
