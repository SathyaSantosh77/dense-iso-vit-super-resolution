"""Measure PSNR and SSIM on a folder of images, next to plain bicubic upscaling.

Usage:
    python evaluate.py path/to/images/ [--output results/scores.csv]

Each image is shrunk ×4 bicubically, upscaled back and compared with the original, over the whole image in RGB. Both
methods see exactly the same pixels, so the difference between them is the fair number to read.
"""
import argparse
import csv
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from dense_iso_vit.inference import load_model
from dense_iso_vit.metrics import psnr, ssim
from dense_iso_vit.upscale import upscale_image

SCALE = 4
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def shrink(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """(small, original): the original is cropped so that its sides divide by 4, then shrunk ×4."""
    width, height = (side // SCALE * SCALE for side in image.size)
    original = image.convert("RGB").crop((0, 0, width, height))
    return original.resize((width // SCALE, height // SCALE), Image.BICUBIC), original


def evaluate_image(model, image: Image.Image, device: str = "cpu") -> dict:
    small, original = shrink(image)
    target = TF.to_tensor(original).unsqueeze(0)
    scores = {}
    for name, result in (("model", upscale_image(model, small, device=device)),
                         ("bicubic", small.resize(original.size, Image.BICUBIC))):
        x = TF.to_tensor(result).unsqueeze(0)
        scores[f"{name}_psnr"], scores[f"{name}_ssim"] = psnr(x, target).item(), ssim(x, target)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder of full-size images")
    parser.add_argument("--output", help="also write the per-image numbers to this CSV file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise SystemExit(f"No images in {args.folder}")
    model, _ = load_model(device=args.device)
    rows = []
    for path in paths:
        with Image.open(path) as image:
            rows.append({"image": path.name, **evaluate_image(model, image, args.device)})
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: v if k == "image" else round(v, 4) for k, v in row.items()} for row in rows)
    mean = {k: sum(row[k] for row in rows) / len(rows) for k in rows[0] if k != "image"}
    print(f"{len(rows)} images")
    print(f"model    PSNR {mean['model_psnr']:.2f} dB  SSIM {mean['model_ssim']:.4f}")
    print(f"bicubic  PSNR {mean['bicubic_psnr']:.2f} dB  SSIM {mean['bicubic_ssim']:.4f}")


if __name__ == "__main__":
    main()
