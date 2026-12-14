"""Upscale an image ×4 with Dense-Iso-ViT.

Usage:
    python upscale.py input.png output.png [--device cuda]
"""
import argparse

import torch
from PIL import Image

from dense_iso_vit.inference import load_model
from dense_iso_vit.upscale import upscale_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="image to upscale")
    parser.add_argument("output", help="where to save the ×4 result")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, _ = load_model(device=args.device)
    image = Image.open(args.input)
    result = upscale_image(model, image, device=args.device)
    result.save(args.output)
    print(f"{image.size[0]}×{image.size[1]} → {result.size[0]}×{result.size[1]}: saved {args.output}")


if __name__ == "__main__":
    main()
