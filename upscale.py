"""Upscale an image ×4 with Dense-Iso-ViT.

Usage:
    python upscale.py input.png output.png [--device cuda]
"""
import argparse

import torch
from PIL import Image, ImageOps

from dense_iso_vit.inference import load_model
from dense_iso_vit.upscale import upscale_image


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="image to upscale")
    parser.add_argument("output", help="where to save the ×4 result")
    parser.add_argument("--overlap", type=int, default=16,
                        help="input pixels shared by neighbouring tiles; 0 is faster but can show seams")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    model, _ = load_model(device=args.device)
    image = ImageOps.exif_transpose(Image.open(args.input))     # phone photos store their rotation separately
    result = upscale_image(model, image, device=args.device, overlap=args.overlap)
    result.save(args.output)
    print(f"{image.size[0]}×{image.size[1]} → {result.size[0]}×{result.size[1]}: saved {args.output}")


if __name__ == "__main__":
    main()
