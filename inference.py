"""Enhance one image using a CWS-UIE state dictionary."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor

from model import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resize", action="store_true", help="Use the 256 x 256 benchmark resolution"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to avoid overwriting an image.")
    model = load_model(args.checkpoint, args.device)
    with Image.open(args.input) as source:
        rgb = source.convert("RGB")
    if args.resize:
        rgb = rgb.resize((256, 256), Image.Resampling.BILINEAR)
    x = to_tensor(rgb).unsqueeze(0).to(args.device)
    h, w = x.shape[-2:]
    padded = F.pad(x, (0, -w % 4, 0, -h % 4), mode="replicate")
    y = model(padded)[0, :, :h, :w]
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite prediction")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pixels = (255 * y.clamp(0, 1)).round().byte().cpu()
    to_pil_image(pixels).save(args.output)


if __name__ == "__main__":
    main()
