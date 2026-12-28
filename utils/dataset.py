# Adapted for CWS-UIE. See THIRD_PARTY_NOTICES.md for sources and changes.
"""Paired UIEB and LSUI data with the published filename splits."""

import json
import random
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

SIZE = (256, 256)


class PairedImages(Dataset):
    def __init__(self, data, dataset, split):
        self.root = Path(data) / dataset / split
        self.training = split == "train"
        manifest = Path(__file__).resolve().parents[1] / "splits" / f"{dataset}.json"
        self.names = sorted(json.loads(manifest.read_text(encoding="utf-8"))[split])
        for folder in ("input", "GT"):
            for name in self.names:
                path = self.root / folder / name
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {split} image: {path}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.root / "input" / name) as image:
            x = image.convert("RGB")
        with Image.open(self.root / "GT" / name) as image:
            y = image.convert("RGB")
        if y.size != x.size:
            y = y.resize(x.size, Image.Resampling.BILINEAR)
        x, y = (im.resize(SIZE, Image.Resampling.BILINEAR) for im in (x, y))
        if self.training:
            # The original full-size crop sampled two zero offsets before augmentation.
            random.randrange(1)
            random.randrange(1)
            for operation in (ImageOps.flip, ImageOps.mirror):
                if random.random() < 0.5:
                    x, y = operation(x), operation(y)
            if random.random() < 0.5:
                angle = random.choice((90, 180, 270))
                x, y = x.rotate(angle), y.rotate(angle)
        return to_tensor(x), to_tensor(y), name
