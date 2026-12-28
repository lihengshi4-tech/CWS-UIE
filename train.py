# Adapted for CWS-UIE. See THIRD_PARTY_NOTICES.md for sources and changes.
"""Train CWS-UIE on paired UIEB or LSUI images and select by validation PSNR."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import CWSUIE
from utils.dataset import PairedImages
from utils.loss_funcs import EnhancementLoss
from utils.metrics import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=["UIEB", "LSUI"], default="UIEB")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.workers < 0:
        parser.error("Epochs and batch size must be positive. Workers must be nonnegative.")
    out = args.output / args.dataset / f"seed{args.seed}" / "best_model.pth"
    if out.exists():
        parser.error(f"{out} exists. Choose a different --output directory.")
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    train = PairedImages(args.data, args.dataset, "train")
    val = PairedImages(args.data, args.dataset, "val")
    loader_args = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    batches = DataLoader(train, shuffle=True, **loader_args)
    validation = DataLoader(val, shuffle=False, **loader_args)
    model = CWSUIE().to(device)
    # Preserve the sampler's CPU RNG stream after removing the auxiliary
    # network. Initializing it originally consumed 1,973,484 uniform draws.
    torch.rand(1_973_484, device="cpu")
    criterion = EnhancementLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=args.lr * 1e-4
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loop = tqdm(batches, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y, _ in loop:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())
        scores = measure(model, validation, device)["mean"]
        print(f"Validation PSNR {scores['PSNR']:.4f} dB, SSIM {scores['SSIM']:.5f}")
        if scores["PSNR"] > best:
            best = scores["PSNR"]
            torch.save(model.state_dict(), out)
        scheduler.step()
    print(f"Best validation PSNR {best:.4f} dB. Saved {out}")


if __name__ == "__main__":
    main()
