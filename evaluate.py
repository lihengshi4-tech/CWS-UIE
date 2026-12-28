"""Evaluate CWS-UIE on a paired validation or test split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import load_model
from utils.dataset import PairedImages
from utils.metrics import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=["UIEB", "LSUI"], default="UIEB")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    net = load_model(args.checkpoint, args.device)
    pairs = PairedImages(args.data, args.dataset, args.split)
    report = measure(net, DataLoader(pairs, batch_size=args.batch), args.device)
    print(args.dataset, args.split, len(pairs), report["mean"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
