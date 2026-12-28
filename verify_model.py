"""Check model size, stationary Haar analysis and gradient flow."""

import json

import torch

from full_model import WaveletEnhanceBlock
from model import CWSUIE


def test_dense():
    block = WaveletEnhanceBlock(8, stationary=True).double()
    decimated = WaveletEnhanceBlock(8).double()
    decimated.load_state_dict(block.state_dict())
    x = torch.randn(2, 8, 40, 48, dtype=torch.float64, requires_grad=True)
    dense = block(x)
    shifts = [(0, 0), (0, 1), (1, 0), (1, 1)]
    refs = [decimated(x.roll(s, (-2, -1))).roll((-s[0], -s[1]), (-2, -1)) for s in shifts]
    reference = torch.stack(refs).mean(0)
    crop = lambda t: t[:, :, 6:-6, 6:-6]
    err = (crop(dense) - crop(reference)).abs().max().item()
    assert err < 1e-12, err
    aligned = block(x.roll(1, -1)).roll(-1, -1)
    equivariance = (crop(dense) - crop(aligned)).abs().max().item()
    assert equivariance < 1e-12
    dense.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    return {"interior_max_error": err, "shift_max_error": equivariance}


def check(seed):
    torch.manual_seed(seed)
    model = CWSUIE()
    total = sum(p.numel() for p in model.parameters())
    assert total == 770547
    dense = [
        n for n, m in model.named_modules() if isinstance(m, WaveletEnhanceBlock) and m.stationary
    ]
    assert dense == ["encoder2.fwawb", "bottleneck.fwawb"]
    with torch.no_grad():
        x = torch.rand(1, 3, 256, 256)
        assert model(x).shape == x.shape
    x = torch.rand(2, 3, 48, 64, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.square().mean().backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    for block in (model.encoder2, model.bottleneck):
        grad = block.fwawb.fuse.weight.grad.unflatten(1, (-1, 4))
        assert (grad.abs().sum((0, 1, 3, 4)) > 0).all()
    return {"seed": seed, "parameters": total, "gradients": True, "stationary": dense}


if __name__ == "__main__":
    print(json.dumps({"algebra": test_dense(), "seeds": [check(s) for s in (7, 17, 27)]}, indent=2))
