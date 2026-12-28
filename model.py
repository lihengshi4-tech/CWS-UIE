"""CWS-UIE with stationary Haar analysis in the second encoder and bottleneck."""

import math

import torch

from full_model import Backbone
from phase_kernel import parameterize_upsampler


@torch.no_grad()
def initialize_rgb_stem(conv):
    """Equalize constant-color gain while preserving spatial contrast filters."""
    w = conv.weight
    cout, cin, h, width = w.shape
    if cout < cin or conv.groups != 1 or conv.bias is None:
        raise ValueError("Expected the dense CWS RGB stem with at least 3 features.")
    # For default Conv2d init, var(sum of a kernel) = 1/(3*cin).
    # The polar factor keeps the random orientation closest to the original DC map.
    dc = w.sum(dim=(-2, -1))
    u, _, vh = torch.linalg.svd(dc.float(), full_matrices=False)
    target = (math.sqrt(cout / (3 * cin)) * (u @ vh)).to(w.dtype)
    w.add_(((target - dc) / (h * width))[:, :, None, None])
    # Only center the initial response to neutral grey. Do not remove image means.
    conv.bias.copy_(-0.5 * w.sum(dim=(1, 2, 3)))


@torch.no_grad()
def initialize_residual_head(conv):
    # Nonzero weights retain gradient flow to all upstream paths on the first step.
    conv.weight.mul_(0.1)
    conv.bias.zero_()


class CWSUIE(Backbone):
    """Enhance RGB tensors with height and width divisible by four."""

    def __init__(self, in_channels=3, feature_channels=32):
        super().__init__(in_channels, feature_channels)
        initialize_rgb_stem(self.first)
        initialize_residual_head(self.out)
        parameterize_upsampler(self.up1)
        parameterize_upsampler(self.up2)


def load_model(checkpoint, device):
    """Load a plain CWS-UIE state dict with strict shape and key checks."""
    model = CWSUIE()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
