"""Invertible parameterization of the four subpixels in each PixelShuffle group.

Each coefficient multiplies one row of the same Haar convention as HWFF.
The inverse is applied to kernels, never to the spatial feature maps.
"""

import math

import torch
from torch import nn
from torch.nn.utils import parametrize


def _split(weight):
    if weight.ndim != 4 or weight.shape[0] % 4:
        raise ValueError("Expected [4*C_out, C_in, kH, kW] subpixel convolution weights.")
    return weight.unflatten(0, (-1, 4)).unbind(1)


def _join(a, b, c, d):
    return torch.stack((a, b, c, d), dim=1).flatten(0, 1)


class PhaseKernel(nn.Module):
    """Use a full-rank LL, LH, HL, HH basis with equal energy for LL and details combined.

    For equal uncorrelated update variances in coefficient space, each pixel
    receives variance 1/2 from LL and 3*(1/6) from the three difference bands.
    This normalizes the coordinates, without clipping or filtering the features.
    """

    def forward(self, bands):
        low, vertical, horizontal, diagonal = _split(bands)
        low = low / math.sqrt(2.0)
        vertical = vertical / math.sqrt(6.0)
        horizontal = horizontal / math.sqrt(6.0)
        diagonal = diagonal / math.sqrt(6.0)
        top, bottom = low - vertical, low + vertical
        left, right = horizontal - diagonal, horizontal + diagonal
        # PixelShuffle order is top-left, top-right, bottom-left, bottom-right.
        return _join(top - left, top + left, bottom - right, bottom + right)

    def right_inverse(self, pixels):
        a, b, c, d = _split(pixels)
        top, bottom = a + b, c + d
        dx_top, dx_bottom = b - a, d - c
        inv = math.sqrt(6.0) / 4.0
        return _join(
            (top + bottom) * (math.sqrt(2.0) / 4.0),
            (bottom - top) * inv,
            (dx_top + dx_bottom) * inv,
            (dx_bottom - dx_top) * inv,
        )


def _accept_pixel_weights(conv, state, prefix, metadata, strict, missing, unexpected, errors):
    old = prefix + "weight"
    new = prefix + "parametrizations.weight.original"
    if old in state:
        if new in state:
            raise RuntimeError("Ambiguous checkpoint with both pixel and band weights at " + prefix)
        state[new] = conv.parametrizations.weight[0].right_inverse(state.pop(old))


def parameterize_upsampler(upsampler):
    conv, shuffle = upsampler.body
    if (
        not isinstance(shuffle, nn.PixelShuffle)
        or shuffle.upscale_factor != 2
        or conv.bias is not None
    ):
        raise ValueError("Expected a bias-free Conv2d → PixelShuffle(2) path.")
    if parametrize.is_parametrized(conv, "weight"):
        raise ValueError("This upsampler is already parameterized.")
    # register_parametrization calls right_inverse on the existing kernel.
    # No new parameters, no random draws, identical effective initialization up to roundoff.
    parametrize.register_parametrization(conv, "weight", PhaseKernel())
    conv.register_load_state_dict_pre_hook(_accept_pixel_weights)
