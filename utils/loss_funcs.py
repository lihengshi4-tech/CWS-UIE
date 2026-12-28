"""CWS-UIE training objective. Adapted losses are documented in THIRD_PARTY_NOTICES.md."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import VGG16_Weights, vgg16


def hvi(rgb):
    """Convert bounded RGB to HVI using the fixed density from the training setup."""
    eps = 1e-8
    r, g, b = rgb.unbind(1)
    value = rgb.max(dim=1).values
    delta = value - rgb.min(dim=1).values
    denom = delta + eps
    # Match the R, G, B tie-breaking order in the original transform.
    sector = torch.where(
        r == value,
        ((g - b) / denom) % 6,
        torch.where(g == value, 2 + (b - r) / denom, 4 + (r - g) / denom),
    )
    hue = torch.where(delta == 0, 0.0, sector) / 6.0
    saturation = torch.where(value == 0, 0.0, delta / (value + eps))
    density = rgb.new_tensor([0.3794581890106201])
    radius = ((value * 0.5 * math.pi).sin() + eps).pow(density) * saturation
    angle = 2 * math.pi * hue
    return torch.stack((radius * angle.cos(), radius * angle.sin(), value), dim=1)


def charbonnier(x, y):
    return ((x - y).square() + 1e-6).sqrt().mean()


class EnhancementLoss(nn.Module):
    def __init__(self):
        super().__init__()
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        self.features = features.eval().requires_grad_(False)
        kernel = torch.tensor([math.exp(-(i**2) / (2 * 1.5**2)) for i in range(-2, 3)])
        kernel = kernel / kernel.sum()
        self.register_buffer("window", torch.outer(kernel, kernel).repeat(3, 1, 1, 1))
        dx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]])
        self.register_buffer("dx", dx.repeat(3, 1, 1, 1))
        self.register_buffer("dy", dx.T.repeat(3, 1, 1, 1))

    def edges(self, x):
        gx = F.conv2d(x, self.dx, padding=1, groups=3)
        gy = F.conv2d(x, self.dy, padding=1, groups=3)
        return (gx.square() + gy.square() + 1e-6).sqrt()

    def perceptual(self, x, y):
        losses = []
        for i, layer in enumerate(self.features):
            x, y = layer(x), layer(y)
            if i in (3, 8, 15):
                losses.append(F.mse_loss(x, y))
        return sum(losses) / len(losses)

    def ssim_loss(self, x, y):
        def mean(t):
            return F.conv2d(t, self.window, groups=3)

        # Training uses the raw prediction to establish the SSIM dynamic range.
        span = (255 if x.max() > 128 else 1) + int(x.min() < -0.5)
        c1, c2 = (0.01 * span) ** 2, (0.03 * span) ** 2
        a, b = mean(x), mean(y)
        vx, vy = mean(x * x) - a * a, mean(y * y) - b * b
        cov = mean(x * y) - a * b
        numerator = (2 * a * b + c1) * (2 * cov + c2 + 1e-8)
        denominator = (a * a + b * b + c1) * (vx + vy + c2 + 1e-8)
        return 1 - (numerator / denominator).mean()

    def forward(self, pred, target):
        return (
            charbonnier(pred, target)
            + 0.5 * charbonnier(hvi(pred.clamp(0, 1)), hvi(target))
            + 0.1 * self.ssim_loss(pred, target)
            + 0.1 * self.perceptual(pred, target)
            + 0.1 * F.mse_loss(self.edges(pred), self.edges(target))
        )
