"""Scene-conditioned cross-channel color features for the CWS-UIE encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def scene_support(rgb, pooled):
    """18 values per image, 3 relative contrasts + 3 texture pairs + 3 chromaticities, mean/std."""
    h, w = rgb.shape[-2:]
    size = pooled.shape[-2:]
    light = pooled.mean(1, keepdim=True)
    chroma = (pooled - light) / (light + 1 / 16)
    var = F.adaptive_avg_pool2d(rgb.square(), size) - pooled.square()
    relative = (var.clamp_min(0) + 0.01**2).sqrt() / (pooled + 1 / 16)
    fine = F.adaptive_avg_pool2d(rgb, (min(64, h), min(64, w)))
    residual = fine - F.interpolate(pooled, size=fine.shape[-2:], mode="nearest")
    r, g, b = residual.chunk(3, 1)
    moments = F.adaptive_avg_pool2d(torch.cat((residual.square(), r * g, r * b, g * b), 1), size)
    power, cross = moments.chunk(2, 1)
    u, v, w = (power + 0.01**2).sqrt().chunk(3, 1)
    corr = cross / torch.cat((u * v, u * w, v * w), 1)
    features = torch.cat((relative, corr, chroma), dim=1)
    spread, center = torch.std_mean(features, dim=(-2, -1), correction=0)
    return torch.cat((center, spread), 1)


class SceneInput(nn.Linear):
    """Keep all 21 original statistics and project new observations before the same SiLU."""

    def __init__(self):
        super().__init__(21, 16)
        with torch.random.fork_rng(devices=[]):
            self.support = nn.Linear(18, 16, bias=False)
            nn.init.zeros_(self.support.weight)

    def forward(self, descriptor):
        return super().forward(descriptor[:, :21]) + self.support(descriptor[:, 21:])


class ColorBasisPrior(nn.Module):
    """RGB in [0,1] -> a bounded additive field in first-layer feature units."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.condition = nn.Sequential(SceneInput(), nn.SiLU(), nn.Linear(16, 7 * channels))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    @staticmethod
    def describe(rgb):
        height, width = rgb.shape[-2:]
        pooled = F.adaptive_avg_pool2d(rgb, (min(16, height), min(16, width)))
        small = pooled.flatten(2)
        mean = small.mean(-1, keepdim=True)
        centered = small - mean
        covariance = torch.bmm(centered, centered.transpose(1, 2)) / small.shape[-1]
        moments = torch.stack(
            (
                covariance[:, 0, 0],
                covariance[:, 1, 1],
                covariance[:, 2, 2],
                covariance[:, 0, 1],
                covariance[:, 0, 2],
                covariance[:, 1, 2],
            ),
            dim=1,
        )
        # Soft channel endpoints distinguish a weak channel from a dim scene.
        low = (small * (-10 * small).softmax(-1)).sum(-1)
        high = (small * (10 * small).softmax(-1)).sum(-1)
        # Estimate per-channel variation at two scales. Neither changes the input image.
        smooth = F.avg_pool2d(rgb, 3, stride=1, padding=1, count_include_pad=False)
        fine = (rgb - smooth).abs().mean((-2, -1))
        mid = F.adaptive_avg_pool2d(rgb, (min(64, height), min(64, width)))
        blocks = F.interpolate(pooled, size=mid.shape[-2:], mode="nearest")
        regional = (mid - blocks).abs().mean((-2, -1))
        base = torch.cat((mean.squeeze(-1), 4 * moments, low, high, 16 * fine, 4 * regional), dim=1)
        return torch.cat((base, scene_support(rgb, pooled)), dim=1)

    def forward(self, rgb):
        batch, _, height, width = rgb.shape
        descriptor = self.describe(rgb)
        coefficients = self.condition(descriptor).reshape(batch, self.channels, 7).tanh() / 14

        r, g, b = rgb.unbind(1)
        products = torch.stack((r * g, r * b, g * b), dim=1)
        epsilon = 1 / 32
        mixed = (products + epsilon**2).sqrt() - epsilon
        basis = torch.cat((rgb, mixed), dim=1).flatten(2)
        field = torch.baddbmm(coefficients[:, :, 6:], coefficients[:, :, :6], basis)
        return field.reshape(batch, self.channels, height, width)


class ColorSkipFusion(nn.Module):
    """Reweight the coarse part of the last skip, leaving the original sum intact at init."""

    def __init__(self, channels):
        super().__init__()
        self.balance = nn.Sequential(
            nn.Conv2d(3 * channels, 16, 1), nn.SiLU(), nn.Conv2d(16, channels, 1)
        )
        nn.init.zeros_(self.balance[-1].weight)
        nn.init.zeros_(self.balance[-1].bias)

    def forward(self, skip, decoded, field):
        size = tuple(min(16, length) for length in skip.shape[-2:])
        shallow, deep, color = (F.adaptive_avg_pool2d(t, size) for t in (skip, decoded, field))
        # Scale inputs according to the activation ranges of the trained ColorBasis.
        context = torch.cat((4 * shallow, 4 * deep, 16 * color), dim=1)
        weight = 0.25 * self.balance(context).tanh()
        change = weight * (shallow - deep)
        adjustment = F.interpolate(
            change, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return decoded + skip + adjustment
