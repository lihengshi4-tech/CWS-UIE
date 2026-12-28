# Adapted for CWS-UIE. See THIRD_PARTY_NOTICES.md for sources and changes.
"""Per-image RGB metrics for validation and testing."""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@torch.inference_mode()
def measure(model, loader, device):
    model.eval()
    rows = []
    for inputs, targets, names in loader:
        prediction = model(inputs.to(device))
        if not torch.isfinite(prediction).all():
            raise ValueError("Non-finite prediction")
        outputs = prediction.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        references = targets.permute(0, 2, 3, 1).numpy()
        for name, pred, ref in zip(names, outputs, references):
            rows.append(
                {
                    "image": name,
                    "PSNR": float(peak_signal_noise_ratio(ref, pred, data_range=1.0)),
                    "SSIM": float(
                        structural_similarity(
                            ref, pred, data_range=1.0, channel_axis=-1, win_size=5
                        )
                    ),
                }
            )
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("PSNR", "SSIM")}
    return {"mean": means, "images": rows}
