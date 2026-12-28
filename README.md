# CWS-UIE

PyTorch implementation of CWS-UIE for underwater image enhancement. The model predicts an RGB residual using 770,547 trainable parameters.

- **Scene-conditioned color basis (SCCB)** uses 39 scene statistics to generate a color field from RGB values and channel interactions.
- **Haar wavelet feature fusion (HWFF)** uses overlapping windows in the second encoder stage and the bottleneck. The remaining stages use stride-two Haar analysis.
- **Gradient fitting and residual fusion (GFRF)** combines a local prediction with its signed residual.

[Model entry point](model.py) · [Network](full_model.py) · [Color features](color_basis.py) · [Upsampling](phase_kernel.py)

This source release includes the model, training and evaluation scripts, single-image inference, and filename splits. Images and trained checkpoints are excluded. To run inference, train a model below or supply a compatible CWS-UIE state dictionary.

## Installation

Use Python 3.11 and a matching pair of PyTorch and torchvision builds. The reported experiments used PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.6. For GPU training, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) first.

```bash
git clone https://github.com/lihengshi4-tech/CWS-UIE.git
cd CWS-UIE
python -m pip install -r requirements.txt
python verify_model.py
```

The verification script runs on CPU without data or checkpoints. It checks parameter count, output shape, gradient flow, and the alignment of stationary Haar features.

## Data

Obtain the paired UIEB or LSUI images from the dataset authors. Use the exact filenames in [UIEB.json](splits/UIEB.json) or [LSUI.json](splits/LSUI.json) for each split. Place each underwater image in `input` and its reference with the same filename in `GT`.

```text
data/
  UIEB/
    train/
      input/
      GT/
    val/
      input/
      GT/
    test/
      input/
      GT/
```

Use the same layout under `data/LSUI/`. The `--data` argument points to the directory containing the dataset folders. Only files listed in the selected split are read.

| Dataset | Train | Validation | Test | PSNR (dB) ↑ | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| UIEB | 712 | 89 | 89 | 24.288 | 0.91718 |
| LSUI | 3,423 | 428 | 428 | 30.498 | 0.93010 |

The table gives the paper's mean test results over seeds 7, 17 and 27. Each run uses the checkpoint with the highest validation PSNR. Exact results can vary with library versions, hardware and batch size.

## Training

```bash
python train.py --data data --dataset UIEB --seed 7
python train.py --data data --dataset LSUI --seed 7
```

Repeat with `--seed 17` and `--seed 27` for the three-run protocol. Training uses 256 × 256 bilinear resizing, paired flips and rotations, AdamW, an initial learning rate of 0.002, weight decay of 0.00001, cosine decay, batch size 24 and 100 epochs. The objective combines RGB and HVI Charbonnier losses, SSIM, VGG16 feature loss and a Sobel edge loss.

Training downloads the ImageNet VGG16 weights through torchvision on first use unless they are already cached. A CUDA GPU is recommended. Reduce `--batch` to fit smaller devices. Checkpoints are written to `output/<dataset>/seed<seed>/best_model.pth`. Use a different `--output` directory for a new run with the same seed.

## Evaluation

```bash
python evaluate.py output/UIEB/seed7/best_model.pth --dataset UIEB --data data --batch 24 --output output/uieb7.json
python evaluate.py output/LSUI/seed7/best_model.pth --dataset LSUI --data data --batch 24 --output output/lsui7.json
```

Use `--split val` to evaluate the validation set. The default split is `test`. The script computes per-image RGB PSNR and SSIM with a 5 × 5 SSIM window, then averages across images. Predictions are clipped to [0, 1] and evaluated before 8-bit conversion. Omit `--output` for console results only.

## Single-image inference

```bash
python inference.py output/UIEB/seed7/best_model.pth input.jpg enhanced.png
```

By default the script pads the right and bottom edges to multiples of four, then crops the output to the original dimensions. Add `--resize` to process and save a 256 × 256 image. Use `--device cpu` to force CPU execution.

## License and credits

Released under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for code provenance and acknowledgments.
