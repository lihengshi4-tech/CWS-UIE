# Third-party notices

## WWE-UIE

The starting implementation for parts of the encoder and decoder, paired data pipeline, training objective and RGB evaluation was distributed with [WWE-UIE](https://arxiv.org/abs/2511.16321) by Ching-Heng Cheng, Jen-Wei Lee, Chia-Ming Lee and Chih-Chung Hsu, under the [Apache License 2.0](LICENSE).

Changes in this repository include the CWS-UIE backbone and stationary Haar stages in `full_model.py`, split-based loading in `utils/dataset.py`, a consolidated training objective in `utils/loss_funcs.py`, and per-image reporting in `utils/metrics.py`. The training entry point has been rewritten for CWS-UIE.

## HVI color space

The HVI loss follows the RGB-to-HVI transformation from [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet). The fixed density exponent (0.3794581890106201) is the value of `trans.density_k` from the LOLv2 best-SSIM checkpoint used during training. Only the forward color transform is implemented here. No CIDNet network or weight file is distributed.

## Other resources

Training uses torchvision's ImageNet VGG16 features. Model weights and the UIEB and LSUI images remain subject to the terms of their respective providers. The repository includes only the split filenames for these datasets.
