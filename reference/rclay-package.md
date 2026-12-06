# rclay: Native Interface to the 'Clay' Earth-Observation Foundation Model

Native 'R' implementation of the 'Clay' v1.5 Earth-observation Vision
Transformer Masked Autoencoder ('ViT-MAE') with Dynamic One-For-All
('DOFA') wavelength-conditioned patch embeddings (Xiong et al. 2024
[doi:10.48550/arXiv.2403.15356](https://doi.org/10.48550/arXiv.2403.15356)
), powered directly by 'C++' 'LibTorch' via 'torch' and 'safetensors'
with zero 'Python' dependencies. Supports multispectral and Synthetic
Aperture Radar ('SAR') imagery across nine preconfigured satellite
sensors and arbitrary user-defined spectral bands, seamless 'terra'
raster and 'sf' vector integration, 'STAC' chip retrieval, metadata-free
embeddings that eliminate sun-synchronous 'UTC' longitude leakage,
cosine landscape similarity, and spatially calibrated Area of
Applicability ('AOA') diagnostics (Meyer and Pebesma 2021
[doi:10.1111/2041-210X.13650](https://doi.org/10.1111/2041-210X.13650)
).

## See also

Useful links:

- <https://huggingface.co/alrobles/clay-v1.5-safetensors>

## Author

**Maintainer**: Angel Robles-Fernandez <a.l.robles.fernandez@gmail.com>
\[copyright holder\]

Authors:

- Angel Robles-Fernandez <a.l.robles.fernandez@gmail.com> \[copyright
  holder\]
