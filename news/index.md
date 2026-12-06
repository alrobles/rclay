# Changelog

## rclay 0.1.0

- Initial release implementing the Clay v1.5 Vision Transformer Masked
  Autoencoder (`ViT-MAE`) inference encoder (`265` tensors) and Dynamic
  One-For-All (`DOFA`) wavelength-conditioned patch hypernetwork
  natively in R via [torch](https://torch.mlverse.org/docs) (`LibTorch`
  C++) and [safetensors](https://github.com/mlverse/safetensors), with
  zero Python runtime dependencies.
- Verified bit-level numerical parity (`cos > 0.999999`,
  `max |delta| < 1e-4` in `float32`) against upstream PyTorch
  `claymodel` v1.5 across `cls`, `mean`, and dense `(H/8, W/8, 1024)`
  spatial patch embeddings.
- Bundled preconfigured spectral specifications for nine satellite and
  aerial platforms (`sentinel-2-l2a`, `sentinel-1-rtc`,
  `landsat-c2l2-sr`, `landsat-c2l1`, `naip`, `linz`, `modis`,
  `planetscope-sr`, and `satellogic-MSI-L1D`) plus arbitrary
  user-defined DOFA wavelength subsets.
- Added [terra](https://rspatial.org/) and
  [sf](https://r-spatial.github.io/sf/) integration
  ([`clay_prepare_tensor()`](https://alrobles.github.io/rclay/reference/clay_prepare_tensor.md),
  [`clay_embed()`](https://alrobles.github.io/rclay/reference/clay_embed.md),
  [`clay_embed_patches()`](https://alrobles.github.io/rclay/reference/clay_embed_patches.md)),
  Planetary Computer STAC chip fetching
  ([`clay_fetch_chip()`](https://alrobles.github.io/rclay/reference/clay_fetch_chip.md),
  [`clay_fetch_chips()`](https://alrobles.github.io/rclay/reference/clay_fetch_chips.md)),
  metadata-free default inference (`metadata = "none"`), unit-sphere
  spatial fold blocking
  ([`clay_chord_coords()`](https://alrobles.github.io/rclay/reference/clay_chord_coords.md),
  [`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md)),
  cosine similarity
  ([`clay_cosine_similarity()`](https://alrobles.github.io/rclay/reference/clay_cosine_similarity.md)),
  and Meyer and Pebesma (2021) Area of Applicability
  ([`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md)).
