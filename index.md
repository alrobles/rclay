# rclay

**Native R interface to the Clay v1.5 Earth-observation foundation model
— 100% Python-free ([torch](https://torch.mlverse.org/docs) C++
LibTorch + [safetensors](https://github.com/mlverse/safetensors)).**

- **Documentation & Python-vs-R Practical Guides:**
  <https://alrobles.github.io/rclay/>
- **Pretrained `.safetensors` Weights (`fp32` & `fp16`):**
  <https://huggingface.co/alrobles/clay-v1.5-safetensors>

`rclay` executes the **Clay v1.5** Vision Transformer Masked Autoencoder
(`ViT-MAE`) and its Dynamic One-For-All (`DOFA`) wavelength-conditioned
patch hypernetwork (`265` encoder tensors) directly in R on CPU, CUDA,
or Apple Silicon MPS — without `reticulate`, Conda, or Python —
achieving verified numerical parity against PyTorch `claymodel` v1.5
(`cosine similarity >= 0.9999999`, `max |delta| <= 2.56e-7`).

## Python (`claymodel`) vs. R (`rclay`) at a Glance

| Task | Python (`claymodel` + `stackstac` + `scipy`) | R (`rclay` native) |
|----|----|----|
| Runtime stack | Conda + PyTorch + Lightning + `einops` + `rasterio` | CRAN [torch](https://torch.mlverse.org/docs) + [safetensors](https://github.com/mlverse/safetensors) + [terra](https://rspatial.org/) |
| Load Clay v1.5 encoder | `Embedder(img_size=256, ckpt_path=...).clay_encoder` | `enc <- clay_load_encoder("v1.5")` (or `"v1.5-fp16"`) |
| Fetch UTM Sentinel-2 chip | ~35 lines (`pystac_client` + `pc.sign` + `WarpedVRT`) | `chip <- clay_fetch_chip(lon, lat, sensor = "sentinel-2-l2a")` |
| Pooled chip embeddings | Manual `metadata.yaml` z-score + `datacube` dict (~25 lines) | `emb <- clay_embed(chip, model = enc, metadata = "none")` |
| Dense `32x32` patch map | Manual token slice + `sklearn` PCA + `Affine` GeoTIFF | `pcs <- clay_embed_patches(chip, model = enc, n_pcs = 3L)` |
| Spatial CV & Meyer-Pebesma AOA | `KMeans` chord + `StandardScaler` + `cKDTree` (~30 lines) | `folds <- clay_spatial_folds(lon, lat); clay_aoa(emb, new_emb, folds = folds)` |

See the full [Python vs. R Side-by-Side Practical
Guide](https://alrobles.github.io/rclay/articles/python-to-r-comparison.html)
and the [Spatial Suitability & AOA Case
Study](https://alrobles.github.io/rclay/articles/ecological-case-study.html).

## Installation

``` r

# Install from GitHub
remotes::install_github("alrobles/rclay")

# Download C++ LibTorch backend once (CPU, CUDA, or MPS)
torch::install_torch()
```

## Quick Start

``` r

library(rclay)

# 1. Inspect the 9 preconfigured optical and radar sensors (plus arbitrary DOFA subsets)
clay_sensors()

# 2. Load official Clay v1.5 encoder (cached & SHA-256 verified in R_user_dir)
enc <- clay_load_encoder("v1.5") # or "v1.5-fp16" (594 MiB download)

# 3. Fetch a cloud-screened 256x256 Sentinel-2 L2A chip from Planetary Computer
chip <- clay_fetch_chip(-103.6583, 19.2431, sensor = "sentinel-2-l2a")

# 4. Extract leakage-free pooled embeddings (metadata = "none") & dense patch PCs
emb <- clay_embed(chip, model = enc, sensor = "sentinel-2-l2a", metadata = "none")
pcs <- clay_embed_patches(chip, model = enc, sensor = "sentinel-2-l2a", n_pcs = 3L)

as.matrix(emb)
terra::plotRGB(pcs, r = 1, g = 2, b = 3, stretch = "lin")
```

## Offline Reproducible Example (Zero Download)

[`clay_synthetic_encoder()`](https://alrobles.github.io/rclay/reference/clay_synthetic_encoder.md)
instantiates a compact `200 KB` encoder for testing, teaching, and CI
pipelines without downloading the `1.16 GiB` checkpoint:

``` r

library(rclay)

mini <- clay_synthetic_encoder()
r <- terra::rast(nrows = 32, ncols = 32, nlyr = 4, vals = runif(32 * 32 * 4, 200, 3000))
names(r) <- c("blue", "green", "red", "nir")

emb <- clay_embed(r, model = mini, sensor = "sentinel-2-l2a",
                  bands = c("blue", "green", "red", "nir"))
dim(emb)
```

## License

Apache License (\>= 2.0). Pretrained Clay v1.5 weights derive from the
[Clay Foundation](https://huggingface.co/made-with-clay/Clay) under
Apache-2.0.
