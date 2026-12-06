# Getting Started with rclay: Python-Free Clay v1.5 Embeddings in R

## Overview

`rclay` provides a native R interface to the **Clay v1.5**
Earth-observation foundation model (`ViT-MAE` + Dynamic One-For-All
`DOFA` wavelength hypernetwork). Because `rclay` links directly to C++
`LibTorch` via [torch](https://torch.mlverse.org/docs) and loads weights
from [safetensors](https://github.com/mlverse/safetensors), inference
runs natively on CPU, CUDA, or Apple Silicon MPS with **zero Python,
`reticulate`, or Conda dependencies**.

## 1. Exploring Preconfigured Sensors and DOFA Subsets

`rclay` ships with official band wavelengths and normalization constants
for nine optical and Synthetic Aperture Radar (`SAR`) platforms:

``` r

library(rclay)

clay_sensors()
#>               sensor n_bands   gsd is_sar
#> 1     sentinel-2-l2a      10  10.0  FALSE
#> 2     planetscope-sr       8   5.0  FALSE
#> 3       landsat-c2l1       6  30.0  FALSE
#> 4    landsat-c2l2-sr       6  30.0  FALSE
#> 5               naip       4   1.0  FALSE
#> 6               linz       3   0.5  FALSE
#> 7     sentinel-1-rtc       2  10.0   TRUE
#> 8              modis       7 500.0  FALSE
#> 9 satellogic-MSI-L1D       4   1.0  FALSE
#>                                                                                              bands
#> 1                       blue, green, red, rededge1, rededge2, rededge3, nir, nir08, swir16, swir22
#> 2                                    coastal_blue, blue, green_i, green, yellow, red, rededge, nir
#> 3                                                          red, green, blue, nir08, swir16, swir22
#> 4                                                          red, green, blue, nir08, swir16, swir22
#> 5                                                                            red, green, blue, nir
#> 6                                                                                 red, green, blue
#> 7                                                                                           vv, vh
#> 8 sur_refl_b01, sur_refl_b02, sur_refl_b03, sur_refl_b04, sur_refl_b05, sur_refl_b06, sur_refl_b07
#> 9                                                                            red, green, blue, nir
```

Because Clay v1.5 synthesizes convolutional patch kernels dynamically
from central wavelengths (`DOFA`), you can pass any subset or ordering
of spectral bands without changing model checkpoints:

``` r

clay_sensor_spec("sentinel-2-l2a", bands = c("blue", "green", "red", "nir"))
#> $sensor
#> [1] "sentinel-2-l2a"
#> 
#> $band_names
#> [1] "blue"  "green" "red"   "nir"  
#> 
#> $band_order
#> [1] "blue"  "green" "red"   "nir"  
#> 
#> $n_bands
#> [1] 4
#> 
#> $gsd
#> [1] 10
#> 
#> $mean
#>  blue green   red   nir 
#>  1105  1355  1552  2743 
#> 
#> $std
#>  blue green   red   nir 
#>  1809  1757  1888  1742 
#> 
#> $wavelength
#>  blue green   red   nir 
#> 0.493 0.560 0.665 0.842 
#> 
#> $is_sar
#> [1] FALSE
#> 
#> $rgb_indices
#> [1] 3 2 1
```

## 2. Extracting Pooled and Dense Patch Embeddings from `terra::SpatRaster`

For fast, offline workflows and unit tests,
[`clay_synthetic_encoder()`](https://alrobles.github.io/rclay/reference/clay_synthetic_encoder.md)
creates a tiny, randomly initialized Clay encoder
(`dim = 32, depth = 2`). In production, replace it with
`clay_load_encoder("v1.5")` (which downloads and verifies the `SHA-256`
checksum of the official Clay v1.5 `.safetensors` weights inside
`tools::R_user_dir("rclay", which = "cache")`).

``` r

enc <- clay_synthetic_encoder()

# Create a synthetic 4-band (RGB + NIR) 32x32 SpatRaster
set.seed(42)
r <- terra::rast(
  nrows = 32, ncols = 32, nlyr = 4,
  xmin = 640000, xmax = 640320, ymin = 2128000, ymax = 2128320,
  crs = "EPSG:32613",
  vals = runif(32 * 32 * 4, min = 200, max = 3000)
)
names(r) <- c("blue", "green", "red", "nir")

# Default metadata = "none" zeroes UTC time and lat/lon encodings,
# preventing sun-synchronous orbital longitude leakage in ecological models
emb <- clay_embed(
  r,
  model = enc,
  sensor = "sentinel-2-l2a",
  bands = c("blue", "green", "red", "nir"),
  metadata = "none"
)
print(emb)
#> Clay embeddings object (clay_embeddings)
#>   chips:           1
#>   embedding dim:   32
#>   poolings:        mean, cls
#>   sensor:          sentinel-2-l2a
#>   gsd:             10 m/px
#>   metadata mode:   none
dim(as.matrix(emb))
#> [1]  1 32
```

To map within-scene heterogeneity without spatial pooling,
[`clay_embed_patches()`](https://alrobles.github.io/rclay/reference/clay_embed_patches.md)
returns a
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
at `8 x 8` pixel patch resolution (`(H/8) x (W/8)`), optionally
projected onto its leading principal components:

``` r

patch_pcs <- clay_embed_patches(
  r,
  model = enc,
  sensor = "sentinel-2-l2a",
  bands = c("blue", "green", "red", "nir"),
  n_pcs = 3L
)
patch_pcs
#> class       : SpatRaster
#> size        : 4, 4, 3  (nrow, ncol, nlyr)
#> resolution  : 80, 80  (x, y)
#> extent      : 640000, 640320, 2128000, 2128320  (xmin, xmax, ymin, ymax)
#> coord. ref. : WGS 84 / UTM zone 13N (EPSG:32613)
#> source(s)   : memory
#> names       : clay_pc_01, clay_pc_02, clay_pc_03
#> min values  :  -2.982762,  -3.168843,  -1.847672
#> max values  :   2.914678,   2.049527,   2.379504
```

## 3. Production Sentinel-2 STAC Retrieval and Clay v1.5 Inference

When connected to the internet with
[rstac](https://brazil-data-cube.github.io/rstac/) installed and Clay
v1.5 weights cached, fetching a cloud-screened UTM Sentinel-2 L2A chip
and computing 1024-dimensional embeddings takes three calls:

``` r

# 1. Load official Clay v1.5 encoder ("v1.5" fp32 or "v1.5-fp16" half precision)
enc_v15 <- clay_load_encoder(weights = "v1.5")

# 2. Fetch a 256x256 (2.56 x 2.56 km at 10 m) Sentinel-2 chip from Planetary Computer
chip <- clay_fetch_chip(
  lon = -103.6583, lat = 19.2431,
  sensor = "sentinel-2-l2a",
  datetime = "2024-01-01/2025-07-01",
  chip_size = 256L
)

# 3. Extract 1024-D mean and CLS embeddings
chip_emb <- clay_embed(chip, model = enc_v15, sensor = "sentinel-2-l2a", metadata = "none")
```

## 4. Spatially Calibrated Area of Applicability (AOA) and Cosine Similarity

Downstream ecological and biogeographical models require explicit
extrapolation diagnostics in embedding space.
[`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md),
[`clay_cosine_similarity()`](https://alrobles.github.io/rclay/reference/clay_cosine_similarity.md),
and
[`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md)
operate directly on embedding matrices or `clay_embeddings` objects
without requiring [torch](https://torch.mlverse.org/docs):

``` r

set.seed(101)
lon <- runif(80, -105, -97)
lat <- runif(80, 17, 24)
train_mat <- matrix(rnorm(80 * 16), nrow = 80, ncol = 16)
new_mat <- rbind(
  matrix(rnorm(10 * 16), nrow = 10, ncol = 16),       # in-distribution
  matrix(rnorm(5 * 16, mean = 6), nrow = 5, ncol = 16) # out-of-distribution
)

folds <- clay_spatial_folds(lon, lat, k = 5L, seed = 42L)
aoa <- clay_aoa(train_mat, new_emb = new_mat, folds = folds)
print(aoa)
#> <clay_aoa> Area of Applicability
#> scored rows : 15
#> inside AOA : 10 (66.7%)
#> threshold : 0.9401
#> d_bar : 5.5634

# Cosine similarity of all training sites to site 1
sim <- clay_cosine_similarity(train_mat, query_idx = 1L)
summary(sim)
#>     Min.  1st Qu.   Median     Mean  3rd Qu.     Max. 
#> -0.51928 -0.19010  0.09605  0.04598  0.24288  1.00000
```
