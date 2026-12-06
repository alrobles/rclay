# Extract Dense Patch Embeddings as a Raster

Runs a Clay encoder on a single chip and returns the per-patch token
embeddings `(L, D)` – where `L = (H/8) * (W/8)` in row-major spatial
order – as a
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
aligned to the input extent and CRS. This produces a dense embedding
surface at patch resolution without collapsing to `[CLS]`/mean poolings.

## Usage

``` r
clay_embed_patches(
  x,
  model,
  sensor = "sentinel-2-l2a",
  bands = NULL,
  wavelengths = NULL,
  mean = NULL,
  std = NULL,
  gsd = NULL,
  n_pcs = NULL,
  metadata = c("none", "full"),
  datetime = NULL,
  lonlat = NULL,
  input_scale = c("auto", "linear", "db")
)
```

## Arguments

- x:

  Input raster(s), array, or tensor (see Details).

- model:

  A Clay encoder
  [`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
  (e.g. from
  [`clay_load_encoder()`](https://alrobles.github.io/rclay/reference/clay_load_encoder.md))
  called as `model(pixels, waves, gsd, time = time, latlon = latlon)`.

- sensor:

  Sensor name from the Clay metadata catalogue (e.g. `"sentinel-2-l2a"`,
  `"sentinel-1-rtc"`). Ignored when `wavelengths` is given.

- bands:

  Optional band subset passed to
  [`clay_sensor_spec()`](https://alrobles.github.io/rclay/reference/clay_sensor_spec.md).

- wavelengths:

  Optional numeric vector of central wavelengths (custom sensor mode).
  When supplied, `mean`, `std` and `gsd` are required.

- mean:

  Per-band means for z-score normalization (custom mode).

- std:

  Per-band standard deviations for z-score normalization (custom mode;
  must be strictly positive).

- gsd:

  Ground sampling distance in metres (custom mode; scalar or constant
  across bands).

- n_pcs:

  Optional number of principal components. When supplied, the `(L, D)`
  patch matrix is reduced via
  [`stats::prcomp()`](https://rdrr.io/r/stats/prcomp.html) (centered,
  not scaled) and the output raster has `n_pcs` layers named
  `clay_pc_01`, `clay_pc_02`, ...; otherwise it has `D` layers named
  `clay_dim_0001`, `clay_dim_0002`, ...

- metadata:

  Metadata mode: `"none"` (default; zeroes `time` and `latlon`, avoiding
  sun-synchronous longitude leakage) or `"full"`.

- datetime:

  Optional acquisition datetime(s) used when `metadata = "full"` (passed
  through to
  [`clay_encode_metadata()`](https://alrobles.github.io/rclay/reference/clay_encode_metadata.md)).

- lonlat:

  Optional WGS84 coordinates `(B, 2)` used when `metadata = "full"`.
  When `NULL`, centroids are inferred automatically from georeferenced
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  inputs.

- input_scale:

  Input intensity scale: `"auto"` (dB transform for SAR sensors only),
  `"linear"` (apply dB transform), or `"db"` (already in decibels; skip
  transform).

## Value

A
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
with `nrows = H/8`, `ncols = W/8` and one layer per embedding dimension
(or PC), sharing the input's extent and CRS. For non-`SpatRaster` inputs
the output uses a neutral local grid (`xmin = 0`, `xmax = W/8`,
`ymin = 0`, `ymax = H/8`) with no CRS.

## Examples

``` r
mini <- clay_synthetic_encoder()
r <- terra::rast(nrows = 16, ncols = 16, nlyr = 4, vals = runif(16 * 16 * 4))
pr <- clay_embed_patches(
  r, model = mini,
  sensor = "sentinel-2-l2a",
  bands = c("blue", "green", "red", "nir"),
  n_pcs = 2L
)
pr
#> class       : SpatRaster
#> size        : 2, 2, 2  (nrow, ncol, nlyr)
#> resolution  : 180, 90  (x, y)
#> extent      : -180, 180, -90, 90  (xmin, xmax, ymin, ymax)
#> coord. ref. : lon/lat WGS 84 (CRS84) (OGC:CRS84)
#> source(s)   : memory
#> names       : clay_pc_01, clay_pc_02
#> min values  :   -2.19954,   -2.08958
#> max values  :   2.390743,   1.872474
```
