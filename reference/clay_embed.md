# Extract Clay Embeddings from Raster Chips

Runs a Clay v1.5 encoder over one or more image chips and returns pooled
`[CLS]` and/or mean-pooled patch embeddings as a `"clay_embeddings"`
object. Inference runs under
[`torch::with_no_grad()`](https://torch.mlverse.org/docs/reference/with_no_grad.html)
and is chunked by `batch_size` to bound memory.

## Usage

``` r
clay_embed(
  x,
  model,
  sensor = "sentinel-2-l2a",
  bands = NULL,
  wavelengths = NULL,
  mean = NULL,
  std = NULL,
  gsd = NULL,
  pooling = c("mean", "cls"),
  metadata = c("none", "full"),
  datetime = NULL,
  lonlat = NULL,
  batch_size = 16L,
  input_scale = c("auto", "linear", "db"),
  ids = NULL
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

- pooling:

  Poolings to compute: `"mean"`, `"cls"`, or both (default). At least
  one is required.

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

- batch_size:

  Number of chips per forward pass.

- input_scale:

  Input intensity scale: `"auto"` (dB transform for SAR sensors only),
  `"linear"` (apply dB transform), or `"db"` (already in decibels; skip
  transform).

- ids:

  Optional vector of length `B` identifying each chip.

## Value

An object of class `"clay_embeddings"` (see
[`new_clay_embeddings()`](https://alrobles.github.io/rclay/reference/new_clay_embeddings.md)).

## Examples

``` r
mini <- clay_synthetic_encoder()
x <- array(runif(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
emb <- clay_embed(
  x, model = mini,
  sensor = "sentinel-2-l2a",
  bands = c("blue", "green", "red", "nir")
)
dim(emb)
#> [1]  2 32
```
