# Prepare Clay input tensors from rasters, arrays, or torch tensors

Converts `x` into a normalized `(B, C, H, W)` float32 `torch` tensor
plus the wavelength (`waves`), ground sampling distance (`gsd`) and –
when `x` is georeferenced – WGS84 centroid coordinates needed by
`metadata = "full"` mode.

## Usage

``` r
clay_prepare_tensor(
  x,
  sensor = "sentinel-2-l2a",
  bands = NULL,
  wavelengths = NULL,
  mean = NULL,
  std = NULL,
  gsd = NULL,
  patch_size = 8L,
  input_scale = c("auto", "linear", "db"),
  device = "cpu"
)
```

## Arguments

- x:

  Input raster(s), array, or tensor (see Details).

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

- patch_size:

  Patch edge length; `H` and `W` must be multiples of it.

- input_scale:

  Input intensity scale: `"auto"` (dB transform for SAR sensors only),
  `"linear"` (apply dB transform), or `"db"` (already in decibels; skip
  transform).

- device:

  Target device for the returned tensors (`"cpu"`, `"cuda"`, `"mps"`,
  ...). Conversion always happens on `"cpu"` first.

## Value

A `list` with elements:

- `pixels`: float32 `torch_tensor` `(B, C, H, W)`, z-score normalized,
  on `device`;

- `waves`: float32 `torch_tensor` `(C,)` of wavelengths;

- `gsd`: float32 `torch_tensor` scalar ground sampling distance;

- `inferred_lonlat`: `NULL` or a `data.frame` `(B, 2)` with WGS84
  `lon`/`lat` centroids extracted from georeferenced rasters.

The resolved sensor specification is stored as the `"spec"` attribute.

## Details

Supported inputs:

- a single
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  `(H, W, C)`;

- a `list` of
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)s
  with identical `(H, W, C)`;

- a numeric `array` `(C, H, W)` or `(B, C, H, W)`;

- a `torch_tensor` `(C, H, W)` or `(B, C, H, W)`.

`H` and `W` must be multiples of `patch_size` (default `8`, the Clay
patch size). Missing (`NA`/`NaN`) or infinite pixels abort with
[`cli::cli_abort()`](https://cli.r-lib.org/reference/cli_abort.html) –
Clay fails closed and never imputes silently.

Spectral parameters can come from a preconfigured `sensor` (resolved via
[`clay_sensor_spec()`](https://alrobles.github.io/rclay/reference/clay_sensor_spec.md))
or, when `wavelengths` is supplied, from explicit `wavelengths`, `mean`,
`std` and `gsd` vectors (custom sensor mode).

For SAR sensors (`sentinel-1-rtc`) – or whenever
`input_scale = "linear"` is requested – linear radar intensity is
converted to decibels, `10 * log10(pmax(x, 1e-8))`, *before* per-band
z-score normalization. `input_scale = "db"` skips this transform.

## Examples

``` r
# Custom two-band sensor, 16x16 chips (multiple of patch_size = 8):
x <- array(runif(2 * 16 * 16), dim = c(2, 16, 16))
prep <- clay_prepare_tensor(
  x,
  wavelengths = c(0.56, 0.66),
  mean = c(0.1, 0.1), std = c(0.05, 0.05), gsd = 10
)
as.integer(prep$pixels$size()) # B=1, C=2, H=16, W=16
#> [1]  1  2 16 16
```
