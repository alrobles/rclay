# Encode 'Clay' Temporal and Geographic Metadata Tensors

Builds the `(B, 4)` temporal
(`[sin(week), cos(week), sin(hour), cos(hour)]`) and `(B, 4)` geographic
(`[sin(lat), cos(lat), sin(lon), cos(lon)]`) tensors expected by the
'Clay' v1.5 encoder. By default (`metadata = "none"`), both tensors are
zeroed out to match 'Clay' joint metadata dropout and prevent
sun-synchronous 'UTC' longitude leakage in ecological modelling.

## Usage

``` r
clay_encode_metadata(
  batch_size,
  datetime = NULL,
  lonlat = NULL,
  metadata = c("none", "full"),
  device = "cpu"
)
```

## Arguments

- batch_size:

  Positive integer batch size `B`.

- datetime:

  Optional `POSIXt` vector or ISO-8601 character vector of length `1` or
  `batch_size`. Required when `metadata = "full"`.

- lonlat:

  Optional geographic coordinates in WGS84 decimal degrees: a numeric
  vector `c(lon, lat)`, a 2-column matrix `(B, 2)` (`[, 1] = lon`,
  `[, 2] = lat`), or a `data.frame` containing `lon`/`lat` columns (or 2
  columns `(lon, lat)`). Length/row `1` is recycled to `batch_size`.
  Required when `metadata = "full"`.

- metadata:

  Either `"none"` (default; zeroes both `time` and `latlon`) or
  `"full"`.

- device:

  Target `'LibTorch'` device (default `"cpu"`).

## Value

A named list with elements `time` and `latlon`, each a contiguous
`float32` `torch_tensor` of shape `(batch_size, 4L)`.

## Examples

``` r
clay_encode_metadata(batch_size = 2L, metadata = "none")
#> $time
#> torch_tensor
#>  0  0  0  0
#>  0  0  0  0
#> [ CPUFloatType{2,4} ]
#> 
#> $latlon
#> torch_tensor
#>  0  0  0  0
#>  0  0  0  0
#> [ CPUFloatType{2,4} ]
#> 
clay_encode_metadata(
  batch_size = 1L,
  datetime = "2024-12-01T16:16:31.024000+00:00",
  lonlat = c(-84.41, 30.62),
  metadata = "full"
)
#> $time
#> torch_tensor
#> -0.4647  0.8855 -0.8988 -0.4384
#> [ CPUFloatType{1,4} ]
#> 
#> $latlon
#> torch_tensor
#>  0.5093  0.8606 -0.9952  0.0974
#> [ CPUFloatType{1,4} ]
#> 
```
