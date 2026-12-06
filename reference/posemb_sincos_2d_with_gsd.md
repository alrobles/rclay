# 2D Sine-Cosine Spatial Positional Encoding Scaled by GSD

Computes the 2D sinusoidal positional encoding scaled by Ground Sample
Distance (`gsd`) for a grid of `(h, w)` patches. Matches
`claymodel.utils.posemb_sincos_2d_with_gsd` bit-for-bit, including the
`2 * omega / dim` frequency exponent, `(quarter - 1)` denominator, and
`[x.sin, x.cos, y.sin, y.cos]` channel ordering.

## Usage

``` r
posemb_sincos_2d_with_gsd(
  h,
  w,
  dim = 1016L,
  gsd = 10,
  temperature = 10000,
  device = NULL
)
```

## Arguments

- h:

  Positive integer patch grid height (`H / 8`).

- w:

  Positive integer patch grid width (`W / 8`).

- dim:

  Positive integer feature dimension divisible by 4 (default `1016L`).

- gsd:

  Positive numeric scalar or 1-element `torch_tensor` giving Ground
  Sample Distance in metres per pixel (default `10.0`).

- temperature:

  Positive numeric frequency base (default `10000`).

- device:

  Optional `'LibTorch'` device (e.g. `"cpu"`, `"cuda"`, `"mps"`). If
  `NULL`, inferred from `gsd` when `gsd` is a `torch_tensor`, otherwise
  `"cpu"`.

## Value

A contiguous `float32` `torch_tensor` of shape `(h * w, dim)`.

## Examples

``` r
pe2d <- posemb_sincos_2d_with_gsd(h = 32L, w = 32L, dim = 1016L, gsd = 10.0)
pe2d$shape
#> [1] 1024 1016
```
