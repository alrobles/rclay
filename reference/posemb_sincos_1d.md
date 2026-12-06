# 1D Sine-Cosine Wavelength Positional Encoding ('DOFA')

Computes the 1D sinusoidal positional encoding of central sensor
wavelengths used by the 'Clay' v1.5 Dynamic One-For-All ('DOFA')
hypernetwork. Matches `claymodel.utils.posemb_sincos_1d` bit-for-bit:
frequencies divide by `(dim / 2 - 1)` (63 for `dim = 128`) and
concatenate all `sin` channels before all `cos` channels.

## Usage

``` r
posemb_sincos_1d(waves, dim = 128L, temperature = 10000)
```

## Arguments

- waves:

  Numeric vector or 1D `torch_tensor` of length `C` giving band
  wavelengths (in micrometres for optical sensors or centimetres for
  SAR, as defined in `metadata.yaml`).

- dim:

  Even positive integer feature dimension (default `128L`).

- temperature:

  Positive numeric frequency base (default `10000`).

## Value

A contiguous `float32` `torch_tensor` of shape `(C, dim)`.

## Examples

``` r
s2 <- clay_sensor_spec("sentinel-2-l2a")
pe1d <- posemb_sincos_1d(s2$wavelength, dim = 128L)
pe1d$shape
#> [1]  10 128
```
