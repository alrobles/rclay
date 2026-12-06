# Create a Tiny Synthetic 'Clay' Encoder for Offline Testing and Examples

Instantiates a compact, randomly initialized
[`clay_encoder_module()`](https://alrobles.github.io/rclay/reference/clay_encoder_module.md)
in evaluation mode with frozen gradients (`dim = 32L, depth = 2L` by
default, ~200 KB) so unit tests and 'CRAN' examples run offline in
milliseconds without downloading the 1.24 GB 'Clay' v1.5 weights.

## Usage

``` r
clay_synthetic_encoder(
  dim = 32L,
  depth = 2L,
  heads = 4L,
  dim_head = 8L,
  wave_dim = 16L,
  num_latent_tokens = 8L,
  patch_size = 8L,
  device = "cpu"
)
```

## Arguments

- dim:

  Integer scalar; hidden embedding dimension (default `32L`). Must
  satisfy `dim >= 12L` and `(dim - 8L) %% 4L == 0L`.

- depth:

  Integer scalar; number of Transformer blocks (default `2L`).

- heads:

  Integer scalar; number of self-attention heads (default `4L`).

- dim_head:

  Integer scalar; per-head feature dimension (default `8L`).

- wave_dim:

  Integer scalar; internal dimension of the 'DOFA' wavelength
  hypernetwork (default `16L`).

- num_latent_tokens:

  Integer scalar; number of latent weight tokens in the 'DOFA' generator
  (default `8L`).

- patch_size:

  Integer scalar; spatial patch size in pixels (default `8L`).

- device:

  Character scalar; target compute device (default `"cpu"`).

## Value

A frozen `ClayEncoder`
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
in [`eval()`](https://rdrr.io/r/base/eval.html) mode on `device`,
carrying attributes `"weights_sha256"` (`"synthetic"`) and
`"clay_device"`.

## Examples

``` r
mini <- clay_synthetic_encoder()
attr(mini, "clay_device")
#> [1] "cpu"
```
