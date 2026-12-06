# Post-Norm Transformer Encoder Layer for 'Clay' Wavelength Hypernetwork

Matches 'PyTorch'
`nn.TransformerEncoderLayer(d_model = wave_dim, nhead = 4, dim_feedforward = wave_dim * 16, activation = "gelu", norm_first = FALSE, batch_first = TRUE)`
in both parameter layout and Post-Norm residual order (`eps = 1e-5`).

## Usage

``` r
clay_waves_encoder_layer(
  d_model = 128L,
  nhead = 4L,
  dim_feedforward = d_model * 16L,
  eps = 1e-05
)
```

## Arguments

- d_model:

  Integer token feature dimension (default `128L`).

- nhead:

  Integer number of self-attention heads (default `4L`).

- dim_feedforward:

  Integer hidden dimension of the feed-forward network (default
  `d_model * 16L`).

- eps:

  Numeric epsilon for
  [`torch::nn_layer_norm()`](https://torch.mlverse.org/docs/reference/nn_layer_norm.html)
  (default `1e-5`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance of class `"ClayWavesEncoderLayer"` whose `$forward(x)` method
maps `(B, N, d_model)` to `(B, N, d_model)`.

## Examples

``` r
layer <- clay_waves_encoder_layer(d_model = 16L, nhead = 4L)
x <- torch::torch_randn(c(1L, 12L, 16L))
layer(x)$shape
#> [1]  1 12 16
```
