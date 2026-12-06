# Multi-Head Self-Attention for 'Clay' Wavelength Hypernetwork

Implements exact scaled dot-product multi-head self-attention matching
the parameter layout of 'PyTorch'
`nn.MultiheadAttention(..., batch_first = TRUE)` (`in_proj_weight`,
`in_proj_bias`, `out_proj.weight`, `out_proj.bias`).

## Usage

``` r
clay_waves_self_attn(d_model = 128L, nhead = 4L)
```

## Arguments

- d_model:

  Integer embedding dimension (default `128L`). Must be divisible by
  `nhead`.

- nhead:

  Integer number of attention heads (default `4L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance of class `"ClayWavesSelfAttn"` whose `$forward(x)` method maps
`(B, N, d_model)` to `(B, N, d_model)`.

## Examples

``` r
attn <- clay_waves_self_attn(d_model = 16L, nhead = 4L)
x <- torch::torch_randn(c(1L, 12L, 16L))
attn(x)$shape
#> [1]  1 12 16
```
