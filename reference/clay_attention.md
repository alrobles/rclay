# Pre-Norm Multi-Head Self-Attention Block for 'Clay' v1.5

Implements the Pre-Norm multi-head self-attention layer used in each
block of the 'Clay' v1.5 Vision Transformer encoder
(`transformer.layers.{i}.0`), matching the exact parameter layout
(`norm`, `to_qkv` without bias, and `to_out` without bias) of the
upstream checkpoint.

## Usage

``` r
clay_attention(dim = 1024L, heads = 16L, dim_head = 64L)
```

## Arguments

- dim:

  Integer scalar; token embedding dimension (default `1024L`).

- heads:

  Integer scalar; number of attention heads (default `16L`).

- dim_head:

  Integer scalar; per-head feature dimension (default `64L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`ClayAttention`) mapping `(B, N, dim)` tensors to
`(B, N, dim)`.

## Examples

``` r
attn <- clay_attention(dim = 32L, heads = 4L, dim_head = 8L)
x <- torch::torch_randn(c(2L, 5L, 32L))
y <- attn(x)
as.integer(y$size())
#> [1]  2  5 32
```
