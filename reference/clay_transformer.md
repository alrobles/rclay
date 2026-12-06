# Pre-Norm Vision Transformer Backbone for 'Clay' v1.5

Stacks `depth` residual `[ClayAttention, ClayFeedForward]` blocks
followed by a terminal `nn_layer_norm(dim)`, matching the 242
`transformer.*` tensors of the 'Clay' v1.5 encoder `state_dict` when
`depth = 24L`.

## Usage

``` r
clay_transformer(
  dim = 1024L,
  depth = 24L,
  heads = 16L,
  dim_head = 64L,
  mlp_dim = 4096L
)
```

## Arguments

- dim:

  Integer scalar; token embedding dimension (default `1024L`).

- depth:

  Integer scalar; number of Transformer blocks (default `24L`).

- heads:

  Integer scalar; number of attention heads per block (default `16L`).

- dim_head:

  Integer scalar; per-head feature dimension (default `64L`).

- mlp_dim:

  Integer scalar; feed-forward hidden dimension (default `4096L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`ClayTransformer`) mapping `(B, N, dim)` token sequences to
`(B, N, dim)`.

## Examples

``` r
tf <- clay_transformer(dim = 32L, depth = 2L, heads = 4L, dim_head = 8L, mlp_dim = 128L)
x <- torch::torch_randn(c(2L, 5L, 32L))
y <- tf(x)
as.integer(y$size())
#> [1]  2  5 32
```
