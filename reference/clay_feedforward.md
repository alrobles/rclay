# Pre-Norm Feed-Forward Network Block for 'Clay' v1.5

Implements the Pre-Norm two-layer 'GELU' multilayer perceptron used in
each block of the 'Clay' v1.5 Vision Transformer encoder
(`transformer.layers.{i}.1`), producing exact `state_dict` keys
`net.0.{weight,bias}`, `net.1.{weight,bias}`, and `net.3.{weight,bias}`.

## Usage

``` r
clay_feedforward(dim = 1024L, hidden_dim = 4096L)
```

## Arguments

- dim:

  Integer scalar; input and output token dimension (default `1024L`).

- hidden_dim:

  Integer scalar; intermediate 'MLP' dimension (default `4096L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`ClayFeedForward`) mapping `(B, N, dim)` tensors to
`(B, N, dim)`.

## Examples

``` r
ff <- clay_feedforward(dim = 32L, hidden_dim = 128L)
x <- torch::torch_randn(c(2L, 5L, 32L))
y <- ff(x)
as.integer(y$size())
#> [1]  2  5 32
```
