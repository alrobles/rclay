# Residual Fully Connected Wavelength Block ('Clay' v1.5 'DOFA')

Two-layer residual feed-forward block
(`Linear -> GELU -> Linear -> GELU`) applied to 1D sinusoidal wavelength
encodings prior to the
[`clay_waves_transformer()`](https://alrobles.github.io/rclay/reference/clay_waves_transformer.md)
hypernetwork. Parameter names (`l1.weight`, `l1.bias`, `l2.weight`,
`l2.bias`) match the official 'Clay' v1.5 `patch_embedding.fclayer`
state dictionary 1-to-1.

## Usage

``` r
clay_fc_block(size = 128L)
```

## Arguments

- size:

  Integer feature dimension of the wavelength embedding (default
  `128L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance of class `"ClayFCBlock"` whose `$forward(x)` method maps a
tensor of shape `(C, size)` to `(C, size)`.

## Examples

``` r
blk <- clay_fc_block(size = 16L)
x <- torch::torch_randn(c(4L, 16L))
y <- blk(x)
y$shape
#> [1]  4 16
```
