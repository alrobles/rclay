# Dynamic Wavelength Hypernetwork ('WavesTransformer' in 'Clay' v1.5)

Synthesizes per-channel convolutional patch projection weights and bias
from transformed wavelength embeddings (`x` of shape
`(C_in, wave_dim)`), using learnable latent `weight_tokens`, a single
`bias_token`, a Post-Norm Transformer encoder layer, and a partial
residual skip connection applied strictly to the channel weight slice
(never to `bias_token`). All 18 state dictionary keys match
`patch_embedding.weight_generator.*` 1-to-1.

## Usage

``` r
clay_waves_transformer(
  wave_dim = 128L,
  output_dim = 65536L,
  num_latent_tokens = 128L,
  embed_dim = 1024L,
  nhead = 4L
)
```

## Arguments

- wave_dim:

  Integer internal wavelength embedding dimension (default `128L`).

- output_dim:

  Integer flattened kernel output dimension per input channel
  (`embed_dim * patch_size * patch_size`, default `65536L`).

- num_latent_tokens:

  Integer number of learnable latent weight tokens prepended to the
  sequence (default `128L`).

- embed_dim:

  Integer encoder patch embedding dimension (default `1024L`).

- nhead:

  Integer number of attention heads in the wavelength encoder layer
  (default `4L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance of class `"ClayWavesTransformer"` whose `$forward(x)` method
returns a named `list(weights, bias)` with `weights` of shape
`(C_in, output_dim)` and `bias` of shape `(1, embed_dim)`.

## Examples

``` r
gen <- clay_waves_transformer(
  wave_dim = 16L,
  output_dim = 32L * 8L * 8L,
  num_latent_tokens = 8L,
  embed_dim = 32L,
  nhead = 4L
)
wb <- gen(torch::torch_randn(c(3L, 16L)))
wb$weights$shape
#> [1]    3 2048
wb$bias$shape
#> [1]  1 32
```
