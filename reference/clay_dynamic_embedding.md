# Dynamic Wavelength-Conditioned Patch Embedding ('DOFA' in 'Clay' v1.5)

Projects an arbitrary-channel multispectral or 'SAR' image batch
`(B, C_in, H, W)` into flattened spatial patch tokens
`(B, L, embed_dim)` where `L = (H / patch_size) * (W / patch_size)` by
generating convolutional weights dynamically from the input band central
`waves` (Xiong et al. 2024). State dictionary keys (`22` tensors across
`fclayer.*` and `weight_generator.*`) match 'Clay' v1.5
`patch_embedding.*` 1-to-1 with `strict = TRUE`.

## Usage

``` r
clay_dynamic_embedding(
  wave_dim = 128L,
  num_latent_tokens = 128L,
  patch_size = 8L,
  embed_dim = 1024L,
  is_small = FALSE
)
```

## Arguments

- wave_dim:

  Integer internal wavelength embedding dimension (default `128L`). Must
  be even and divisible by `4L`.

- num_latent_tokens:

  Integer number of learnable latent tokens in the wavelength
  hypernetwork (default `128L`).

- patch_size:

  Integer spatial patch size and convolution stride in pixels (default
  `8L`). Input height `H` and width `W` must be positive multiples of
  `patch_size`.

- embed_dim:

  Integer output token embedding dimension (default `1024L`).

- is_small:

  Logical flag retained for upstream 'DOFA' signature parity (default
  `FALSE`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance of class `"ClayDynamicEmbedding"` whose
`$forward(batch, waves)` method returns a named list with elements:

- `patches`:

  Patch token tensor of shape
  `(B, (H / patch_size) * (W / patch_size), embed_dim)`.

- `dyn_weight`:

  Scaled dynamic convolution kernel of shape
  `(embed_dim, C_in, patch_size, patch_size)`.

- `dyn_bias`:

  Dynamic convolution bias vector of shape `(embed_dim)`.

## Examples

``` r
pe <- clay_dynamic_embedding(
  wave_dim = 16L,
  num_latent_tokens = 8L,
  patch_size = 8L,
  embed_dim = 32L
)
x <- torch::torch_randn(c(2L, 4L, 16L, 16L))
w <- torch::torch_tensor(c(0.49, 0.56, 0.66, 0.84))
out <- pe(x, w)
out$patches$shape
#> [1]  2  4 32
```
