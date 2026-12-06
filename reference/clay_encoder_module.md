# 'Clay' v1.5 Vision Transformer Encoder Module

Native
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
implementation of the 'Clay' v1.5 Masked Autoencoder ('MAE') inference
encoder combining Dynamic One-For-All ('DOFA') wavelength-conditioned
patch embeddings, ground-sample-distance ('GSD') 2D sine-cosine
positional encodings, optional temporal/geographic encodings, a
learnable `[CLS]` token, and the 24-block Pre-Norm Vision Transformer
backbone (`265` total `state_dict` tensors at full scale).

## Usage

``` r
clay_encoder_module(
  dim = 1024L,
  depth = 24L,
  heads = 16L,
  dim_head = 64L,
  mlp_ratio = 4,
  patch_size = 8L,
  wave_dim = 128L,
  num_latent_tokens = 128L
)
```

## Arguments

- dim:

  Integer scalar; hidden embedding dimension (default `1024L`). Must
  satisfy `dim >= 12L` and `(dim - 8L) %% 4L == 0L`.

- depth:

  Integer scalar; number of Transformer blocks (default `24L`).

- heads:

  Integer scalar; number of self-attention heads (default `16L`).

- dim_head:

  Integer scalar; per-head feature dimension (default `64L`).

- mlp_ratio:

  Numeric scalar; ratio of 'MLP' hidden dimension to `dim` (default
  `4.0`).

- patch_size:

  Integer scalar; spatial patch size in pixels (default `8L`).

- wave_dim:

  Integer scalar; internal dimension of the 'DOFA' wavelength
  hypernetwork (default `128L`).

- num_latent_tokens:

  Integer scalar; number of latent weight tokens in the 'DOFA' generator
  (default `128L`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`ClayEncoder`) whose `$forward()` returns a named list with
components `tokens` (`(B, 1 + L, dim)`), `cls` (`(B, dim)`), `mean`
(`(B, dim)` averaged across the `L` spatial patches excluding `[CLS]`),
and `grid_size` (`c(h, w)`).

## Examples

``` r
enc <- clay_synthetic_encoder()
enc$dim
#> [1] 32
```
