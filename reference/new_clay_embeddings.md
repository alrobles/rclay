# Construct a Clay Embeddings Object

Creates an S3 object of class `"clay_embeddings"` holding the pooled
embedding matrices produced by
[`clay_embed()`](https://alrobles.github.io/rclay/reference/clay_embed.md),
together with provenance metadata (sensor, ground sampling distance,
metadata mode and weight checksum).

## Usage

``` r
new_clay_embeddings(
  emb_mean = NULL,
  emb_cls = NULL,
  ids = NULL,
  sensor = NA_character_,
  gsd = NA_real_,
  metadata_mode = "none",
  weights_sha256 = NA_character_
)
```

## Arguments

- emb_mean:

  Optional numeric matrix `(B, D)` of mean-pooled patch embeddings
  (`NULL` when the `"mean"` pooling was not requested).

- emb_cls:

  Optional numeric matrix `(B, D)` of `[CLS]` token embeddings (`NULL`
  when the `"cls"` pooling was not requested).

- ids:

  Vector of length `B` identifying each embedded chip/raster (e.g. STAC
  item ids or row names). May be `NULL`.

- sensor:

  Name of the Clay sensor configuration used (e.g. `"sentinel-2-l2a"`,
  `"sentinel-1-rtc"`, or `"custom"` for user-defined wavelengths).
  `NA_character_` when unknown.

- gsd:

  Ground sampling distance in metres per pixel used by the model
  (`NA_real_` when unknown).

- metadata_mode:

  Metadata mode used at inference time: `"none"` (recommended; zeroes
  `time` and `latlon`) or `"full"`.

- weights_sha256:

  SHA-256 checksum of the `.safetensors` weight file used to produce the
  embeddings (`NA_character_` when unknown).

## Value

An object of class `"clay_embeddings"`: a `list` with elements
`emb_mean`, `emb_cls`, `ids`, `sensor`, `gsd`, `metadata_mode` and
`weights_sha256`.

## Examples

``` r
emb <- new_clay_embeddings(
  emb_mean = matrix(rnorm(6), nrow = 2, ncol = 3),
  emb_cls  = matrix(rnorm(6), nrow = 2, ncol = 3),
  ids      = c("chip_a", "chip_b"),
  sensor   = "sentinel-2-l2a",
  gsd      = 10,
  metadata_mode = "none"
)
print(emb)
#> Clay embeddings object (clay_embeddings)
#>   chips:           2
#>   embedding dim:   3
#>   poolings:        mean, cls
#>   sensor:          sentinel-2-l2a
#>   gsd:             10 m/px
#>   metadata mode:   none
as.matrix(emb)
#>           [,1]       [,2]       [,3]
#> [1,] 0.3645820 -0.1123462  0.3981059
#> [2,] 0.7685329  0.8811077 -0.6120264
as.data.frame(emb)
#>       id  emb_0001   emb_0002   emb_0003
#> 1 chip_a 0.3645820 -0.1123462  0.3981059
#> 2 chip_b 0.7685329  0.8811077 -0.6120264
```
