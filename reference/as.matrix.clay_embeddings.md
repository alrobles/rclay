# Coerce Clay Embeddings to a Matrix

Coerce Clay Embeddings to a Matrix

## Usage

``` r
# S3 method for class 'clay_embeddings'
as.matrix(x, pooling = c("mean", "cls"), ...)
```

## Arguments

- x:

  A `"clay_embeddings"` object.

- pooling:

  Which pooling to return: `"mean"` (default when available) or `"cls"`.
  When omitted, falls back to whichever pooling is available; when
  explicitly supplied, fails closed if that pooling was not computed.

- ...:

  Ignored.

## Value

A numeric matrix `(B, D)`.

## Examples

``` r
emb <- new_clay_embeddings(
  emb_mean = matrix(rnorm(4), nrow = 2),
  emb_cls  = matrix(rnorm(4), nrow = 2),
  ids = c("a", "b")
)
as.matrix(emb)
#>           [,1]       [,2]
#> [1,] 0.6215527 -1.8218177
#> [2,] 1.1484116 -0.2473253
as.matrix(emb, pooling = "cls")
#>            [,1]       [,2]
#> [1,] -0.2441996 -0.5536994
#> [2,] -0.2827054  0.6289820
```
