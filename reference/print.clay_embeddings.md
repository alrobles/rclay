# Print Clay Embeddings

Print Clay Embeddings

## Usage

``` r
# S3 method for class 'clay_embeddings'
print(x, ...)
```

## Arguments

- x:

  A `"clay_embeddings"` object.

- ...:

  Ignored.

## Value

`x`, invisibly.

## Examples

``` r
emb <- new_clay_embeddings(
  emb_mean = matrix(rnorm(4), nrow = 2),
  ids = c("a", "b"), sensor = "sentinel-2-l2a", gsd = 10
)
print(emb)
#> Clay embeddings object (clay_embeddings)
#>   chips:           2
#>   embedding dim:   2
#>   poolings:        mean
#>   sensor:          sentinel-2-l2a
#>   gsd:             10 m/px
#>   metadata mode:   none
```
