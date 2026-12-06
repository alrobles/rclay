# Dimensions of Clay Embeddings

Dimensions of Clay Embeddings

## Usage

``` r
# S3 method for class 'clay_embeddings'
dim(x)
```

## Arguments

- x:

  A `"clay_embeddings"` object.

## Value

An integer vector `c(n_chips, embedding_dim)`.

## Examples

``` r
emb <- new_clay_embeddings(emb_cls = matrix(rnorm(6), nrow = 2, ncol = 3))
dim(emb)
#> [1] 2 3
```
