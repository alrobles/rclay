# Coerce Clay Embeddings to a Data Frame

Coerce Clay Embeddings to a Data Frame

## Usage

``` r
# S3 method for class 'clay_embeddings'
as.data.frame(
  x,
  row.names = NULL,
  optional = FALSE,
  pooling = c("mean", "cls"),
  ...
)
```

## Arguments

- x:

  A `"clay_embeddings"` object.

- row.names:

  `NULL` or a character vector of row names for the data frame (passed
  to [`base::data.frame()`](https://rdrr.io/r/base/data.frame.html)).

- optional:

  Logical passed to
  [`base::as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html);
  when `FALSE`, column names are syntactically validated.

- pooling:

  Which pooling to export (see
  [`as.matrix.clay_embeddings()`](https://alrobles.github.io/rclay/reference/as.matrix.clay_embeddings.md)).

- ...:

  Ignored.

## Value

A `data.frame` with an `id` column followed by embedding columns named
`emb_0001`, `emb_0002`, ..., `emb_D`.

## Examples

``` r
emb <- new_clay_embeddings(
  emb_mean = matrix(rnorm(4), nrow = 2),
  ids = c("a", "b")
)
as.data.frame(emb)
#>   id   emb_0001     emb_0002
#> 1  a -1.4000435 -2.437263611
#> 2  b  0.2553171 -0.005571287
```
