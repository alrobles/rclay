# Row-wise Cosine Similarity Between Embeddings

Computes cosine similarity between L2-normalized embedding rows. Accepts
numeric matrices or `clay_embeddings` S3 objects.

## Usage

``` r
clay_cosine_similarity(x, y = NULL, query_idx = NULL)
```

## Arguments

- x:

  Numeric matrix `(N, D)` or a `clay_embeddings` object.

- y:

  Optional numeric matrix `(M, D)`. When `NULL` and `query_idx` is also
  `NULL`, the full `(N, N)` self-similarity matrix is returned.

- query_idx:

  Optional 1-based integer row index of `x`. When supplied, a numeric
  vector of length `nrow(x)` giving the similarity of every row to row
  `query_idx` is returned.

## Value

- If `query_idx` is not `NULL`: a numeric vector of length `nrow(x)`.

- Else if `y` is `NULL`: an `(nrow(x), nrow(x))` numeric matrix.

- Else: an `(nrow(x), nrow(y))` numeric matrix.

## Details

Fails closed on `NA`/`NaN` inputs and on zero-norm rows, and when
`ncol(x) != ncol(y)`.

## Examples

``` r
m <- matrix(rnorm(20), nrow = 4)
clay_cosine_similarity(m, query_idx = 1L)
#> [1]  1.0000000 -0.3106201  0.4064763 -0.4592729
```
