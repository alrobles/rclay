# Area of Applicability (AOA) of a Trained Model

Implements the Dissimilarity Index (DI) and Area of Applicability (AOA)
of Meyer & Pebesma (2021) <doi:10.1111/2041-210X.13650> for a set of
training embeddings, optionally scoring new (unseen) embeddings.

## Usage

``` r
clay_aoa(
  train_emb,
  new_emb = NULL,
  weights = NULL,
  folds = NULL,
  lonlat = NULL,
  k_folds = 5L,
  seed = 42L
)
```

## Arguments

- train_emb:

  Numeric matrix `(N, D)` (or `clay_embeddings`) of training embeddings,
  `N >= 4`.

- new_emb:

  Optional numeric matrix `(M, D)` (or `clay_embeddings`) of embeddings
  to score against the training set. When `NULL`, the training rows
  themselves are scored.

- weights:

  Optional numeric vector of length `D` used to weight (scale) the
  standardized features. Defaults to all-ones. Non-negative magnitudes
  are used (`abs(weights)`) and normalized to mean 1.

- folds:

  Optional integer vector of length `N` giving pre-computed fold
  assignments in `1..k`. When `NULL`, spatial folds are derived from
  `lonlat` via
  [`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md)
  (or a deterministic round-robin if `lonlat` is `NULL`).

- lonlat:

  Optional two-column matrix/data.frame `(N, 2)` of `(lon, lat)` in
  WGS84 used to build spatially balanced folds.

- k_folds:

  Integer number of folds used when `folds` is `NULL`.

- seed:

  Integer scalar seed for deterministic fold construction.

## Value

An object of class `clay_aoa`: a list with elements

- `di` – numeric dissimilarity index for the scored rows;

- `aoa` – logical vector, `di <= threshold`;

- `threshold` – numeric scalar `Q75 + 1.5 * IQR` of `di_train`;

- `d_bar` – mean pairwise training distance (normalization constant);

- `di_train` – per-training-row cross-fold dissimilarity index;

- `center`, `scale` – per-feature mean and standard deviation;

- `weights` – normalized feature weights;

- `train_weighted` – the weighted standardized training matrix.

## Details

Features are standardized column-wise (`NA`-free, with constant columns
assigned `sd = 1`), weighted, and compared in weighted space. Distances
are normalized by the mean pairwise training distance `d_bar` (exact for
`<= 2000` rows, otherwise a deterministic 4000-pair subsample).
Cross-fold nearest-neighbor distances form the DI used to derive the
`Q75 + 1.5 * IQR` threshold.

## Examples

``` r
set.seed(42)
train <- matrix(rnorm(400), nrow = 100)
out <- clay_aoa(train, k_folds = 5L)
mean(out$aoa)
#> [1] 0.98
```
