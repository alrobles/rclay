# Spatially Balanced Folds via Chord-Space k-Means

Partitions sample locations into `k` spatially balanced folds by running
k-means on their unit-sphere chord coordinates (see
[`clay_chord_coords()`](https://alrobles.github.io/rclay/reference/clay_chord_coords.md)).
The caller's global `.Random.seed` is saved and restored around the
k-means call so the function has no side effects on the RNG stream (CRAN
safe).

## Usage

``` r
clay_spatial_folds(lon, lat, k = 5L, seed = 42L)
```

## Arguments

- lon:

  Numeric vector of longitudes in decimal degrees (WGS84).

- lat:

  Numeric vector of latitudes in decimal degrees (WGS84).

- k:

  Integer number of folds, `k >= 2`.

- seed:

  Integer scalar seed passed to
  [`set.seed()`](https://rdrr.io/r/base/Random.html), or `NULL` to use
  the caller's current RNG state.

## Value

An integer vector of length `length(lon)` with fold assignments in
`1..k`.

## Details

Fails closed when `k < 2`, when there are fewer than `k` rows, or when
there are fewer than `k` unique coordinates.

## Examples

``` r
set.seed(1)
lon <- runif(40, -105, -95)
lat <- runif(40, 15, 25)
table(clay_spatial_folds(lon, lat, k = 4L))
#> 
#>  1  2  3  4 
#> 12 11  8  9 
```
