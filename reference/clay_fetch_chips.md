# Fetch Spectral Chips for Multiple Points

Batch wrapper around
[`clay_fetch_chip()`](https://alrobles.github.io/rclay/reference/clay_fetch_chip.md)
for a set of points given either as an `sf` object or a `data.frame`
with longitude/latitude columns.

## Usage

``` r
clay_fetch_chips(points, lon_col = "lon", lat_col = "lat", id_col = NULL, ...)
```

## Arguments

- points:

  An `sf` point object or `data.frame` in WGS84.

- lon_col, lat_col:

  Column names holding longitude/latitude when `points` is a
  `data.frame`.

- id_col:

  Optional column name with point identifiers (used as names of the
  result). Defaults to sequential ids.

- ...:

  Further arguments forwarded to
  [`clay_fetch_chip()`](https://alrobles.github.io/rclay/reference/clay_fetch_chip.md).

## Value

A named `list` of
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
chips, one per input point.

## Examples

``` r
if (FALSE) { # interactive() && requireNamespace("rstac", quietly = TRUE)
pts <- data.frame(id = 1:2, lon = c(-103.65, -99.13), lat = c(19.24, 18.92))
chips <- clay_fetch_chips(pts, chip_size = 64L, gsd = 20)
}
```
