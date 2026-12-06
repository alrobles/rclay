# Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates

Projects geographic coordinates onto the unit sphere so that Euclidean
distances between the resulting vectors are valid great-circle chords.
This avoids the sinusoidal shear of naive lon/lat clustering near
Greenwich and at high latitudes.

## Usage

``` r
clay_chord_coords(lon, lat)
```

## Arguments

- lon:

  Numeric vector of longitudes in decimal degrees (WGS84),
  `abs(lon) <= 180`.

- lat:

  Numeric vector of latitudes in decimal degrees (WGS84),
  `abs(lat) <= 90`.

## Value

An `(N, 3)` numeric matrix with column names `c("x", "y", "z")`, where
`x = cos(lat) * cos(lon)`, `y = cos(lat) * sin(lon)`, and
`z = sin(lat)`.

## Details

Fails closed via
[`cli::cli_abort()`](https://cli.r-lib.org/reference/cli_abort.html)
when `lon`/`lat` are not numeric vectors of equal length `>= 1`, contain
`NA`, `NaN`, or `Inf`, or fall outside the valid longitude/latitude
bounds.

## Examples

``` r
clay_chord_coords(c(-103.6583, -99.1332), c(19.2431, 18.9218))
#>               x          y         z
#> [1,] -0.2229380 -0.9174299 0.3295769
#> [2,] -0.1501527 -0.9339691 0.3242774
```
