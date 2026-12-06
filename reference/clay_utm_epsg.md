# UTM EPSG Code for a WGS84 Coordinate

Vectorized helper mapping WGS84 `(lon, lat)` to the EPSG code of the
corresponding UTM zone (`326xx` for northern, `327xx` for southern
latitudes).

## Usage

``` r
clay_utm_epsg(lon, lat)
```

## Arguments

- lon:

  Numeric vector of longitudes in decimal degrees, `abs(lon) <= 180`.

- lat:

  Numeric vector of latitudes in decimal degrees, `abs(lat) <= 90`.

## Value

An integer vector of EPSG codes, the same length as `lon`.

## Details

Fails closed via
[`cli::cli_abort()`](https://cli.r-lib.org/reference/cli_abort.html) on
non-numeric, `NA`, `NaN`, `Inf`, mismatched lengths, or out-of-bounds
coordinates.

## Examples

``` r
clay_utm_epsg(c(-103.6583, 151.2093), c(19.2431, -33.8688))
#> [1] 32613 32756
```
