# Fetch a Single Spectral Chip from STAC

Queries a STAC API (Microsoft Planetary Computer by default) for imagery
at a point, signs the asset URLs when required, and returns the
requested bands cropped and reprojected onto a target UTM grid of exact
dimensions `(chip_size, chip_size)` at resolution `gsd`.

## Usage

``` r
clay_fetch_chip(
  lon,
  lat,
  sensor = "sentinel-2-l2a",
  datetime = "2024-01-01/2025-07-01",
  max_cloud = 40,
  chip_size = 256L,
  gsd = NULL,
  max_zero_frac = 0.05,
  hard_zero_frac = 0.5,
  stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1",
  sign_planetary_computer = TRUE,
  cache_dir = NULL
)
```

## Arguments

- lon, lat:

  Numeric scalars, WGS84 point location.

- sensor:

  Character scalar Clay sensor name (see
  [`clay_stac_asset_map()`](https://alrobles.github.io/rclay/reference/clay_stac_asset_map.md)).

- datetime:

  Character scalar ISO-8601 datetime or interval, e.g.
  `"2024-01-01/2025-07-01"`.

- max_cloud:

  Numeric maximum acceptable `eo:cloud_cover` (percent).

- chip_size:

  Integer chip side length in pixels.

- gsd:

  Optional numeric output resolution in metres; defaults to the sensor's
  native resolution.

- max_zero_frac:

  Numeric. An item is accepted immediately when its zero/`NA` fraction
  is `<= max_zero_frac`.

- hard_zero_frac:

  Numeric. If no item satisfies `max_zero_frac`, the best item with a
  zero/`NA` fraction `<= hard_zero_frac` is returned.

- stac_url:

  Character scalar STAC API root URL.

- sign_planetary_computer:

  Logical; sign asset URLs via
  [`rstac::items_sign_planetary_computer()`](https://brazil-data-cube.github.io/rstac/reference/items_sign_planetary_computer.html)
  when `TRUE`.

- cache_dir:

  Optional character path; when supplied the returned chip is written to
  a uniquely keyed GeoTIFF inside `cache_dir` encoding the collection,
  item id, coordinates, GSD, and chip size.

## Value

A
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
with one layer per sensor band (`length(spec$bands)`), carrying the
attributes `item_id`, `datetime`, `cloud_cover`, `zero_frac`, `lonlat`,
`gsd`, and `sensor`.

## Details

Fails closed on invalid arguments, empty STAC responses, latitudes
outside standard UTM `[-80, 84]` bounds, and items whose zero/`NA`
fraction exceeds `hard_zero_frac`. Items lacking an `eo:cloud_cover`
property (such as radar `sentinel-1-rtc`) are retained and sorted after
items with explicit cloud cover percentages.

## Examples

``` r
if (FALSE) { # interactive() && requireNamespace("rstac", quietly = TRUE)
chip <- clay_fetch_chip(-103.6583, 19.2431, chip_size = 64L, gsd = 20)
}
```
