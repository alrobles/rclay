# Retrieve 'Clay' v1.5 Band Normalization and Wavelength Specification

Reads `inst/extdata/metadata.yaml` for a preconfigured sensor, orders
`mean`, `std`, and `wavelength` strictly according to `band_order`,
converts `rgb_indices` to 1-based R indices, and optionally
subsets/reorders bands for Dynamic One-For-All ('DOFA') arbitrary band
inference.

## Usage

``` r
clay_sensor_spec(sensor, bands = NULL)
```

## Arguments

- sensor:

  Scalar character sensor name (see
  [`clay_sensors()`](https://alrobles.github.io/rclay/reference/clay_sensors.md)).

- bands:

  Optional band subset/reordering: either a character vector of band
  names (e.g. `c("red", "green", "blue", "nir")`) or a 1-based integer
  vector of band positions in canonical `band_order`.

## Value

A named list containing:

- sensor:

  Character sensor identifier.

- band_names:

  Character vector of selected band names in order.

- band_order:

  Alias of `band_names` for specification compatibility.

- n_bands:

  Integer count of selected bands.

- gsd:

  Numeric default Ground Sample Distance (m/px).

- mean:

  Named numeric vector of band means.

- std:

  Named numeric vector of band standard deviations.

- wavelength:

  Named numeric vector of central wavelengths.

- is_sar:

  Logical flag (`TRUE` only for `"sentinel-1-rtc"`).

- rgb_indices:

  1-based integer vector of RGB display band indices (or `integer(0)`
  when unavailable, such as SAR or subsets omitting RGB).

## Examples

``` r
clay_sensor_spec("sentinel-2-l2a")
#> $sensor
#> [1] "sentinel-2-l2a"
#> 
#> $band_names
#>  [1] "blue"     "green"    "red"      "rededge1" "rededge2" "rededge3"
#>  [7] "nir"      "nir08"    "swir16"   "swir22"  
#> 
#> $band_order
#>  [1] "blue"     "green"    "red"      "rededge1" "rededge2" "rededge3"
#>  [7] "nir"      "nir08"    "swir16"   "swir22"  
#> 
#> $n_bands
#> [1] 10
#> 
#> $gsd
#> [1] 10
#> 
#> $mean
#>     blue    green      red rededge1 rededge2 rededge3      nir    nir08 
#>     1105     1355     1552     1887     2422     2630     2743     2785 
#>   swir16   swir22 
#>     2388     1835 
#> 
#> $std
#>     blue    green      red rededge1 rededge2 rededge3      nir    nir08 
#>     1809     1757     1888     1870     1732     1697     1742     1648 
#>   swir16   swir22 
#>     1470     1379 
#> 
#> $wavelength
#>     blue    green      red rededge1 rededge2 rededge3      nir    nir08 
#>    0.493    0.560    0.665    0.704    0.740    0.783    0.842    0.865 
#>   swir16   swir22 
#>    1.610    2.190 
#> 
#> $is_sar
#> [1] FALSE
#> 
#> $rgb_indices
#> [1] 3 2 1
#> 
clay_sensor_spec("sentinel-2-l2a", bands = c("red", "green", "blue", "nir"))
#> $sensor
#> [1] "sentinel-2-l2a"
#> 
#> $band_names
#> [1] "red"   "green" "blue"  "nir"  
#> 
#> $band_order
#> [1] "red"   "green" "blue"  "nir"  
#> 
#> $n_bands
#> [1] 4
#> 
#> $gsd
#> [1] 10
#> 
#> $mean
#>   red green  blue   nir 
#>  1552  1355  1105  2743 
#> 
#> $std
#>   red green  blue   nir 
#>  1888  1757  1809  1742 
#> 
#> $wavelength
#>   red green  blue   nir 
#> 0.665 0.560 0.493 0.842 
#> 
#> $is_sar
#> [1] FALSE
#> 
#> $rgb_indices
#> [1] 1 2 3
#> 
```
