# List Preconfigured 'Clay' v1.5 Satellite Sensors

Returns a summary table of all satellite and aerial sensors bundled in
`inst/extdata/metadata.yaml` for 'Clay' v1.5 inference.

## Usage

``` r
clay_sensors()
```

## Value

A `data.frame` with columns:

- sensor:

  Character sensor identifier (e.g. `"sentinel-2-l2a"`).

- n_bands:

  Integer number of preconfigured spectral/polarimetric bands.

- gsd:

  Numeric default Ground Sample Distance in metres per pixel.

- is_sar:

  Logical flag; `TRUE` for Synthetic Aperture Radar
  (`"sentinel-1-rtc"`).

- bands:

  Character comma-separated band names in canonical `band_order`.

## Examples

``` r
clay_sensors()
#>               sensor n_bands   gsd is_sar
#> 1     sentinel-2-l2a      10  10.0  FALSE
#> 2     planetscope-sr       8   5.0  FALSE
#> 3       landsat-c2l1       6  30.0  FALSE
#> 4    landsat-c2l2-sr       6  30.0  FALSE
#> 5               naip       4   1.0  FALSE
#> 6               linz       3   0.5  FALSE
#> 7     sentinel-1-rtc       2  10.0   TRUE
#> 8              modis       7 500.0  FALSE
#> 9 satellogic-MSI-L1D       4   1.0  FALSE
#>                                                                                              bands
#> 1                       blue, green, red, rededge1, rededge2, rededge3, nir, nir08, swir16, swir22
#> 2                                    coastal_blue, blue, green_i, green, yellow, red, rededge, nir
#> 3                                                          red, green, blue, nir08, swir16, swir22
#> 4                                                          red, green, blue, nir08, swir16, swir22
#> 5                                                                            red, green, blue, nir
#> 6                                                                                 red, green, blue
#> 7                                                                                           vv, vh
#> 8 sur_refl_b01, sur_refl_b02, sur_refl_b03, sur_refl_b04, sur_refl_b05, sur_refl_b06, sur_refl_b07
#> 9                                                                            red, green, blue, nir
```
