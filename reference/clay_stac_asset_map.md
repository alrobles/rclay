# Map a Clay Sensor Name to a STAC Collection and Asset Keys

Returns the STAC collection identifier, the ordered list of STAC asset
keys (aligned to the sensor's `band_order` in
`inst/extdata/metadata.yaml`), and the native ground sample distance for
a supported Clay sensor.

## Usage

``` r
clay_stac_asset_map(sensor = "sentinel-2-l2a")
```

## Arguments

- sensor:

  Character scalar Clay sensor name, e.g. `"sentinel-2-l2a"`.

## Value

A list with elements:

- `collection` – STAC collection id on Planetary Computer;

- `assets` – character vector of STAC asset keys, ordered to match
  `band_order`;

- `bands` – character vector of Clay band names in the same order;

- `gsd` – native ground sample distance (metres).

## Details

Fails closed via
[`cli::cli_abort()`](https://cli.r-lib.org/reference/cli_abort.html) on
unknown sensors, listing the supported collection names.

## Examples

``` r
clay_stac_asset_map("sentinel-2-l2a")$assets
#>  [1] "B02" "B03" "B04" "B05" "B06" "B07" "B08" "B8A" "B11" "B12"
```
