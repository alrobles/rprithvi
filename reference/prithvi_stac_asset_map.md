# Map a 'Prithvi-EO-2.0' Sensor to STAC Collection and 6-Band Asset Keys

Returns the Planetary Computer STAC collection id, ordered 6-band asset
keys, canonical HLS band names (`blue`, `green`, `red`, `nir08`,
`swir16`, `swir22`), and native ground sample distance (`30` m).

## Usage

``` r
prithvi_stac_asset_map(sensor = "hls2-s30")
```

## Arguments

- sensor:

  Character scalar sensor name: `"hls2-s30"` (default), `"hls2-l30"`,
  `"sentinel-2-l2a"`, or `"landsat-c2l2-sr"`.

## Value

A named list with `collection`, `assets`, `bands`, and `gsd`.

## Examples

``` r
prithvi_stac_asset_map("hls2-s30")
#> $collection
#> [1] "hls2-s30"
#> 
#> $assets
#> [1] "B02" "B03" "B04" "B8A" "B11" "B12"
#> 
#> $bands
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $gsd
#> [1] 30
#> 
prithvi_stac_asset_map("hls2-l30")
#> $collection
#> [1] "hls2-l30"
#> 
#> $assets
#> [1] "B02" "B03" "B04" "B05" "B06" "B07"
#> 
#> $bands
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $gsd
#> [1] 30
#> 
```
