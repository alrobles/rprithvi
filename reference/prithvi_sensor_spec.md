# Retrieve 'Prithvi-EO-2.0' 6-Band HLS Normalization Specification

Reads `inst/extdata/metadata.yaml` for a preconfigured 6-band sensor
(`"hls2-s30"`, `"hls2-l30"`, `"sentinel-2-l2a"`, or
`"landsat-c2l2-sr"`), returning canonical band order, STAC asset codes,
HLS V2 reflectance `mean` and `std` vectors, central wavelengths, and
1-based RGB display indices.

## Usage

``` r
prithvi_sensor_spec(sensor = "hls2-s30")
```

## Arguments

- sensor:

  Scalar character sensor identifier (default `"hls2-s30"`; see
  [`prithvi_sensors()`](https://alrobles.github.io/rprithvi/reference/prithvi_sensors.md)).

## Value

A named list with `sensor`, `description`, `stac_collection`,
`band_names`, `band_order`, `stac_assets`, `n_bands`, `gsd`, `nodata`,
`scale_factor`, `add_offset`, `mean`, `std`, `wavelength`, and
`rgb_indices`.

## Examples

``` r
prithvi_sensor_spec("hls2-s30")
#> $sensor
#> [1] "hls2-s30"
#> 
#> $description
#> [1] "NASA Harmonized Landsat Sentinel-2 (Sentinel-2 MSI 30 m)"
#> 
#> $stac_collection
#> [1] "hls2-s30"
#> 
#> $band_names
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $band_order
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $stac_assets
#> [1] "B02" "B03" "B04" "B8A" "B11" "B12"
#> 
#> $n_bands
#> [1] 6
#> 
#> $gsd
#> [1] 30
#> 
#> $nodata
#> [1] -9999
#> 
#> $scale_factor
#> [1] 1
#> 
#> $add_offset
#> [1] 0
#> 
#> $mean
#>   blue  green    red  nir08 swir16 swir22 
#>   1087   1342   1433   2734   1958   1363 
#> 
#> $std
#>   blue  green    red  nir08 swir16 swir22 
#>   2248   2179   2178   1850   1242   1049 
#> 
#> $wavelength
#>   blue  green    red  nir08 swir16 swir22 
#>  0.493  0.560  0.665  0.865  1.610  2.190 
#> 
#> $rgb_indices
#> [1] 3 2 1
#> 
prithvi_sensor_spec("hls2-l30")
#> $sensor
#> [1] "hls2-l30"
#> 
#> $description
#> [1] "NASA Harmonized Landsat Sentinel-2 (Landsat 8/9 OLI 30 m)"
#> 
#> $stac_collection
#> [1] "hls2-l30"
#> 
#> $band_names
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $band_order
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $stac_assets
#> [1] "B02" "B03" "B04" "B05" "B06" "B07"
#> 
#> $n_bands
#> [1] 6
#> 
#> $gsd
#> [1] 30
#> 
#> $nodata
#> [1] -9999
#> 
#> $scale_factor
#> [1] 1
#> 
#> $add_offset
#> [1] 0
#> 
#> $mean
#>   blue  green    red  nir08 swir16 swir22 
#>   1087   1342   1433   2734   1958   1363 
#> 
#> $std
#>   blue  green    red  nir08 swir16 swir22 
#>   2248   2179   2178   1850   1242   1049 
#> 
#> $wavelength
#>   blue  green    red  nir08 swir16 swir22 
#>  0.482  0.561  0.655  0.865  1.609  2.201 
#> 
#> $rgb_indices
#> [1] 3 2 1
#> 
```
