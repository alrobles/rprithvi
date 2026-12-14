# List Preconfigured 'Prithvi-EO-2.0' Satellite Sensor Specifications

Returns a summary table of all 6-band Harmonized Landsat Sentinel-2
('HLS') and compatible surface-reflectance platforms bundled in
`inst/extdata/metadata.yaml`.

## Usage

``` r
prithvi_sensors()
```

## Value

A `data.frame` with columns `sensor`, `stac_collection`, `n_bands`,
`gsd`, `nodata`, `bands`, `stac_assets`, and `description`.

## Examples

``` r
prithvi_sensors()
#>            sensor stac_collection n_bands gsd nodata
#> 1        hls2-s30        hls2-s30       6  30  -9999
#> 2        hls2-l30        hls2-l30       6  30  -9999
#> 3  sentinel-2-l2a  sentinel-2-l2a       6  30      0
#> 4 landsat-c2l2-sr   landsat-c2-l2       6  30      0
#>                                     bands
#> 1 blue, green, red, nir08, swir16, swir22
#> 2 blue, green, red, nir08, swir16, swir22
#> 3 blue, green, red, nir08, swir16, swir22
#> 4 blue, green, red, nir08, swir16, swir22
#>                               stac_assets
#> 1            B02, B03, B04, B8A, B11, B12
#> 2            B02, B03, B04, B05, B06, B07
#> 3            B02, B03, B04, B8A, B11, B12
#> 4 blue, green, red, nir08, swir16, swir22
#>                                                                        description
#> 1                         NASA Harmonized Landsat Sentinel-2 (Sentinel-2 MSI 30 m)
#> 2                        NASA Harmonized Landsat Sentinel-2 (Landsat 8/9 OLI 30 m)
#> 3           Copernicus Sentinel-2 L2A Surface Reflectance (6 HLS-equivalent bands)
#> 4 USGS Landsat Collection 2 Level-2 Surface Reflectance (rescaled to HLS 0..10000)
```
