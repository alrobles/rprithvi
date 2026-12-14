# UTM EPSG Code for a WGS84 Coordinate

Vectorized helper mapping WGS84 `(lon, lat)` coordinates to their UTM
zone EPSG code (`326xx` northern hemisphere, `327xx` southern
hemisphere).

## Usage

``` r
prithvi_utm_epsg(lon, lat)
```

## Arguments

- lon:

  Numeric vector of longitudes in decimal degrees (`[-180, 180]`).

- lat:

  Numeric vector of latitudes in decimal degrees (`[-80, 84]`).

## Value

Integer vector of UTM EPSG codes.

## Examples

``` r
prithvi_utm_epsg(c(-103.6583, 151.2093), c(19.2431, -33.8688))
#> [1] 32613 32756
```
