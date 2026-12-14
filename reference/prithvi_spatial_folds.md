# Spatially Balanced Folds via Unit-Sphere Chord k-Means

Partitions sample locations into `k` spatial clusters over unit-sphere
chord coordinates while preserving the caller's global `.Random.seed`.

## Usage

``` r
prithvi_spatial_folds(lon, lat, k = 5L, seed = 42L)
```

## Arguments

- lon, lat:

  Equal-length numeric WGS84 coordinate vectors.

- k:

  Integer fold count (`>= 2L`, default `5L`).

- seed:

  Optional integer random seed (default `42L`).

## Value

Integer fold vector of length `length(lon)` in `1..k`.

## Examples

``` r
lon <- runif(40, -105, -95)
lat <- runif(40, 15, 25)
table(prithvi_spatial_folds(lon, lat, k = 4L))
#> 
#>  1  2  3  4 
#>  5 12 13 10 
```
