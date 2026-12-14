# Residual Spatial Autocorrelation Audit via Moran's I

Computes global Moran's \\I\\ on out-of-fold residuals over a
row-standardized `k`-nearest-neighbor great-circle spatial weights
matrix with Monte Carlo permutation testing.

## Usage

``` r
prithvi_moran_i(residuals, lon, lat, k = 5L, n_perm = 199L, seed = 42L)
```

## Arguments

- residuals:

  Numeric vector of residuals.

- lon, lat:

  Numeric WGS84 coordinate vectors.

- k:

  Integer spatial nearest-neighbor count (default `5L`).

- n_perm:

  Non-negative integer Monte Carlo permutations (default `199L`).

- seed:

  Optional integer random seed.

## Value

Named list (`moran_i`, `expected_i`, `p_value`, `k`, `n`).

## Examples

``` r
lon <- seq(-73.0, -72.7, length.out = 30)
lat <- seq(41.2, 41.5, length.out = 30)
prithvi_moran_i(sin(seq(0, 2 * pi, length.out = 30)), lon, lat, k = 4L)
#> $moran_i
#> [1] 0.9493412
#> 
#> $expected_i
#> [1] -0.03448276
#> 
#> $p_value
#> [1] 0.005
#> 
#> $k
#> [1] 4
#> 
#> $n
#> [1] 30
#> 
```
