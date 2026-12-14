# Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates

Projects `(lon, lat)` decimal degrees onto 3D unit-sphere `(x, y, z)`
Cartesian coordinates so Euclidean distances correspond to exact
great-circle chords across the antimeridian and high latitudes.

## Usage

``` r
prithvi_chord_coords(lon, lat)
```

## Arguments

- lon, lat:

  Equal-length numeric vectors of WGS84 longitudes and latitudes.

## Value

Numeric `(N, 3)` matrix with columns `x`, `y`, `z`.

## Examples

``` r
prithvi_chord_coords(c(-103.6583, -99.1332), c(19.2431, 18.9218))
#>               x          y         z
#> [1,] -0.2229380 -0.9174299 0.3295769
#> [2,] -0.1501527 -0.9339691 0.3242774
```
