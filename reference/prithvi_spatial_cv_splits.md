# Generate Spatial Cross-Validation Splits Across Four Canonical Families

Constructs `(train_idx, test_idx)` resampling splits implementing
`"cluster"` (unit-sphere chord k-means via
[`prithvi_spatial_folds()`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_folds.md)),
`"grid"` (regular spatial bounding-box blocks), `"block_attr"` (grouped
folds over ecoregions or administrative units), `"sloo"` (buffered
spatial folds excluding training sites within `buffer_km` km of held-out
test sites), and `"random"` (non-spatial baseline).

## Usage

``` r
prithvi_spatial_cv_splits(
  lon,
  lat,
  method = c("cluster", "grid", "block_attr", "sloo", "random"),
  v = 5L,
  buffer_km = 5,
  group = NULL,
  grid_nx = 3L,
  grid_ny = 3L,
  seed = 42L
)

# S3 method for class 'prithvi_cv_splits'
print(x, ...)
```

## Arguments

- lon, lat:

  Equal-length numeric WGS84 coordinate vectors (`>= 4`).

- method:

  Partitioning strategy: `"cluster"`, `"grid"`, `"block_attr"`,
  `"sloo"`, or `"random"`.

- v:

  Integer fold count (`>= 2L`, default `5L`).

- buffer_km:

  Non-negative exclusion buffer in km when `method = "sloo"` (default
  `5`).

- group:

  Grouping vector required when `method = "block_attr"`.

- grid_nx, grid_ny:

  Grid divisions when `method = "grid"` (defaults `3L`).

- seed:

  Optional integer random seed.

- x:

  A `"prithvi_cv_splits"` object.

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_cv_splits"` where each element is a named
list `list(fold, train_idx, test_idx)`, carrying attributes `"method"`
and `"buffer_km"`.

## Examples

``` r
lon <- runif(40, -73.05, -72.75)
lat <- runif(40, 41.25, 41.50)
sp <- prithvi_spatial_cv_splits(lon, lat, method = "sloo", v = 4L, buffer_km = 2)
print(sp)
#> <prithvi_cv_splits> method=sloo, folds=4, buffer_km=2
```
