# Honest Spatial Benchmark & Ablation Harness for 'Prithvi-EO-2.0' Embeddings

Benchmarks frozen 'Prithvi-EO-2.0' embeddings (`emb`) against a smooth
coordinate-only baseline (`coord_only`), an optional spectral/climate
baseline (`domain_baseline`), and an optional temporal/location-enabled
`-TL` embedding (`emb_fullmeta`) across both `"random"` CV and spatially
blocked CV (`spatial_method`), auditing out-of-fold residual Moran's
\\I\\.

## Usage

``` r
prithvi_evaluate(
  emb,
  y,
  lon,
  lat,
  task = c("auto", "regression", "binary"),
  spatial_method = c("cluster", "sloo", "grid", "block_attr"),
  v = 5L,
  buffer_km = 5,
  group = NULL,
  domain_baseline = NULL,
  emb_fullmeta = NULL,
  pooling = c("mean", "cls"),
  arch = c("linear", "mlp"),
  epochs = 120L,
  weight_decay = 0.01,
  seed = 42L
)

# S3 method for class 'prithvi_evaluation'
print(x, ...)
```

## Arguments

- emb:

  Frozen `"prithvi_embeddings"` (`metadata = "none"`) or `(N, D)`
  numeric matrix.

- y:

  Target vector of length `N` (regression numeric or binary
  `0/1`/factor).

- lon, lat:

  Numeric WGS84 coordinate vectors of length `N`.

- task:

  `"auto"`, `"regression"`, or `"binary"`.

- spatial_method:

  Spatial CV strategy (`"cluster"`, `"sloo"`, `"grid"`, or
  `"block_attr"`).

- v:

  Integer fold count (default `5L`).

- buffer_km:

  Exclusion buffer in km when `spatial_method = "sloo"` (default `5`).

- group:

  Optional grouping vector when `spatial_method = "block_attr"`.

- domain_baseline:

  Optional numeric matrix/`data.frame` of domain predictors (`N` rows).

- emb_fullmeta:

  Optional `"prithvi_embeddings"` or matrix extracted with
  `metadata = "full"` on a `-TL` encoder to audit geolocation/date
  leakage.

- pooling:

  Preferred pooling (`"mean"` or `"cls"`) when `emb` / `emb_fullmeta`
  are `"prithvi_embeddings"` objects.

- arch:

  Probe architecture (`"linear"` default or `"mlp"`).

- epochs:

  Probe training epochs per fold (default `120L`).

- weight_decay:

  Probe L2 weight decay (default `1e-2`).

- seed:

  Integer random seed (default `42L`).

- x:

  A `"prithvi_evaluation"` object.

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_evaluation"` containing `task`,
`spatial_method`, `summary` (`data.frame` comparing candidate models
across random and spatial CV alongside residual Moran's \\I\\),
`oof_predictions`, `y_num`, and `spatial_splits`.

## Examples

``` r
set.seed(12)
lon <- runif(24, -73.05, -72.75)
lat <- runif(24, 41.25, 41.50)
X <- matrix(rnorm(24 * 16), nrow = 24, ncol = 16)
y <- 3 * X[, 1] - 2 * X[, 2] + rnorm(24, sd = 0.5)
ev <- prithvi_evaluate(X, y, lon = lon, lat = lat, v = 3L, epochs = 20L)
ev$summary
#>            model cv_scheme     rmse      mae          r2    spearman
#> 1 prithvi_nometa    random 2.501390 1.935644 -0.03157973  0.23217391
#> 2 prithvi_nometa   cluster 2.706192 2.201256 -0.20741642  0.31652174
#> 3     coord_only    random 2.726762 2.068084 -0.22584149 -0.07478261
#> 4     coord_only   cluster 2.971513 2.374803 -0.45577853 -0.03130435
#>   residual_moran_i moran_p
#> 1      -0.08737587   0.705
#> 2      -0.07357459   0.790
#> 3      -0.04870855   0.975
#> 4       0.22325583   0.035
```
