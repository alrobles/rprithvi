# Spatially Aware Split / Out-of-Fold Conformal Prediction Intervals

Calibrates distribution-free `(1 - alpha)` prediction intervals from
out-of-fold regression residuals, optionally using `local_k` spatial
nearest calibration neighbors to capture spatial heteroscedasticity.

## Usage

``` r
prithvi_conformal(
  oof_pred,
  y,
  level = 0.9,
  new_pred = NULL,
  coords_cal = NULL,
  coords_new = NULL,
  local_k = NULL
)

# S3 method for class 'prithvi_conformal'
print(x, ...)
```

## Arguments

- oof_pred:

  Numeric vector of out-of-fold point predictions.

- y:

  Numeric vector of observed calibration targets.

- level:

  Nominal coverage probability in `(0, 1)` (default `0.90`).

- new_pred:

  Optional numeric vector of point predictions at new sites.

- coords_cal, coords_new:

  Optional `(lon, lat)` coordinate matrices for locally adaptive
  conformal intervals.

- local_k:

  Optional integer local calibration neighborhood size (`>= 5L`).

- x:

  A `"prithvi_conformal"` object.

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_conformal"` with elements `level`,
`q_hat`, `n_cal`, `mean_abs_error`, and `predictions` (`NULL` or a
`data.frame` with columns `pred`, `lower`, `upper`, and `width`).

## Examples

``` r
set.seed(7)
y <- rnorm(50, mean = 30, sd = 4)
cf <- prithvi_conformal(y + rnorm(50, sd = 1.5), y, level = 0.90, new_pred = c(28, 35))
print(cf)
#> <prithvi_conformal> level=0.90, q_hat=2.4537, n_cal=50, n_pred=2
```
