# Predict with a Fitted 'Prithvi-EO-2.0' Probe

Predict with a Fitted 'Prithvi-EO-2.0' Probe

## Usage

``` r
# S3 method for class 'prithvi_probe'
predict(object, newdata, type = c("response", "class"), ...)
```

## Arguments

- object:

  A `"prithvi_probe"` object returned by
  [`prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md).

- newdata:

  New predictor data (`"prithvi_embeddings"`, numeric matrix,
  `data.frame`, or
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  with `object$in_dim` layers).

- type:

  Output scale (`"response"` or `"class"`).

- ...:

  Unused.

## Value

Numeric vector (regression or binary probability), probability matrix
(multiclass `"response"`), factor vector (`type = "class"`), or
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
when `newdata` is a `SpatRaster`.

## Examples

``` r
set.seed(2)
X <- matrix(rnorm(40 * 8), nrow = 40, ncol = 8)
y <- factor(ifelse(X[, 1] > 0, "present", "absent"))
fit <- prithvi_probe(X, y, task = "binary", epochs = 40L, seed = 1L)
predict(fit, X[1:4, ], type = "class")
#> [1] absent  present present absent 
#> Levels: absent present
```
