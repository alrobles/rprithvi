# Fit a Supervised Probe on Frozen 'Prithvi-EO-2.0' Embeddings

Trains a ridge-regularized linear or LayerNorm-GELU multilayer
perceptron probe on frozen `"prithvi_embeddings"`, numeric matrices, or
dense
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
patch grids in native `torch`, with optional graph-Laplacian spatial
smoothness regularization (`spatial_lambda > 0`).

## Usage

``` r
prithvi_probe(
  x,
  y,
  task = c("auto", "regression", "binary", "multiclass"),
  arch = c("linear", "mlp"),
  pooling = c("mean", "cls"),
  hidden_dim = 128L,
  dropout = 0.1,
  epochs = 150L,
  lr = NULL,
  weight_decay = 0.01,
  coords = NULL,
  spatial_lambda = 0,
  spatial_k = 4L,
  device = "cpu",
  seed = 42L
)

# S3 method for class 'prithvi_probe'
print(x, ...)
```

## Arguments

- x:

  Feature input: `"prithvi_embeddings"` object, numeric matrix `(N, D)`,
  `data.frame`, or multi-layer
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  of patch embeddings.

- y:

  Supervision target vector of length `N` (numeric, `0/1`/logical, or
  factor), or a single-layer
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  aligned with `x`.

- task:

  Task type: `"auto"` (default), `"regression"`, `"binary"`, or
  `"multiclass"`.

- arch:

  Probe architecture: `"linear"` (default) or `"mlp"`.

- pooling:

  Preferred pooling (`"mean"` or `"cls"`) when `x` is a
  `"prithvi_embeddings"` object.

- hidden_dim:

  Integer MLP hidden width (default `128L`).

- dropout:

  Numeric MLP dropout probability in `[0, 1)` (default `0.1`).

- epochs:

  Positive integer AdamW training epochs (default `150L`).

- lr:

  Positive numeric learning rate (`1e-2` for `"linear"`, `3e-3` for
  `"mlp"` when `NULL`).

- weight_decay:

  Non-negative L2 weight decay (default `1e-2`).

- coords:

  Optional `(N, 2)` spatial coordinates when `spatial_lambda > 0`.

- spatial_lambda:

  Non-negative weight on spatial neighbor smoothness loss (default `0`).

- spatial_k:

  Integer spatial nearest-neighbor count (default `4L`).

- device:

  Compute device (default `"cpu"`).

- seed:

  Optional integer random seed (restores caller's `.Random.seed` and
  `'LibTorch'` RNG state).

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_probe"` containing `module` (the fitted
`PrithviProbeHead` `nn_module` on CPU), `task`, `arch`, `pooling`,
`in_dim`, `out_dim`, `feature_names`, `x_center`, `x_scale`, `y_mean`,
`y_sd`, `levels`, `spatial_lambda`, `n_obs`, and `loss_history`.

## Examples

``` r
set.seed(1)
X <- matrix(rnorm(60 * 32), nrow = 60, ncol = 32)
y <- 2.5 * X[, 1] - 1.2 * X[, 2] + rnorm(60, sd = 0.2)
fit <- prithvi_probe(X, y, arch = "linear", epochs = 80L, seed = 42L)
length(predict(fit, X[1:5, ]))
#> [1] 5
```
