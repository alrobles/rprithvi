# Predict a Dense Wall-to-Wall Surface from 'Prithvi-EO-2.0' Patch Embeddings

Applies a fitted `"prithvi_probe"` across every cell of a dense
patch-embedding
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
(from
[`prithvi_embed_patches()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed_patches.md)),
optionally attaching conformal prediction bounds and Meyer-Pebesma Area
of Applicability (`di` and `aoa`) layers.

## Usage

``` r
prithvi_predict_raster(
  probe,
  patch_raster,
  type = c("response", "class"),
  conformal = NULL,
  train_emb = NULL,
  folds = NULL
)
```

## Arguments

- probe:

  A fitted `"prithvi_probe"` object.

- patch_raster:

  A
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
  with `probe$in_dim` layers.

- type:

  Prediction type (`"response"` or `"class"`).

- conformal:

  Optional `"prithvi_conformal"` calibration object (regression tasks).

- train_emb:

  Optional training embedding matrix `(N_train, D)` used to append `di`
  and `aoa` layers via
  [`prithvi_aoa()`](https://alrobles.github.io/rprithvi/reference/prithvi_aoa.md).

- folds:

  Optional spatial fold vector for `train_emb`.

## Value

A
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
aligned to `patch_raster`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
r <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 200, 3000))
pr <- prithvi_embed_patches(r, model = mini)
y_r <- terra::rast(nrows = 2, ncols = 2, vals = c(10, 25, 40, 60))
terra::ext(y_r) <- terra::ext(pr)
fit <- prithvi_probe(pr, y_r, epochs = 40L, seed = 1L)
prithvi_predict_raster(fit, pr)
#> class       : SpatRaster
#> size        : 2, 2, 1  (nrow, ncol, nlyr)
#> resolution  : 180, 90  (x, y)
#> extent      : -180, 180, -90, 90  (xmin, xmax, ymin, ymax)
#> coord. ref. : lon/lat WGS 84 (CRS84) (OGC:CRS84)
#> source(s)   : memory
#> name        : prediction
#> min value   :   8.390222
#> max value   :  62.541705
```
