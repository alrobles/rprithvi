# Predict with a 'LoRA' Fine-Tuned 'Prithvi-EO-2.0' Model

Predict with a 'LoRA' Fine-Tuned 'Prithvi-EO-2.0' Model

## Usage

``` r
# S3 method for class 'prithvi_finetuned'
predict(
  object,
  newdata,
  type = c("response", "class"),
  mode = object$mode,
  multi_temporal = FALSE,
  batch_size = 4L,
  datetime = NULL,
  lonlat = NULL,
  ...
)
```

## Arguments

- object:

  A `"prithvi_finetuned"` object returned by
  [`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md).

- newdata:

  Single-date or multi-temporal HLS inputs matching `object`.

- type:

  Output scale: `"response"` (default; continuous values or class
  probabilities) or `"class"` (predicted factor classes or categorical
  `SpatRaster` for classification tasks).

- mode:

  Prediction granularity (`"pooled"` or `"patches"`; defaults to
  `object$mode`).

- multi_temporal:

  Logical forwarded to
  [`prithvi_prepare_tensor()`](https://alrobles.github.io/rprithvi/reference/prithvi_prepare_tensor.md).

- batch_size:

  Mini-batch size (default `4L`).

- datetime, lonlat:

  Optional metadata overrides when `object$metadata != "none"`.

- ...:

  Unused.

## Value

Numeric vector, probability matrix, or factor vector
(`mode = "pooled"`), or a
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
/ list of `SpatRaster`s (`mode = "patches"`).

## Examples

``` r
mini <- prithvi_synthetic_encoder()
chips <- array(runif(4 * 6 * 1 * 32 * 32, 200, 3000), dim = c(4L, 6L, 1L, 32L, 32L))
y <- factor(c("absent", "present", "absent", "present"))
ft <- prithvi_finetune(chips, y, model = mini, rank = 2L, epochs = 6L, seed = 1L)
predict(ft, chips[1:2, , , , , drop = FALSE], type = "class")
#> [1] absent  present
#> Levels: absent present
```
