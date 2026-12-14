# Fine-Tune a 'Prithvi-EO-2.0' Encoder End-to-End with 'LoRA' Adapters

Adapts any single-date (`T = 1`) or multi-temporal (`T >= 1`)
'Prithvi-EO-2.0' backbone end-to-end in native `torch` using Low-Rank
Adaptation (`LoRA`) jointly with a prediction head, supporting both
observation-level (`mode = "pooled"`) and dense wall-to-wall spatial
patch (`mode = "patches"`) regression or classification while caching
frozen prefix activations across epochs.

## Usage

``` r
prithvi_finetune(
  x,
  y,
  model,
  mode = c("pooled", "patches"),
  task = c("auto", "regression", "binary", "multiclass"),
  pooling = c("mean", "cls"),
  temporal_pooling = c("mean", "concat"),
  sensor = "hls2-s30",
  num_frames = NULL,
  multi_temporal = FALSE,
  metadata = c("none", "full", "time", "location"),
  datetime = NULL,
  lonlat = NULL,
  input_scale = c("hls", "raw_dn"),
  na_action = c("error", "prithvi_nodata"),
  zero_is_nodata = FALSE,
  rank = 4L,
  alpha = 8,
  dropout = 0.05,
  targets = c("qkv", "proj"),
  blocks = NULL,
  clone = TRUE,
  epochs = 25L,
  lr = 0.002,
  weight_decay = 0.01,
  batch_size = 4L,
  seed = 42L
)

# S3 method for class 'prithvi_finetuned'
print(x, ...)
```

## Arguments

- x:

  Single-date or multi-temporal HLS inputs (accepted by
  [`prithvi_prepare_tensor()`](https://alrobles.github.io/rprithvi/reference/prithvi_prepare_tensor.md)).

- y:

  Supervision targets:

  - `mode = "pooled"`: vector of length `B`;

  - `mode = "patches"`: a
    [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html),
    list of `B` single-layer `SpatRaster`s, or numeric matrix
    `(B, L_hw)` where `L_hw = (H/P) * (W/P)` (`NA` permitted on masked
    cells).

- model:

  A `PrithviEncoder` module.

- mode:

  Supervision granularity: `"pooled"` (default) or `"patches"`.

- task:

  `"auto"`, `"regression"`, `"binary"`, or `"multiclass"`.

- pooling:

  Pooling when `mode = "pooled"` (`"mean"` or `"cls"`).

- temporal_pooling:

  Temporal patch aggregation across `T` frames when `mode = "patches"`:
  `"mean"` (`D` features per spatial patch) or `"concat"` (`T * D`
  features per spatial patch).

- sensor:

  Sensor identifier in
  [`prithvi_sensors()`](https://alrobles.github.io/rprithvi/reference/prithvi_sensors.md)
  (default `"hls2-s30"`).

- num_frames, multi_temporal, input_scale, na_action, zero_is_nodata:

  Forwarded to
  [`prithvi_prepare_tensor()`](https://alrobles.github.io/rprithvi/reference/prithvi_prepare_tensor.md).

- metadata, datetime, lonlat:

  Forwarded to
  [`prithvi_encode_metadata()`](https://alrobles.github.io/rprithvi/reference/prithvi_encode_metadata.md).

- rank, alpha, dropout, targets, blocks:

  LoRA parameters forwarded to
  [`prithvi_inject_lora()`](https://alrobles.github.io/rprithvi/reference/prithvi_inject_lora.md)
  when `model` is not yet adapted (defaults to final 2 blocks for fast
  adaptation).

- clone:

  Logical; deep-copy `model` before adaptation/training so the caller's
  encoder (even if already LoRA-adapted) is never mutated in-place
  (default `TRUE`).

- epochs:

  Positive integer training epochs (default `25L`).

- lr:

  Learning rate for `optim_adamw` (default `2e-3`).

- weight_decay:

  Weight decay for `optim_adamw` (default `1e-2`).

- batch_size:

  Mini-batch size (default `4L`).

- seed:

  Optional integer random seed (preserves both R `.Random.seed` and
  `'LibTorch'` RNG state).

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_finetuned"` containing `encoder` (the
LoRA-adapted `PrithviEncoder`), `head` (`nn_linear`), `mode`, `task`,
`pooling`, `temporal_pooling`, `num_frames`, `patch_tokens_t`,
`head_in_dim`, `sensor`, `input_scale`, `metadata`, `na_action`,
`zero_is_nodata`, `y_mean`, `y_sd`, `levels`, `out_dim`, `lora_summary`,
`lora_config`, and `loss_history`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
chips <- array(runif(6 * 6 * 2 * 32 * 32, 200, 3000), dim = c(6L, 6L, 2L, 32L, 32L))
y <- c(12.5, 18.0, 25.4, 30.1, 41.2, 50.0)
ft <- prithvi_finetune(chips, y, model = mini, rank = 2L, epochs = 10L, seed = 42L)
predict(ft, chips[1:2, , , , , drop = FALSE])
#> [1] 28.24120 29.90929
```
