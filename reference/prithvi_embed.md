# Extract 'Prithvi-EO-2.0' Embeddings from Single-Date or Multi-Temporal Chips

Runs a 'Prithvi-EO-2.0' Vision Transformer encoder (`tiny-TL`,
`100M-TL`, `300M`, `300M-TL`, `600M`, `600M-TL`, or
[`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md))
over single-date (`T = 1`) or multi-temporal (`T >= 1`) HLS satellite
imagery and returns pooled `[CLS]` and/or mean-pooled spatio-temporal
patch embeddings as a `"prithvi_embeddings"` object.

## Usage

``` r
prithvi_embed(
  x,
  model,
  sensor = "hls2-s30",
  mean = NULL,
  std = NULL,
  gsd = NULL,
  num_frames = NULL,
  multi_temporal = FALSE,
  pooling = c("mean", "cls"),
  metadata = c("none", "full", "time", "location"),
  datetime = NULL,
  lonlat = NULL,
  batch_size = 16L,
  input_scale = c("hls", "raw_dn"),
  na_action = c("error", "prithvi_nodata"),
  zero_is_nodata = FALSE,
  ids = NULL
)
```

## Arguments

- x:

  Input data:

  - a
    [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
    with `6` layers (`T = 1`) or `6 * T` stacked layers (or a named
    10-band Sentinel-2 raster automatically subsetted to the 6 HLS
    bands);

  - a `list` of `B` `SpatRaster`s (`multi_temporal = FALSE`), a `list`
    of `T` temporal `SpatRaster`s (`multi_temporal = TRUE`), or a nested
    `list` of `B` lists of `T` `SpatRaster`s;

  - a numeric `array` or `torch_tensor` of shape `(6, H, W)`,
    `(B, 6, H, W)`, `(6, T, H, W)` (`multi_temporal = TRUE`), or
    `(B, 6, T, H, W)`.

- model:

  A `PrithviEncoder`
  [`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
  returned by
  [`prithvi_load_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_load_encoder.md)
  or
  [`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md).

- sensor:

  Preconfigured sensor name from
  [`prithvi_sensors()`](https://alrobles.github.io/rprithvi/reference/prithvi_sensors.md)
  (default `"hls2-s30"`).

- mean, std:

  Optional explicit length-6 numeric vectors overriding sensor `mean`
  and `std`.

- gsd:

  Optional positive scalar ground sample distance override (meters).

- num_frames:

  Optional expected temporal frame count `T`.

- multi_temporal:

  Logical; when `TRUE`, interprets a flat `list` of `T` `SpatRaster`s or
  a 4D `(6, T, H, W)` array/tensor as a single `B = 1` multi-temporal
  sequence of `T` frames (default `FALSE`; automatically set to `TRUE`
  when omitted and `attr(x, "multi_temporal")` is `TRUE`, e.g. from
  [`prithvi_fetch_chip()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chip.md)
  with `n_frames > 1`).

- pooling:

  Character vector of poolings to compute: `"mean"`, `"cls"`, or both
  (default `c("mean", "cls")`).

- metadata:

  Metadata injection mode: `"none"` (default; omits temporal and
  location coordinates across all models to prevent spatial/date
  shortcut leakage), `"full"`, `"time"`, or `"location"`. Note:
  coordinate encodings are active only on `-TL` architectures
  (`model$temporal_encoding` / `model$location_encoding`).

- datetime:

  Optional acquisition dates/timestamps used when `metadata` is `"full"`
  or `"time"` (inferred from `SpatRaster` attributes or
  [`terra::time()`](https://rspatial.github.io/terra/reference/time.html)
  when `NULL`).

- lonlat:

  Optional WGS84 `(lon, lat)` coordinates used when `metadata` is
  `"full"` or `"location"` (inferred from georeferenced `SpatRaster`s
  when `NULL`).

- batch_size:

  Positive integer mini-batch size per forward pass (default `16L`;
  lowered automatically to `4L` on `xpu`/`mps` when unspecified).

- input_scale:

  Either `"hls"` (default; values already in `0..10000` HLS surface
  reflectance units) or `"raw_dn"` (applies sensor `scale_factor` and
  `add_offset`, e.g. for raw Landsat Collection-2 Level-2 integers).

- na_action:

  Missing-data policy: `"error"` (default; fail closed on `NA`) or
  `"prithvi_nodata"` (replaces `NA` and sensor `nodata` `-9999` values
  post-normalization with `1e-4`, matching upstream `inference.py`).

- zero_is_nodata:

  Logical; when `na_action = "prithvi_nodata"`, also treat exact `0`
  reflectance values as nodata (`1e-4`), matching `geoseek` STAC fill
  conventions (default `FALSE`).

- ids:

  Optional observation identifier vector of length `B`.

## Value

An S3 object of class `"prithvi_embeddings"` (see
[`new_prithvi_embeddings()`](https://alrobles.github.io/rprithvi/reference/new_prithvi_embeddings.md)).

## Examples

``` r
mini <- prithvi_synthetic_encoder()
x <- array(runif(2 * 6 * 3 * 32 * 32, 200, 3000), dim = c(2L, 6L, 3L, 32L, 32L))
emb <- prithvi_embed(x, model = mini, sensor = "hls2-s30")
dim(emb)
#> [1]  2 32
```
