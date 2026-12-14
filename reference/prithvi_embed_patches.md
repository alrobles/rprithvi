# Extract Dense Patch Embeddings as a 'SpatRaster'

Runs a 'Prithvi-EO-2.0' encoder on a single chip or single
multi-temporal sequence (`B = 1`, `T >= 1`) and returns the spatial
patch representation on grid `(H / P, W / P)` aligned to the input
extent and CRS. For multi-temporal sequences (`T > 1`), patch tokens
`(T, H/P, W/P, D)` can either be averaged across time
(`temporal_pooling = "mean"`, yielding `D` layers) or concatenated
across time (`temporal_pooling = "concat"`, yielding `T * D` layers
matching TerraTorch `prepare_features_for_image_model`).

## Usage

``` r
prithvi_embed_patches(
  x,
  model,
  sensor = "hls2-s30",
  mean = NULL,
  std = NULL,
  gsd = NULL,
  num_frames = NULL,
  multi_temporal = FALSE,
  n_pcs = NULL,
  temporal_pooling = c("mean", "concat"),
  metadata = c("none", "full", "time", "location"),
  datetime = NULL,
  lonlat = NULL,
  input_scale = c("hls", "raw_dn"),
  na_action = c("error", "prithvi_nodata"),
  zero_is_nodata = FALSE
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

- n_pcs:

  Optional positive integer number of principal components via
  `stats::prcomp(center = TRUE, scale. = FALSE)`.

- temporal_pooling:

  Temporal aggregation across `T` frames: `"mean"` (default;
  `(H/P, W/P, D)`) or `"concat"` (`(H/P, W/P, T * D)`).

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

## Value

A
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
of dimension `(H / P, W / P)` sharing the spatial extent and CRS of `x`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
r <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 200, 3000))
pr <- prithvi_embed_patches(r, model = mini, n_pcs = 3L)
pr
#> class       : SpatRaster
#> size        : 2, 2, 3  (nrow, ncol, nlyr)
#> resolution  : 180, 90  (x, y)
#> extent      : -180, 180, -90, 90  (xmin, xmax, ymin, ymax)
#> coord. ref. : lon/lat WGS 84 (CRS84) (OGC:CRS84)
#> source(s)   : memory
#> names       : prithvi_pc_01, prithvi_pc_02, prithvi_pc_03
#> min values  :     -2.414383,     -3.172622,     -2.088911
#> max values  :      3.288925,      1.635177,      1.159474
```
