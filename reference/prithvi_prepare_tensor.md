# Prepare 'Prithvi-EO-2.0' Spatio-Temporal Tensors from Rasters or Arrays

Converts single-date (`T = 1`) or multi-temporal (`T >= 1`) 6-band HLS
inputs into a z-score normalized 5D `(B, 6, T, H, W)` `float32`
`torch_tensor`, extracting WGS84 centroids and acquisition timestamps
when available.

## Usage

``` r
prithvi_prepare_tensor(
  x,
  sensor = "hls2-s30",
  mean = NULL,
  std = NULL,
  gsd = NULL,
  num_frames = NULL,
  multi_temporal = FALSE,
  patch_hw = 16L,
  input_scale = c("hls", "raw_dn"),
  na_action = c("error", "prithvi_nodata"),
  zero_is_nodata = FALSE,
  device = "cpu"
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

- patch_hw:

  Spatial patch edge length (`16L` default for tiny/100M/300M; `14L` for
  600M), or length-3 integer vector `c(P_t, P_h, P_w)`. Spatio-temporal
  dimensions must be positive multiples of patch size.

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

- device:

  Target compute device (default `"cpu"`).

## Value

A named list with `pixels` (`(B, 6, T, H, W)` `float32` `torch_tensor`),
`num_frames`, `inferred_lonlat`, and `inferred_datetime`, carrying
attribute `"spec"`.

## Examples

``` r
x <- array(runif(6 * 4 * 32 * 32, 200, 3000), dim = c(1L, 6L, 4L, 32L, 32L))
prep <- prithvi_prepare_tensor(x, sensor = "hls2-s30", patch_hw = 16L)
as.integer(prep$pixels$shape)
#> [1]  1  6  4 32 32
```
