# Fetch Single-Date or Multi-Temporal 6-Band HLS Chips from STAC

Queries a STAC API (Microsoft Planetary Computer by default) for 6-band
Harmonized Landsat Sentinel-2 (`hls2-s30`, `hls2-l30`) or Sentinel-2 /
Landsat surface-reflectance scenes at `(lon, lat)`, signs asset URLs,
and reprojects onto a co-registered UTM grid of `(chip_size, chip_size)`
pixels (default `224 x 224` at `30` m = `6.72 km` footprint). When
`n_frames > 1L`, selects `n_frames` chronologically ordered, temporally
spread acquisitions for native 3D multi-temporal 'Prithvi-EO-2.0'
inference.

## Usage

``` r
prithvi_fetch_chip(
  lon,
  lat,
  sensor = "hls2-s30",
  datetime = "2024-01-01/2025-07-01",
  n_frames = 1L,
  max_cloud = 40,
  chip_size = 224L,
  gsd = NULL,
  max_zero_frac = 0.05,
  hard_zero_frac = 0.5,
  stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1",
  sign_planetary_computer = TRUE,
  cache_dir = NULL
)
```

## Arguments

- lon, lat:

  Numeric WGS84 point coordinates.

- sensor:

  Sensor identifier (default `"hls2-s30"`; see
  [`prithvi_stac_asset_map()`](https://alrobles.github.io/rprithvi/reference/prithvi_stac_asset_map.md)).

- datetime:

  ISO-8601 datetime interval, e.g. `"2024-01-01/2025-07-01"`.

- n_frames:

  Positive integer number of temporal acquisitions to retrieve (`1L`
  default returns a single
  [`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html);
  `> 1L` returns a chronologically ordered `list` of `n_frames`
  `SpatRaster`s).

- max_cloud:

  Numeric maximum acceptable `eo:cloud_cover` percent (default `40`).

- chip_size:

  Positive integer chip side length in pixels (default `224L`).

- gsd:

  Optional output resolution in meters (defaults to `30` m).

- max_zero_frac:

  Preferred maximum zero/`NA`/nodata fraction (default `0.05`).

- hard_zero_frac:

  Hard rejection threshold on zero/`NA`/nodata fraction (default
  `0.50`).

- stac_url:

  STAC API endpoint URL.

- sign_planetary_computer:

  Logical; sign assets via
  [`rstac::items_sign_planetary_computer()`](https://brazil-data-cube.github.io/rstac/reference/items_sign_planetary_computer.html)
  (default `TRUE`).

- cache_dir:

  Optional directory to cache fetched GeoTIFF chips.

## Value

A 6-layer
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
when `n_frames == 1L`, or a chronologically sorted `list` of `n_frames`
6-layer
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)s
when `n_frames > 1L`.

## Examples

``` r
if (FALSE) { # interactive() && requireNamespace("rstac", quietly = TRUE)
chip <- prithvi_fetch_chip(-103.6583, 19.2431, sensor = "hls2-s30", chip_size = 64L)
}
```
