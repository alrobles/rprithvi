# Fetch 6-Band HLS Chips Across Multiple Point Locations

Batch wrapper around
[`prithvi_fetch_chip()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chip.md)
accepting `sf` `POINT` objects or WGS84 `data.frame`s.

## Usage

``` r
prithvi_fetch_chips(
  points,
  lon_col = "lon",
  lat_col = "lat",
  id_col = NULL,
  ...
)
```

## Arguments

- points:

  An `sf` point object or `data.frame` with longitude/latitude columns.

- lon_col, lat_col:

  Column names when `points` is a `data.frame`.

- id_col:

  Optional identifier column name.

- ...:

  Additional arguments forwarded to
  [`prithvi_fetch_chip()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chip.md).

## Value

A named `list` of `SpatRaster`s (when `n_frames = 1L`) or a named `list`
of `n_frames`-element `SpatRaster` lists (when `n_frames > 1L`).

## Examples

``` r
if (FALSE) { # interactive() && requireNamespace("rstac", quietly = TRUE)
pts <- data.frame(id = 1:2, lon = c(-103.65, -99.13), lat = c(19.24, 18.92))
chips <- prithvi_fetch_chips(pts, chip_size = 64L)
}
```
