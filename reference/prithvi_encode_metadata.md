# Encode 'Prithvi-EO-2.0' Temporal and Geographic Metadata Tensors

Builds the `(B, T, 2)` `temporal_coords` (`[year, julian_day]`) and
`(B, 2)` `location_coords` (`[lat, lon]`) tensors consumed by `-TL`
'Prithvi-EO-2.0' encoders. By default (`metadata = "none"`), both
entries are `NULL`, invoking Prithvi's pretrained coordinate-dropout
pathway and preventing geographic or seasonal shortcut leakage during
ecological evaluation.

## Usage

``` r
prithvi_encode_metadata(
  batch_size,
  num_frames = 1L,
  datetime = NULL,
  lonlat = NULL,
  metadata = c("none", "full", "time", "location"),
  device = "cpu"
)
```

## Arguments

- batch_size:

  Positive integer batch size `B`.

- num_frames:

  Positive integer temporal sequence length `T` (default `1L`).

- datetime:

  Optional acquisition dates/timestamps:

  - ISO-8601 character vector, `Date`, or `POSIXt` of length `1`, `T`
    (recycled across `B`), `B` (when `T == 1`), or `B * T`;

  - a `list` of length `B`, each containing `T` timestamps; or

  - a numeric matrix `(T, 2)` / 3D array `(B, T, 2)` giving
    `[year, julian_day]`. Required when `metadata` is `"full"` or
    `"time"`.

- lonlat:

  Optional WGS84 coordinates in user-standard `(lon, lat)` order:
  length-2 numeric vector `c(lon, lat)`, 2-column matrix `(B, 2)`, or
  `data.frame` with `lon`/`lat` columns. Converted internally to
  Prithvi's `[lat, lon]` tensor layout. Required when `metadata` is
  `"full"` or `"location"`.

- metadata:

  One of `"none"` (default), `"full"`, `"time"`, or `"location"`.

- device:

  Target `'LibTorch'` device (default `"cpu"`).

## Value

A named list `list(temporal_coords = ..., location_coords = ...)` where
disabled components are `NULL`.

## Examples

``` r
prithvi_encode_metadata(batch_size = 2L, num_frames = 4L, metadata = "none")
#> $temporal_coords
#> NULL
#> 
#> $location_coords
#> NULL
#> 
prithvi_encode_metadata(
  batch_size = 1L,
  num_frames = 2L,
  datetime = c("2024-03-15", "2024-08-20"),
  lonlat = c(-103.6583, 19.2431),
  metadata = "full"
)
#> $temporal_coords
#> torch_tensor
#> (1,.,.) = 
#>  2024    75
#>   2024   233
#> [ CPUFloatType{1,2,2} ]
#> 
#> $location_coords
#> torch_tensor
#>   19.2431 -103.6583
#> [ CPUFloatType{1,2} ]
#> 
```
