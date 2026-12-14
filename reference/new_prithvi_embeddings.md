# Construct a 'Prithvi-EO-2.0' Embeddings Object

Creates an S3 object of class `"prithvi_embeddings"` holding pooled
`[CLS]` and/or mean-pooled spatio-temporal patch embedding matrices
produced by
[`prithvi_embed()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed.md),
together with model, temporal, sensor, and checksum provenance.

## Usage

``` r
new_prithvi_embeddings(
  emb_mean = NULL,
  emb_cls = NULL,
  ids = NULL,
  model_id = NA_character_,
  num_frames = 1L,
  sensor = NA_character_,
  gsd = NA_real_,
  metadata_mode = "none",
  weights_sha256 = NA_character_
)
```

## Arguments

- emb_mean:

  Optional numeric matrix `(B, D)` of mean-pooled patch embeddings
  (`NULL` when `"mean"` pooling was not requested).

- emb_cls:

  Optional numeric matrix `(B, D)` of `[CLS]` token embeddings (`NULL`
  when `"cls"` pooling was not requested).

- ids:

  Optional vector of length `B` identifying each embedded chip or
  multi-temporal sequence.

- model_id:

  Character scalar identifying the 'Prithvi-EO-2.0' variant (e.g.
  `"eo-2.0-300m"`, `"eo-2.0-tiny-tl"`, or `"synthetic"`).

- num_frames:

  Positive integer number of temporal frames `T` per sample (default
  `1L`).

- sensor:

  Character scalar sensor name (e.g. `"hls2-s30"` or `"custom"`).

- gsd:

  Numeric scalar ground sample distance in meters per pixel (or
  `NA_real_` when unknown).

- metadata_mode:

  Metadata mode used at inference: `"none"` (default), `"full"`,
  `"time"`, or `"location"`.

- weights_sha256:

  Character scalar SHA-256 digest of the `.safetensors` weights used
  (`NA_character_` when unknown).

## Value

An S3 list of class `"prithvi_embeddings"` with elements `emb_mean`
(numeric matrix `(B, D)` or `NULL`), `emb_cls` (numeric matrix `(B, D)`
or `NULL`), `ids`, `model_id`, `num_frames`, `sensor`, `gsd`,
`metadata_mode`, and `weights_sha256`.

## Examples

``` r
emb <- new_prithvi_embeddings(
  emb_mean = matrix(rnorm(6), nrow = 2, ncol = 3),
  emb_cls  = matrix(rnorm(6), nrow = 2, ncol = 3),
  ids      = c("site_a", "site_b"),
  model_id = "eo-2.0-300m",
  num_frames = 4L,
  sensor   = "hls2-s30",
  gsd      = 30
)
print(emb)
#> Prithvi-EO-2.0 embeddings object (prithvi_embeddings)
#>   observations:    2
#>   temporal frames: 4
#>   embedding dim:   3
#>   poolings:        mean, cls
#>   model:           eo-2.0-300m
#>   sensor:          hls2-s30
#>   gsd:             30 m/px
#>   metadata mode:   none
as.matrix(emb)
#>            [,1]      [,2]       [,3]
#> [1,]  0.5429963 0.4681544 -1.3045435
#> [2,] -0.9140748 0.3629513  0.7377763
as.data.frame(emb)
#>       id   emb_0001  emb_0002   emb_0003
#> 1 site_a  0.5429963 0.4681544 -1.3045435
#> 2 site_b -0.9140748 0.3629513  0.7377763
```
