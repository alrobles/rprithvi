# 3D Spatio-Temporal Sine-Cosine Positional Encoding ('Prithvi-EO-2.0')

Computes the deterministic 3D sinusoidal positional encoding over
`(t_size, h_size, w_size)` patch grids matching
`prithvi_mae.get_3d_sincos_pos_embed` bit-for-bit. Partitions
`embed_dim` (`embed_dim %% 16 == 0`) into `(6/16, 6/16, 4/16)` channels
for width, height, and time respectively, evaluates trigonometric tables
in IEEE-754 `float64` before casting to `float32`, concatenates
`[w, h, t]` columns with `w` varying fastest across tokens, and
optionally prepends a zero `[CLS]` row.

## Usage

``` r
posemb_sincos_3d(
  grid_size,
  embed_dim = 1024L,
  add_cls_token = TRUE,
  device = "cpu"
)
```

## Arguments

- grid_size:

  Integer vector `c(t_size, h_size, w_size)` of positive grid extents.

- embed_dim:

  Positive integer embedding dimension divisible by `16` (default
  `1024L`).

- add_cls_token:

  Logical; whether to prepend a zero row for `[CLS]` (default `TRUE`).

- device:

  Target `'LibTorch'` device (default `"cpu"`).

## Value

A contiguous `float32` `torch_tensor` of shape
`(1, 1 + t*h*w, embed_dim)` when `add_cls_token = TRUE`, or
`(1, t*h*w, embed_dim)` when `add_cls_token = FALSE`.

## Examples

``` r
pe3d <- posemb_sincos_3d(c(4L, 14L, 14L), embed_dim = 192L)
as.integer(pe3d$shape)
#> [1]   1 785 192
```
