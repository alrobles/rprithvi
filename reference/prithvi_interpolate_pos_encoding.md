# Interpolate 'Prithvi-EO-2.0' 3D Positional Encoding Across Arbitrary Grids

Reproduces `prithvi_mae._interpolate_pos_encoding`: evaluates exact 3D
sinusoidal embeddings at `(t_patches, base_h, base_w)` and, whenever
`(h_patches, w_patches)` differs from `(base_h, base_w)`, applies
per-frame 2D bicubic interpolation (`align_corners = TRUE`) across
spatial patch tokens.

## Usage

``` r
prithvi_interpolate_pos_encoding(
  grid_size,
  base_hw = 14L,
  embed_dim = 1024L,
  device = "cpu"
)
```

## Arguments

- grid_size:

  Target patch grid `c(t_patches, h_patches, w_patches)`.

- base_hw:

  Base pretraining spatial grid `c(base_h, base_w)` or scalar (`14L` for
  `patch_size = 16` at `224x224`; `16L` for `patch_size = 14`).

- embed_dim:

  Positive integer embedding dimension divisible by `16`.

- device:

  Target `'LibTorch'` device (default `"cpu"`).

## Value

A contiguous `float32` `torch_tensor` of shape
`(1, 1 + t_patches * h_patches * w_patches, embed_dim)`.

## Examples

``` r
pe_interp <- prithvi_interpolate_pos_encoding(c(1L, 16L, 16L), base_hw = 14L, embed_dim = 192L)
as.integer(pe_interp$shape)
#> [1]   1 257 192
```
