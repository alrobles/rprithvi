# 'Prithvi-EO-2.0' Spatio-Temporal Vision Transformer Encoder Module

Native
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
implementation of `PrithviViT` (`prithvi_mae.py`), supporting all six
official 'IBM' / 'NASA' 'Prithvi-EO-2.0' architectures (`tiny-TL`,
`100M-TL`, `300M`, `300M-TL`, `600M`, `600M-TL`) across arbitrary
`T >= 1` temporal frame counts and arbitrary spatial multiples of
`patch_size`.

## Usage

``` r
prithvi_encoder_module(
  img_size = 224L,
  patch_size = c(1L, 16L, 16L),
  num_frames = 4L,
  in_chans = 6L,
  embed_dim = 1024L,
  depth = 24L,
  num_heads = 16L,
  mlp_ratio = 4,
  coords_encoding = character(0),
  coords_scale_learn = TRUE
)
```

## Arguments

- img_size:

  Integer scalar or length-2 vector giving the reference pretraining
  spatial size in pixels (default `224L`), used to anchor the base 2D
  positional grid `(img_size / P_h, img_size / P_w)` prior to bicubic
  interpolation.

- patch_size:

  Integer scalar (`P -> c(1L, P, P)`) or length-3 integer vector
  `c(P_t, P_h, P_w)` (default `c(1L, 16L, 16L)`; `c(1L, 14L, 14L)` for
  `600M` variants).

- num_frames:

  Positive integer reference temporal frame count (default `4L`);
  inference dynamically accepts any `T >= 1` divisible by `P_t`.

- in_chans:

  Positive integer spectral band count (default `6L` for HLS).

- embed_dim:

  Positive integer hidden dimension divisible by `16` and by `num_heads`
  (default `1024L`).

- depth:

  Positive integer number of Transformer blocks (default `24L`).

- num_heads:

  Positive integer number of attention heads (default `16L`).

- mlp_ratio:

  Positive numeric MLP hidden ratio (default `4.0`).

- coords_encoding:

  Character vector subset of `c("time", "location")` enabling
  [`prithvi_temporal_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_temporal_encoder.md)
  and/or
  [`prithvi_location_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_location_encoder.md)
  (default `character(0)` for non-`-TL` models; `c("time", "location")`
  for `-TL` models).

- coords_scale_learn:

  Logical; whether coordinate scales are learnable `nn_parameter`
  scalars matching `-TL` checkpoints (default `TRUE`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviEncoder`) whose `$forward()` accepts 4D `(B, C, H, W)`
or 5D `(B, C, T, H, W)` tensors and returns a named list with `tokens`
(`(B, 1 + t*h*w, embed_dim)`), `cls` (`(B, embed_dim)`), `mean`
(`(B, embed_dim)` averaged over spatio-temporal patch tokens excluding
`[CLS]`), and `grid_size` (`c(t, h, w)`).

## Examples

``` r
enc <- prithvi_synthetic_encoder()
enc$embed_dim
#> [1] 32
```
