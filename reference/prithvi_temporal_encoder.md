# 'Prithvi-EO-2.0-TL' Temporal Coordinate Encoder Module

Encodes per-frame calendar `(year, julian_day)` tensors of shape
`(B, T, 2)` into `(B, T * tokens_per_frame, embed_dim)` using learned or
unit scaling, matching `prithvi_mae.TemporalEncoder`
(`temporal_embed_enc.scale`).

## Usage

``` r
prithvi_temporal_encoder(embed_dim = 1024L, trainable_scale = TRUE)
```

## Arguments

- embed_dim:

  Positive even integer embedding dimension.

- trainable_scale:

  Logical; when `TRUE` (default for `-TL` checkpoints), `scale` is
  registered as a learnable `nn_parameter` initialized at `0.1`; when
  `FALSE`, registered as a fixed `nn_buffer` of `1.0`.

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviTemporalEncoder`).

## Examples

``` r
te <- prithvi_temporal_encoder(embed_dim = 32L, trainable_scale = TRUE)
tc <- torch::torch_tensor(array(c(2024, 180), dim = c(1L, 1L, 2L)))
as.integer(te(tc, tokens_per_frame = 4L)$shape)
#> [1]  1  4 32
```
