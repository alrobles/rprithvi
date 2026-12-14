# 'Prithvi-EO-2.0-TL' Geographic Location Encoder Module

Encodes per-chip `(latitude, longitude)` tensors of shape `(B, 2)`
(`lat` in column 1, `lon` in column 2) into `(B, 1, embed_dim)`,
matching `prithvi_mae.LocationEncoder` (`location_embed_enc.scale`).

## Usage

``` r
prithvi_location_encoder(embed_dim = 1024L, trainable_scale = TRUE)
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
instance (`PrithviLocationEncoder`).

## Examples

``` r
le <- prithvi_location_encoder(embed_dim = 32L, trainable_scale = TRUE)
lc <- torch::torch_tensor(matrix(c(19.24, -103.65), nrow = 1L))
as.integer(le(lc)$shape)
#> [1]  1  1 32
```
