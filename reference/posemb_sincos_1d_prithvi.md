# 1D Sine-Cosine Positional Encoding ('Prithvi-EO-2.0')

Computes the 1D sinusoidal positional encoding used by the
'Prithvi-EO-2.0' temporal and geographic coordinate encoders. Matches
upstream `prithvi_mae._get_1d_sincos_embed_from_grid_torch` bit-for-bit:
frequencies divide `0:(embed_dim / 2 - 1)` by `embed_dim / 2` (rather
than `half - 1`) and concatenate all `sin` channels before all `cos`
channels.

## Usage

``` r
posemb_sincos_1d_prithvi(pos, embed_dim = 64L, temperature = 10000)
```

## Arguments

- pos:

  Numeric vector or floating-point `torch_tensor` of positions to encode
  (length `M`).

- embed_dim:

  Positive even integer feature dimension.

- temperature:

  Positive numeric frequency base (default `10000`).

## Value

A contiguous `torch_tensor` of shape `(M, embed_dim)`.

## Examples

``` r
pe <- posemb_sincos_1d_prithvi(c(0, 1, 2, 3), embed_dim = 64L)
as.integer(pe$shape)
#> [1]  4 64
```
