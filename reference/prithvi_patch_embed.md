# 3D Spatio-Temporal Patch Embedding Module ('Prithvi-EO-2.0')

Projects 5D `(B, C, T, H, W)` multi-temporal satellite cubes into
flattened `(B, t * h * w, embed_dim)` patch token sequences using a
non-overlapping
[`torch::nn_conv3d`](https://torch.mlverse.org/docs/reference/nn_conv3d.html)
layer (`patch_embed.proj.{weight,bias}`), matching
`prithvi_mae.PatchEmbed` bit-for-bit.

## Usage

``` r
prithvi_patch_embed(
  patch_size = c(1L, 16L, 16L),
  in_chans = 6L,
  embed_dim = 1024L,
  bias = TRUE
)
```

## Arguments

- patch_size:

  Integer scalar (spatial patch size `P`, expanded to `c(1L, P, P)`) or
  length-3 integer vector `c(P_t, P_h, P_w)` (default
  `c(1L, 16L, 16L)`).

- in_chans:

  Positive integer number of spectral bands (default `6L` for HLS V2).

- embed_dim:

  Positive integer token dimension (default `1024L`).

- bias:

  Logical; include conv3d bias term (default `TRUE`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviPatchEmbed`).

## Examples

``` r
pe <- prithvi_patch_embed(patch_size = c(1L, 16L, 16L), in_chans = 6L, embed_dim = 32L)
x <- torch::torch_randn(c(2L, 6L, 4L, 32L, 32L))
as.integer(pe(x)$shape)
#> [1]  2 16 32
```
