# Create a Tiny Synthetic 'Prithvi-EO-2.0' Encoder for Offline Testing

Instantiates a compact, frozen
[`prithvi_encoder_module()`](https://alrobles.github.io/rprithvi/reference/prithvi_encoder_module.md)
(`embed_dim = 32L`, `depth = 2L`, `num_heads = 4L`, `img_size = 32L`,
`patch_size = 16L` by default) so unit tests and 'CRAN' examples execute
offline in milliseconds without downloading pretrained checkpoints.

## Usage

``` r
prithvi_synthetic_encoder(
  embed_dim = 32L,
  depth = 2L,
  num_heads = 4L,
  patch_size = 16L,
  img_size = 32L,
  in_chans = 6L,
  coords_encoding = c("time", "location"),
  device = "cpu"
)
```

## Arguments

- embed_dim:

  Positive integer embedding dimension divisible by `16` and `num_heads`
  (default `32L`).

- depth:

  Positive integer Transformer block count (default `2L`).

- num_heads:

  Positive integer attention head count (default `4L`).

- patch_size:

  Integer scalar or length-3 vector (default `16L`).

- img_size:

  Integer reference spatial size (default `32L`).

- in_chans:

  Integer spectral band count (default `6L`).

- coords_encoding:

  Character vector subset of `c("time", "location")` (default
  `c("time", "location")` so `-TL` metadata paths can be tested
  offline).

- device:

  Target compute device (default `"cpu"`).

## Value

A frozen `PrithviEncoder`
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
in [`eval()`](https://rdrr.io/r/base/eval.html) mode on `device`,
carrying attributes `"model_id"` (`"synthetic"`), `"weights_sha256"`
(`"synthetic"`), `"prithvi_device"`, and `"prithvi_dtype"`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
mini$embed_dim
#> [1] 32
```
