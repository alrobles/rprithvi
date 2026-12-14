# Pre-Norm Vision Transformer Block for 'Prithvi-EO-2.0'

Implements one Pre-Norm Vision Transformer block
(`norm1 -> attn -> residual`, `norm2 -> mlp -> residual`) using
`nn_layer_norm(eps = 1e-5)` to match `PrithviViT`
(`norm_layer = torch.nn.LayerNorm`) and exact `blocks.{i}.*`
`state_dict` keys.

## Usage

``` r
prithvi_block(dim = 1024L, num_heads = 16L, mlp_ratio = 4, qkv_bias = TRUE)
```

## Arguments

- dim:

  Positive integer token dimension.

- num_heads:

  Positive integer attention head count.

- mlp_ratio:

  Positive numeric MLP expansion ratio (default `4.0`).

- qkv_bias:

  Logical; enable bias on `qkv` (default `TRUE`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviBlock`).

## Examples

``` r
blk <- prithvi_block(dim = 32L, num_heads = 4L)
x <- torch::torch_randn(c(2L, 5L, 32L))
as.integer(blk(x)$shape)
#> [1]  2  5 32
```
