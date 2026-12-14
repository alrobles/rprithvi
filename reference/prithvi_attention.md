# Multi-Head Self-Attention Layer for 'Prithvi-EO-2.0'

Implements the `timm` Vision Transformer multi-head self-attention
module used in `PrithviViT` (`blocks.{i}.attn`), with bias enabled on
both `qkv` and `proj` linear projections for 1-to-1 `state_dict`
compatibility.

## Usage

``` r
prithvi_attention(dim = 1024L, num_heads = 16L, qkv_bias = TRUE)
```

## Arguments

- dim:

  Positive integer token embedding dimension (divisible by `num_heads`).

- num_heads:

  Positive integer number of attention heads.

- qkv_bias:

  Logical; include bias on `qkv` projection (default `TRUE`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviAttention`).

## Examples

``` r
attn <- prithvi_attention(dim = 32L, num_heads = 4L)
x <- torch::torch_randn(c(2L, 5L, 32L))
as.integer(attn(x)$shape)
#> [1]  2  5 32
```
