# Low-Rank Adaptation ('LoRA') Wrapper for `nn_linear`

Wraps an existing
[`torch::nn_linear`](https://torch.mlverse.org/docs/reference/nn_linear.html)
projection (`attn$qkv`, `attn$proj`, `mlp$fc1`, or `mlp$fc2`) with a
trainable low-rank update \\\Delta W = (\alpha / r) B A\\ (Hu et al.
2022
[doi:10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685)
) while freezing the pretrained base weight and bias tensors and keeping
master LoRA weights in `>= float32` precision.

## Usage

``` r
prithvi_lora_linear(base_linear, rank = 4L, alpha = 8, dropout = 0)
```

## Arguments

- base_linear:

  A
  [`torch::nn_linear`](https://torch.mlverse.org/docs/reference/nn_linear.html)
  module instance.

- rank:

  Positive integer low-rank bottleneck dimension `r` (default `4L`).

- alpha:

  Positive numeric scaling factor (default `8.0`).

- dropout:

  Numeric dropout probability in `[0, 1)` (default `0.0`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviLoRALinear`).

## Examples

``` r
base_fc <- torch::nn_linear(32L, 64L, bias = TRUE)
lora_fc <- prithvi_lora_linear(base_fc, rank = 4L, alpha = 8)
x <- torch::torch_randn(c(2L, 5L, 32L))
max(abs(as.numeric((lora_fc(x) - base_fc(x))$cpu())))
#> [1] 0
```
