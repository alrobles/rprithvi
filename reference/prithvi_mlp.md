# Two-Layer GELU Multilayer Perceptron for 'Prithvi-EO-2.0'

Matches `timm` Vision Transformer `Mlp` (`blocks.{i}.mlp.{fc1,fc2}`).

## Usage

``` r
prithvi_mlp(dim = 1024L, hidden_dim = 4096L)
```

## Arguments

- dim:

  Positive integer input and output dimension.

- hidden_dim:

  Positive integer intermediate dimension (`4 * dim`).

## Value

A
[`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
instance (`PrithviMlp`).

## Examples

``` r
mlp <- prithvi_mlp(dim = 32L, hidden_dim = 128L)
x <- torch::torch_randn(c(2L, 5L, 32L))
as.integer(mlp(x)$shape)
#> [1]  2  5 32
```
