# Summarize Trainable vs. Frozen Parameters of a 'Prithvi-EO-2.0' Encoder

Summarize Trainable vs. Frozen Parameters of a 'Prithvi-EO-2.0' Encoder

## Usage

``` r
prithvi_lora_summary(model)
```

## Arguments

- model:

  A
  [`torch::nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
  (such as the output of
  [`prithvi_inject_lora()`](https://alrobles.github.io/rprithvi/reference/prithvi_inject_lora.md)).

## Value

One-row `data.frame` with `trainable_params`, `frozen_params`,
`total_params`, and `trainable_pct`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
prithvi_lora_summary(prithvi_inject_lora(mini, rank = 2L))
#>   trainable_params frozen_params total_params trainable_pct
#> 1              832         74626        75458        1.1026
```
