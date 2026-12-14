# Inject Low-Rank Adapters ('LoRA') into a 'Prithvi-EO-2.0' Encoder

Freezes all pretrained parameters of a `PrithviEncoder` and injects
trainable
[`prithvi_lora_linear()`](https://alrobles.github.io/rprithvi/reference/prithvi_lora_linear.md)
adapters into selected Vision Transformer linear layers (`"qkv"`,
`"proj"`, `"fc1"`, `"fc2"`) across `blocks`. By default (`clone = TRUE`)
deep-copies `model` first so the caller's frozen backbone is never
mutated.

## Usage

``` r
prithvi_inject_lora(
  model,
  rank = 4L,
  alpha = 8,
  dropout = 0.05,
  targets = c("qkv", "proj"),
  blocks = NULL,
  train_norm = TRUE,
  clone = TRUE
)
```

## Arguments

- model:

  A `PrithviEncoder` module (from
  [`prithvi_load_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_load_encoder.md)
  or
  [`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md)).

- rank:

  Positive integer LoRA rank `r` (default `4L`).

- alpha:

  Positive numeric LoRA scaling factor (default `8.0`).

- dropout:

  Numeric LoRA dropout probability in `[0, 1)` (default `0.05`).

- targets:

  Subset of `c("qkv", "proj", "fc1", "fc2")` (default
  `c("qkv", "proj")`).

- blocks:

  Optional 1-based integer vector of Transformer blocks
  (`1..model$depth`) to adapt. Defaults (`NULL`) to the final 4 blocks
  (`max(1, depth - 3):depth`).

- train_norm:

  Logical; keep terminal `norm` LayerNorm trainable (default `TRUE`).

- clone:

  Logical; deep-copy `model` before adapter injection (default `TRUE`).

## Value

The LoRA-adapted `PrithviEncoder` carrying attribute `"lora_config"`.

## Examples

``` r
mini <- prithvi_synthetic_encoder()
lora_enc <- prithvi_inject_lora(mini, rank = 2L, alpha = 4)
prithvi_lora_summary(lora_enc)
#>   trainable_params frozen_params total_params trainable_pct
#> 1              832         74626        75458        1.1026
```
