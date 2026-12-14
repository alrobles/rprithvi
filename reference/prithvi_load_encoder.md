# Load a Pretrained 'Prithvi-EO-2.0' Vision Transformer Encoder

Resolves and verifies any of the six official 'Prithvi-EO-2.0'
`.safetensors` checkpoints (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`,
`600M`, `600M-TL` in `fp32` or `fp16`) or a local `.safetensors` file,
validates exact `state_dict` key membership, tensor shapes, storage
precision, and finiteness, freezes all parameters, and moves the encoder
to `device` in [`eval()`](https://rdrr.io/r/base/eval.html) mode.

## Usage

``` r
prithvi_load_encoder(
  weights = "eo-2.0-300m",
  model_id = NULL,
  num_heads = NULL,
  img_size = NULL,
  device = prithvi_default_device(),
  dtype = c("fp32", "fp16", "bf16"),
  cache_dir = getOption("rprithvi.cache_dir"),
  verify_sha256 = TRUE,
  quiet = FALSE
)
```

## Arguments

- weights:

  Character scalar; registry key (e.g. `"eo-2.0-300m"`,
  `"eo-2.0-300m-fp16"`, `"eo-2.0-tiny-tl"`, `"eo-2.0-600m-tl"`) or path
  to an existing `.safetensors` file.

- model_id:

  Optional explicit architecture identifier from
  [`prithvi_models()`](https://alrobles.github.io/rprithvi/reference/prithvi_models.md)
  when loading a custom local `.safetensors` path. Automatically
  inferred from catalog metadata or tensor shapes when `NULL`.

- num_heads:

  Optional positive integer attention head count required when loading a
  custom non-catalog `.safetensors` file whose header lacks `num_heads`
  in `__metadata__`.

- img_size:

  Optional positive integer scalar or length-2 vector giving the
  pretraining reference spatial size for custom `.safetensors` files
  (defaults to header `img_size` metadata or `224L`).

- device:

  Target compute device (`"cuda"`, `"xpu"`, `"mps"`, or `"cpu"`).
  Defaults to
  [`prithvi_default_device()`](https://alrobles.github.io/rprithvi/reference/prithvi_default_device.md).

- dtype:

  Compute precision: `"fp32"` (default; exact IEEE-754 single
  precision), `"fp16"`, or `"bf16"`.

- cache_dir:

  Character scalar or `NULL`; cache directory defaulting to
  `getOption("rprithvi.cache_dir")`, falling back to
  `tools::R_user_dir("rprithvi", which = "cache")`.

- verify_sha256:

  Logical scalar; verify 'SHA-256' checksum (default `TRUE`).

- quiet:

  Logical scalar; suppress download progress messages (default `FALSE`).

## Value

A frozen
[`prithvi_encoder_module()`](https://alrobles.github.io/rprithvi/reference/prithvi_encoder_module.md)
instance in [`eval()`](https://rdrr.io/r/base/eval.html) mode on
`device`, carrying attributes `"model_id"`, `"weights_sha256"`,
`"prithvi_device"`, and `"prithvi_dtype"`.

## Examples

``` r
if (FALSE) { # interactive() && torch::torch_is_installed()
enc <- prithvi_load_encoder("eo-2.0-tiny-tl-fp16", device = "cpu")
}
```
