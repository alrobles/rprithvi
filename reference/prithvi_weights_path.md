# Resolve, Cache, and Verify 'Prithvi-EO-2.0' 'SafeTensors' Weights

Resolves a registry identifier (see
[`prithvi_weights_registry()`](https://alrobles.github.io/rprithvi/reference/prithvi_weights_registry.md))
or an existing local `.safetensors` path. Missing registry files are
downloaded atomically into
`tools::R_user_dir("rprithvi", which = "cache")` and verified against
their pinned 'SHA-256' digest.

## Usage

``` r
prithvi_weights_path(
  weights = "eo-2.0-300m",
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

- cache_dir:

  Character scalar or `NULL`; cache directory defaulting to
  `getOption("rprithvi.cache_dir")`, falling back to
  `tools::R_user_dir("rprithvi", which = "cache")`.

- verify_sha256:

  Logical scalar; verify 'SHA-256' checksum (default `TRUE`).

- quiet:

  Logical scalar; suppress download progress messages (default `FALSE`).

## Value

Normalized file path (`character(1)`) to the `.safetensors` weights.

## Examples

``` r
if (FALSE) { # interactive() && torch::torch_is_installed()
prithvi_weights_path("eo-2.0-tiny-tl-fp16")
}
```
