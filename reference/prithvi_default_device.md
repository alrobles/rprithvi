# Detect Default Compute Device for 'Prithvi-EO-2.0' Inference

Selects the active `getOption("rprithvi.device")` override when set,
otherwise `"cuda"` if a 'CUDA' GPU is available, `"xpu"` if an 'Intel'
'XPU' backend is available, `"mps"` on 'Apple Silicon' when 'Metal
Performance Shaders' are available, or `"cpu"` otherwise.

## Usage

``` r
prithvi_default_device()
```

## Value

A scalar character string (`"cuda"`, `"xpu"`, `"mps"`, or `"cpu"`).

## Examples

``` r
prithvi_default_device()
#> [1] "cpu"
```
