# Print a `prithvi_aoa` Object

Print a `prithvi_aoa` Object

## Usage

``` r
# S3 method for class 'prithvi_aoa'
print(x, ...)
```

## Arguments

- x:

  A `"prithvi_aoa"` object returned by
  [`prithvi_aoa()`](https://alrobles.github.io/rprithvi/reference/prithvi_aoa.md).

- ...:

  Ignored.

## Value

`x`, invisibly.

## Examples

``` r
set.seed(1)
aoa <- prithvi_aoa(matrix(rnorm(120), nrow = 30), k_folds = 3L)
print(aoa)
#> <prithvi_aoa> Area of Applicability
#>   scored rows     : 30
#>   inside AOA      : 28 (93.3%)
#>   threshold       : 0.6710
#>   d_bar           : 2.6684
```
