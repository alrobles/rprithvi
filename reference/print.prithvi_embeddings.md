# Print 'Prithvi-EO-2.0' Embeddings

Print 'Prithvi-EO-2.0' Embeddings

## Usage

``` r
# S3 method for class 'prithvi_embeddings'
print(x, ...)
```

## Arguments

- x:

  A `"prithvi_embeddings"` object.

- ...:

  Ignored.

## Value

`x`, invisibly.

## Examples

``` r
emb <- new_prithvi_embeddings(
  emb_mean = matrix(rnorm(4), nrow = 2),
  ids = c("a", "b"), model_id = "eo-2.0-300m", sensor = "hls2-s30", gsd = 30
)
print(emb)
#> Prithvi-EO-2.0 embeddings object (prithvi_embeddings)
#>   observations:    2
#>   temporal frames: 1
#>   embedding dim:   2
#>   poolings:        mean
#>   model:           eo-2.0-300m
#>   sensor:          hls2-s30
#>   gsd:             30 m/px
#>   metadata mode:   none
```
