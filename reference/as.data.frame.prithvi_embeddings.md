# Coerce 'Prithvi-EO-2.0' Embeddings to a Data Frame

Coerce 'Prithvi-EO-2.0' Embeddings to a Data Frame

## Usage

``` r
# S3 method for class 'prithvi_embeddings'
as.data.frame(
  x,
  row.names = NULL,
  optional = FALSE,
  pooling = c("mean", "cls"),
  ...
)
```

## Arguments

- x:

  A `"prithvi_embeddings"` object.

- row.names:

  `NULL` or character vector of row names.

- optional:

  Logical passed to
  [`base::as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html).

- pooling:

  Which pooling to export (`"mean"` or `"cls"`).

- ...:

  Ignored.

## Value

A `data.frame` with column `id` followed by `emb_0001`..`emb_D`.

## Examples

``` r
emb <- new_prithvi_embeddings(
  emb_mean = matrix(rnorm(4), nrow = 2),
  ids = c("a", "b")
)
as.data.frame(emb)
#>   id   emb_0001     emb_0002
#> 1  a -1.4000435 -2.437263611
#> 2  b  0.2553171 -0.005571287
```
