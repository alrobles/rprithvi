# Row-Wise Cosine Similarity Between 'Prithvi-EO-2.0' Embeddings

Computes cosine similarity across numeric matrices or
`"prithvi_embeddings"` objects using overflow-safe L2 row normalization.

## Usage

``` r
prithvi_cosine_similarity(x, y = NULL, query_idx = NULL)
```

## Arguments

- x:

  Numeric matrix `(N, D)` or `"prithvi_embeddings"` object.

- y:

  Optional numeric matrix `(M, D)` or `"prithvi_embeddings"` object.

- query_idx:

  Optional 1-based row index of `x` returning a similarity vector of
  length `N`.

## Value

Numeric vector (when `query_idx` is set) or similarity matrix.

## Examples

``` r
m <- matrix(rnorm(20), nrow = 4)
prithvi_cosine_similarity(m, query_idx = 1L)
#> [1]  1.0000000 -0.2877438 -0.6338306  0.1803946
```
