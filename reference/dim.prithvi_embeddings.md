# Dimensions of 'Prithvi-EO-2.0' Embeddings

Dimensions of 'Prithvi-EO-2.0' Embeddings

## Usage

``` r
# S3 method for class 'prithvi_embeddings'
dim(x)
```

## Arguments

- x:

  A `"prithvi_embeddings"` object.

## Value

An integer vector `c(n_observations, embedding_dim)`.

## Examples

``` r
emb <- new_prithvi_embeddings(emb_cls = matrix(rnorm(6), nrow = 2, ncol = 3))
dim(emb)
#> [1] 2 3
```
