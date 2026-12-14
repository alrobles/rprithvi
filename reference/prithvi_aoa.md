# Area of Applicability (AOA) for 'Prithvi-EO-2.0' Embeddings

Implements the Dissimilarity Index (`DI`) and Area of Applicability
(`AOA`) diagnostic of Meyer and Pebesma (2021)
[doi:10.1111/2041-210X.13650](https://doi.org/10.1111/2041-210X.13650)
over standardized, optionally feature-weighted embeddings across
cross-validation folds.

## Usage

``` r
prithvi_aoa(
  train_emb,
  new_emb = NULL,
  weights = NULL,
  folds = NULL,
  lonlat = NULL,
  k_folds = 5L,
  seed = 42L
)
```

## Arguments

- train_emb:

  Numeric matrix `(N, D)` or `"prithvi_embeddings"` (`N >= 4`).

- new_emb:

  Optional numeric matrix `(M, D)` or `"prithvi_embeddings"` to evaluate
  against `train_emb`.

- weights:

  Optional numeric feature importance vector of length `D`.

- folds:

  Optional integer fold vector of length `N`.

- lonlat:

  Optional `(N, 2)` WGS84 `(lon, lat)` coordinates used to build spatial
  folds when `folds` is `NULL`.

- k_folds:

  Integer fold count when `folds` is `NULL` (default `5L`).

- seed:

  Optional integer random seed (default `42L`).

## Value

An S3 object of class `"prithvi_aoa"` containing `di`, `aoa`,
`threshold`, `d_bar`, `di_train`, `center`, `scale`, `weights`, and
`train_weighted`.

## Examples

``` r
set.seed(42)
train <- matrix(rnorm(400), nrow = 100)
out <- prithvi_aoa(train, k_folds = 5L)
mean(out$aoa)
#> [1] 0.98
```
