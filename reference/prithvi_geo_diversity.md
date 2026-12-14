# Geographic Representation Diversity via Hill Numbers (\\^q D\\)

Quantifies geographic coverage, sampling bias, and spatial evenness
across ecoregions, spatial blocks, or land-cover strata using the Hill
diversity family (\\^q D\\; Hill 1973; Jost 2006).

## Usage

``` r
prithvi_geo_diversity(strata, q = c(0, 1, 2))

# S3 method for class 'prithvi_geo_diversity'
print(x, ...)
```

## Arguments

- strata:

  Vector of geographic stratum memberships (`>= 1`, no `NA`).

- q:

  Numeric vector of Hill sensitivity orders (default `c(0, 1, 2)`).

- x:

  A `"prithvi_geo_diversity"` object.

- ...:

  Unused.

## Value

An S3 list of class `"prithvi_geo_diversity"` with elements `hill`
(`data.frame` of `q` and `hill_d`), `richness`, `shannon_effective`,
`simpson_effective`, `evenness_ratio`, and `proportions`.

## Examples

``` r
balanced <- rep(c("cropland", "savanna", "forest", "wetland"), each = 25)
print(prithvi_geo_diversity(balanced))
#> <prithvi_geo_diversity> richness=4, shannon=4.000, simpson=4.000, evenness=1.000
```
