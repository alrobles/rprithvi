# Catalog of Official 'Prithvi-EO-2.0' Architecture Configurations

Returns the architectural hyperparameters, tensor counts, and parameter
counts for all six official 'IBM' / 'NASA' 'Prithvi-EO-2.0' Vision
Transformer encoders (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`, `600M`,
`600M-TL`).

## Usage

``` r
prithvi_models()
```

## Value

A `data.frame` with columns `model_id`, `embed_dim`, `depth`,
`num_heads`, `patch_hw`, `has_tl`, `num_tensors`, `num_params`, and
`upstream_repo`.

## Examples

``` r
prithvi_models()
#>         model_id embed_dim depth num_heads patch_hw has_tl num_tensors
#> 1 eo-2.0-tiny-tl       192    12         3       16   TRUE         151
#> 2 eo-2.0-100m-tl       768    12        12       16   TRUE         151
#> 3    eo-2.0-300m      1024    24        16       16  FALSE         293
#> 4 eo-2.0-300m-tl      1024    24        16       16   TRUE         295
#> 5    eo-2.0-600m      1280    32        16       14  FALSE         389
#> 6 eo-2.0-600m-tl      1280    32        16       14   TRUE         391
#>   num_params                              upstream_repo
#> 1    5634050 ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL
#> 2   86237186 ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL
#> 3  303886336    ibm-nasa-geospatial/Prithvi-EO-2.0-300M
#> 4  303886338 ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL
#> 5  631188480    ibm-nasa-geospatial/Prithvi-EO-2.0-600M
#> 6  631188482 ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL
```
