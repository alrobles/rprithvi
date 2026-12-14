# Multi-Temporal Phenology, Spatial Probes, LoRA & Area of Applicability

## Motivation: Phenological Signals and Spatially Honest GeoAI

Single-date optical imagery often confuses deciduous dry-season forests,
irrigated croplands, and senescent pastures. **Prithvi-EO-2.0**
processes chronological sequences `(B, 6, T, H, W)` jointly through 3D
patch embeddings and 3D spatio-temporal positional encodings so
phenological trajectories are encoded directly into every patch token.

At the same time, spatial autocorrelation and coordinate metadata
shortcuts can inflate naive random cross-validation metrics. This
vignette demonstrates the complete `rprithvi` workflow:

1.  Extracting multi-temporal embeddings with `metadata = "none"`
    (preventing coordinate/date shortcut leakage).
2.  Benchmarking against coordinate-only and domain baselines under
    spatially blocked CV
    ([`prithvi_evaluate()`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md)),
    auditing residual Moran’s $`I`$, and quantifying geographic
    diversity
    ([`prithvi_geo_diversity()`](https://alrobles.github.io/rprithvi/reference/prithvi_geo_diversity.md)).
3.  Fitting spatially regularized probes
    ([`prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md))
    and conformal prediction intervals
    ([`prithvi_conformal()`](https://alrobles.github.io/rprithvi/reference/prithvi_conformal.md)).
4.  End-to-end multi-temporal Low-Rank Adaptation
    ([`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md)).

## 1. Multi-Temporal Representation Extraction

``` r

library(rprithvi)

set.seed(2026)
mini <- prithvi_synthetic_encoder()

# Simulate N = 36 monitoring sites across 4 seasonal HLS acquisitions (32x32 px)
N <- 36L
lon <- runif(N, -104.2, -99.5)
lat <- runif(N, 18.8, 21.8)
ecoregion <- ifelse(lat > 20.3, "highland_oak", ifelse(lon < -101.8, "pacific_dry", "central_valley"))

# Geographic representation audit via Hill numbers (^0 D, ^1 D, ^2 D)
div <- prithvi_geo_diversity(ecoregion)
div$hill
#>   q   hill_d
#> 1 0 3.000000
#> 2 1 2.819693
#> 3 2 2.655738
div$evenness_ratio
#> [1] 0.9398976

hls_cubes <- array(runif(N * 6L * 4L * 32L * 32L, 300, 3200), dim = c(N, 6L, 4L, 32L, 32L))
emb_nometa <- prithvi_embed(hls_cubes, model = mini, metadata = "none")

# Synthetic phenological biomass response driven by latent spatio-temporal features
X_mat <- as.matrix(emb_nometa)
biomass <- 45 + 12 * scale(X_mat[, 1])[, 1] - 8 * scale(X_mat[, 2])[, 1] + rnorm(N, sd = 2.5)
```

## 2. Honest Spatial Evaluation & Conformal Uncertainty

[`prithvi_evaluate()`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md)
compares `prithvi_nometa` against a smooth 9-basis `coord_only` baseline
under both random CV and buffered Spatial Leave-One-Out / block CV
(`method = "sloo"`), reporting out-of-fold residual Moran’s $`I`$:

``` r

ev <- prithvi_evaluate(
  emb = emb_nometa,
  y = biomass,
  lon = lon,
  lat = lat,
  task = "regression",
  spatial_method = "sloo",
  buffer_km = 15,
  v = 4L,
  epochs = 80L,
  seed = 42L
)
print(ev)
#> Prithvi-EO-2.0 Geospatial Evaluation Card (regression, spatial CV = sloo)
#>           model cv_scheme    rmse     mae      r2 spearman residual_moran_i
#>  prithvi_nometa    random 12.2574  9.3262  0.3146   0.5359          -0.0032
#>  prithvi_nometa      sloo 12.4546  9.9585  0.2923   0.5737          -0.0961
#>      coord_only    random 19.2817 15.2251 -0.6962  -0.5181          -0.2164
#>      coord_only      sloo 22.1406 17.8402 -1.2364  -0.0291           0.1922
#>  moran_p
#>    0.790
#>    0.460
#>    0.030
#>    0.015

# Locally adaptive 90% split conformal intervals from out-of-fold spatial predictions
cf <- prithvi_conformal(
  oof_pred = ev$oof_predictions$prithvi_nometa,
  y = biomass,
  level = 0.90,
  new_pred = ev$oof_predictions$prithvi_nometa[1:5],
  coords_cal = cbind(lon, lat),
  coords_new = cbind(lon[1:5], lat[1:5]),
  local_k = 12L
)
cf$predictions
#>       pred     lower     upper    width
#> 1 26.98633  4.064726  49.90794 45.84321
#> 2 38.79558  6.675408  70.91575 64.24034
#> 3 32.88420  8.038290  57.73011 49.69182
#> 4 49.97725 17.857077  82.09742 64.24034
#> 5 74.60786 42.487690 106.72803 64.24034
```

## 3. Wall-to-Wall Raster Prediction with Conformal Bounds & AOA

``` r

site1_cube <- hls_cubes[1, , , , , drop = FALSE]
patch_rast <- prithvi_embed_patches(site1_cube, model = mini, temporal_pooling = "mean")

probe_fit <- prithvi_probe(
  emb_nometa, biomass,
  arch = "linear",
  coords = cbind(lon, lat),
  spatial_lambda = 0.05,
  epochs = 100L,
  seed = 42L
)

wall_map <- prithvi_predict_raster(
  probe = probe_fit,
  patch_raster = patch_rast,
  conformal = cf,
  train_emb = emb_nometa,
  folds = prithvi_spatial_folds(lon, lat, k = 4L)
)
names(wall_map)
#> [1] "prediction"      "conformal_lower" "conformal_upper" "di"             
#> [5] "aoa"
```

## 4. Parameter-Efficient Multi-Temporal LoRA Fine-Tuning

When domain shift warrants adapting the Vision Transformer attention/MLP
projections directly,
[`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md)
injects rank-$`r`$ adapters into the final blocks while caching frozen
prefix activations:

``` r

ft <- prithvi_finetune(
  x = hls_cubes[1:12, , , , , drop = FALSE],
  y = biomass[1:12],
  model = mini,
  mode = "pooled",
  rank = 2L,
  alpha = 4.0,
  epochs = 10L,
  batch_size = 4L,
  seed = 42L
)
print(ft)
#> <prithvi_finetuned> mode=pooled, task=regression, T=4, rank=2, blocks=1,2, trainable=832 (1.103%)
predict(ft, hls_cubes[1:3, , , , , drop = FALSE])
#> [1] 43.69862 42.25814 43.18187
```
