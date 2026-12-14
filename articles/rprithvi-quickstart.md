# Getting Started with rprithvi: Multi-Temporal Prithvi-EO-2.0 Embeddings in R

## Overview

`rprithvi` provides a native R interface to the **IBM / NASA / Jülich
Prithvi-EO-2.0** family of multi-temporal Earth-observation foundation
models (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`, `600M`, and `600M-TL`;
Szwarcman et al. 2024). Because `rprithvi` links directly to C++
`LibTorch` via [torch](https://torch.mlverse.org/docs) and loads weights
from [safetensors](https://github.com/mlverse/safetensors), inference
and fine-tuning run natively on CPU, CUDA, Intel Arc XPU, or Apple
Silicon MPS with **zero Python, `reticulate`, or Conda dependencies**.

## 1. Exploring Prithvi-EO-2.0 Architectures and 6-Band HLS Sensors

`rprithvi` supports all six official Prithvi-EO-2.0 encoder scales
across four preconfigured Harmonized Landsat Sentinel-2 (`HLS`) and
compatible 6-band surface-reflectance platforms (`blue`, `green`, `red`,
`nir08`, `swir16`, `swir22`):

``` r

library(rprithvi)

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
prithvi_sensors()
#>            sensor stac_collection n_bands gsd nodata
#> 1        hls2-s30        hls2-s30       6  30  -9999
#> 2        hls2-l30        hls2-l30       6  30  -9999
#> 3  sentinel-2-l2a  sentinel-2-l2a       6  30      0
#> 4 landsat-c2l2-sr   landsat-c2-l2       6  30      0
#>                                     bands
#> 1 blue, green, red, nir08, swir16, swir22
#> 2 blue, green, red, nir08, swir16, swir22
#> 3 blue, green, red, nir08, swir16, swir22
#> 4 blue, green, red, nir08, swir16, swir22
#>                               stac_assets
#> 1            B02, B03, B04, B8A, B11, B12
#> 2            B02, B03, B04, B05, B06, B07
#> 3            B02, B03, B04, B8A, B11, B12
#> 4 blue, green, red, nir08, swir16, swir22
#>                                                                        description
#> 1                         NASA Harmonized Landsat Sentinel-2 (Sentinel-2 MSI 30 m)
#> 2                        NASA Harmonized Landsat Sentinel-2 (Landsat 8/9 OLI 30 m)
#> 3           Copernicus Sentinel-2 L2A Surface Reflectance (6 HLS-equivalent bands)
#> 4 USGS Landsat Collection 2 Level-2 Surface Reflectance (rescaled to HLS 0..10000)
```

Inspect the exact HLS V2 normalization statistics and Planetary Computer
STAC asset mapping for `hls2-s30` (Sentinel-2 MSI harmonized to 30 m):

``` r

prithvi_sensor_spec("hls2-s30")
#> $sensor
#> [1] "hls2-s30"
#> 
#> $description
#> [1] "NASA Harmonized Landsat Sentinel-2 (Sentinel-2 MSI 30 m)"
#> 
#> $stac_collection
#> [1] "hls2-s30"
#> 
#> $band_names
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $band_order
#> [1] "blue"   "green"  "red"    "nir08"  "swir16" "swir22"
#> 
#> $stac_assets
#> [1] "B02" "B03" "B04" "B8A" "B11" "B12"
#> 
#> $n_bands
#> [1] 6
#> 
#> $gsd
#> [1] 30
#> 
#> $nodata
#> [1] -9999
#> 
#> $scale_factor
#> [1] 1
#> 
#> $add_offset
#> [1] 0
#> 
#> $mean
#>   blue  green    red  nir08 swir16 swir22 
#>   1087   1342   1433   2734   1958   1363 
#> 
#> $std
#>   blue  green    red  nir08 swir16 swir22 
#>   2248   2179   2178   1850   1242   1049 
#> 
#> $wavelength
#>   blue  green    red  nir08 swir16 swir22 
#>  0.493  0.560  0.665  0.865  1.610  2.190 
#> 
#> $rgb_indices
#> [1] 3 2 1
```

## 2. Single-Date and Multi-Temporal Embeddings (`terra::SpatRaster`)

To run examples offline in milliseconds without downloading checkpoints,
[`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md)
creates a compact `32`-dimensional encoder sharing the exact 3D
spatio-temporal `PrithviViT` architecture. In production, replace it
with `prithvi_load_encoder("eo-2.0-300m-fp16")` or
`prithvi_load_encoder("eo-2.0-tiny-tl")`.

``` r

enc <- prithvi_synthetic_encoder()

# Simulate a 3-season phenological sequence (dry, onset, peak greenness)
make_hls_frame <- function(seed_offset) {
  set.seed(100 + seed_offset)
  r <- terra::rast(
    nrows = 32, ncols = 32, nlyr = 6,
    xmin = 630000, xmax = 630960, ymin = 2120000, ymax = 2120960,
    crs = "EPSG:32613",
    vals = runif(32 * 32 * 6, min = 300, max = 3200)
  )
  names(r) <- c("blue", "green", "red", "nir08", "swir16", "swir22")
  r
}

t1_dry  <- make_hls_frame(1)
t2_grow <- make_hls_frame(2)
t3_peak <- make_hls_frame(3)
attr(t1_dry, "datetime")  <- "2024-02-15"
attr(t2_grow, "datetime") <- "2024-06-20"
attr(t3_peak, "datetime") <- "2024-09-10"

# Extract leakage-free pooled multi-temporal embeddings (metadata = "none")
emb_mt <- prithvi_embed(
  list(t1_dry, t2_grow, t3_peak),
  model = enc,
  sensor = "hls2-s30",
  multi_temporal = TRUE,
  metadata = "none"
)
print(emb_mt)
#> Prithvi-EO-2.0 embeddings object (prithvi_embeddings)
#>   observations:    1
#>   temporal frames: 3
#>   embedding dim:   32
#>   poolings:        mean, cls
#>   model:           synthetic
#>   sensor:          hls2-s30
#>   gsd:             30 m/px
#>   metadata mode:   none
dim(emb_mt)
#> [1]  1 32
```

For `-TL` models (`tiny-TL`, `100M-TL`, `300M-TL`, `600M-TL`), you can
also activate acquisition timestamps (`[year, julian_day]`) and WGS84
centroids (`[lat, lon]`) via `metadata = "full"`:

``` r

emb_tl <- prithvi_embed(
  list(t1_dry, t2_grow, t3_peak),
  model = enc,
  sensor = "hls2-s30",
  multi_temporal = TRUE,
  metadata = "full"
)
as.data.frame(emb_tl)[, 1:5]
#>   id  emb_0001  emb_0002  emb_0003  emb_0004
#> 1  1 0.1520391 0.1879153 -0.819056 -1.375815
```

## 3. Dense Spatio-Temporal Patch Rasters

[`prithvi_embed_patches()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed_patches.md)
preserves spatial structure on the `(H / P, W / P)` patch grid
(`14 x 14` for `224 x 224` at `P = 16`), supporting temporal mean
pooling (`D` layers), temporal concatenation (`T * D` layers for
segmentation heads), or principal components (`n_pcs`):

``` r

pcs <- prithvi_embed_patches(
  list(t1_dry, t2_grow, t3_peak),
  model = enc,
  multi_temporal = TRUE,
  n_pcs = 3L
)
pcs
#> class       : SpatRaster
#> size        : 2, 2, 3  (nrow, ncol, nlyr)
#> resolution  : 480, 480  (x, y)
#> extent      : 630000, 630960, 2120000, 2120960  (xmin, xmax, ymin, ymax)
#> coord. ref. : WGS 84 / UTM zone 13N (EPSG:32613)
#> source(s)   : memory
#> names       : prithvi_pc_01, prithvi_pc_02, prithvi_pc_03
#> min values  :     -1.504339,     -1.141006,     -0.668388
#> max values  :      1.183216,      0.884551,      0.489363
```

## 4. Spatial Similarity and Area of Applicability (AOA)

Before projecting suitability or regression models into new regions,
compute unit-sphere spatial folds and Meyer and Pebesma (2021) Area of
Applicability diagnostics:

``` r

set.seed(42)
lon <- runif(40, -104.5, -99.0)
lat <- runif(40, 18.5, 22.0)
train_mat <- matrix(rnorm(40 * 16), nrow = 40, ncol = 16)
target_mat <- rbind(train_mat[1:4, ], matrix(rnorm(2 * 16, mean = 6), nrow = 2))

folds <- prithvi_spatial_folds(lon, lat, k = 4L)
aoa <- prithvi_aoa(train_mat, target_mat, folds = folds)
print(aoa)
#> <prithvi_aoa> Area of Applicability
#>   scored rows     : 6
#>   inside AOA      : 4 (66.7%)
#>   threshold       : 1.0497
#>   d_bar           : 5.5790
aoa$aoa
#> [1]  TRUE  TRUE  TRUE  TRUE FALSE FALSE
```
