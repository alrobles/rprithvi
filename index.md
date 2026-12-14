# rprithvi

**Native R interface to the IBM / NASA Prithvi-EO-2.0 multi-temporal
Earth-observation foundation models — 100% Python-free
([torch](https://torch.mlverse.org/docs) C++ LibTorch +
[safetensors](https://github.com/mlverse/safetensors)).**

- **Documentation & Practical Guides (`vignettes/`):**
  <https://alrobles.github.io/rprithvi/>
- **Source Repository:** <https://github.com/alrobles/rprithvi>
- **Pretrained `.safetensors` Weights (`fp32` & `fp16`, 6 model
  scales):**
  <https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors>
- **Sibling Multi-Sensor DOFA Package (`rclay`):**
  <https://github.com/alrobles/rclay>

`rprithvi` executes all six official **IBM / NASA / Jülich
Prithvi-EO-2.0** Spatio-Temporal Vision Transformer encoders (`tiny-TL`,
`100M-TL`, `300M`, `300M-TL`, `600M`, and `600M-TL`; Szwarcman et
al. 2024, `arXiv:2412.02732`) directly in R across CPU, NVIDIA CUDA,
Intel Arc XPU, and Apple Silicon MPS — without `reticulate`, Conda, or
Python — achieving verified bit-level numerical parity against upstream
PyTorch `PrithviViT` (`cosine similarity > 0.999999`,
`max |delta| < 1e-4` across single-frame $`T = 1`$, multi-temporal
$`T = 4`$, bicubic spatial interpolation, and `-TL` temporal/location
encodings).

## Python (`terratorch` / `prithvi_mae`) vs. R (`rprithvi`) at a Glance

| Task | Python (`terratorch` + `stackstac` + `rasterio`) | R (`rprithvi` native) |
|----|----|----|
| Runtime stack | Conda + PyTorch + `timm` + `einops` + `rasterio` | CRAN [torch](https://torch.mlverse.org/docs) + [safetensors](https://github.com/mlverse/safetensors) + [terra](https://rspatial.org/) |
| Load Prithvi-EO-2.0 encoder | `PrithviViT(...)` + manual `pos_embed` strip (~25 lines) | `enc <- prithvi_load_encoder("eo-2.0-300m")` (or `"eo-2.0-tiny-tl"`) |
| Fetch `T = 4` seasonal HLS chips | ~45 lines (`pystac_client` + `pc.sign` + UTM `WarpedVRT`) | `seq4 <- prithvi_fetch_chip(lon, lat, sensor = "hls2-s30", n_frames = 4L)` |
| Multi-temporal pooled embeddings | Manual `(B, 6, T, H, W)` cube + `-9999 -> 1e-4` (~30 lines) | `emb <- prithvi_embed(seq4, model = enc, multi_temporal = TRUE)` |
| Dense spatio-temporal patch map | `prepare_features_for_image_model` + `sklearn` PCA | `pcs <- prithvi_embed_patches(seq4, model = enc, multi_temporal = TRUE, n_pcs = 3L)` |
| Probes, LoRA & Spatial AOA/CV | Custom PyTorch loops + `KMeans` + `cKDTree` | [`prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md), [`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md), [`prithvi_evaluate()`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md), [`prithvi_aoa()`](https://alrobles.github.io/rprithvi/reference/prithvi_aoa.md) |

## Supported Official Prithvi-EO-2.0 Backbones

| `model_id` | Parameters | `embed_dim` | `depth` | `patch_hw` | Temporal/Location (`-TL`) | `fp16` Download |
|----|---:|---:|---:|---:|----|---:|
| `"eo-2.0-tiny-tl"` | `5.6 M` | `192` | `12` | `16` | Yes (`metadata = "none"` default) | `10.8 MiB` |
| `"eo-2.0-100m-tl"` | `86.2 M` | `768` | `12` | `16` | Yes (`metadata = "none"` default) | `164.5 MiB` |
| `"eo-2.0-300m"` | `303.9 M` | `1024` | `24` | `16` | Imagery-only | `579.6 MiB` |
| `"eo-2.0-300m-tl"` | `303.9 M` | `1024` | `24` | `16` | Yes (`metadata = "none"` default) | `579.6 MiB` |
| `"eo-2.0-600m"` | `631.2 M` | `1280` | `32` | `14` | Imagery-only | `1203.9 MiB` |
| `"eo-2.0-600m-tl"` | `631.2 M` | `1280` | `32` | `14` | Yes (`metadata = "none"` default) | `1203.9 MiB` |

## Installation

``` r

# Install from GitHub
remotes::install_github("alrobles/rprithvi")

# Download C++ LibTorch backend once (CPU, CUDA, or MPS)
torch::install_torch()
```

## Quick Start (Multi-Temporal 3D HLS Workflow)

``` r

library(rprithvi)

# 1. Inspect the 6 Prithvi-EO-2.0 model scales and 6-band HLS sensor specs
prithvi_models()
prithvi_sensors()

# 2. Load official Prithvi-EO-2.0 encoder (cached & SHA-256 verified in R_user_dir)
enc <- prithvi_load_encoder("eo-2.0-300m-fp16") # or "eo-2.0-tiny-tl" (~11 MiB!)

# 3. Fetch a 4-frame phenological HLS-S30 sequence (224x224 @ 30 m) from Planetary Computer
seq4 <- prithvi_fetch_chip(
  lon = -103.6583, lat = 19.2431,
  sensor = "hls2-s30",
  datetime = "2024-01-01/2024-12-31",
  n_frames = 4L
)

# 4. Extract leakage-free pooled embeddings & dense patch PCs
emb <- prithvi_embed(seq4, model = enc, multi_temporal = TRUE, metadata = "none")
pcs <- prithvi_embed_patches(seq4, model = enc, multi_temporal = TRUE, n_pcs = 3L)

as.matrix(emb)
terra::plotRGB(pcs, r = 1, g = 2, b = 3, stretch = "lin")
```

## Offline Reproducible Example (Zero Download)

[`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md)
instantiates a compact offline encoder for unit tests, teaching, and CI
pipelines without downloading checkpoints:

``` r

library(rprithvi)

mini <- prithvi_synthetic_encoder()
r_spring <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 300, 2800))
r_autumn <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 300, 2800))

emb <- prithvi_embed(list(r_spring, r_autumn), model = mini, multi_temporal = TRUE)
dim(emb)
```

## License

Apache License (\>= 2.0). Pretrained Prithvi-EO-2.0 weights derive from
[IBM / NASA Geospatial
(`ibm-nasa-geospatial`)](https://huggingface.co/ibm-nasa-geospatial)
under Apache-2.0 (Szwarcman et al. 2024).
