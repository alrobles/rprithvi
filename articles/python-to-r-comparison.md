# Python (TerraTorch / PrithviViT) vs. R (rprithvi): Side-by-Side Practical Guide

## Why `rprithvi` Needs Zero Python

In Python, running **Prithvi-EO-2.0** requires a Conda/virtualenv stack
(`terratorch` or `prithvi_mae.py`, `timm`, `einops`, `torch`,
`rasterio`, `pystac-client`, `planetary-computer`, `stackstac`) and
manual handling of several upstream pitfalls:

1.  Stripping the fixed 4-frame `encoder.pos_embed` buffer from `.pt`
    checkpoints so dynamic 1-to-$`T`$ frame inference does not fail
    (`strict=False`).
2.  Mapping HLS-S30 Sentinel-2 codes (`B02, B03, B04, B8A, B11, B12`)
    versus HLS-L30 Landsat codes (`B02..B07`) in `config.json`.
3.  Swapping geospatial `(lon, lat)` coordinates to Prithvi’s internal
    `[lat, lon]` `LocationEncoder` order.
4.  Replacing `-9999` HLS nodata values with `1e-4` *after* per-band
    z-score normalization.

`rprithvi` encapsulates all of these invariants directly in C++
`LibTorch` via CRAN [torch](https://torch.mlverse.org/docs) and
[safetensors](https://github.com/mlverse/safetensors), achieving
verified bit-level numerical parity (`cosine similarity > 0.999999`,
`max |delta| < 1e-4`).

------------------------------------------------------------------------

## 1. Loading Pretrained Prithvi-EO-2.0 Checkpoints

Python (`prithvi_mae.py` / PyTorch)

``` python
import re, json, torch
from prithvi_mae import PrithviViT

cfg = json.load(open("config.json"))["pretrained_cfg"]
enc = PrithviViT(
    img_size=224,
    patch_size=tuple(cfg["patch_size"]),
    num_frames=4,
    in_chans=6,
    embed_dim=cfg["embed_dim"],
    depth=cfg["depth"],
    num_heads=cfg["num_heads"],
    coords_encoding=cfg["coords_encoding"],
    coords_scale_learn=cfg["coords_scale_learn"],
)
sd = torch.load("Prithvi_EO_V2_300M_TL.pt", map_location="cpu", weights_only=True)
enc_sd = {
    re.sub(r"^encoder\.", "", k): v
    for k, v in sd.items()
    if k.startswith("encoder.") and k != "encoder.pos_embed"
}
enc.load_state_dict(enc_sd, strict=False)
enc.eval()
```

R (`rprithvi` native LibTorch)

``` r

library(rprithvi)

# Atomic download to R_user_dir + SHA-256 check + strict 295-tensor validation
enc <- prithvi_load_encoder("eo-2.0-300m-tl-fp16")
```

------------------------------------------------------------------------

## 2. Multi-Temporal Phenological STAC Retrieval (`T = 4` HLS Frames)

Python (`pystac_client` + `stackstac`)

``` python
import planetary_computer, pystac_client, stackstac

pc = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)
# Manual search, temporal binning, UTM EPSG calculation,
# stackstac reprojection, and center-cropping to 224x224 @ 30 m...
```

R (`prithvi_fetch_chip`)

``` r

seq4 <- prithvi_fetch_chip(
  lon = -103.6583, lat = 19.2431,
  sensor = "hls2-s30",
  datetime = "2024-01-01/2024-12-31",
  n_frames = 4L,
  chip_size = 224L
)
```

------------------------------------------------------------------------

## 3. Extracting Spatio-Temporal Embeddings & Dense Patch Features

Python (`torch` + `einops`)

``` python
import numpy as np, torch
from einops import rearrange

# Normalize 6 HLS bands and map -9999 nodata -> 1e-4
norm = np.where(cube == -9999, 1e-4, (cube - mean) / std)
x = torch.from_numpy(norm).float().unsqueeze(0)  # (1, 6, 4, 224, 224)

with torch.no_grad():
    feats = enc.forward_features(x)[-1]
    emb_cls = feats[:, 0].numpy()
    emb_mean = feats[:, 1:].mean(1).numpy()
    dense = enc.prepare_features_for_image_model([feats])[0]
```

R (`prithvi_embed` & `prithvi_embed_patches`)

``` r

emb <- prithvi_embed(
  seq4, model = enc,
  multi_temporal = TRUE,
  metadata = "none",
  na_action = "prithvi_nodata"
)

dense_concat <- prithvi_embed_patches(
  seq4, model = enc,
  multi_temporal = TRUE,
  temporal_pooling = "concat"
)
```

------------------------------------------------------------------------

## Choosing Between `rprithvi` and `rclay`

`rprithvi` and [`rclay`](https://github.com/alrobles/rclay) share a
symmetric API so R users can benchmark or combine both foundation models
seamlessly:

| Dimension | `rprithvi` (**Prithvi-EO-2.0**) | `rclay` (**Clay v1.5**) |
|----|----|----|
| Core architectural strength | **3D multi-temporal** `nn_conv3d` across $`T \ge 1`$ dates | **DOFA wavelength hypernetwork** across arbitrary bands |
| Native sensor / resolution | 6-band Harmonized Landsat Sentinel-2 (`30 m`, `224x224`) | 9 optical & SAR sensors (`0.5 m` NAIP/LINZ to `500 m` MODIS) |
| Model scale choices | **6 scales** (`5.6 M` `tiny-TL` up to `631 M` `600M-TL`) | Single `303 M` `v1.5` encoder |
| Default metadata policy | `metadata = "none"` (coordinate dropout) | `metadata = "none"` (zeroed `time` + `latlon`) |

Executable offline demonstration using
[`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md):

``` r

library(rprithvi)

mini <- prithvi_synthetic_encoder()
cube <- array(runif(2 * 6 * 4 * 32 * 32, 250, 3000), dim = c(2L, 6L, 4L, 32L, 32L))
emb <- prithvi_embed(cube, model = mini)
as.matrix(emb)[, 1:4]
#>             [,1]        [,2]      [,3]      [,4]
#> [1,]  0.08511443  0.03813651 -1.791821 -1.491665
#> [2,] -0.03946950 -0.29651028 -1.737586 -1.398840
```
