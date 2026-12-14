# Changelog

## rprithvi 0.2.0

- Initial release implementing the complete **IBM / NASA / Jülich
  Prithvi-EO-2.0** Spatio-Temporal Vision Transformer family
  (`eo-2.0-tiny-tl`, `eo-2.0-100m-tl`, `eo-2.0-300m`, `eo-2.0-300m-tl`,
  `eo-2.0-600m`, and `eo-2.0-600m-tl`) natively in R via
  [torch](https://torch.mlverse.org/docs) (`LibTorch` C++) and
  [safetensors](https://github.com/mlverse/safetensors), with zero
  Python runtime dependencies.
- Verified bit-level numerical parity (`cos > 0.999999`,
  `max |delta| < 1e-4` in `float32`) against upstream PyTorch
  `PrithviViT` across single-date (`T = 1`) and multi-temporal (`T = 4`)
  3D cubes, 2D bicubic spatial positional interpolation, and `-TL`
  temporal/location coordinate encodings on CPU and CUDA GPUs.
- Added preconfigured 6-band Harmonized Landsat Sentinel-2 (`HLS` V2)
  surface reflectance specifications (`hls2-s30`, `hls2-l30`,
  `sentinel-2-l2a`, and `landsat-c2l2-sr`) with automatic 10-band
  Sentinel-2 subsetting, fail-closed default `NA` checks
  (`na_action = "error"`), and optional upstream `1e-4` nodata
  imputation (`na_action = "prithvi_nodata"`).
- Added [terra](https://rspatial.org/) and
  [sf](https://r-spatial.github.io/sf/) integration
  ([`prithvi_prepare_tensor()`](https://alrobles.github.io/rprithvi/reference/prithvi_prepare_tensor.md),
  [`prithvi_embed()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed.md),
  [`prithvi_embed_patches()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed_patches.md)
  with `"mean"` and `"concat"` temporal patch pooling), single-date and
  phenological `n_frames` Planetary Computer STAC chip retrieval
  ([`prithvi_fetch_chip()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chip.md),
  [`prithvi_fetch_chips()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chips.md)),
  unit-sphere spatial blocking
  ([`prithvi_chord_coords()`](https://alrobles.github.io/rprithvi/reference/prithvi_chord_coords.md),
  [`prithvi_spatial_folds()`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_folds.md)),
  cosine similarity
  ([`prithvi_cosine_similarity()`](https://alrobles.github.io/rprithvi/reference/prithvi_cosine_similarity.md)),
  and Meyer and Pebesma (2021) Area of Applicability
  ([`prithvi_aoa()`](https://alrobles.github.io/rprithvi/reference/prithvi_aoa.md)).
- Added supervised linear and GELU-MLP probes with spatial neighbor
  smoothness regularization
  ([`prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md),
  [`predict.prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/predict.prithvi_probe.md),
  [`prithvi_predict_raster()`](https://alrobles.github.io/rprithvi/reference/prithvi_predict_raster.md)),
  native [torch](https://torch.mlverse.org/docs) Low-Rank Adaptation
  (`LoRA`) fine-tuning across single-date and multi-temporal cubes
  ([`prithvi_lora_linear()`](https://alrobles.github.io/rprithvi/reference/prithvi_lora_linear.md),
  [`prithvi_inject_lora()`](https://alrobles.github.io/rprithvi/reference/prithvi_inject_lora.md),
  [`prithvi_lora_summary()`](https://alrobles.github.io/rprithvi/reference/prithvi_lora_summary.md),
  [`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md),
  [`predict.prithvi_finetuned()`](https://alrobles.github.io/rprithvi/reference/predict.prithvi_finetuned.md)),
  and an honest GeoAI spatial evaluation harness
  ([`prithvi_spatial_cv_splits()`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_cv_splits.md),
  [`prithvi_evaluate()`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md),
  [`prithvi_conformal()`](https://alrobles.github.io/rprithvi/reference/prithvi_conformal.md),
  [`prithvi_moran_i()`](https://alrobles.github.io/rprithvi/reference/prithvi_moran_i.md),
  and
  [`prithvi_geo_diversity()`](https://alrobles.github.io/rprithvi/reference/prithvi_geo_diversity.md)).
