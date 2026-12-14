# rprithvi 0.2.0

* Initial release implementing the complete **IBM / NASA / Jülich Prithvi-EO-2.0**
  Spatio-Temporal Vision Transformer family (`eo-2.0-tiny-tl`, `eo-2.0-100m-tl`,
  `eo-2.0-300m`, `eo-2.0-300m-tl`, `eo-2.0-600m`, and `eo-2.0-600m-tl`) natively
  in R via `{torch}` (`LibTorch` C++) and `{safetensors}`, with zero Python
  runtime dependencies.
* Verified bit-level numerical parity (`cos > 0.999999`, `max |delta| < 1e-4`
  in `float32`) against upstream PyTorch `PrithviViT` across single-date
  (`T = 1`) and multi-temporal (`T = 4`) 3D cubes, 2D bicubic spatial positional
  interpolation, and `-TL` temporal/location coordinate encodings on CPU and
  CUDA GPUs.
* Added preconfigured 6-band Harmonized Landsat Sentinel-2 (`HLS` V2) surface
  reflectance specifications (`hls2-s30`, `hls2-l30`, `sentinel-2-l2a`, and
  `landsat-c2l2-sr`) with automatic 10-band Sentinel-2 subsetting, fail-closed
  default `NA` checks (`na_action = "error"`), and optional upstream `1e-4`
  nodata imputation (`na_action = "prithvi_nodata"`).
* Added `{terra}` and `{sf}` integration (`prithvi_prepare_tensor()`,
  `prithvi_embed()`, `prithvi_embed_patches()` with `"mean"` and `"concat"`
  temporal patch pooling), single-date and phenological `n_frames` Planetary
  Computer STAC chip retrieval (`prithvi_fetch_chip()`,
  `prithvi_fetch_chips()`), unit-sphere spatial blocking
  (`prithvi_chord_coords()`, `prithvi_spatial_folds()`), cosine similarity
  (`prithvi_cosine_similarity()`), and Meyer and Pebesma (2021) Area of
  Applicability (`prithvi_aoa()`).
* Added supervised linear and GELU-MLP probes with spatial neighbor smoothness
  regularization (`prithvi_probe()`, `predict.prithvi_probe()`,
  `prithvi_predict_raster()`), native `{torch}` Low-Rank Adaptation (`LoRA`)
  fine-tuning across single-date and multi-temporal cubes
  (`prithvi_lora_linear()`, `prithvi_inject_lora()`, `prithvi_lora_summary()`,
  `prithvi_finetune()`, `predict.prithvi_finetuned()`), and an honest GeoAI
  spatial evaluation harness (`prithvi_spatial_cv_splits()`,
  `prithvi_evaluate()`, `prithvi_conformal()`, `prithvi_moran_i()`, and
  `prithvi_geo_diversity()`).
