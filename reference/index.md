# Package index

## Package, Model Catalog & HLS Sensors

Inspect the six official Prithvi-EO-2.0 architectures and 6-band HLS
sensor specifications.

- [`rprithvi`](https://alrobles.github.io/rprithvi/reference/rprithvi-package.md)
  [`rprithvi-package`](https://alrobles.github.io/rprithvi/reference/rprithvi-package.md)
  : rprithvi: Native Interface to the 'Prithvi-EO-2.0' Earth-Observation
  Foundation Models
- [`prithvi_models()`](https://alrobles.github.io/rprithvi/reference/prithvi_models.md)
  : Catalog of Official 'Prithvi-EO-2.0' Architecture Configurations
- [`prithvi_sensors()`](https://alrobles.github.io/rprithvi/reference/prithvi_sensors.md)
  : List Preconfigured 'Prithvi-EO-2.0' Satellite Sensor Specifications
- [`prithvi_sensor_spec()`](https://alrobles.github.io/rprithvi/reference/prithvi_sensor_spec.md)
  : Retrieve 'Prithvi-EO-2.0' 6-Band HLS Normalization Specification

## Weights & Encoder Loading

Download, verify (SHA-256), and instantiate pretrained or synthetic
Prithvi-EO-2.0 encoders.

- [`prithvi_load_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_load_encoder.md)
  : Load a Pretrained 'Prithvi-EO-2.0' Vision Transformer Encoder
- [`prithvi_weights_registry()`](https://alrobles.github.io/rprithvi/reference/prithvi_weights_registry.md)
  : Registry of Official 'Prithvi-EO-2.0' 'SafeTensors' Encoder Weights
- [`prithvi_weights_path()`](https://alrobles.github.io/rprithvi/reference/prithvi_weights_path.md)
  : Resolve, Cache, and Verify 'Prithvi-EO-2.0' 'SafeTensors' Weights
- [`prithvi_default_device()`](https://alrobles.github.io/rprithvi/reference/prithvi_default_device.md)
  : Detect Default Compute Device for 'Prithvi-EO-2.0' Inference
- [`prithvi_synthetic_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_synthetic_encoder.md)
  : Create a Tiny Synthetic 'Prithvi-EO-2.0' Encoder for Offline Testing

## Single-Date & Multi-Temporal Embedding Extraction

Extract pooled embeddings and dense spatial/spatio-temporal patch
rasters from terra::SpatRaster or cubes.

- [`prithvi_embed()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed.md)
  : Extract 'Prithvi-EO-2.0' Embeddings from Single-Date or
  Multi-Temporal Chips
- [`prithvi_embed_patches()`](https://alrobles.github.io/rprithvi/reference/prithvi_embed_patches.md)
  : Extract Dense Patch Embeddings as a 'SpatRaster'
- [`prithvi_prepare_tensor()`](https://alrobles.github.io/rprithvi/reference/prithvi_prepare_tensor.md)
  : Prepare 'Prithvi-EO-2.0' Spatio-Temporal Tensors from Rasters or
  Arrays
- [`new_prithvi_embeddings()`](https://alrobles.github.io/rprithvi/reference/new_prithvi_embeddings.md)
  : Construct a 'Prithvi-EO-2.0' Embeddings Object
- [`print(`*`<prithvi_embeddings>`*`)`](https://alrobles.github.io/rprithvi/reference/print.prithvi_embeddings.md)
  : Print 'Prithvi-EO-2.0' Embeddings
- [`dim(`*`<prithvi_embeddings>`*`)`](https://alrobles.github.io/rprithvi/reference/dim.prithvi_embeddings.md)
  : Dimensions of 'Prithvi-EO-2.0' Embeddings
- [`as.matrix(`*`<prithvi_embeddings>`*`)`](https://alrobles.github.io/rprithvi/reference/as.matrix.prithvi_embeddings.md)
  : Coerce 'Prithvi-EO-2.0' Embeddings to a Matrix
- [`as.data.frame(`*`<prithvi_embeddings>`*`)`](https://alrobles.github.io/rprithvi/reference/as.data.frame.prithvi_embeddings.md)
  : Coerce 'Prithvi-EO-2.0' Embeddings to a Data Frame

## STAC HLS & Sentinel-2 Imagery Retrieval

Fetch single-date or phenological multi-frame UTM chips from Microsoft
Planetary Computer via rstac and GDAL.

- [`prithvi_fetch_chip()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chip.md)
  : Fetch Single-Date or Multi-Temporal 6-Band HLS Chips from STAC
- [`prithvi_fetch_chips()`](https://alrobles.github.io/rprithvi/reference/prithvi_fetch_chips.md)
  : Fetch 6-Band HLS Chips Across Multiple Point Locations
- [`prithvi_stac_asset_map()`](https://alrobles.github.io/rprithvi/reference/prithvi_stac_asset_map.md)
  : Map a 'Prithvi-EO-2.0' Sensor to STAC Collection and 6-Band Asset
  Keys
- [`prithvi_utm_epsg()`](https://alrobles.github.io/rprithvi/reference/prithvi_utm_epsg.md)
  : UTM EPSG Code for a WGS84 Coordinate

## Spatial Similarity & Area of Applicability

Unit-sphere spatial blocking, cosine similarity search, and Meyer &
Pebesma (2021) AOA diagnostics.

- [`prithvi_cosine_similarity()`](https://alrobles.github.io/rprithvi/reference/prithvi_cosine_similarity.md)
  : Row-Wise Cosine Similarity Between 'Prithvi-EO-2.0' Embeddings

- [`prithvi_aoa()`](https://alrobles.github.io/rprithvi/reference/prithvi_aoa.md)
  : Area of Applicability (AOA) for 'Prithvi-EO-2.0' Embeddings

- [`print(`*`<prithvi_aoa>`*`)`](https://alrobles.github.io/rprithvi/reference/print.prithvi_aoa.md)
  :

  Print a `prithvi_aoa` Object

- [`prithvi_spatial_folds()`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_folds.md)
  : Spatially Balanced Folds via Unit-Sphere Chord k-Means

- [`prithvi_chord_coords()`](https://alrobles.github.io/rprithvi/reference/prithvi_chord_coords.md)
  : Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates

## Supervised Probes & Multi-Temporal LoRA Fine-Tuning

Adapt frozen embeddings or fine-tune Prithvi-EO-2.0 end-to-end with
Low-Rank Adaptation in native torch.

- [`prithvi_probe()`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md)
  [`print(`*`<prithvi_probe>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_probe.md)
  : Fit a Supervised Probe on Frozen 'Prithvi-EO-2.0' Embeddings

- [`predict(`*`<prithvi_probe>`*`)`](https://alrobles.github.io/rprithvi/reference/predict.prithvi_probe.md)
  : Predict with a Fitted 'Prithvi-EO-2.0' Probe

- [`prithvi_predict_raster()`](https://alrobles.github.io/rprithvi/reference/prithvi_predict_raster.md)
  : Predict a Dense Wall-to-Wall Surface from 'Prithvi-EO-2.0' Patch
  Embeddings

- [`prithvi_lora_linear()`](https://alrobles.github.io/rprithvi/reference/prithvi_lora_linear.md)
  :

  Low-Rank Adaptation ('LoRA') Wrapper for `nn_linear`

- [`prithvi_inject_lora()`](https://alrobles.github.io/rprithvi/reference/prithvi_inject_lora.md)
  : Inject Low-Rank Adapters ('LoRA') into a 'Prithvi-EO-2.0' Encoder

- [`prithvi_lora_summary()`](https://alrobles.github.io/rprithvi/reference/prithvi_lora_summary.md)
  : Summarize Trainable vs. Frozen Parameters of a 'Prithvi-EO-2.0'
  Encoder

- [`prithvi_finetune()`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md)
  [`print(`*`<prithvi_finetuned>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_finetune.md)
  : Fine-Tune a 'Prithvi-EO-2.0' Encoder End-to-End with 'LoRA' Adapters

- [`predict(`*`<prithvi_finetuned>`*`)`](https://alrobles.github.io/rprithvi/reference/predict.prithvi_finetuned.md)
  : Predict with a 'LoRA' Fine-Tuned 'Prithvi-EO-2.0' Model

## Honest Geospatial Evaluation, Conformal UQ & Diversity

Spatial cross-validation splits, coordinate/TL ablations, conformal
prediction intervals, residual Moran’s I, and Hill diversity.

- [`prithvi_spatial_cv_splits()`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_cv_splits.md)
  [`print(`*`<prithvi_cv_splits>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_spatial_cv_splits.md)
  : Generate Spatial Cross-Validation Splits Across Four Canonical
  Families
- [`prithvi_evaluate()`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md)
  [`print(`*`<prithvi_evaluation>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_evaluate.md)
  : Honest Spatial Benchmark & Ablation Harness for 'Prithvi-EO-2.0'
  Embeddings
- [`prithvi_conformal()`](https://alrobles.github.io/rprithvi/reference/prithvi_conformal.md)
  [`print(`*`<prithvi_conformal>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_conformal.md)
  : Spatially Aware Split / Out-of-Fold Conformal Prediction Intervals
- [`prithvi_moran_i()`](https://alrobles.github.io/rprithvi/reference/prithvi_moran_i.md)
  : Residual Spatial Autocorrelation Audit via Moran's I
- [`prithvi_geo_diversity()`](https://alrobles.github.io/rprithvi/reference/prithvi_geo_diversity.md)
  [`print(`*`<prithvi_geo_diversity>`*`)`](https://alrobles.github.io/rprithvi/reference/prithvi_geo_diversity.md)
  : Geographic Representation Diversity via Hill Numbers (\\^q D\\)

## Low-Level Prithvi-EO-2.0 Torch Modules & 3D Encodings

Native LibTorch nn_module building blocks and 3D/temporal/location
encodings matching PyTorch PrithviViT.

- [`prithvi_encoder_module()`](https://alrobles.github.io/rprithvi/reference/prithvi_encoder_module.md)
  : 'Prithvi-EO-2.0' Spatio-Temporal Vision Transformer Encoder Module
- [`prithvi_patch_embed()`](https://alrobles.github.io/rprithvi/reference/prithvi_patch_embed.md)
  : 3D Spatio-Temporal Patch Embedding Module ('Prithvi-EO-2.0')
- [`prithvi_block()`](https://alrobles.github.io/rprithvi/reference/prithvi_block.md)
  : Pre-Norm Vision Transformer Block for 'Prithvi-EO-2.0'
- [`prithvi_attention()`](https://alrobles.github.io/rprithvi/reference/prithvi_attention.md)
  : Multi-Head Self-Attention Layer for 'Prithvi-EO-2.0'
- [`prithvi_mlp()`](https://alrobles.github.io/rprithvi/reference/prithvi_mlp.md)
  : Two-Layer GELU Multilayer Perceptron for 'Prithvi-EO-2.0'
- [`prithvi_temporal_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_temporal_encoder.md)
  : 'Prithvi-EO-2.0-TL' Temporal Coordinate Encoder Module
- [`prithvi_location_encoder()`](https://alrobles.github.io/rprithvi/reference/prithvi_location_encoder.md)
  : 'Prithvi-EO-2.0-TL' Geographic Location Encoder Module
- [`posemb_sincos_1d_prithvi()`](https://alrobles.github.io/rprithvi/reference/posemb_sincos_1d_prithvi.md)
  : 1D Sine-Cosine Positional Encoding ('Prithvi-EO-2.0')
- [`posemb_sincos_3d()`](https://alrobles.github.io/rprithvi/reference/posemb_sincos_3d.md)
  : 3D Spatio-Temporal Sine-Cosine Positional Encoding
  ('Prithvi-EO-2.0')
- [`prithvi_interpolate_pos_encoding()`](https://alrobles.github.io/rprithvi/reference/prithvi_interpolate_pos_encoding.md)
  : Interpolate 'Prithvi-EO-2.0' 3D Positional Encoding Across Arbitrary
  Grids
- [`prithvi_encode_metadata()`](https://alrobles.github.io/rprithvi/reference/prithvi_encode_metadata.md)
  : Encode 'Prithvi-EO-2.0' Temporal and Geographic Metadata Tensors
