# rprithvi: Native Interface to the 'Prithvi-EO-2.0' Earth-Observation Foundation Models

Native 'R' implementation of the 'IBM' and 'NASA' 'Prithvi-EO-2.0'
multi-temporal Earth-observation Vision Transformer Masked Autoencoder
('ViT-MAE') family (Szwarcman et al. 2024
[doi:10.48550/arXiv.2412.02732](https://doi.org/10.48550/arXiv.2412.02732)
), powered directly by 'C++' 'LibTorch' via 'torch' and 'safetensors'
with zero 'Python' dependencies. Supports all six official
'Prithvi-EO-2.0' model scales ('tiny-TL', '100M-TL', '300M', '300M-TL',
'600M', and '600M-TL') across single-date and multi-temporal Harmonized
'Landsat' 'Sentinel-2' ('HLS') reflectance sequences, seamless 'terra'
raster and 'sf' vector integration, single-frame and phenological
multi-frame 'STAC' chip retrieval, leakage-free coordinate-dropout
inference alongside optional temporal and geographic encodings,
supervised linear and multilayer perceptron probes with spatial loss
regularization, Low-Rank Adaptation ('LoRA') fine-tuning (Hu et al. 2022
[doi:10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685)
), spatial cross-validation benchmarks, conformal prediction intervals,
Hill-number geographic diversity audits, and Area of Applicability
('AOA') diagnostics (Meyer and Pebesma 2021
[doi:10.1111/2041-210X.13650](https://doi.org/10.1111/2041-210X.13650)
).

## See also

Useful links:

- <https://alrobles.github.io/rprithvi/>

- <https://github.com/alrobles/rprithvi>

- <https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors>

- <https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M>

- Report bugs at <https://github.com/alrobles/rprithvi/issues>

## Author

**Maintainer**: Angel Robles-Fernandez <a.l.robles.fernandez@gmail.com>
\[copyright holder\]
