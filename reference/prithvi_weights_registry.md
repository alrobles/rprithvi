# Registry of Official 'Prithvi-EO-2.0' 'SafeTensors' Encoder Weights

Returns 'Hugging Face' download URLs, byte sizes, storage precision, and
pinned 'SHA-256' digests for all twelve zero-pickle `.safetensors`
exports (`fp32` and `fp16` across all six 'Prithvi-EO-2.0' models).

## Usage

``` r
prithvi_weights_registry()
```

## Value

A `data.frame` with columns `id`, `model_id`, `filename`, `dtype`,
`url`, `sha256`, and `size_bytes`.

## Examples

``` r
prithvi_weights_registry()
#>                     id       model_id
#> 1       eo-2.0-tiny-tl eo-2.0-tiny-tl
#> 2  eo-2.0-tiny-tl-fp16 eo-2.0-tiny-tl
#> 3       eo-2.0-100m-tl eo-2.0-100m-tl
#> 4  eo-2.0-100m-tl-fp16 eo-2.0-100m-tl
#> 5          eo-2.0-300m    eo-2.0-300m
#> 6     eo-2.0-300m-fp16    eo-2.0-300m
#> 7       eo-2.0-300m-tl eo-2.0-300m-tl
#> 8  eo-2.0-300m-tl-fp16 eo-2.0-300m-tl
#> 9          eo-2.0-600m    eo-2.0-600m
#> 10    eo-2.0-600m-fp16    eo-2.0-600m
#> 11      eo-2.0-600m-tl eo-2.0-600m-tl
#> 12 eo-2.0-600m-tl-fp16 eo-2.0-600m-tl
#>                                           filename   dtype
#> 1  prithvi_eo_2_0_tiny_tl_encoder_fp32.safetensors float32
#> 2  prithvi_eo_2_0_tiny_tl_encoder_fp16.safetensors float16
#> 3  prithvi_eo_2_0_100m_tl_encoder_fp32.safetensors float32
#> 4  prithvi_eo_2_0_100m_tl_encoder_fp16.safetensors float16
#> 5     prithvi_eo_2_0_300m_encoder_fp32.safetensors float32
#> 6     prithvi_eo_2_0_300m_encoder_fp16.safetensors float16
#> 7  prithvi_eo_2_0_300m_tl_encoder_fp32.safetensors float32
#> 8  prithvi_eo_2_0_300m_tl_encoder_fp16.safetensors float16
#> 9     prithvi_eo_2_0_600m_encoder_fp32.safetensors float32
#> 10    prithvi_eo_2_0_600m_encoder_fp16.safetensors float16
#> 11 prithvi_eo_2_0_600m_tl_encoder_fp32.safetensors float32
#> 12 prithvi_eo_2_0_600m_tl_encoder_fp16.safetensors float16
#>                                                                                                                        url
#> 1  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_tiny_tl_encoder_fp32.safetensors
#> 2  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_tiny_tl_encoder_fp16.safetensors
#> 3  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_100m_tl_encoder_fp32.safetensors
#> 4  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_100m_tl_encoder_fp16.safetensors
#> 5     https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_300m_encoder_fp32.safetensors
#> 6     https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_300m_encoder_fp16.safetensors
#> 7  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_300m_tl_encoder_fp32.safetensors
#> 8  https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_300m_tl_encoder_fp16.safetensors
#> 9     https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_600m_encoder_fp32.safetensors
#> 10    https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_600m_encoder_fp16.safetensors
#> 11 https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_600m_tl_encoder_fp32.safetensors
#> 12 https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main/prithvi_eo_2_0_600m_tl_encoder_fp16.safetensors
#>                                                              sha256 size_bytes
#> 1  ffb5daf9cf42f8c92637623c5e3600fd03e1bcbca743a0c0d5cd072c4f38921d   22550040
#> 2  309b026df361c491e1557ae77af552cd6a7d90351555b70ed1709720e09123a5   11281780
#> 3  cf0636a710031040f225583236bd4d3f6efe54b2261770f19b4dee6fd7c4373c  344962992
#> 4  d25c422ab22c29d2cdc86d739ebb3e1661fa797a36e8e5996c68de478f5a4c88  172488532
#> 5  288b98f6f5b861b7779df33a764eef2a36d480938023c2e6889e50833dbb7eaa 1215573456
#> 6  bc54df18b25220b5bcaae0fe044a84b86c4b273f2d8b9e142ce29526026310ef  607800616
#> 7  19a08b408fbf8558f41c33c41df86e6e25bd41fe86d21b54ceec32789edf7116 1215573656
#> 8  46db21f6a5f6f53b6a2761906084a188abc0cc6c306109719187fb919e35b1d7  607800812
#> 9  8cc10f074c3aadbeb2067572268bd9e8d665ed999e871a5bd8b5101b5b100b08 2524791568
#> 10 c030b7014d34a2444320ffc3873e0b8b325a270d5a1c64e8d1a3ff35be271925 1262414272
#> 11 21eb3bebd942c934353e7c22e9dee34bcfaa93b17efeb815c9c5b1ffee58b7c2 2524791768
#> 12 da3db9c8795f78dc461482a3e9dce94dab9acdc6195b5ef2d367de39667fc3d9 1262414468
```
