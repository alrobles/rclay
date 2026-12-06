# Registry of Official 'Clay' v1.5 'SafeTensors' Encoder Weights

Returns metadata, 'Hugging Face' download URLs, byte sizes, and
'SHA-256' checksums for the zero-pickle `.safetensors` exports of the
'Clay' v1.5 Vision Transformer encoder (`265` tensors).

## Usage

``` r
clay_weights_registry()
```

## Value

A `data.frame` with columns `id`, `filename`, `dtype`, `url`, `sha256`,
and `size_bytes`.

## Examples

``` r
clay_weights_registry()
#>          id                          filename   dtype
#> 1      v1.5 clay_v15_encoder_fp32.safetensors float32
#> 2 v1.5-fp16 clay_v15_encoder_fp16.safetensors float16
#>                                                                                                    url
#> 1 https://huggingface.co/alrobles/clay-v1.5-safetensors/resolve/main/clay_v15_encoder_fp32.safetensors
#> 2 https://huggingface.co/alrobles/clay-v1.5-safetensors/resolve/main/clay_v15_encoder_fp16.safetensors
#>                                                             sha256 size_bytes
#> 1 56ecb91c7b522a845c59be0850fd566c0fa6197565d5c6bee701a6f51917e699 1245800832
#> 2 48314268e9ea70170544a9a57cf48f15c5dbb9ca885d04af9abed559068abda8  622914792
```
