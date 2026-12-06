# Detect Default Compute Device for 'Clay' Inference

Selects `"cuda"` if a 'CUDA' GPU is available, `"mps"` on 'Apple
Silicon' when 'Metal Performance Shaders' are available, or `"cpu"`
otherwise.

## Usage

``` r
clay_default_device()
```

## Value

A scalar character string (`"cuda"`, `"mps"`, or `"cpu"`).

## Examples

``` r
clay_default_device()
#> [1] "cpu"
```
