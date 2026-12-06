# Resolve, Cache, and Verify 'Clay' v1.5 'SafeTensors' Weights

Resolves a registry identifier (`"v1.5"`, `"v1.5-fp16"`, `"fp32"`,
`"fp16"`) or an existing local `.safetensors` path. Missing registry
weights are downloaded atomically into
`tools::R_user_dir("rclay", which = "cache")` (or `cache_dir`) and
verified against their pinned 'SHA-256' digest; corrupted files are
deleted immediately before aborting.

## Usage

``` r
clay_weights_path(
  weights = "v1.5",
  cache_dir = getOption("rclay.cache_dir"),
  verify_sha256 = TRUE,
  quiet = FALSE
)
```

## Arguments

- weights:

  Character scalar; registry key (`"v1.5"`, `"v1.5-fp16"`, `"fp32"`,
  `"fp16"`) or path to an existing `.safetensors` file.

- cache_dir:

  Character scalar or `NULL`; directory used to store cached weights.
  Defaults to `getOption("rclay.cache_dir")`, falling back to
  `tools::R_user_dir("rclay", which = "cache")` when `NULL`.

- verify_sha256:

  Logical scalar; whether to compute and verify the 'SHA-256' digest via
  [`cli::hash_file_sha256()`](https://cli.r-lib.org/reference/hash_sha256.html)
  (default `TRUE`).

- quiet:

  Logical scalar; suppress download progress messages (default `FALSE`).

## Value

Normalized file path (`character(1)`) to the `.safetensors` weights.

## Examples

``` r
if (FALSE) { # interactive() && torch::torch_is_installed()
clay_weights_path("v1.5-fp16")
}
```
