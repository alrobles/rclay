# Load the Pretrained 'Clay' v1.5 Vision Transformer Encoder

Resolves and verifies the `265`-tensor 'Clay' v1.5 `.safetensors`
checkpoint via
[`clay_weights_path()`](https://alrobles.github.io/rclay/reference/clay_weights_path.md),
loads tensors with zero 'Python' dependencies via
[`safetensors::safe_load_file()`](https://mlverse.github.io/safetensors/reference/safe_load_file.html),
casts `float16` weights to `float32` for exact 'LibTorch' parity,
verifies strict `state_dict` completeness, freezes all parameters, and
moves the encoder to `device` in evaluation mode.

## Usage

``` r
clay_load_encoder(
  weights = "v1.5",
  device = clay_default_device(),
  cache_dir = getOption("rclay.cache_dir"),
  verify_sha256 = TRUE,
  quiet = FALSE
)
```

## Arguments

- weights:

  Character scalar; registry key (`"v1.5"`, `"v1.5-fp16"`, `"fp32"`,
  `"fp16"`) or path to an existing `.safetensors` file.

- device:

  Character scalar; target compute device (`"cuda"`, `"mps"`, or
  `"cpu"`). Defaults to
  [`clay_default_device()`](https://alrobles.github.io/rclay/reference/clay_default_device.md).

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

A frozen
[`clay_encoder_module()`](https://alrobles.github.io/rclay/reference/clay_encoder_module.md)
instance in [`eval()`](https://rdrr.io/r/base/eval.html) mode on
`device`, with attributes `"weights_sha256"` and `"clay_device"`.

## Details

Registry profile `"v1.5-fp16"` (`"fp16"`) halves network download and
disk storage size using IEEE-754 `float16` serialization and is upcast
to `float32` at load time so all 'LibTorch' forward computations run in
full `float32` precision. Every checkpoint tensor is validated for exact
key membership, shape, floating-point storage type (`float32` or
`float16`), and finiteness prior to loading.

## Examples

``` r
if (FALSE) { # interactive() && torch::torch_is_installed()
enc <- clay_load_encoder("v1.5-fp16", device = "cpu")
}
```
