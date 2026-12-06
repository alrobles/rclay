## Test environments

* Local Ubuntu 24.04.3 LTS (`reumanlab-terminal`), R 4.5.2 (x86_64-pc-linux-gnu)
* Secondary Linux node (`reumanlab-beta`), R 4.5.2 (x86_64-pc-linux-gnu)

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release (`Version: 0.1.0`).
* All examples, vignettes, and unit tests guard `LibTorch` execution with
  `torch::torch_is_installed()` and complete offline in under 5 seconds using a
  compact synthetic encoder (`clay_synthetic_encoder()`), never writing outside
  `tempdir()` during checks or `tools::R_user_dir("rclay", which = "cache")`
  when explicitly requested by the user.
