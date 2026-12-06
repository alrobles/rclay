.rclay_env <- new.env(parent = emptyenv())

#' Detect Default Compute Device for 'Clay' Inference
#'
#' Selects `"cuda"` if a 'CUDA' GPU is available, `"mps"` on 'Apple Silicon'
#' when 'Metal Performance Shaders' are available, or `"cpu"` otherwise.
#'
#' @return A scalar character string (`"cuda"`, `"mps"`, or `"cpu"`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' clay_default_device()
clay_default_device <- function() {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  if (torch::cuda_is_available()) {
    return("cuda")
  }
  if (torch::backends_mps_is_available()) {
    return("mps")
  }
  "cpu"
}
