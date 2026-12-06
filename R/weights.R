#' Registry of Official 'Clay' v1.5 'SafeTensors' Encoder Weights
#'
#' Returns metadata, 'Hugging Face' download URLs, byte sizes, and 'SHA-256'
#' checksums for the zero-pickle `.safetensors` exports of the 'Clay' v1.5
#' Vision Transformer encoder (`265` tensors).
#'
#' @return A `data.frame` with columns `id`, `filename`, `dtype`, `url`,
#'   `sha256`, and `size_bytes`.
#' @export
#' @examples
#' clay_weights_registry()
clay_weights_registry <- function() {
  base_url <- "https://huggingface.co/alrobles/clay-v1.5-safetensors/resolve/main"
  data.frame(
    id = c("v1.5", "v1.5-fp16"),
    filename = c(
      "clay_v15_encoder_fp32.safetensors",
      "clay_v15_encoder_fp16.safetensors"
    ),
    dtype = c("float32", "float16"),
    url = c(
      paste0(base_url, "/clay_v15_encoder_fp32.safetensors"),
      paste0(base_url, "/clay_v15_encoder_fp16.safetensors")
    ),
    sha256 = c(
      "56ecb91c7b522a845c59be0850fd566c0fa6197565d5c6bee701a6f51917e699",
      "48314268e9ea70170544a9a57cf48f15c5dbb9ca885d04af9abed559068abda8"
    ),
    size_bytes = c(1245800832, 622914792),
    stringsAsFactors = FALSE
  )
}

.resolve_weights_info <- function(weights = "v1.5",
                                  cache_dir = getOption("rclay.cache_dir"),
                                  verify_sha256 = TRUE,
                                  quiet = FALSE) {
  if (!is.character(weights) || length(weights) != 1L || is.na(weights) || !nzchar(weights)) {
    cli::cli_abort("{.arg weights} must be a non-empty character scalar.")
  }
  if (!is.logical(verify_sha256) || length(verify_sha256) != 1L || is.na(verify_sha256)) {
    cli::cli_abort("{.arg verify_sha256} must be {.code TRUE} or {.code FALSE}.")
  }
  if (!is.logical(quiet) || length(quiet) != 1L || is.na(quiet)) {
    cli::cli_abort("{.arg quiet} must be {.code TRUE} or {.code FALSE}.")
  }

  reg <- clay_weights_registry()
  aliases <- c(
    "v1.5" = "v1.5",
    "fp32" = "v1.5",
    "v1.5-fp16" = "v1.5-fp16",
    "fp16" = "v1.5-fp16"
  )

  if (weights %in% names(aliases)) {
    canonical_id <- unname(aliases[[weights]])
    row <- reg[reg$id == canonical_id, , drop = FALSE]

    if (is.null(cache_dir)) {
      cache_dir <- tools::R_user_dir("rclay", which = "cache")
    }
    if (!is.character(cache_dir) || length(cache_dir) != 1L || is.na(cache_dir) || !nzchar(cache_dir)) {
      cli::cli_abort("{.arg cache_dir} must be a non-empty character path or {.code NULL}.")
    }

    dest_path <- file.path(cache_dir, row$filename)

    if (file.exists(dest_path)) {
      if (isTRUE(verify_sha256)) {
        actual_sha <- tolower(unname(cli::hash_file_sha256(dest_path)))
        if (!identical(actual_sha, row$sha256)) {
          unlink(dest_path, force = TRUE)
          cli::cli_abort(c(
            "SHA-256 checksum mismatch for cached weights {.file {dest_path}} (corrupted file removed).",
            "x" = "Expected: {.val {row$sha256}}",
            "x" = "Actual:   {.val {actual_sha}}"
          ))
        }
        return(list(
          path = normalizePath(dest_path, mustWork = TRUE),
          sha256 = actual_sha
        ))
      }
      return(list(
        path = normalizePath(dest_path, mustWork = TRUE),
        sha256 = NA_character_
      ))
    }

    dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
    tmp_path <- paste0(dest_path, ".part.", Sys.getpid())
    on.exit({
      if (file.exists(tmp_path)) {
        unlink(tmp_path, force = TRUE)
      }
    }, add = TRUE)

    if (!isTRUE(quiet)) {
      cli::cli_inform(
        "Downloading {.val {canonical_id}} weights ({round(row$size_bytes / (1024^2), 1)} MiB) to {.file {dest_path}}..."
      )
    }

    tryCatch(
      curl::curl_download(url = row$url, destfile = tmp_path, quiet = isTRUE(quiet)),
      error = function(e) {
        if (file.exists(tmp_path)) {
          unlink(tmp_path, force = TRUE)
        }
        cli::cli_abort(
          c(
            "Failed to download 'Clay' weights from {.url {row$url}}.",
            "x" = conditionMessage(e)
          ),
          parent = e
        )
      }
    )

    if (isTRUE(verify_sha256)) {
      actual_sha <- tolower(unname(cli::hash_file_sha256(tmp_path)))
      if (!identical(actual_sha, row$sha256)) {
        unlink(tmp_path, force = TRUE)
        cli::cli_abort(c(
          "SHA-256 checksum mismatch after downloading {.file {row$filename}} (partial file removed).",
          "x" = "Expected: {.val {row$sha256}}",
          "x" = "Actual:   {.val {actual_sha}}"
        ))
      }
    } else {
      actual_sha <- NA_character_
    }

    renamed <- file.rename(tmp_path, dest_path)
    if (!isTRUE(renamed)) {
      if (file.exists(tmp_path)) {
        unlink(tmp_path, force = TRUE)
      }
      cli::cli_abort("Failed to atomically rename verified weights into {.file {dest_path}}.")
    }

    return(list(
      path = normalizePath(dest_path, mustWork = TRUE),
      sha256 = actual_sha
    ))
  }

  # Direct path to a local .safetensors file
  if (file.exists(weights) && !dir.exists(weights)) {
    if (!grepl("\\.safetensors$", weights, ignore.case = TRUE)) {
      cli::cli_abort(
        "Local weights file {.file {weights}} must have a {.val .safetensors} extension."
      )
    }
    norm_path <- normalizePath(weights, mustWork = TRUE)
    sha <- if (isTRUE(verify_sha256)) {
      tolower(unname(cli::hash_file_sha256(norm_path)))
    } else {
      NA_character_
    }
    return(list(path = norm_path, sha256 = sha))
  }

  cli::cli_abort(c(
    "Unknown {.arg weights} identifier or missing file {.val {weights}}.",
    "i" = "Valid registry identifiers: {.val {c('v1.5', 'v1.5-fp16', 'fp32', 'fp16')}}, or a path to an existing {.val .safetensors} file."
  ))
}

#' Resolve, Cache, and Verify 'Clay' v1.5 'SafeTensors' Weights
#'
#' Resolves a registry identifier (`"v1.5"`, `"v1.5-fp16"`, `"fp32"`, `"fp16"`)
#' or an existing local `.safetensors` path. Missing registry weights are
#' downloaded atomically into `tools::R_user_dir("rclay", which = "cache")` (or
#' `cache_dir`) and verified against their pinned 'SHA-256' digest; corrupted
#' files are deleted immediately before aborting.
#'
#' @param weights Character scalar; registry key (`"v1.5"`, `"v1.5-fp16"`,
#'   `"fp32"`, `"fp16"`) or path to an existing `.safetensors` file.
#' @param cache_dir Character scalar or `NULL`; directory used to store cached
#'   weights. Defaults to `getOption("rclay.cache_dir")`, falling back to
#'   `tools::R_user_dir("rclay", which = "cache")` when `NULL`.
#' @param verify_sha256 Logical scalar; whether to compute and verify the
#'   'SHA-256' digest via `cli::hash_file_sha256()` (default `TRUE`).
#' @param quiet Logical scalar; suppress download progress messages (default
#'   `FALSE`).
#'
#' @return Normalized file path (`character(1)`) to the `.safetensors` weights.
#' @export
#' @examplesIf interactive() && torch::torch_is_installed()
#' clay_weights_path("v1.5-fp16")
clay_weights_path <- function(weights = "v1.5",
                              cache_dir = getOption("rclay.cache_dir"),
                              verify_sha256 = TRUE,
                              quiet = FALSE) {
  .resolve_weights_info(
    weights = weights,
    cache_dir = cache_dir,
    verify_sha256 = verify_sha256,
    quiet = quiet
  )$path
}

#' Load the Pretrained 'Clay' v1.5 Vision Transformer Encoder
#'
#' Resolves and verifies the `265`-tensor 'Clay' v1.5 `.safetensors` checkpoint
#' via [clay_weights_path()], loads tensors with zero 'Python' dependencies via
#' `safetensors::safe_load_file()`, casts `float16` weights to `float32` for
#' exact 'LibTorch' parity, verifies strict `state_dict` completeness, freezes
#' all parameters, and moves the encoder to `device` in evaluation mode.
#'
#' @inheritParams clay_weights_path
#' @param device Character scalar; target compute device (`"cuda"`, `"mps"`, or
#'   `"cpu"`). Defaults to [clay_default_device()].
#'
#' @details Registry profile `"v1.5-fp16"` (`"fp16"`) halves network download
#'   and disk storage size using IEEE-754 `float16` serialization and is upcast
#'   to `float32` at load time so all 'LibTorch' forward computations run in
#'   full `float32` precision. Every checkpoint tensor is validated for exact
#'   key membership, shape, floating-point storage type (`float32` or
#'   `float16`), and finiteness prior to loading.
#'
#' @return A frozen [clay_encoder_module()] instance in `eval()` mode on
#'   `device`, with attributes `"weights_sha256"` and `"clay_device"`.
#' @export
#' @examplesIf interactive() && torch::torch_is_installed()
#' enc <- clay_load_encoder("v1.5-fp16", device = "cpu")
clay_load_encoder <- function(weights = "v1.5",
                              device = clay_default_device(),
                              cache_dir = getOption("rclay.cache_dir"),
                              verify_sha256 = TRUE,
                              quiet = FALSE) {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  if (!is.character(device) || length(device) != 1L || is.na(device) || !nzchar(device)) {
    cli::cli_abort("{.arg device} must be a non-empty character string.")
  }

  info <- .resolve_weights_info(
    weights = weights,
    cache_dir = cache_dir,
    verify_sha256 = verify_sha256,
    quiet = quiet
  )

  sd <- safetensors::safe_load_file(info$path, framework = "torch", device = "cpu")
  if (length(sd) != 265L) {
    cli::cli_abort(
      "Invalid 'Clay' v1.5 encoder checkpoint {.file {info$path}}: expected {.val {265L}} tensors, got {.val {length(sd)}}."
    )
  }
  if (is.null(sd[["cls_token"]]) ||
      !identical(as.integer(sd[["cls_token"]]$shape), c(1L, 1L, 1024L))) {
    cli::cli_abort(
      "Checkpoint tensor {.val cls_token} in {.file {info$path}} must exist with shape {.val 1x1x1024}."
    )
  }

  enc <- clay_encoder_module()
  target_sd <- enc$state_dict()
  expected_keys <- names(target_sd)

  if (length(sd) != length(expected_keys) || !setequal(names(sd), expected_keys)) {
    cli::cli_abort(c(
      "Invalid 'Clay' v1.5 encoder checkpoint {.file {info$path}}: state_dict key mismatch.",
      "i" = "Expected {.val {length(expected_keys)}} tensors, got {.val {length(sd)}} (missing: {.val {length(setdiff(expected_keys, names(sd)))}}, unexpected: {.val {length(setdiff(names(sd), expected_keys))}})."
    ))
  }

  f32 <- torch::torch_float()
  f16 <- torch::torch_half()
  for (k in expected_keys) {
    tk <- sd[[k]]
    if (!inherits(tk, "torch_tensor") || !(tk$dtype == f32 || tk$dtype == f16)) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} must have dtype {.val float32} or {.val float16}."
      )
    }
    exp_shape <- as.integer(target_sd[[k]]$shape)
    got_shape <- as.integer(tk$shape)
    if (!identical(got_shape, exp_shape)) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} has shape {.val {paste(got_shape, collapse = 'x')}}, expected {.val {paste(exp_shape, collapse = 'x')}}."
      )
    }
    tk32 <- if (tk$dtype != f32) tk$to(dtype = f32) else tk
    if (!isTRUE(torch::torch_isfinite(tk32)$all()$item())) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} contains non-finite values."
      )
    }
    sd[[k]] <- tk32
  }

  enc$load_state_dict(sd[expected_keys], strict = TRUE)
  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  enc$eval()
  enc$to(device = device)

  attr(enc, "weights_sha256") <- info$sha256
  attr(enc, "clay_device") <- device
  enc
}
