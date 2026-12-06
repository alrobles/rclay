#' 'Clay' v1.5 Vision Transformer Encoder Module
#'
#' Native `torch::nn_module` implementation of the 'Clay' v1.5 Masked
#' Autoencoder ('MAE') inference encoder combining Dynamic One-For-All ('DOFA')
#' wavelength-conditioned patch embeddings, ground-sample-distance ('GSD') 2D
#' sine-cosine positional encodings, optional temporal/geographic encodings, a
#' learnable `[CLS]` token, and the 24-block Pre-Norm Vision Transformer
#' backbone (`265` total `state_dict` tensors at full scale).
#'
#' @param dim Integer scalar; hidden embedding dimension (default `1024L`). Must
#'   satisfy `dim >= 12L` and `(dim - 8L) %% 4L == 0L`.
#' @param depth Integer scalar; number of Transformer blocks (default `24L`).
#' @param heads Integer scalar; number of self-attention heads (default `16L`).
#' @param dim_head Integer scalar; per-head feature dimension (default `64L`).
#' @param mlp_ratio Numeric scalar; ratio of 'MLP' hidden dimension to `dim`
#'   (default `4.0`).
#' @param patch_size Integer scalar; spatial patch size in pixels (default
#'   `8L`).
#' @param wave_dim Integer scalar; internal dimension of the 'DOFA' wavelength
#'   hypernetwork (default `128L`).
#' @param num_latent_tokens Integer scalar; number of latent weight tokens in
#'   the 'DOFA' generator (default `128L`).
#'
#' @return A `torch::nn_module` instance (`ClayEncoder`) whose `$forward()`
#'   returns a named list with components `tokens` (`(B, 1 + L, dim)`), `cls`
#'   (`(B, dim)`), `mean` (`(B, dim)` averaged across the `L` spatial patches
#'   excluding `[CLS]`), and `grid_size` (`c(h, w)`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' enc <- clay_synthetic_encoder()
#' enc$dim
clay_encoder_module <- torch::nn_module(
  "ClayEncoder",
  initialize = function(dim = 1024L, depth = 24L, heads = 16L, dim_head = 64L,
                        mlp_ratio = 4.0, patch_size = 8L, wave_dim = 128L,
                        num_latent_tokens = 128L) {
    .clay_require_torch()
    if (!is.numeric(dim) || length(dim) != 1L || !is.finite(dim) ||
        dim != trunc(dim) || dim < 12 || (as.integer(dim) - 8L) %% 4L != 0L) {
      cli::cli_abort(
        "{.arg dim} must be an integer >= 12 with {.code (dim - 8) %% 4 == 0} (got {.val {dim}})."
      )
    }
    dim <- as.integer(dim)
    depth <- .clay_check_pos_int(depth, "depth", min_val = 1L)
    heads <- .clay_check_pos_int(heads, "heads", min_val = 1L)
    dim_head <- .clay_check_pos_int(dim_head, "dim_head", min_val = 1L)
    patch_size <- .clay_check_pos_int(patch_size, "patch_size", min_val = 1L)
    wave_dim <- .clay_check_pos_int(wave_dim, "wave_dim", min_val = 4L, multiple_of = 4L)
    num_latent_tokens <- .clay_check_pos_int(num_latent_tokens, "num_latent_tokens", min_val = 1L)
    if (!is.numeric(mlp_ratio) || length(mlp_ratio) != 1L || !is.finite(mlp_ratio) || mlp_ratio <= 0) {
      cli::cli_abort("{.arg mlp_ratio} must be a positive finite number.")
    }
    mlp_ratio <- as.numeric(mlp_ratio)
    mlp_dim <- as.integer(round(dim * mlp_ratio))

    self$dim <- dim
    self$depth <- depth
    self$heads <- heads
    self$dim_head <- dim_head
    self$mlp_ratio <- mlp_ratio
    self$mlp_dim <- mlp_dim
    self$patch_size <- patch_size
    self$wave_dim <- wave_dim
    self$num_latent_tokens <- num_latent_tokens

    self$cls_token <- torch::nn_parameter(
      torch::torch_randn(c(1L, 1L, dim)) * 0.02
    )
    self$patch_embedding <- clay_dynamic_embedding(
      wave_dim = wave_dim,
      num_latent_tokens = num_latent_tokens,
      patch_size = patch_size,
      embed_dim = dim
    )
    self$transformer <- clay_transformer(
      dim = dim,
      depth = depth,
      heads = heads,
      dim_head = dim_head,
      mlp_dim = mlp_dim
    )
  },
  to_patch_embed = function(pixels, waves) {
    self$patch_embedding(pixels, waves)
  },
  add_encodings = function(patches, time, latlon, gsd, h = NULL, w = NULL) {
    if (!inherits(patches, "torch_tensor") || patches$ndim != 3L) {
      cli::cli_abort(
        "{.arg patches} must be a 3D {.cls torch_tensor} of shape {.val (B, L, dim)}."
      )
    }
    B <- patches$size(1)
    if (B < 1L) {
      cli::cli_abort("Batch size {.val {B}} must be >= 1.")
    }
    L <- patches$size(2)
    if (patches$size(3) != self$dim) {
      cli::cli_abort(
        "{.arg patches} has embedding dimension {.val {patches$size(3)}}, expected {.val {self$dim}}."
      )
    }

    if (is.null(h) && is.null(w)) {
      side <- as.integer(round(sqrt(L)))
      if (side * side != L) {
        cli::cli_abort(
          "Cannot infer square patch grid from {.val L = {L}}; supply explicit {.arg h} and {.arg w}."
        )
      }
      h <- side
      w <- side
    } else if (is.null(h)) {
      w <- .clay_check_pos_int(w, "w", min_val = 1L)
      if (L %% w != 0L) {
        cli::cli_abort("Token count {.val L = {L}} is not divisible by {.arg w = {w}}.")
      }
      h <- as.integer(L %/% w)
    } else if (is.null(w)) {
      h <- .clay_check_pos_int(h, "h", min_val = 1L)
      if (L %% h != 0L) {
        cli::cli_abort("Token count {.val L = {L}} is not divisible by {.arg h = {h}}.")
      }
      w <- as.integer(L %/% h)
    } else {
      h <- .clay_check_pos_int(h, "h", min_val = 1L)
      w <- .clay_check_pos_int(w, "w", min_val = 1L)
    }
    if (length(h) != 1L || length(w) != 1L || is.na(h) || is.na(w) ||
        h < 1L || w < 1L || h * w != L) {
      cli::cli_abort(
        "Patch grid {.val {h}} x {.val {w}} does not match token count {.val L = {L}}."
      )
    }

    if (!inherits(time, "torch_tensor") || time$ndim != 2L || time$size(2) != 4L ||
        !(time$size(1) %in% c(1L, B))) {
      cli::cli_abort(
        "{.arg time} must be a 2D {.cls torch_tensor} of shape {.val (B, 4)}."
      )
    }
    if (!inherits(latlon, "torch_tensor") || latlon$ndim != 2L || latlon$size(2) != 4L ||
        !(latlon$size(1) %in% c(1L, B))) {
      cli::cli_abort(
        "{.arg latlon} must be a 2D {.cls torch_tensor} of shape {.val (B, 4)}."
      )
    }

    if (!isTRUE(torch::torch_isfinite(patches)$all()$item())) {
      cli::cli_abort(
        "{.arg patches} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
      )
    }
    if (!isTRUE(torch::torch_isfinite(time)$all()$item())) {
      cli::cli_abort(
        "{.arg time} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
      )
    }
    if (!isTRUE(torch::torch_isfinite(latlon)$all()$item())) {
      cli::cli_abort(
        "{.arg latlon} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
      )
    }

    model_device <- self$cls_token$device
    model_dtype <- self$cls_token$dtype
    if (patches$device != model_device || patches$dtype != model_dtype) {
      patches <- patches$to(device = model_device, dtype = model_dtype)
    }

    if (time$device != patches$device || time$dtype != patches$dtype) {
      time <- time$to(device = patches$device, dtype = patches$dtype)
    }
    if (latlon$device != patches$device || latlon$dtype != patches$dtype) {
      latlon <- latlon$to(device = patches$device, dtype = patches$dtype)
    }
    if (time$size(1) == 1L && B > 1L) {
      time <- time$expand(c(B, 4L))
    }
    if (latlon$size(1) == 1L && B > 1L) {
      latlon <- latlon$expand(c(B, 4L))
    }

    pos_dim <- self$dim - 8L
    pos_2d <- posemb_sincos_2d_with_gsd(
      h = h,
      w = w,
      dim = pos_dim,
      gsd = gsd,
      device = patches$device
    )
    if (pos_2d$device != patches$device || pos_2d$dtype != patches$dtype) {
      pos_2d <- pos_2d$to(device = patches$device, dtype = patches$dtype)
    }
    pos_2d <- pos_2d$unsqueeze(1L)$expand(c(B, L, pos_dim))

    meta_8 <- torch::torch_cat(list(time, latlon), dim = 2L)$unsqueeze(2L)$expand(c(B, L, 8L))
    pos_meta <- torch::torch_cat(list(pos_2d, meta_8), dim = 3L)
    patches + pos_meta
  },
  forward = function(pixels, waves, gsd, time = NULL, latlon = NULL) {
    if (!inherits(pixels, "torch_tensor") || pixels$ndim != 4L) {
      cli::cli_abort(
        "{.arg pixels} must be a 4D {.cls torch_tensor} of shape {.val (B, C, H, W)}."
      )
    }
    B <- pixels$size(1)
    if (B < 1L) {
      cli::cli_abort("Batch size {.val {B}} must be >= 1.")
    }
    if (!isTRUE(pixels$dtype$is_floating_point)) {
      cli::cli_abort(
        "{.arg pixels} must be a floating-point {.cls torch_tensor} (got dtype {.val {as.character(pixels$dtype)}})."
      )
    }
    C <- pixels$size(2)
    H <- pixels$size(3)
    W <- pixels$size(4)
    P <- self$patch_size

    if (H < P || W < P || (H %% P != 0L) || (W %% P != 0L)) {
      cli::cli_abort(c(
        "Spatial dimensions {.val {H}} x {.val {W}} must be positive multiples of patch size {.val {P}}.",
        "i" = "Nearest valid dimensions: {.val {max(P, as.integer(ceiling(H / P)) * P)}} x {.val {max(P, as.integer(ceiling(W / P)) * P)}}."
      ))
    }

    if (!isTRUE(torch::torch_isfinite(pixels)$all()$item())) {
      cli::cli_abort(
        "{.arg pixels} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
      )
    }

    model_device <- self$cls_token$device
    model_dtype <- self$cls_token$dtype
    if (pixels$device != model_device || pixels$dtype != model_dtype) {
      pixels <- pixels$to(device = model_device, dtype = model_dtype)
      if (!isTRUE(torch::torch_isfinite(pixels)$all()$item())) {
        cli::cli_abort(
          "{.arg pixels} contains values that overflow {.val {as.character(model_dtype)}}."
        )
      }
    }

    if (inherits(waves, "torch_tensor")) {
      if (waves$ndim != 1L || waves$size(1) != C) {
        cli::cli_abort(
          "Band count mismatch: {.arg pixels} has {.val {C}} channel{?s}, while {.arg waves} has length {.val {waves$numel()}}."
        )
      }
      if (!isTRUE(torch::torch_isfinite(waves)$all()$item())) {
        cli::cli_abort(
          "{.arg waves} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
        )
      }
      if (waves$device != model_device || waves$dtype != model_dtype) {
        waves <- waves$to(device = model_device, dtype = model_dtype)
      }
    } else if (is.numeric(waves) && is.null(dim(waves))) {
      if (length(waves) != C) {
        cli::cli_abort(
          "Band count mismatch: {.arg pixels} has {.val {C}} channel{?s}, while {.arg waves} has length {.val {length(waves)}}."
        )
      }
      if (!all(is.finite(waves))) {
        cli::cli_abort(
          "{.arg waves} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf})."
        )
      }
      waves <- torch::torch_tensor(
        as.numeric(waves),
        dtype = model_dtype,
        device = model_device
      )
    } else {
      cli::cli_abort(
        "{.arg waves} must be a 1D {.cls torch_tensor} or numeric vector of wavelengths."
      )
    }

    pe <- self$to_patch_embed(pixels, waves)
    patches <- if (is.list(pe)) {
      if (!is.null(pe$patches)) pe$patches else pe[[1L]]
    } else {
      pe
    }

    h <- as.integer(H %/% P)
    w <- as.integer(W %/% P)

    if (is.null(time)) {
      time <- torch::torch_zeros(c(B, 4L), device = model_device, dtype = model_dtype)
    }
    if (is.null(latlon)) {
      latlon <- torch::torch_zeros(c(B, 4L), device = model_device, dtype = model_dtype)
    }

    patches <- self$add_encodings(patches, time, latlon, gsd, h = h, w = w)
    cls_tokens <- self$cls_token$expand(c(B, -1L, -1L))
    tokens <- self$transformer(torch::torch_cat(list(cls_tokens, patches), dim = 2L))
    if (!isTRUE(torch::torch_isfinite(tokens)$all()$item())) {
      cli::cli_abort(
        "Encoder forward pass produced non-finite output tokens (input magnitude overflowed float32)."
      )
    }

    list(
      tokens = tokens,
      cls = tokens[, 1L, ],
      mean = tokens[, 2L:tokens$size(2), , drop = FALSE]$mean(dim = 2L),
      grid_size = c(h, w)
    )
  }
)

#' Create a Tiny Synthetic 'Clay' Encoder for Offline Testing and Examples
#'
#' Instantiates a compact, randomly initialized [clay_encoder_module()] in
#' evaluation mode with frozen gradients (`dim = 32L, depth = 2L` by default,
#' ~200 KB) so unit tests and 'CRAN' examples run offline in milliseconds
#' without downloading the 1.24 GB 'Clay' v1.5 weights.
#'
#' @param dim Integer scalar; hidden embedding dimension (default `32L`). Must
#'   satisfy `dim >= 12L` and `(dim - 8L) %% 4L == 0L`.
#' @param depth Integer scalar; number of Transformer blocks (default `2L`).
#' @param heads Integer scalar; number of self-attention heads (default `4L`).
#' @param dim_head Integer scalar; per-head feature dimension (default `8L`).
#' @param wave_dim Integer scalar; internal dimension of the 'DOFA' wavelength
#'   hypernetwork (default `16L`).
#' @param num_latent_tokens Integer scalar; number of latent weight tokens in
#'   the 'DOFA' generator (default `8L`).
#' @param patch_size Integer scalar; spatial patch size in pixels (default
#'   `8L`).
#' @param device Character scalar; target compute device (default `"cpu"`).
#'
#' @return A frozen `ClayEncoder` `torch::nn_module` in `eval()` mode on
#'   `device`, carrying attributes `"weights_sha256"` (`"synthetic"`) and
#'   `"clay_device"`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- clay_synthetic_encoder()
#' attr(mini, "clay_device")
clay_synthetic_encoder <- function(dim = 32L, depth = 2L, heads = 4L,
                                   dim_head = 8L, wave_dim = 16L,
                                   num_latent_tokens = 8L, patch_size = 8L,
                                   device = "cpu") {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  if (!is.character(device) || length(device) != 1L || is.na(device) || !nzchar(device)) {
    cli::cli_abort("{.arg device} must be a non-empty character string.")
  }

  enc <- clay_encoder_module(
    dim = dim,
    depth = depth,
    heads = heads,
    dim_head = dim_head,
    mlp_ratio = 4.0,
    patch_size = patch_size,
    wave_dim = wave_dim,
    num_latent_tokens = num_latent_tokens
  )
  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  enc$eval()
  enc$to(device = device)
  attr(enc, "weights_sha256") <- "synthetic"
  attr(enc, "clay_device") <- device
  enc
}
