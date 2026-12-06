# Internal whole-number scalar validator for neural network constructors.
.clay_check_pos_int <- function(x, arg, min_val = 1L, multiple_of = NULL) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
      x != trunc(x) || x < min_val) {
    cli::cli_abort(
      "{.arg {arg}} must be a single integer >= {.val {min_val}}, got {.val {x}}."
    )
  }
  xi <- as.integer(x)
  if (!is.null(multiple_of) && (xi %% multiple_of) != 0L) {
    cli::cli_abort(
      "{.arg {arg}} ({.val {xi}}) must be divisible by {.val {multiple_of}}."
    )
  }
  xi
}

#' Residual Fully Connected Wavelength Block ('Clay' v1.5 'DOFA')
#'
#' Two-layer residual feed-forward block (`Linear -> GELU -> Linear -> GELU`)
#' applied to 1D sinusoidal wavelength encodings prior to the
#' [clay_waves_transformer()] hypernetwork. Parameter names (`l1.weight`,
#' `l1.bias`, `l2.weight`, `l2.bias`) match the official 'Clay' v1.5
#' `patch_embedding.fclayer` state dictionary 1-to-1.
#'
#' @param size Integer feature dimension of the wavelength embedding (default
#'   `128L`).
#'
#' @return A `torch::nn_module` instance of class `"ClayFCBlock"` whose
#'   `$forward(x)` method maps a tensor of shape `(C, size)` to `(C, size)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' blk <- clay_fc_block(size = 16L)
#' x <- torch::torch_randn(c(4L, 16L))
#' y <- blk(x)
#' y$shape
clay_fc_block <- torch::nn_module(
  "ClayFCBlock",
  initialize = function(size = 128L) {
    .clay_require_torch()
    size <- .clay_check_pos_int(size, "size", min_val = 1L)
    self$size <- size
    self$l1 <- torch::nn_linear(size, size)
    self$l2 <- torch::nn_linear(size, size)
  },
  forward = function(x) {
    y1 <- torch::nnf_gelu(self$l1(x))
    y2 <- torch::nnf_gelu(self$l2(y1))
    x + y2
  }
)

#' Multi-Head Self-Attention for 'Clay' Wavelength Hypernetwork
#'
#' Implements exact scaled dot-product multi-head self-attention matching the
#' parameter layout of 'PyTorch' `nn.MultiheadAttention(..., batch_first = TRUE)`
#' (`in_proj_weight`, `in_proj_bias`, `out_proj.weight`, `out_proj.bias`).
#'
#' @param d_model Integer embedding dimension (default `128L`). Must be
#'   divisible by `nhead`.
#' @param nhead Integer number of attention heads (default `4L`).
#'
#' @return A `torch::nn_module` instance of class `"ClayWavesSelfAttn"` whose
#'   `$forward(x)` method maps `(B, N, d_model)` to `(B, N, d_model)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' attn <- clay_waves_self_attn(d_model = 16L, nhead = 4L)
#' x <- torch::torch_randn(c(1L, 12L, 16L))
#' attn(x)$shape
clay_waves_self_attn <- torch::nn_module(
  "ClayWavesSelfAttn",
  initialize = function(d_model = 128L, nhead = 4L) {
    .clay_require_torch()
    d_model <- .clay_check_pos_int(d_model, "d_model", min_val = 1L)
    nhead <- .clay_check_pos_int(nhead, "nhead", min_val = 1L)
    if (d_model %% nhead != 0L) {
      cli::cli_abort(
        "{.arg d_model} ({d_model}) must be divisible by {.arg nhead} ({nhead})."
      )
    }
    self$d_model <- d_model
    self$nhead <- nhead
    self$head_dim <- as.integer(d_model %/% nhead)
    self$scale <- self$head_dim ^ (-0.5)

    self$in_proj_weight <- torch::nn_parameter(
      torch::torch_empty(c(3L * d_model, d_model))
    )
    self$in_proj_bias <- torch::nn_parameter(
      torch::torch_zeros(c(3L * d_model))
    )
    torch::nn_init_xavier_uniform_(self$in_proj_weight)

    self$out_proj <- torch::nn_linear(d_model, d_model, bias = TRUE)
  },
  forward = function(x) {
    if (x$ndim != 3L || x$size(3) != self$d_model) {
      cli::cli_abort(
        "Expected 3D input {.val (B, N, {self$d_model})}, got shape {.val {paste(x$shape, collapse = 'x')}}."
      )
    }
    bsz <- x$size(1)
    seq_len <- x$size(2)

    qkv <- torch::nnf_linear(x, self$in_proj_weight, self$in_proj_bias)
    chunks <- qkv$chunk(3L, dim = -1L)

    q <- chunks[[1]]$view(c(bsz, seq_len, self$nhead, self$head_dim))$permute(c(1L, 3L, 2L, 4L))
    k <- chunks[[2]]$view(c(bsz, seq_len, self$nhead, self$head_dim))$permute(c(1L, 3L, 2L, 4L))
    v <- chunks[[3]]$view(c(bsz, seq_len, self$nhead, self$head_dim))$permute(c(1L, 3L, 2L, 4L))

    attn_scores <- torch::torch_matmul(q, k$transpose(-2L, -1L)) * self$scale
    attn_probs <- torch::nnf_softmax(attn_scores, dim = -1L)
    attn_out <- torch::torch_matmul(attn_probs, v)
    attn_out <- attn_out$permute(c(1L, 3L, 2L, 4L))$contiguous()$view(c(bsz, seq_len, self$d_model))

    self$out_proj(attn_out)
  }
)

#' Post-Norm Transformer Encoder Layer for 'Clay' Wavelength Hypernetwork
#'
#' Matches 'PyTorch'
#' `nn.TransformerEncoderLayer(d_model = wave_dim, nhead = 4, dim_feedforward = wave_dim * 16, activation = "gelu", norm_first = FALSE, batch_first = TRUE)`
#' in both parameter layout and Post-Norm residual order (`eps = 1e-5`).
#'
#' @param d_model Integer token feature dimension (default `128L`).
#' @param nhead Integer number of self-attention heads (default `4L`).
#' @param dim_feedforward Integer hidden dimension of the feed-forward network
#'   (default `d_model * 16L`).
#' @param eps Numeric epsilon for `torch::nn_layer_norm()` (default `1e-5`).
#'
#' @return A `torch::nn_module` instance of class `"ClayWavesEncoderLayer"`
#'   whose `$forward(x)` method maps `(B, N, d_model)` to `(B, N, d_model)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' layer <- clay_waves_encoder_layer(d_model = 16L, nhead = 4L)
#' x <- torch::torch_randn(c(1L, 12L, 16L))
#' layer(x)$shape
clay_waves_encoder_layer <- torch::nn_module(
  "ClayWavesEncoderLayer",
  initialize = function(d_model = 128L,
                        nhead = 4L,
                        dim_feedforward = d_model * 16L,
                        eps = 1e-5) {
    .clay_require_torch()
    d_model <- .clay_check_pos_int(d_model, "d_model", min_val = 1L)
    nhead <- .clay_check_pos_int(nhead, "nhead", min_val = 1L)
    dim_feedforward <- .clay_check_pos_int(dim_feedforward, "dim_feedforward", min_val = 1L)
    if (!is.numeric(eps) || length(eps) != 1L || !is.finite(eps) || eps <= 0) {
      cli::cli_abort("{.arg eps} must be a positive finite scalar, got {.val {eps}}.")
    }

    self$self_attn <- clay_waves_self_attn(d_model = d_model, nhead = nhead)
    self$linear1 <- torch::nn_linear(d_model, dim_feedforward)
    self$linear2 <- torch::nn_linear(dim_feedforward, d_model)
    self$norm1 <- torch::nn_layer_norm(d_model, eps = eps)
    self$norm2 <- torch::nn_layer_norm(d_model, eps = eps)
  },
  forward = function(x) {
    z <- self$norm1(x + self$self_attn(x))
    self$norm2(z + self$linear2(torch::nnf_gelu(self$linear1(z))))
  }
)

# Internal wrapper producing exact `encoder.layers.0.*` state_dict keys.
.clay_waves_encoder_seq <- torch::nn_module(
  "ClayWavesEncoderSeq",
  initialize = function(wave_dim = 128L, nhead = 4L) {
    self$layers <- torch::nn_module_list(list(
      clay_waves_encoder_layer(
        d_model = wave_dim,
        nhead = nhead,
        dim_feedforward = wave_dim * 16L
      )
    ))
  },
  forward = function(x) {
    self$layers[[1]](x)
  }
)

#' Dynamic Wavelength Hypernetwork ('WavesTransformer' in 'Clay' v1.5)
#'
#' Synthesizes per-channel convolutional patch projection weights and bias from
#' transformed wavelength embeddings (`x` of shape `(C_in, wave_dim)`), using
#' learnable latent `weight_tokens`, a single `bias_token`, a Post-Norm
#' Transformer encoder layer, and a partial residual skip connection applied
#' strictly to the channel weight slice (never to `bias_token`). All 18 state
#' dictionary keys match `patch_embedding.weight_generator.*` 1-to-1.
#'
#' @param wave_dim Integer internal wavelength embedding dimension (default
#'   `128L`).
#' @param output_dim Integer flattened kernel output dimension per input channel
#'   (`embed_dim * patch_size * patch_size`, default `65536L`).
#' @param num_latent_tokens Integer number of learnable latent weight tokens
#'   prepended to the sequence (default `128L`).
#' @param embed_dim Integer encoder patch embedding dimension (default `1024L`).
#' @param nhead Integer number of attention heads in the wavelength encoder
#'   layer (default `4L`).
#'
#' @return A `torch::nn_module` instance of class `"ClayWavesTransformer"`
#'   whose `$forward(x)` method returns a named `list(weights, bias)` with
#'   `weights` of shape `(C_in, output_dim)` and `bias` of shape
#'   `(1, embed_dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' gen <- clay_waves_transformer(
#'   wave_dim = 16L,
#'   output_dim = 32L * 8L * 8L,
#'   num_latent_tokens = 8L,
#'   embed_dim = 32L,
#'   nhead = 4L
#' )
#' wb <- gen(torch::torch_randn(c(3L, 16L)))
#' wb$weights$shape
#' wb$bias$shape
clay_waves_transformer <- torch::nn_module(
  "ClayWavesTransformer",
  initialize = function(wave_dim = 128L,
                        output_dim = 65536L,
                        num_latent_tokens = 128L,
                        embed_dim = 1024L,
                        nhead = 4L) {
    .clay_require_torch()
    wave_dim <- .clay_check_pos_int(wave_dim, "wave_dim", min_val = 4L, multiple_of = 4L)
    output_dim <- .clay_check_pos_int(output_dim, "output_dim", min_val = 1L)
    num_latent_tokens <- .clay_check_pos_int(num_latent_tokens, "num_latent_tokens", min_val = 1L)
    embed_dim <- .clay_check_pos_int(embed_dim, "embed_dim", min_val = 1L)
    nhead <- .clay_check_pos_int(nhead, "nhead", min_val = 1L)

    self$wave_dim <- wave_dim
    self$output_dim <- output_dim
    self$num_latent_tokens <- num_latent_tokens
    self$embed_dim <- embed_dim
    self$nhead <- nhead

    self$weight_tokens <- torch::nn_parameter(
      torch::torch_randn(c(num_latent_tokens, wave_dim)) * 0.02
    )
    self$bias_token <- torch::nn_parameter(
      torch::torch_randn(c(1L, wave_dim)) * 0.02
    )
    self$encoder <- .clay_waves_encoder_seq(wave_dim = wave_dim, nhead = nhead)
    self$fc_weight <- torch::nn_linear(wave_dim, output_dim)
    self$fc_bias <- torch::nn_linear(wave_dim, embed_dim)
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 2L || x$size(2) != self$wave_dim) {
      cli::cli_abort(
        "{.arg x} must be a 2D {.cls torch_tensor} of shape {.val (C_in, {self$wave_dim})}."
      )
    }
    c_in <- x$size(1)
    if (c_in < 1L) {
      cli::cli_abort("{.arg x} must have at least 1 input channel.")
    }

    seq <- torch::torch_cat(
      list(self$weight_tokens, x, self$bias_token),
      dim = 1L
    )$unsqueeze(1L)
    out <- self$encoder$layers[[1]](seq)$squeeze(1L)

    w_idx <- (self$num_latent_tokens + 1L):(self$num_latent_tokens + c_in)
    b_idx <- self$num_latent_tokens + c_in + 1L

    w_slice <- out[w_idx, , drop = FALSE] + x
    b_slice <- out[b_idx, , drop = FALSE]

    list(
      weights = self$fc_weight(w_slice),
      bias = self$fc_bias(b_slice)
    )
  }
)

#' Dynamic Wavelength-Conditioned Patch Embedding ('DOFA' in 'Clay' v1.5)
#'
#' Projects an arbitrary-channel multispectral or 'SAR' image batch
#' `(B, C_in, H, W)` into flattened spatial patch tokens `(B, L, embed_dim)`
#' where `L = (H / patch_size) * (W / patch_size)` by generating convolutional
#' weights dynamically from the input band central `waves` (Xiong et al. 2024).
#' State dictionary keys (`22` tensors across `fclayer.*` and
#' `weight_generator.*`) match 'Clay' v1.5 `patch_embedding.*` 1-to-1 with
#' `strict = TRUE`.
#'
#' @param wave_dim Integer internal wavelength embedding dimension (default
#'   `128L`). Must be even and divisible by `4L`.
#' @param num_latent_tokens Integer number of learnable latent tokens in the
#'   wavelength hypernetwork (default `128L`).
#' @param patch_size Integer spatial patch size and convolution stride in pixels
#'   (default `8L`). Input height `H` and width `W` must be positive multiples
#'   of `patch_size`.
#' @param embed_dim Integer output token embedding dimension (default `1024L`).
#' @param is_small Logical flag retained for upstream 'DOFA' signature parity
#'   (default `FALSE`).
#'
#' @return A `torch::nn_module` instance of class `"ClayDynamicEmbedding"`
#'   whose `$forward(batch, waves)` method returns a named list with elements:
#'   \describe{
#'     \item{`patches`}{Patch token tensor of shape `(B, (H / patch_size) * (W / patch_size), embed_dim)`.}
#'     \item{`dyn_weight`}{Scaled dynamic convolution kernel of shape `(embed_dim, C_in, patch_size, patch_size)`.}
#'     \item{`dyn_bias`}{Dynamic convolution bias vector of shape `(embed_dim)`.}
#'   }
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe <- clay_dynamic_embedding(
#'   wave_dim = 16L,
#'   num_latent_tokens = 8L,
#'   patch_size = 8L,
#'   embed_dim = 32L
#' )
#' x <- torch::torch_randn(c(2L, 4L, 16L, 16L))
#' w <- torch::torch_tensor(c(0.49, 0.56, 0.66, 0.84))
#' out <- pe(x, w)
#' out$patches$shape
clay_dynamic_embedding <- torch::nn_module(
  "ClayDynamicEmbedding",
  initialize = function(wave_dim = 128L,
                        num_latent_tokens = 128L,
                        patch_size = 8L,
                        embed_dim = 1024L,
                        is_small = FALSE) {
    .clay_require_torch()
    wave_dim <- .clay_check_pos_int(wave_dim, "wave_dim", min_val = 4L, multiple_of = 4L)
    num_latent_tokens <- .clay_check_pos_int(num_latent_tokens, "num_latent_tokens", min_val = 1L)
    patch_size <- .clay_check_pos_int(patch_size, "patch_size", min_val = 1L)
    embed_dim <- .clay_check_pos_int(embed_dim, "embed_dim", min_val = 1L)

    self$wave_dim <- wave_dim
    self$num_latent_tokens <- num_latent_tokens
    self$patch_size <- patch_size
    self$embed_dim <- embed_dim
    self$is_small <- isTRUE(is_small)

    self$fclayer <- clay_fc_block(wave_dim)
    self$weight_generator <- clay_waves_transformer(
      wave_dim = wave_dim,
      output_dim = embed_dim * patch_size * patch_size,
      num_latent_tokens = num_latent_tokens,
      embed_dim = embed_dim
    )
  },
  forward = function(batch, waves) {
    if (!inherits(batch, "torch_tensor")) {
      cli::cli_abort(
        "{.arg batch} must be a 4D {.cls torch_tensor} of shape {.val (B, C, H, W)}."
      )
    }
    if (batch$ndim != 4L) {
      cli::cli_abort(
        "{.arg batch} must be a 4D tensor {.val (B, C, H, W)}, got {batch$ndim}D ({.val {paste(batch$shape, collapse = 'x')}})."
      )
    }
    if (!isTRUE(batch$dtype$is_floating_point)) {
      cli::cli_abort(
        "{.arg batch} must be a floating-point {.cls torch_tensor} (e.g. {.code torch_float()})."
      )
    }
    if (batch$size(1) < 1L) {
      cli::cli_abort("Batch size {.val {batch$size(1)}} must be >= 1.")
    }

    c_in <- batch$size(2)
    h <- batch$size(3)
    w <- batch$size(4)
    p <- self$patch_size

    if (h < p || w < p || h %% p != 0L || w %% p != 0L) {
      cli::cli_abort(c(
        "Spatial dimensions ({h} x {w}) must be positive multiples of {.code patch_size = {p}}.",
        "i" = "Nearest valid dimensions: {max(p, as.integer(ceiling(h / p) * p))} x {max(p, as.integer(ceiling(w / p) * p))}."
      ))
    }

    model_dtype <- self$fclayer$l1$weight$dtype
    model_device <- self$fclayer$l1$weight$device

    if (inherits(waves, "torch_tensor")) {
      if (waves$ndim != 1L) {
        cli::cli_abort(
          "{.arg waves} tensor must be 1D, got {waves$ndim}D ({.val {paste(waves$shape, collapse = 'x')}})."
        )
      }
      if (!isTRUE(waves$isfinite()$all()$item())) {
        cli::cli_abort(
          "{.arg waves} contains non-finite wavelength values ({.val NA}, {.val NaN}, or {.val Inf})."
        )
      }
    } else if (is.numeric(waves) && !is.factor(waves) && is.null(dim(waves))) {
      if (!all(is.finite(waves))) {
        cli::cli_abort(
          "{.arg waves} contains non-finite wavelength values ({.val NA}, {.val NaN}, or {.val Inf})."
        )
      }
      waves <- torch::torch_tensor(
        as.numeric(waves),
        dtype = model_dtype,
        device = model_device
      )
    } else {
      cli::cli_abort(
        "{.arg waves} must be a 1D {.cls torch_tensor} or numeric vector of central wavelengths."
      )
    }

    n_waves <- waves$numel()
    if (c_in < 1L || n_waves != c_in) {
      cli::cli_abort(c(
        "Band count mismatch between {.arg batch} and {.arg waves}.",
        "x" = "{.arg batch} has {c_in} channel{?s}, whereas {.arg waves} provides {n_waves} wavelength{?s}."
      ))
    }

    if (!isTRUE(batch$isfinite()$all()$item())) {
      cli::cli_abort(
        "{.arg batch} contains non-finite pixel values ({.val NA}, {.val NaN}, or {.val Inf})."
      )
    }

    if (batch$device != model_device || batch$dtype != model_dtype) {
      batch <- batch$to(device = model_device, dtype = model_dtype)
      if (!isTRUE(batch$isfinite()$all()$item())) {
        cli::cli_abort(
          "{.arg batch} contains pixel values that overflow {.val {as.character(model_dtype)}}."
        )
      }
    }

    waves_1d <- waves$to(dtype = model_dtype, device = model_device)
    if (!isTRUE(waves_1d$isfinite()$all()$item())) {
      cli::cli_abort(
        "{.arg waves} contains wavelength values that overflow {.val {as.character(model_dtype)}}."
      )
    }
    w_sincos <- posemb_sincos_1d(waves_1d, dim = self$wave_dim)$to(
      dtype = model_dtype,
      device = model_device
    )

    w_prime <- self$fclayer(w_sincos)
    wb <- self$weight_generator(w_prime)

    dyn_weight <- (wb$weights$view(
      c(c_in, self$embed_dim, p, p)
    )$permute(c(2L, 1L, 3L, 4L))$contiguous()) * 0.02
    dyn_bias <- wb$bias$view(-1L)

    conv_out <- torch::nnf_conv2d(
      batch,
      dyn_weight,
      bias = dyn_bias,
      stride = p
    )
    patches <- conv_out$flatten(start_dim = 3L)$transpose(2L, 3L)$contiguous()

    list(
      patches = patches,
      dyn_weight = dyn_weight,
      dyn_bias = dyn_bias
    )
  }
)
