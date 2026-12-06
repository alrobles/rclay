#' Pre-Norm Multi-Head Self-Attention Block for 'Clay' v1.5
#'
#' Implements the Pre-Norm multi-head self-attention layer used in each block of
#' the 'Clay' v1.5 Vision Transformer encoder (`transformer.layers.{i}.0`),
#' matching the exact parameter layout (`norm`, `to_qkv` without bias, and
#' `to_out` without bias) of the upstream checkpoint.
#'
#' @param dim Integer scalar; token embedding dimension (default `1024L`).
#' @param heads Integer scalar; number of attention heads (default `16L`).
#' @param dim_head Integer scalar; per-head feature dimension (default `64L`).
#'
#' @return A `torch::nn_module` instance (`ClayAttention`) mapping `(B, N, dim)`
#'   tensors to `(B, N, dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' attn <- clay_attention(dim = 32L, heads = 4L, dim_head = 8L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' y <- attn(x)
#' as.integer(y$size())
clay_attention <- torch::nn_module(
  "ClayAttention",
  initialize = function(dim = 1024L, heads = 16L, dim_head = 64L) {
    .clay_require_torch()
    dim <- .clay_check_pos_int(dim, "dim", min_val = 1L)
    heads <- .clay_check_pos_int(heads, "heads", min_val = 1L)
    dim_head <- .clay_check_pos_int(dim_head, "dim_head", min_val = 1L)

    inner_dim <- heads * dim_head

    self$dim <- dim
    self$heads <- heads
    self$dim_head <- dim_head
    self$inner_dim <- inner_dim
    self$scale <- as.numeric(dim_head) ^ -0.5

    self$norm <- torch::nn_layer_norm(dim)
    self$to_qkv <- torch::nn_linear(dim, inner_dim * 3L, bias = FALSE)
    self$to_out <- torch::nn_linear(inner_dim, dim, bias = FALSE)
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3) != self$dim) {
      cli::cli_abort(
        "{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}."
      )
    }
    B <- x$size(1)
    if (B < 1L || x$size(2) < 1L) {
      cli::cli_abort("Batch size and sequence length must be >= 1.")
    }
    w_ref <- self$to_qkv$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    N <- x$size(2)
    z <- self$norm(x)
    qkv <- self$to_qkv(z)$chunk(3L, dim = -1L)
    q <- qkv[[1L]]$view(c(B, N, self$heads, self$dim_head))$permute(c(1L, 3L, 2L, 4L))
    k <- qkv[[2L]]$view(c(B, N, self$heads, self$dim_head))$permute(c(1L, 3L, 2L, 4L))
    v <- qkv[[3L]]$view(c(B, N, self$heads, self$dim_head))$permute(c(1L, 3L, 2L, 4L))

    if (exists("torch_scaled_dot_product_attention", where = asNamespace("torch"), inherits = FALSE)) {
      out <- torch::torch_scaled_dot_product_attention(q, k, v, scale = self$scale)
    } else {
      dots <- torch::torch_matmul(q, k$transpose(-1L, -2L)) * self$scale
      attn <- torch::nnf_softmax(dots, dim = -1L)
      out <- torch::torch_matmul(attn, v)
    }

    out <- out$transpose(2L, 3L)$contiguous()$view(c(B, N, self$inner_dim))
    self$to_out(out)
  }
)

#' Pre-Norm Feed-Forward Network Block for 'Clay' v1.5
#'
#' Implements the Pre-Norm two-layer 'GELU' multilayer perceptron used in each
#' block of the 'Clay' v1.5 Vision Transformer encoder
#' (`transformer.layers.{i}.1`), producing exact `state_dict` keys
#' `net.0.{weight,bias}`, `net.1.{weight,bias}`, and `net.3.{weight,bias}`.
#'
#' @param dim Integer scalar; input and output token dimension (default
#'   `1024L`).
#' @param hidden_dim Integer scalar; intermediate 'MLP' dimension (default
#'   `4096L`).
#'
#' @return A `torch::nn_module` instance (`ClayFeedForward`) mapping
#'   `(B, N, dim)` tensors to `(B, N, dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' ff <- clay_feedforward(dim = 32L, hidden_dim = 128L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' y <- ff(x)
#' as.integer(y$size())
clay_feedforward <- torch::nn_module(
  "ClayFeedForward",
  initialize = function(dim = 1024L, hidden_dim = 4096L) {
    .clay_require_torch()
    dim <- .clay_check_pos_int(dim, "dim", min_val = 1L)
    hidden_dim <- .clay_check_pos_int(hidden_dim, "hidden_dim", min_val = 1L)

    self$dim <- dim
    self$hidden_dim <- hidden_dim
    self$net <- torch::nn_sequential(
      torch::nn_layer_norm(dim),
      torch::nn_linear(dim, hidden_dim),
      torch::nn_gelu(),
      torch::nn_linear(hidden_dim, dim)
    )
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3) != self$dim) {
      cli::cli_abort(
        "{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}."
      )
    }
    if (x$size(1) < 1L || x$size(2) < 1L) {
      cli::cli_abort("Batch size and sequence length must be >= 1.")
    }
    w_ref <- self$net[[1L]]$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    self$net(x)
  }
)

#' Pre-Norm Vision Transformer Backbone for 'Clay' v1.5
#'
#' Stacks `depth` residual `[ClayAttention, ClayFeedForward]` blocks followed by
#' a terminal `nn_layer_norm(dim)`, matching the 242 `transformer.*` tensors of
#' the 'Clay' v1.5 encoder `state_dict` when `depth = 24L`.
#'
#' @param dim Integer scalar; token embedding dimension (default `1024L`).
#' @param depth Integer scalar; number of Transformer blocks (default `24L`).
#' @param heads Integer scalar; number of attention heads per block (default
#'   `16L`).
#' @param dim_head Integer scalar; per-head feature dimension (default `64L`).
#' @param mlp_dim Integer scalar; feed-forward hidden dimension (default
#'   `4096L`).
#'
#' @return A `torch::nn_module` instance (`ClayTransformer`) mapping
#'   `(B, N, dim)` token sequences to `(B, N, dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' tf <- clay_transformer(dim = 32L, depth = 2L, heads = 4L, dim_head = 8L, mlp_dim = 128L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' y <- tf(x)
#' as.integer(y$size())
clay_transformer <- torch::nn_module(
  "ClayTransformer",
  initialize = function(dim = 1024L, depth = 24L, heads = 16L,
                        dim_head = 64L, mlp_dim = 4096L) {
    .clay_require_torch()
    dim <- .clay_check_pos_int(dim, "dim", min_val = 1L)
    depth <- .clay_check_pos_int(depth, "depth", min_val = 1L)
    heads <- .clay_check_pos_int(heads, "heads", min_val = 1L)
    dim_head <- .clay_check_pos_int(dim_head, "dim_head", min_val = 1L)
    mlp_dim <- .clay_check_pos_int(mlp_dim, "mlp_dim", min_val = 1L)

    self$dim <- dim
    self$depth <- depth
    self$norm <- torch::nn_layer_norm(dim)
    self$layers <- torch::nn_module_list(
      lapply(seq_len(depth), function(i) {
        torch::nn_module_list(list(
          clay_attention(dim = dim, heads = heads, dim_head = dim_head),
          clay_feedforward(dim = dim, hidden_dim = mlp_dim)
        ))
      })
    )
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3) != self$dim) {
      cli::cli_abort(
        "{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}."
      )
    }
    if (x$size(1) < 1L || x$size(2) < 1L) {
      cli::cli_abort("Batch size and sequence length must be >= 1.")
    }
    w_ref <- self$norm$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    for (i in seq_len(length(self$layers))) {
      blk <- self$layers[[i]]
      x <- blk[[1L]](x) + x
      x <- blk[[2L]](x) + x
    }
    self$norm(x)
  }
)
