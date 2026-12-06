#' Construct a Clay Embeddings Object
#'
#' Creates an S3 object of class `"clay_embeddings"` holding the pooled
#' embedding matrices produced by [clay_embed()], together with provenance
#' metadata (sensor, ground sampling distance, metadata mode and weight
#' checksum).
#'
#' @param emb_mean Optional numeric matrix `(B, D)` of mean-pooled patch
#'   embeddings (`NULL` when the `"mean"` pooling was not requested).
#' @param emb_cls Optional numeric matrix `(B, D)` of `[CLS]` token
#'   embeddings (`NULL` when the `"cls"` pooling was not requested).
#' @param ids Vector of length `B` identifying each embedded chip/raster
#'   (e.g. STAC item ids or row names). May be `NULL`.
#' @param sensor Name of the Clay sensor configuration used
#'   (e.g. `"sentinel-2-l2a"`, `"sentinel-1-rtc"`, or `"custom"` for
#'   user-defined wavelengths). `NA_character_` when unknown.
#' @param gsd Ground sampling distance in metres per pixel used by the model
#'   (`NA_real_` when unknown).
#' @param metadata_mode Metadata mode used at inference time: `"none"`
#'   (recommended; zeroes `time` and `latlon`) or `"full"`.
#' @param weights_sha256 SHA-256 checksum of the `.safetensors` weight file
#'   used to produce the embeddings (`NA_character_` when unknown).
#'
#' @return An object of class `"clay_embeddings"`: a `list` with elements
#'   `emb_mean`, `emb_cls`, `ids`, `sensor`, `gsd`, `metadata_mode` and
#'   `weights_sha256`.
#' @export
#' @examples
#' emb <- new_clay_embeddings(
#'   emb_mean = matrix(rnorm(6), nrow = 2, ncol = 3),
#'   emb_cls  = matrix(rnorm(6), nrow = 2, ncol = 3),
#'   ids      = c("chip_a", "chip_b"),
#'   sensor   = "sentinel-2-l2a",
#'   gsd      = 10,
#'   metadata_mode = "none"
#' )
#' print(emb)
#' as.matrix(emb)
#' as.data.frame(emb)
new_clay_embeddings <- function(emb_mean = NULL,
                                emb_cls = NULL,
                                ids = NULL,
                                sensor = NA_character_,
                                gsd = NA_real_,
                                metadata_mode = "none",
                                weights_sha256 = NA_character_) {
  for (nm in c("emb_mean", "emb_cls")) {
    m <- if (identical(nm, "emb_mean")) emb_mean else emb_cls
    if (!is.null(m)) {
      if (!is.matrix(m) || !is.numeric(m)) {
        cli::cli_abort("{.arg {nm}} must be a numeric matrix or {.code NULL}.")
      }
      if (anyNA(m) || any(!is.finite(m))) {
        cli::cli_abort("{.arg {nm}} must not contain {.val NA}, {.val NaN}, or {.val Inf} values.")
      }
    }
  }
  if (!is.null(emb_mean) && !is.null(emb_cls)) {
    if (nrow(emb_mean) != nrow(emb_cls)) {
      cli::cli_abort(c(
        "{.arg emb_mean} and {.arg emb_cls} must have the same number of rows.",
        "i" = "emb_mean has {nrow(emb_mean)} rows, emb_cls has {nrow(emb_cls)}."
      ))
    }
    if (ncol(emb_mean) != ncol(emb_cls)) {
      cli::cli_abort(c(
        "{.arg emb_mean} and {.arg emb_cls} must share the same embedding dimension.",
        "i" = "emb_mean has {ncol(emb_mean)} columns, emb_cls has {ncol(emb_cls)}."
      ))
    }
  }
  n <- if (!is.null(emb_mean)) {
    nrow(emb_mean)
  } else if (!is.null(emb_cls)) {
    nrow(emb_cls)
  } else {
    NULL
  }
  if (!is.null(ids) && !is.null(n) && length(ids) != n) {
    cli::cli_abort(c(
      "{.arg ids} must have one entry per embedded chip.",
      "i" = "Got {length(ids)} ids for {n} embeddings."
    ))
  }
  if (!is.character(sensor) || length(sensor) != 1L) {
    cli::cli_abort("{.arg sensor} must be a scalar character string.")
  }
  if (!is.numeric(gsd) || length(gsd) != 1L) {
    cli::cli_abort("{.arg gsd} must be a scalar numeric value.")
  }
  metadata_mode <- match.arg(metadata_mode, c("none", "full"))
  if (!is.character(weights_sha256) || length(weights_sha256) != 1L) {
    cli::cli_abort("{.arg weights_sha256} must be a scalar character string.")
  }

  structure(
    list(
      emb_mean = emb_mean,
      emb_cls = emb_cls,
      ids = ids,
      sensor = sensor,
      gsd = gsd,
      metadata_mode = metadata_mode,
      weights_sha256 = weights_sha256
    ),
    class = "clay_embeddings"
  )
}

# Internal helper: resolve which embedding matrix to return.
# Requested pooling is preferred; the other pooling is used as fallback so
# that objects produced with a single pooling still work with the defaults.
.clay_pick_embedding <- function(x, pooling = c("mean", "cls"), explicit = FALSE) {
  pooling <- match.arg(pooling)
  if (isTRUE(explicit)) {
    m <- if (identical(pooling, "mean")) x$emb_mean else x$emb_cls
    if (is.null(m)) {
      cli::cli_abort(c(
        "Requested pooling {.val {pooling}} is not present in this {.cls clay_embeddings} object.",
        "i" = "Include {.val {pooling}} in {.arg pooling} when calling {.fun clay_embed}."
      ))
    }
    return(m)
  }
  m <- if (identical(pooling, "mean")) {
    if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  } else {
    if (!is.null(x$emb_cls)) x$emb_cls else x$emb_mean
  }
  if (is.null(m)) {
    cli::cli_abort(c(
      "This {.cls clay_embeddings} object contains no embeddings.",
      "i" = "Request poolings {.val mean} and/or {.val cls} in {.fun clay_embed}."
    ))
  }
  m
}

#' Print Clay Embeddings
#'
#' @param x A `"clay_embeddings"` object.
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @export
#' @examples
#' emb <- new_clay_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b"), sensor = "sentinel-2-l2a", gsd = 10
#' )
#' print(emb)
print.clay_embeddings <- function(x, ...) {
  m <- if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  n <- if (!is.null(x$ids)) {
    length(x$ids)
  } else if (!is.null(m)) {
    nrow(m)
  } else {
    NA_integer_
  }
  d <- if (!is.null(m)) ncol(m) else NA_integer_
  poolings <- c(
    if (!is.null(x$emb_mean)) "mean",
    if (!is.null(x$emb_cls)) "cls"
  )
  cat("Clay embeddings object (clay_embeddings)\n")
  cat(sprintf("  chips:           %s\n", format(n)))
  cat(sprintf("  embedding dim:   %s\n", format(d)))
  cat(sprintf("  poolings:        %s\n", paste(poolings, collapse = ", ")))
  cat(sprintf("  sensor:          %s\n", x$sensor))
  cat(sprintf("  gsd:             %s m/px\n", format(x$gsd)))
  cat(sprintf("  metadata mode:   %s\n", x$metadata_mode))
  invisible(x)
}

#' Dimensions of Clay Embeddings
#'
#' @param x A `"clay_embeddings"` object.
#' @return An integer vector `c(n_chips, embedding_dim)`.
#' @export
#' @examples
#' emb <- new_clay_embeddings(emb_cls = matrix(rnorm(6), nrow = 2, ncol = 3))
#' dim(emb)
dim.clay_embeddings <- function(x) {
  m <- if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  if (is.null(m)) {
    cli::cli_abort("This {.cls clay_embeddings} object contains no embeddings.")
  }
  dim(m)
}

#' Coerce Clay Embeddings to a Matrix
#'
#' @param x A `"clay_embeddings"` object.
#' @param pooling Which pooling to return: `"mean"` (default when available)
#'   or `"cls"`. When omitted, falls back to whichever pooling is available;
#'   when explicitly supplied, fails closed if that pooling was not computed.
#' @param ... Ignored.
#' @return A numeric matrix `(B, D)`.
#' @export
#' @examples
#' emb <- new_clay_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   emb_cls  = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b")
#' )
#' as.matrix(emb)
#' as.matrix(emb, pooling = "cls")
as.matrix.clay_embeddings <- function(x, pooling = c("mean", "cls"), ...) {
  .clay_pick_embedding(x, pooling = pooling, explicit = !missing(pooling))
}

#' Coerce Clay Embeddings to a Data Frame
#'
#' @param x A `"clay_embeddings"` object.
#' @param row.names `NULL` or a character vector of row names for the data
#'   frame (passed to [base::data.frame()]).
#' @param optional Logical passed to [base::as.data.frame()]; when `FALSE`,
#'   column names are syntactically validated.
#' @param pooling Which pooling to export (see [as.matrix.clay_embeddings()]).
#' @param ... Ignored.
#' @return A `data.frame` with an `id` column followed by embedding columns
#'   named `emb_0001`, `emb_0002`, ..., `emb_D`.
#' @export
#' @examples
#' emb <- new_clay_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b")
#' )
#' as.data.frame(emb)
as.data.frame.clay_embeddings <- function(x,
                                          row.names = NULL,
                                          optional = FALSE,
                                          pooling = c("mean", "cls"),
                                          ...) {
  m <- .clay_pick_embedding(x, pooling = pooling, explicit = !missing(pooling))
  ids <- if (!is.null(x$ids)) x$ids else seq_len(nrow(m))
  emb <- as.data.frame(m, check.names = !isTRUE(optional))
  names(emb) <- sprintf("emb_%04d", seq_len(ncol(m)))
  out <- cbind(data.frame(id = ids, check.names = !isTRUE(optional)), emb)
  if (!is.null(row.names)) {
    rownames(out) <- row.names
  }
  out
}
