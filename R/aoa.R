# =============================================================================
# rclay -- Spatially calibrated Area of Applicability (AOA) and cosine
#          landscape similarity diagnostics.
#
# Pure R implementation (base R + {stats} + {cli}). No {torch}, no {terra},
# no Python. Follows Meyer & Pebesma (2021) <doi:10.1111/2041-210X.13650>
# and mirrors the reference implementation in geoseek-devel.
# =============================================================================

# -- Internal helpers --------------------------------------------------------

#' Evaluate an expression under a temporary, restored RNG seed
#'
#' Runs `expr` with `.Random.seed` set to `seed`, then restores the caller's
#' global RNG state on exit (CRAN safe). When `seed` is `NULL` the RNG is left
#' untouched and `expr` is evaluated as-is.
#'
#' @param seed Integer scalar seed, or `NULL`.
#' @param expr Expression evaluated lazily under the temporary seed.
#' @return The value of `expr`.
#' @noRd
.clay_with_preserved_seed <- function(seed, expr) {
  if (!is.null(seed)) {
    if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) || seed != trunc(seed)) {
      cli::cli_abort("{.arg seed} must be a single finite whole integer or {.code NULL}.")
    }
    seed <- as.integer(seed)
  }
  if (is.null(seed)) {
    return(expr)
  }
  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) {
    get(".Random.seed", envir = globalenv(), inherits = FALSE)
  } else {
    NULL
  }
  on.exit(
    {
      if (has_seed) {
        assign(".Random.seed", old_seed, envir = globalenv())
      } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
        rm(".Random.seed", envir = globalenv())
      }
    },
    add = TRUE
  )
  set.seed(seed)
  expr
}

#' Coerce an embedding input to a numeric matrix
#'
#' Accepts a numeric matrix, a `data.frame`, or a `clay_embeddings` S3 object
#' (from which `emb_mean`, or failing that `emb_cls`, is extracted). Fails
#' closed on non-numeric, non-finite, or empty input.
#'
#' @param x Object to coerce.
#' @param arg Name of the argument, used in error messages.
#' @return A numeric matrix.
#' @noRd
.clay_as_embedding_matrix <- function(x, arg = "x", preferred_pooling = NULL) {
  if (inherits(x, "clay_embeddings")) {
    if (!is.null(preferred_pooling)) {
      x <- if (identical(preferred_pooling, "mean")) x$emb_mean else x$emb_cls
      if (is.null(x)) {
        cli::cli_abort(
          "Object {.arg {arg}} of class {.cls clay_embeddings} lacks required {.val {preferred_pooling}} pooling."
        )
      }
    } else if (!is.null(x$emb_mean)) {
      x <- x$emb_mean
    } else if (!is.null(x$emb_cls)) {
      x <- x$emb_cls
    } else {
      cli::cli_abort(
        "Object {.arg {arg}} of class {.cls clay_embeddings} contains \\
         neither {.field emb_mean} nor {.field emb_cls}."
      )
    }
  }
  if (is.factor(x)) {
    cli::cli_abort("{.arg {arg}} must be coercible to a numeric matrix (not a factor).")
  }
  m <- as.matrix(x)
  if (!is.numeric(m)) {
    cli::cli_abort("{.arg {arg}} must be coercible to a numeric matrix.")
  }
  storage.mode(m) <- "double"
  if (nrow(m) < 1L || ncol(m) < 1L) {
    cli::cli_abort("{.arg {arg}} must have at least one row and one column.")
  }
  if (anyNA(m) || any(!is.finite(m))) {
    cli::cli_abort(
      "{.arg {arg}} must not contain {.val NA}, {.val NaN}, or {.val Inf} \\
       values (fail closed)."
    )
  }
  m
}

#' Resolve a shared pooling when comparing two clay_embeddings objects
#' @noRd
.clay_resolve_shared_pooling <- function(x, y, arg_x = "x", arg_y = "y") {
  if (!inherits(x, "clay_embeddings") || !inherits(y, "clay_embeddings")) {
    return(NULL)
  }
  has_mean_x <- !is.null(x$emb_mean)
  has_cls_x <- !is.null(x$emb_cls)
  has_mean_y <- !is.null(y$emb_mean)
  has_cls_y <- !is.null(y$emb_cls)
  if (has_mean_x && has_mean_y) return("mean")
  if (has_cls_x && has_cls_y) return("cls")
  cli::cli_abort(c(
    "{.arg {arg_x}} and {.arg {arg_y}} do not share a common pooling type ({.val mean} or {.val cls}).",
    "i" = "Compute matching poolings in {.fun clay_embed} before comparing {.cls clay_embeddings} objects."
  ))
}

#' L2-normalize the rows of a matrix without intermediate overflow/underflow
#'
#' @param m Numeric matrix.
#' @param arg Argument name for error messages.
#' @return Numeric matrix with unit-norm rows.
#' @noRd
.clay_l2_normalize_rows <- function(m, arg = "x") {
  storage.mode(m) <- "double"
  row_max <- apply(abs(m), 1L, max)
  bad_max <- !is.finite(row_max) | row_max <= 0
  if (any(bad_max)) {
    cli::cli_abort(
      "Rows of {.arg {arg}} include zero-norm or non-finite vectors at \\
       index {.val {which(bad_max)[1L]}}; cannot compute cosine similarity."
    )
  }
  m_scaled <- sweep(m, 1L, row_max, "/")
  nrm <- sqrt(rowSums(m_scaled * m_scaled))
  bad_nrm <- !is.finite(nrm) | nrm <= 0
  if (any(bad_nrm)) {
    cli::cli_abort(
      "Rows of {.arg {arg}} include zero-norm or non-finite vectors at \\
       index {.val {which(bad_nrm)[1L]}}; cannot compute cosine similarity."
    )
  }
  sweep(m_scaled, 1L, nrm, "/")
}

#' Nearest-neighbor Euclidean distance from every row of `A` to `B`
#'
#' Exact nearest-neighbor distances using fast matrix algebra
#' `outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)`, clamped at
#' `>= 0` before `sqrt()`. Processed in chunks of `chunk` rows to keep peak
#' memory small.
#'
#' @param A Numeric matrix `(M, D)`.
#' @param B Numeric matrix `(N, D)`.
#' @param chunk Integer batch size (rows of `A` per iteration).
#' @return Numeric vector of length `nrow(A)`.
#' @noRd
.clay_nn_dist <- function(A, B, chunk = 512L) {
  A <- as.matrix(A)
  B <- as.matrix(B)
  n <- nrow(A)
  b2 <- rowSums(B * B)
  out <- numeric(n)
  starts <- seq.int(1L, n, by = chunk)
  for (s in starts) {
    e <- min(s + chunk - 1L, n)
    as_sub <- A[s:e, , drop = FALSE]
    dd <- outer(rowSums(as_sub * as_sub), b2, "+") - 2 * tcrossprod(as_sub, B)
    dd <- pmax(dd, 0)
    out[s:e] <- sqrt(apply(dd, 1L, min))
  }
  out
}

# -- Public API --------------------------------------------------------------

#' Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates
#'
#' Projects geographic coordinates onto the unit sphere so that Euclidean
#' distances between the resulting vectors are valid great-circle chords.
#' This avoids the sinusoidal shear of naive lon/lat clustering near
#' Greenwich and at high latitudes.
#'
#' @param lon Numeric vector of longitudes in decimal degrees (WGS84),
#'   `abs(lon) <= 180`.
#' @param lat Numeric vector of latitudes in decimal degrees (WGS84),
#'   `abs(lat) <= 90`.
#'
#' @return An `(N, 3)` numeric matrix with column names `c("x", "y", "z")`,
#'   where `x = cos(lat) * cos(lon)`, `y = cos(lat) * sin(lon)`, and
#'   `z = sin(lat)`.
#'
#' @details Fails closed via [cli::cli_abort()] when `lon`/`lat` are not
#'   numeric vectors of equal length `>= 1`, contain `NA`, `NaN`, or `Inf`,
#'   or fall outside the valid longitude/latitude bounds.
#'
#' @export
#' @examples
#' clay_chord_coords(c(-103.6583, -99.1332), c(19.2431, 18.9218))
clay_chord_coords <- function(lon, lat) {
  if (!is.numeric(lon) || !is.numeric(lat)) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be numeric vectors.")
  }
  if (length(lon) < 1L) {
    cli::cli_abort("{.arg lon} and {.arg lat} must have length >= 1.")
  }
  if (length(lon) != length(lat)) {
    cli::cli_abort(
      "{.arg lon} and {.arg lat} must have equal length \\
       ({.val {length(lon)}} vs {.val {length(lat)}})."
    )
  }
  if (anyNA(lon) || anyNA(lat) || any(!is.finite(lon)) || any(!is.finite(lat))) {
    cli::cli_abort(
      "{.arg lon} and {.arg lat} must not contain {.val NA}, {.val NaN}, or \\
       {.val Inf} values."
    )
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("{.arg lat} must satisfy {.code abs(lat) <= 90} degrees.")
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("{.arg lon} must satisfy {.code abs(lon) <= 180} degrees.")
  }

  lon_c <- ifelse(lon == -180, 180, as.numeric(lon))
  lat_c <- as.numeric(lat)
  lon_r <- lon_c * pi / 180
  lat_r <- lat_c * pi / 180

  cx <- cos(lat_r) * cos(lon_r)
  cy <- cos(lat_r) * sin(lon_r)
  cz <- sin(lat_r)

  poles <- abs(lat_c) == 90
  if (any(poles)) {
    cx[poles] <- 0
    cy[poles] <- 0
    cz[poles] <- sign(lat_c[poles])
  }
  antimer <- !poles & (abs(lon_c) == 180)
  if (any(antimer)) {
    cy[antimer] <- 0
    cx[antimer] <- -cos(lat_r[antimer])
  }
  prime <- !poles & (lon_c == 0)
  if (any(prime)) {
    cy[prime] <- 0
  }
  equator <- lat_c == 0
  if (any(equator)) {
    cz[equator] <- 0
  }

  cbind(x = cx, y = cy, z = cz)
}

#' Spatially Balanced Folds via Chord-Space k-Means
#'
#' Partitions sample locations into `k` spatially balanced folds by running
#' k-means on their unit-sphere chord coordinates (see
#' [clay_chord_coords()]). The caller's global `.Random.seed` is saved and
#' restored around the k-means call so the function has no side effects on the
#' RNG stream (CRAN safe).
#'
#' @param lon Numeric vector of longitudes in decimal degrees (WGS84).
#' @param lat Numeric vector of latitudes in decimal degrees (WGS84).
#' @param k Integer number of folds, `k >= 2`.
#' @param seed Integer scalar seed passed to [set.seed()], or `NULL` to use
#'   the caller's current RNG state.
#'
#' @return An integer vector of length `length(lon)` with fold assignments in
#'   `1..k`.
#'
#' @details Fails closed when `k < 2`, when there are fewer than `k` rows, or
#'   when there are fewer than `k` unique coordinates.
#'
#' @export
#' @examples
#' set.seed(1)
#' lon <- runif(40, -105, -95)
#' lat <- runif(40, 15, 25)
#' table(clay_spatial_folds(lon, lat, k = 4L))
clay_spatial_folds <- function(lon, lat, k = 5L, seed = 42L) {
  coords <- clay_chord_coords(lon, lat)
  n <- nrow(coords)

  if (!is.numeric(k) || length(k) != 1L || !is.finite(k) || k < 2 || k != trunc(k)) {
    cli::cli_abort("{.arg k} must be a single whole integer >= 2.")
  }
  k <- as.integer(k)
  if (n < k) {
    cli::cli_abort(
      "Cannot build {.val {k}} folds from {.val {n}} row{?s} \\
       ({.code nrow(coords) >= k} required)."
    )
  }
  uniq_coords <- unique(coords)
  u <- nrow(uniq_coords)
  if (u < k) {
    cli::cli_abort(
      "Cannot build {.val {k}} folds: only {.val {u}} unique coordinate \\
       location{?s} available."
    )
  }
  if (u == k) {
    key_all <- paste(coords[, 1L], coords[, 2L], coords[, 3L], sep = "|")
    key_u <- paste(uniq_coords[, 1L], uniq_coords[, 2L], uniq_coords[, 3L], sep = "|")
    return(as.integer(match(key_all, key_u)))
  }

  .clay_with_preserved_seed(seed, {
    cl <- stats::kmeans(coords, centers = k, nstart = 20L, iter.max = 100L)
    as.integer(cl$cluster)
  })
}

#' Row-wise Cosine Similarity Between Embeddings
#'
#' Computes cosine similarity between L2-normalized embedding rows. Accepts
#' numeric matrices or `clay_embeddings` S3 objects.
#'
#' @param x Numeric matrix `(N, D)` or a `clay_embeddings` object.
#' @param y Optional numeric matrix `(M, D)`. When `NULL` and `query_idx` is
#'   also `NULL`, the full `(N, N)` self-similarity matrix is returned.
#' @param query_idx Optional 1-based integer row index of `x`. When supplied,
#'   a numeric vector of length `nrow(x)` giving the similarity of every row
#'   to row `query_idx` is returned.
#'
#' @return
#'   * If `query_idx` is not `NULL`: a numeric vector of length `nrow(x)`.
#'   * Else if `y` is `NULL`: an `(nrow(x), nrow(x))` numeric matrix.
#'   * Else: an `(nrow(x), nrow(y))` numeric matrix.
#'
#' @details Fails closed on `NA`/`NaN` inputs and on zero-norm rows, and when
#'   `ncol(x) != ncol(y)`.
#'
#' @export
#' @examples
#' m <- matrix(rnorm(20), nrow = 4)
#' clay_cosine_similarity(m, query_idx = 1L)
clay_cosine_similarity <- function(x, y = NULL, query_idx = NULL) {
  if (!is.null(y) && !is.null(query_idx)) {
    cli::cli_abort("Supply either {.arg y} or {.arg query_idx}, not both.")
  }

  shared_pool <- if (!is.null(y)) .clay_resolve_shared_pooling(x, y, "x", "y") else NULL
  xm <- .clay_as_embedding_matrix(x, "x", preferred_pooling = shared_pool)
  xn <- .clay_l2_normalize_rows(xm, "x")

  if (!is.null(query_idx)) {
    if (length(query_idx) != 1L || !is.numeric(query_idx) || !is.finite(query_idx) ||
      query_idx != trunc(query_idx)) {
      cli::cli_abort("{.arg query_idx} must be a single finite 1-based integer index.")
    }
    qi <- as.integer(query_idx)
    if (qi < 1L || qi > nrow(xn)) {
      cli::cli_abort(
        "{.arg query_idx} ({.val {query_idx}}) is out of range \\
         {.val {1L}}..{.val {nrow(xn)}}."
      )
    }
    return(as.numeric(xn %*% xn[qi, ]))
  }

  if (is.null(y)) {
    return(tcrossprod(xn))
  }

  ym <- .clay_as_embedding_matrix(y, "y", preferred_pooling = shared_pool)
  if (ncol(xm) != ncol(ym)) {
    cli::cli_abort(
      "{.arg x} and {.arg y} must have the same number of columns \\
       ({.val {ncol(xm)}} vs {.val {ncol(ym)}})."
    )
  }
  yn <- .clay_l2_normalize_rows(ym, "y")
  tcrossprod(xn, yn)
}

#' Area of Applicability (AOA) of a Trained Model
#'
#' Implements the Dissimilarity Index (DI) and Area of Applicability (AOA) of
#' Meyer & Pebesma (2021) <doi:10.1111/2041-210X.13650> for a set of training
#' embeddings, optionally scoring new (unseen) embeddings.
#'
#' @param train_emb Numeric matrix `(N, D)` (or `clay_embeddings`) of training
#'   embeddings, `N >= 4`.
#' @param new_emb Optional numeric matrix `(M, D)` (or `clay_embeddings`) of
#'   embeddings to score against the training set. When `NULL`, the training
#'   rows themselves are scored.
#' @param weights Optional numeric vector of length `D` used to weight (scale)
#'   the standardized features. Defaults to all-ones. Non-negative magnitudes
#'   are used (`abs(weights)`) and normalized to mean 1.
#' @param folds Optional integer vector of length `N` giving pre-computed fold
#'   assignments in `1..k`. When `NULL`, spatial folds are derived from
#'   `lonlat` via [clay_spatial_folds()] (or a deterministic round-robin if
#'   `lonlat` is `NULL`).
#' @param lonlat Optional two-column matrix/data.frame `(N, 2)` of `(lon, lat)`
#'   in WGS84 used to build spatially balanced folds.
#' @param k_folds Integer number of folds used when `folds` is `NULL`.
#' @param seed Integer scalar seed for deterministic fold construction.
#'
#' @return An object of class `clay_aoa`: a list with elements
#'   * `di` -- numeric dissimilarity index for the scored rows;
#'   * `aoa` -- logical vector, `di <= threshold`;
#'   * `threshold` -- numeric scalar `Q75 + 1.5 * IQR` of `di_train`;
#'   * `d_bar` -- mean pairwise training distance (normalization constant);
#'   * `di_train` -- per-training-row cross-fold dissimilarity index;
#'   * `center`, `scale` -- per-feature mean and standard deviation;
#'   * `weights` -- normalized feature weights;
#'   * `train_weighted` -- the weighted standardized training matrix.
#'
#' @details Features are standardized column-wise (`NA`-free, with constant
#'   columns assigned `sd = 1`), weighted, and compared in weighted space.
#'   Distances are normalized by the mean pairwise training distance `d_bar`
#'   (exact for `<= 2000` rows, otherwise a deterministic 4000-pair
#'   subsample). Cross-fold nearest-neighbor distances form the DI used to
#'   derive the `Q75 + 1.5 * IQR` threshold.
#'
#' @export
#' @examples
#' set.seed(42)
#' train <- matrix(rnorm(400), nrow = 100)
#' out <- clay_aoa(train, k_folds = 5L)
#' mean(out$aoa)
clay_aoa <- function(train_emb, new_emb = NULL, weights = NULL, folds = NULL,
                     lonlat = NULL, k_folds = 5L, seed = 42L) {
  shared_pool <- if (!is.null(new_emb)) {
    .clay_resolve_shared_pooling(train_emb, new_emb, "train_emb", "new_emb")
  } else {
    NULL
  }
  X <- .clay_as_embedding_matrix(train_emb, "train_emb", preferred_pooling = shared_pool)
  n <- nrow(X)
  if (n < 4L) {
    cli::cli_abort(
      "{.arg train_emb} must have at least {.val 4} rows (got {.val {n}})."
    )
  }

  # --- column-wise standardization --------------------------------------
  mu <- colMeans(X)
  sdv <- apply(X, 2L, stats::sd)
  sdv[!is.finite(sdv) | sdv < 1e-12] <- 1
  x_std <- sweep(sweep(X, 2L, mu, "-"), 2L, sdv, "/")

  # --- feature weights ---------------------------------------------------
  if (is.null(weights)) {
    w <- rep(1, ncol(X))
  } else {
    if (!is.numeric(weights) || length(weights) != ncol(X) ||
      anyNA(weights) || any(!is.finite(weights))) {
      cli::cli_abort(
        "{.arg weights} must be a finite numeric vector of length \\
         {.val {ncol(X)}} without {.val NA}, {.val NaN}, or {.val Inf}."
      )
    }
    w <- abs(as.numeric(weights))
    if (all(w == 0)) {
      cli::cli_abort("{.arg weights} must not be all zeros.")
    }
    w <- w / max(w)
    w <- w / mean(w)
  }
  xw <- sweep(x_std, 2L, w, "*")

  # --- mean pairwise training distance d_bar -----------------------------
  if (n <= 2000L) {
    d_bar <- mean(stats::dist(xw))
  } else {
    d_bar <- .clay_with_preserved_seed(seed, {
      n_anchor <- 4000L
      i <- sample.int(n, n_anchor, replace = TRUE)
      j <- i + sample.int(n - 1L, n_anchor, replace = TRUE)
      j <- ((j - 1L) %% n) + 1L
      d <- sqrt(rowSums((xw[i, , drop = FALSE] - xw[j, , drop = FALSE])^2))
      mean(d)
    })
  }
  if (!is.finite(d_bar) || d_bar <= 0) {
    cli::cli_abort(
      "Mean pairwise training distance {.field d_bar} is zero or non-finite \\
       ({.arg train_emb} rows have zero variance)."
    )
  }

  # --- folds --------------------------------------------------------------
  if (is.null(folds)) {
    if (!is.null(lonlat)) {
      parsed_ll <- .clay_parse_lonlat(lonlat, batch_size = n, allow_recycle = FALSE)
      folds <- clay_spatial_folds(parsed_ll$lon, parsed_ll$lat, k = k_folds, seed = seed)
    } else {
      if (!is.numeric(k_folds) || length(k_folds) != 1L || !is.finite(k_folds) ||
        k_folds < 2 || k_folds != trunc(k_folds)) {
        cli::cli_abort("{.arg k_folds} must be a single whole integer >= 2.")
      }
      kf <- as.integer(k_folds)
      if (kf > n) {
        cli::cli_abort("{.arg k_folds} ({.val {kf}}) cannot exceed {.code nrow(train_emb)} ({.val {n}}).")
      }
      folds <- ((seq_len(n) - 1L) %% kf) + 1L
    }
  } else {
    if (is.factor(folds) || !is.numeric(folds) || length(folds) != n || anyNA(folds) ||
      any(!is.finite(folds)) || any(folds != trunc(folds)) ||
      any(abs(folds) > .Machine$integer.max)) {
      cli::cli_abort(
        "{.arg folds} must be a finite whole-integer vector of length {.val {n}} \\
         matching the rows of {.arg train_emb}."
      )
    }
    folds <- as.integer(folds)
    if (length(unique(folds)) < 2L) {
      cli::cli_abort("{.arg folds} must contain at least {.val 2} distinct folds.")
    }
  }

  # --- cross-fold nearest-neighbor DI ------------------------------------
  di_train <- numeric(n)
  for (f in sort(unique(folds))) {
    te <- which(folds == f)
    tr <- which(folds != f)
    if (length(tr) == 0L) {
      di_train[te] <- Inf
      next
    }
    di_train[te] <- .clay_nn_dist(xw[te, , drop = FALSE], xw[tr, , drop = FALSE])
  }
  di_train <- di_train / d_bar

  # --- threshold ----------------------------------------------------------
  q <- stats::quantile(di_train, probs = c(0.25, 0.75), names = FALSE)
  threshold <- q[2L] + 1.5 * (q[2L] - q[1L])

  # --- score new embeddings ----------------------------------------------
  if (!is.null(new_emb)) {
    xn <- .clay_as_embedding_matrix(new_emb, "new_emb", preferred_pooling = shared_pool)
    if (ncol(xn) != ncol(X)) {
      cli::cli_abort(
        "{.arg new_emb} must have {.val {ncol(X)}} columns to match \\
         {.arg train_emb} (got {.val {ncol(xn)}})."
      )
    }
    xn_std <- sweep(sweep(xn, 2L, mu, "-"), 2L, sdv, "/")
    xn_w <- sweep(xn_std, 2L, w, "*")
    di <- .clay_nn_dist(xn_w, xw) / d_bar
    aoa <- di <= threshold
  } else {
    di <- di_train
    aoa <- di_train <= threshold
  }

  structure(
    list(
      di = di,
      aoa = aoa,
      threshold = threshold,
      d_bar = d_bar,
      di_train = di_train,
      center = mu,
      scale = sdv,
      weights = w,
      train_weighted = xw
    ),
    class = "clay_aoa"
  )
}

#' Print a `clay_aoa` Object
#'
#' @param x A `clay_aoa` object returned by [clay_aoa()].
#' @param ... Ignored.
#'
#' @return `x`, invisibly.
#'
#' @export
print.clay_aoa <- function(x, ...) {
  cli::cli_text("<clay_aoa> Area of Applicability")
  cli::cli_text("  scored rows     : {.val {length(x$aoa)}}")
  cli::cli_text(
    "  inside AOA      : {.val {sum(x$aoa)}} ({.val {if (length(x$aoa) > 0L) round(100 * sum(x$aoa) / length(x$aoa), 1) else NA_real_}}%)"
  )
  cli::cli_text("  threshold       : {.val {round(x$threshold, 4)}}")
  cli::cli_text("  d_bar           : {.val {round(x$d_bar, 4)}}")
  invisible(x)
}
