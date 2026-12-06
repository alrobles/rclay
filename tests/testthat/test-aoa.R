# Offline, deterministic unit tests for rclay AOA / similarity utilities.

# -- clay_chord_coords -------------------------------------------------------

test_that("clay_chord_coords returns a unit-sphere (N, 3) matrix", {
  m <- clay_chord_coords(c(0, 90), c(0, 0))
  expect_true(is.matrix(m))
  expect_identical(dim(m), c(2L, 3L))
  expect_identical(colnames(m), c("x", "y", "z"))
  expect_equal(sqrt(rowSums(m^2)), c(1, 1), tolerance = 1e-12)
  expect_equal(unname(m[1, ]), c(1, 0, 0), tolerance = 1e-12)
  expect_equal(unname(m[2, ]), c(0, 1, 0), tolerance = 1e-12)

  # north pole maps to z = 1
  expect_equal(as.numeric(clay_chord_coords(0, 90)), c(0, 0, 1), tolerance = 1e-12)

  # single point still yields a 1x3 matrix
  expect_identical(dim(clay_chord_coords(-103.6583, 19.2431)), c(1L, 3L))
})

test_that("clay_chord_coords fails closed on invalid input", {
  expect_error(clay_chord_coords("a", "b"), class = "rlang_error")
  expect_error(clay_chord_coords(c(1, 2), 1), class = "rlang_error")
  expect_error(clay_chord_coords(numeric(0), numeric(0)), class = "rlang_error")
  expect_error(clay_chord_coords(NA_real_, 0), class = "rlang_error")
  expect_error(clay_chord_coords(0, NaN), class = "rlang_error")
  expect_error(clay_chord_coords(0, Inf), class = "rlang_error")
  expect_error(clay_chord_coords(0, 91), class = "rlang_error")
  expect_error(clay_chord_coords(-181, 0), class = "rlang_error")
})

# -- clay_spatial_folds ------------------------------------------------------

test_that("clay_spatial_folds returns k folds and preserves .Random.seed", {
  set.seed(123)
  lon <- runif(50, -10, 10)
  lat <- runif(50, -10, 10)
  seed_before <- .Random.seed

  f <- clay_spatial_folds(lon, lat, k = 5L, seed = 42L)
  expect_type(f, "integer")
  expect_length(f, 50L)
  expect_setequal(unique(f), 1:5)

  # RNG state must be untouched (CRAN safe)
  expect_identical(.Random.seed, seed_before)

  # deterministic for a fixed seed
  f2 <- clay_spatial_folds(lon, lat, k = 5L, seed = 42L)
  expect_identical(f, f2)
})

test_that("clay_spatial_folds does not create .Random.seed if absent", {
  if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
    rm(".Random.seed", envir = globalenv())
  }
  lon <- rep(c(-5, 5), each = 6L) + seq(0, 1, length.out = 12L)
  lat <- rep(c(-5, 5), times = 6L) + seq(0, 1, length.out = 12L)
  invisible(clay_spatial_folds(lon, lat, k = 3L, seed = 42L))
  expect_false(exists(".Random.seed", envir = globalenv(), inherits = FALSE))
  set.seed(1) # leave the session in a well-defined state
})

test_that("clay_spatial_folds fails closed", {
  lon <- runif(20)
  lat <- runif(20)
  expect_error(clay_spatial_folds(lon, lat, k = 1L), class = "rlang_error")
  expect_error(clay_spatial_folds(lon[1:3], lat[1:3], k = 5L), class = "rlang_error")
  # fewer unique locations than folds
  expect_error(
    clay_spatial_folds(rep(0, 10), rep(0, 10), k = 5L),
    class = "rlang_error"
  )
})

# -- clay_cosine_similarity --------------------------------------------------

test_that("clay_cosine_similarity returns query vector, self- and cross-matrices", {
  set.seed(1)
  x <- matrix(rnorm(30), nrow = 6L) # 6 x 5

  v <- clay_cosine_similarity(x, query_idx = 1L)
  expect_type(v, "double")
  expect_length(v, 6L)
  expect_equal(v[1L], 1, tolerance = 1e-12)

  s <- clay_cosine_similarity(x)
  expect_identical(dim(s), c(6L, 6L))
  expect_equal(diag(s), rep(1, 6), tolerance = 1e-12)
  expect_equal(s[1L, 2L], v[2L], tolerance = 1e-12)

  y <- matrix(rnorm(20), nrow = 4L) # 4 x 5
  sxy <- clay_cosine_similarity(x, y)
  expect_identical(dim(sxy), c(6L, 4L))

  # clay_embeddings method
  emb <- structure(list(emb_mean = x), class = "clay_embeddings")
  expect_equal(clay_cosine_similarity(emb, query_idx = 1L), v, tolerance = 1e-12)
})

test_that("clay_cosine_similarity fails closed on bad input", {
  x <- matrix(rnorm(20), nrow = 4L)
  expect_error(clay_cosine_similarity(x, query_idx = 9L), class = "rlang_error")
  expect_error(clay_cosine_similarity(x, query_idx = 1.5), class = "rlang_error")
  expect_error(clay_cosine_similarity(x, query_idx = Inf), class = "rlang_error")
  expect_error(clay_cosine_similarity(x, y = x, query_idx = 1L), class = "rlang_error")
  expect_error(clay_cosine_similarity(x, query_idx = c(1L, 2L)), class = "rlang_error")
  expect_error(clay_cosine_similarity(x, y = matrix(rnorm(12), nrow = 3L)),
    class = "rlang_error"
  )
  expect_error(
    clay_cosine_similarity(rbind(c(0, 0), c(1, 1))),
    class = "rlang_error"
  )
  xna <- matrix(rnorm(20), nrow = 4L)
  xna[1L, 1L] <- NA_real_
  expect_error(clay_cosine_similarity(xna), class = "rlang_error")
})

# -- clay_aoa ----------------------------------------------------------------

test_that("clay_aoa returns a well-formed clay_aoa object", {
  set.seed(7)
  train <- matrix(rnorm(600), nrow = 150L, ncol = 4L)
  out <- clay_aoa(train, k_folds = 5L, seed = 42L)

  expect_s3_class(out, "clay_aoa")
  expect_true(is.logical(out$aoa))
  expect_length(out$aoa, 150L)
  expect_length(out$di, 150L)
  expect_length(out$di_train, 150L)
  expect_length(out$center, 4L)
  expect_length(out$scale, 4L)
  expect_length(out$weights, 4L)
  expect_identical(dim(out$train_weighted), c(150L, 4L))
  expect_true(is.numeric(out$threshold) && length(out$threshold) == 1L)
  expect_true(is.finite(out$d_bar) && out$d_bar > 0)
})

test_that("clay_aoa separates in- and out-of-distribution points", {
  set.seed(11)
  train <- matrix(rnorm(400), nrow = 100L, ncol = 4L)
  out <- clay_aoa(train, k_folds = 5L, seed = 42L)

  # points drawn from the training set are trivially inside the AOA
  seen <- clay_aoa(train, new_emb = train[1:20, , drop = FALSE], k_folds = 5L)
  expect_true(all(seen$aoa))
  expect_true(all(seen$di <= out$threshold))

  # far OOD points must fall outside the AOA with larger DI
  far <- clay_aoa(train, new_emb = matrix(50, nrow = 10L, ncol = 4L), k_folds = 5L)
  expect_false(any(far$aoa))
  expect_true(all(far$di > out$threshold))
  expect_true(min(far$di) > max(seen$di))
})

test_that("clay_aoa is deterministic and stable across folds", {
  set.seed(3)
  train <- matrix(rnorm(400), nrow = 100L)
  a <- clay_aoa(train, k_folds = 5L, seed = 42L)
  b <- clay_aoa(train, k_folds = 5L, seed = 42L)
  expect_identical(a$aoa, b$aoa)
  expect_equal(a$threshold, b$threshold, tolerance = 1e-12)
  expect_identical(a$di_train, b$di_train)
})

test_that("clay_aoa handles constant features without NaN", {
  set.seed(5)
  x <- cbind(rnorm(50), 0)
  out <- clay_aoa(x, k_folds = 5L)
  expect_false(anyNA(out$di))
  expect_false(anyNA(out$threshold))
  expect_false(anyNA(out$train_weighted))
})

test_that("clay_aoa honours feature weights and validates them", {
  set.seed(9)
  x <- matrix(rnorm(200), nrow = 50L)
  w <- c(1, 2, 3, 4)
  a <- clay_aoa(x, weights = w, k_folds = 5L)
  expect_length(a$weights, 4L)
  expect_equal(mean(a$weights), 1, tolerance = 1e-6)

  expect_error(clay_aoa(x, weights = c(1, 2)), class = "rlang_error")
  expect_error(clay_aoa(x, weights = c(1, NA_real_, 3, 4)), class = "rlang_error")
  expect_error(clay_aoa(x, weights = c(1, Inf, 3, 4)), class = "rlang_error")
  expect_error(clay_aoa(x, weights = rep(0, 4)), class = "rlang_error")
  expect_error(clay_aoa(matrix(5, nrow = 10L, ncol = 3L)), class = "rlang_error")
  expect_error(clay_aoa(x, folds = rep(1L, 50L)), class = "rlang_error")
  expect_error(clay_aoa(matrix(rnorm(12), nrow = 3L)), class = "rlang_error")
})

test_that("clay_aoa builds spatial folds from lonlat and validates folds", {
  set.seed(2)
  x <- matrix(rnorm(160), nrow = 40L)
  lonlat <- cbind(runif(40, -10, 10), runif(40, -10, 10))
  out <- clay_aoa(x, lonlat = lonlat, k_folds = 4L, seed = 42L)
  expect_length(out$di_train, 40L)
  expect_false(anyNA(out$aoa))

  expect_error(
    clay_aoa(x, folds = rep(1L, 7L), k_folds = 4L),
    class = "rlang_error"
  )
  expect_error(clay_aoa(x, lonlat = cbind(1:3, 1:3)), class = "rlang_error")
})

test_that("clay_aoa handles > 512 rows (chunked NN path)", {
  set.seed(21)
  train <- matrix(rnorm(600 * 3), nrow = 600L, ncol = 3L)
  out <- clay_aoa(train, k_folds = 5L, seed = 42L)
  expect_length(out$di_train, 600L)
  expect_true(all(is.finite(out$di_train)))
  expect_true(all(out$di_train >= 0))
})

test_that("print.clay_aoa works and returns invisibly", {
  set.seed(8)
  out <- clay_aoa(matrix(rnorm(200), nrow = 50L), k_folds = 5L)
  expect_identical(withVisible(print(out))$visible, FALSE)
})

test_that("audit regressions: antimeridian/poles, k==u, joint S3 pooling, overflow norm, tiny weights, n>2000", {
  # Antimeridian (-180 vs 180) and North Pole canonicalization
  expect_error(clay_spatial_folds(c(-180, 180, 0, 0), rep(0, 4), k = 3L), class = "rlang_error")
  expect_error(clay_spatial_folds(c(0, 120, -120, 0), rep(90, 4), k = 3L), class = "rlang_error")

  # Exact k == unique sites succeeds cleanly
  f3 <- clay_spatial_folds(1:3, 1:3, k = 3L)
  expect_setequal(f3, 1:3)

  # Joint S3 pooling resolution between mean+cls and cls-only
  a <- new_clay_embeddings(emb_mean = matrix(c(1, 0), 1L), emb_cls = matrix(c(-1, 0), 1L))
  b <- new_clay_embeddings(emb_cls = matrix(c(-1, 0), 1L))
  expect_equal(as.numeric(clay_cosine_similarity(a, b)), 1, tolerance = 1e-12)
  c_only_mean <- new_clay_embeddings(emb_mean = matrix(c(1, 0), 1L))
  expect_error(clay_cosine_similarity(c_only_mean, b), class = "rlang_error")

  # Overflow-safe cosine similarity (integer 50000L & double 1e200)
  expect_equal(as.numeric(clay_cosine_similarity(matrix(50000L, nrow = 1L, ncol = 2L))), 1, tolerance = 1e-12)
  expect_equal(as.numeric(clay_cosine_similarity(matrix(1e200, nrow = 1L, ncol = 2L))), 1, tolerance = 1e-12)

  # Tiny weights normalize to exact mean 1; overflowing fold label fails closed
  aoa_tiny_w <- clay_aoa(matrix(rnorm(24), nrow = 6L), weights = c(1e-250, 2e-250, 3e-250, 4e-250), k_folds = 3L)
  expect_equal(mean(aoa_tiny_w$weights), 1, tolerance = 1e-12)
  expect_error(clay_aoa(matrix(1:6, ncol = 1L), folds = c(1:5, 2^32)), class = "rlang_error")

  # n > 2000 subsampled d_bar path preserves .Random.seed
  set.seed(99)
  big_x <- matrix(rnorm(2050L * 2L), nrow = 2050L, ncol = 2L)
  seed_pre <- .Random.seed
  aoa_big <- clay_aoa(big_x, k_folds = 5L, seed = 42L)
  expect_identical(.Random.seed, seed_pre)
  expect_length(aoa_big$aoa, 2050L)
})
