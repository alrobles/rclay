# tests/testthat/test-embed-terra.R
#
# Unit tests for clay_prepare_tensor(), clay_embed(), clay_embed_patches()
# and the "clay_embeddings" S3 methods against the integrated rclay namespace.

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

.clay_skip_no_torch <- function() {
  ok <- requireNamespace("torch", quietly = TRUE) &&
    torch::torch_is_installed()
  testthat::skip_if_not(ok, "LibTorch binaries are not installed")
}

.clay_shared_mini_env <- new.env(parent = emptyenv())
.clay_get_mini <- function() {
  if (!exists("enc", envir = .clay_shared_mini_env, inherits = FALSE)) {
    assign("enc", clay_synthetic_encoder(), envir = .clay_shared_mini_env)
  }
  get("enc", envir = .clay_shared_mini_env, inherits = FALSE)
}

# Tiny deterministic parameter-free encoder: (B,C,H,W) -> patch tokens.
# D = 2*C so any band count works; cls = mean + 1 for easy assertions.
.clay_new_dummy_encoder <- function() {
  torch::nn_module(
    "ClayDummyEncoder",
    initialize = function() {},
    forward = function(pixels, waves, gsd, time = NULL, latlon = NULL) {
      B <- pixels$size(1L)
      C <- pixels$size(2L)
      H <- pixels$size(3L)
      W <- pixels$size(4L)
      h <- H %/% 8L
      w <- W %/% 8L
      L <- h * w
      D <- 2L * C
      pooled <- torch::nnf_avg_pool2d(pixels, kernel_size = 8L) # (B,C,h,w)
      pf <- pooled$permute(c(1L, 3L, 4L, 2L))$reshape(c(B, L, C))
      tok <- torch::torch_cat(list(pf, torch::torch_sin(pf)), dim = 3L) # (B,L,D)
      mean_tok <- torch::torch_mean(tok, dim = 2L)                  # (B,D)
      cls_tok <- (mean_tok + 1.0)$unsqueeze(2L)                    # (B,1,D)
      tokens <- torch::torch_cat(list(cls_tok, tok), dim = 2L)     # (B,1+L,D)
      list(
        tokens = tokens,
        cls = cls_tok$squeeze(2L),
        mean = mean_tok,
        grid_size = c(h, w)
      )
    }
  )()
}

# Custom 4-band spectral parameters (mean = 0, std = 1 -> identity z-score)
.clay_w4 <- c(0.49, 0.56, 0.665, 0.842)
.clay_spec_args <- list(
  wavelengths = .clay_w4,
  mean = rep(0, 4),
  std = rep(1, 4),
  gsd = 10
)

# Build a SpatRaster (H x W x C) whose cell (row h, col w, layer c) holds
# value ((h - 1) * W + w - 1) * C + c  (i.e. cell index * C + layer).
.clay_raster <- function(H, W, C, crs = "") {
  r <- terra::rast(nrows = H, ncols = W, nlyr = C)
  vals <- matrix(NA_real_, nrow = H * W, ncol = C)
  for (i in seq_len(H * W)) {
    for (cc in seq_len(C)) {
      vals[i, cc] <- (i - 1L) * C + cc
    }
  }
  terra::values(r) <- vals
  terra::crs(r) <- crs # "" clears the default CRS so unreferenced rasters stay unreferenced
  r
}

# ---------------------------------------------------------------------------
# clay_prepare_tensor()
# ---------------------------------------------------------------------------

test_that("clay_prepare_tensor preserves row-major SpatRaster orientation", {
  .clay_skip_no_torch()
  H <- 16L; W <- 16L; C <- 4L
  r <- .clay_raster(H, W, C)
  prep <- do.call(clay_prepare_tensor, c(list(x = r), .clay_spec_args))

  expect_s3_class(prep$pixels, "torch_tensor")
  expect_equal(as.integer(prep$pixels$size()), c(1L, C, H, W))

  # top-left cell -> [1, c, 1, 1]; bottom-right -> [1, c, H, W]
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 1]), 1)
  expect_equal(as.numeric(prep$pixels[1, 4, 1, 1]), 4)
  expect_equal(as.numeric(prep$pixels[1, 1, 16, 16]), 1021)
  expect_equal(as.numeric(prep$pixels[1, 4, 16, 16]), 1024)
  # top-right (row 1, col 16) and bottom-left (row 16, col 1)
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 16]), 61)
  expect_equal(as.numeric(prep$pixels[1, 1, 16, 1]), 961)
  # a mid-grid spot: row 3, col 5 -> cell (3-1)*16+5 = 37 -> val 144+c-1
  expect_equal(as.numeric(prep$pixels[1, 2, 3, 5]), 146)
})

test_that("clay_prepare_tensor handles 3-D and 4-D numeric arrays", {
  .clay_skip_no_torch()
  # 3-D (C, H, W)
  arr3 <- array(seq_len(4 * 16 * 16), dim = c(4, 16, 16))
  prep3 <- do.call(clay_prepare_tensor, c(list(x = arr3), .clay_spec_args))
  expect_equal(as.integer(prep3$pixels$size()), c(1L, 4L, 16L, 16L))
  expect_equal(as.numeric(prep3$pixels[1, 1, 1, 1]), arr3[1, 1, 1])
  expect_equal(as.numeric(prep3$pixels[1, 4, 16, 16]), arr3[4, 16, 16])
  expect_equal(as.numeric(prep3$pixels[1, 2, 3, 5]), arr3[2, 3, 5])

  # 4-D (B, C, H, W) with torch_tensor() indexing preservation
  arr4 <- array(seq_len(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
  prep4 <- do.call(clay_prepare_tensor, c(list(x = arr4), .clay_spec_args))
  expect_equal(as.integer(prep4$pixels$size()), c(2L, 4L, 16L, 16L))
  # z-score is identity (mean=0, std=1): t[b,c,h,w] == arr4[b,c,h,w]
  expect_equal(as.numeric(prep4$pixels[1, 1, 1, 1]), arr4[1, 1, 1, 1])
  expect_equal(as.numeric(prep4$pixels[1, 4, 16, 16]), arr4[1, 4, 16, 16])
  expect_equal(as.numeric(prep4$pixels[2, 3, 7, 9]), arr4[2, 3, 7, 9])
  # elementwise equality over the whole batch
  same <- (prep4$pixels == torch::torch_tensor(
    arr4, dtype = torch::torch_float()
  ))$all()$item()
  expect_true(isTRUE(same))
})

test_that("clay_prepare_tensor handles torch_tensor inputs", {
  .clay_skip_no_torch()
  arr4 <- array(seq_len(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
  t4 <- torch::torch_tensor(arr4, dtype = torch::torch_float())
  prep <- do.call(clay_prepare_tensor, c(list(x = t4), .clay_spec_args))
  expect_equal(as.integer(prep$pixels$size()), c(2L, 4L, 16L, 16L))
  expect_equal(as.numeric(prep$pixels[2, 2, 5, 5]), arr4[2, 2, 5, 5])

  # 3-D tensor -> unsqueezed
  t3 <- torch::torch_tensor(
    array(seq_len(4 * 16 * 16), dim = c(4, 16, 16)),
    dtype = torch::torch_float()
  )
  prep3 <- do.call(clay_prepare_tensor, c(list(x = t3), .clay_spec_args))
  expect_equal(as.integer(prep3$pixels$size()), c(1L, 4L, 16L, 16L))
})

test_that("clay_prepare_tensor stacks a list of SpatRasters", {
  .clay_skip_no_torch()
  r1 <- .clay_raster(16, 16, 4)
  r2 <- .clay_raster(16, 16, 4)
  prep <- do.call(
    clay_prepare_tensor,
    c(list(x = list(r1, r2)), .clay_spec_args)
  )
  expect_equal(as.integer(prep$pixels$size()), c(2L, 4L, 16L, 16L))
  # second batch element comes from r2 (same values here)
  expect_equal(as.numeric(prep$pixels[2, 1, 1, 1]), 1)

  # mismatched dimensions fail closed
  r_bad <- .clay_raster(16, 16, 3)
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = list(r1, r_bad)), .clay_spec_args)),
    "identical dimensions"
  )

  # mixed georeferenced and unreferenced rasters fail closed
  r_geo <- .clay_raster(16, 16, 4, crs = "EPSG:4326")
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = list(r1, r_geo)), .clay_spec_args)),
    "mix georeferenced"
  )
})

test_that("clay_prepare_tensor fails closed on NA, NaN and Inf", {
  .clay_skip_no_torch()
  # NA in raster
  r <- .clay_raster(16, 16, 4)
  v <- terra::values(r, mat = TRUE)
  v[3, 2] <- NA_real_
  terra::values(r) <- v
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = r), .clay_spec_args)),
    "NA|missing"
  )
  # NaN in array (is.na(NaN) is TRUE -> caught by the NA check)
  arr <- array(seq_len(4 * 16 * 16), dim = c(4, 16, 16))
  arr[1, 1, 1] <- NaN
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = arr), .clay_spec_args)),
    "NA|non-finite|finite"
  )
  # Inf in tensor input
  arr_inf <- array(seq_len(4 * 16 * 16), dim = c(4, 16, 16))
  arr_inf[1, 1, 1] <- Inf
  t <- torch::torch_tensor(arr_inf, dtype = torch::torch_float())
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = t), .clay_spec_args)),
    "finite|Inf|NaN"
  )
})

test_that("clay_prepare_tensor fails closed on bad dimensions and bands", {
  .clay_skip_no_torch()
  # H not a multiple of 8
  r <- .clay_raster(12, 16, 4)
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = r), .clay_spec_args)),
    "multiples of it|dimensions"
  )
  # W smaller than patch_size
  arr <- array(seq_len(4 * 16 * 4), dim = c(4, 16, 4))
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = arr), .clay_spec_args)),
    "multiples of it|dimensions"
  )
  # band count mismatch (3 bands vs 4 wavelengths)
  r3 <- .clay_raster(16, 16, 3)
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = r3), .clay_spec_args)),
    "Band count mismatch"
  )
  # std = 0 in custom mode
  bad <- .clay_spec_args
  bad$std <- rep(0, 4)
  expect_error(
    do.call(clay_prepare_tensor, c(list(x = .clay_raster(16, 16, 4)), bad)),
    "std|spectral|finite"
  )
})

test_that("clay_prepare_tensor extracts WGS84 centroid for georeferenced rasters", {
  .clay_skip_no_torch()
  r <- .clay_raster(16, 16, 4, crs = "EPSG:4326")
  terra::ext(r) <- c(-100, -90, 20, 30) # center lon=-95, lat=25
  prep <- do.call(clay_prepare_tensor, c(list(x = r), .clay_spec_args))
  ll <- prep$inferred_lonlat
  expect_s3_class(ll, "data.frame")
  expect_equal(nrow(ll), 1L)
  expect_equal(ll$lon, -95, tolerance = 1e-6)
  expect_equal(ll$lat, 25, tolerance = 1e-6)

  # non-georeferenced raster -> NULL
  r2 <- .clay_raster(16, 16, 4)
  prep2 <- do.call(clay_prepare_tensor, c(list(x = r2), .clay_spec_args))
  expect_null(prep2$inferred_lonlat)
})

test_that("clay_prepare_tensor applies SAR dB transform correctly", {
  .clay_skip_no_torch()
  # custom 2-band input, linear scale -> dB (mean=0,std=1 -> identity after)
  vals <- c(100, 1, 0.01, 1e-9, 25, 0.5)
  arr <- array(rep(vals, length.out = 2 * 16 * 16), dim = c(2, 16, 16))
  # place distinctive values in band 1 top-left pixels
  arr[1, 1, 1] <- 100
  arr[1, 1, 2] <- 1
  arr[1, 1, 3] <- 0.01
  arr[1, 1, 4] <- 1e-9
  arr[2, 1, 1] <- 25
  spec2 <- list(
    wavelengths = c(3.5, 4.0), mean = c(0, 0), std = c(1, 1), gsd = 10
  )
  prep <- do.call(
    clay_prepare_tensor,
    c(list(x = arr, input_scale = "linear"), spec2)
  )
  # 10*log10(pmax(x, 1e-8))
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 1]), 20, tolerance = 1e-5)
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 2]), 0, tolerance = 1e-5)
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 3]), -20, tolerance = 1e-5)
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 4]), -80, tolerance = 1e-5)
  expect_equal(as.numeric(prep$pixels[1, 2, 1, 1]),
               10 * log10(25), tolerance = 1e-5)

  # input_scale = "db" -> NO transform
  prep_db <- do.call(
    clay_prepare_tensor,
    c(list(x = arr, input_scale = "db"), spec2)
  )
  expect_equal(as.numeric(prep_db$pixels[1, 1, 1, 1]), 100, tolerance = 1e-5)

  # input_scale = "auto" on non-SAR (custom is_sar = FALSE) -> NO transform
  prep_auto <- do.call(
    clay_prepare_tensor,
    c(list(x = arr, input_scale = "auto"), spec2)
  )
  expect_equal(as.numeric(prep_auto$pixels[1, 1, 1, 1]), 100, tolerance = 1e-5)
})

test_that("clay_prepare_tensor applies SAR dB for sentinel-1-rtc (auto)", {
  .clay_skip_no_torch()
  spec <- clay_sensor_spec("sentinel-1-rtc")
  C <- length(spec$wavelength)
  arr <- array(100, dim = c(C, 16, 16))
  prep <- clay_prepare_tensor(arr, sensor = "sentinel-1-rtc")
  # dB of 100 = 20, then z-score with spec mean/std per band
  b1 <- (20 - spec$mean[[1]]) / spec$std[[1]]
  expect_equal(as.numeric(prep$pixels[1, 1, 1, 1]), b1, tolerance = 1e-5)

  # same data declared as dB -> no transform: (100 - mean)/std
  prep2 <- clay_prepare_tensor(
    arr, sensor = "sentinel-1-rtc", input_scale = "db"
  )
  expect_equal(
    as.numeric(prep2$pixels[1, 1, 1, 1]),
    (100 - spec$mean[[1]]) / spec$std[[1]],
    tolerance = 1e-5
  )

  # negative SAR values with input_scale = "auto" emit a warning
  arr_neg <- array(-12, dim = c(C, 16, 16))
  expect_warning(
    clay_prepare_tensor(arr_neg, sensor = "sentinel-1-rtc", input_scale = "auto"),
    "already in decibels"
  )
})

# ---------------------------------------------------------------------------
# clay_embed()
# ---------------------------------------------------------------------------

test_that("clay_embed returns a clay_embeddings object with both poolings", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  arr <- array(seq_len(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
  emb <- do.call(
    clay_embed,
    c(list(x = arr, model = model), .clay_spec_args)
  )
  expect_s3_class(emb, "clay_embeddings")
  expect_equal(dim(emb), c(2L, 8L)) # D = 2*C = 8
  expect_false(is.null(emb$emb_mean))
  expect_false(is.null(emb$emb_cls))
  expect_equal(nrow(emb$emb_mean), 2L)
  expect_equal(nrow(emb$emb_cls), 2L)
  expect_equal(emb$ids, 1:2)
  expect_equal(emb$sensor, "custom")
  expect_equal(emb$metadata_mode, "none")
  expect_true(is.na(emb$weights_sha256))
  # dummy encoder: cls = mean + 1
  expect_equal(emb$emb_cls, emb$emb_mean + 1, tolerance = 1e-5)
})

test_that("clay_embed respects pooling, ids, batch_size and metadata", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  arr <- array(seq_len(3 * 4 * 16 * 16), dim = c(3, 4, 16, 16))

  # cls only, custom ids, tiny batch -> exercises chunking
  emb <- do.call(
    clay_embed,
    c(
      list(x = arr, model = model, pooling = "cls",
           batch_size = 2L, ids = c("a", "b", "c"),
           metadata = "full", datetime = "2024-06-15T17:19:00Z",
           lonlat = c(-99.13, 18.92)),
      .clay_spec_args
    )
  )
  expect_null(emb$emb_mean)
  expect_false(is.null(emb$emb_cls))
  expect_equal(emb$ids, c("a", "b", "c"))
  expect_equal(emb$metadata_mode, "full")
  expect_equal(nrow(emb$emb_cls), 3L)

  # batch_size = 1L vs batch_size = 3L exact equality on real synthetic encoder
  mini <- .clay_get_mini()
  emb_b1 <- clay_embed(
    arr, model = mini,
    sensor = "sentinel-2-l2a", bands = c("blue", "green", "red", "nir"),
    batch_size = 1L, metadata = "full",
    datetime = c("2024-05-12T17:19:01Z", "2024-06-15T18:00:00Z", "2024-08-01T16:30:00Z"),
    lonlat = data.frame(lon = c(-103.65, -99.13, -100.5), lat = c(19.24, 18.92, 20.1))
  )
  emb_b3 <- clay_embed(
    arr, model = mini,
    sensor = "sentinel-2-l2a", bands = c("blue", "green", "red", "nir"),
    batch_size = 3L, metadata = "full",
    datetime = c("2024-05-12T17:19:01Z", "2024-06-15T18:00:00Z", "2024-08-01T16:30:00Z"),
    lonlat = data.frame(lon = c(-103.65, -99.13, -100.5), lat = c(19.24, 18.92, 20.1))
  )
  expect_equal(emb_b1$emb_mean, emb_b3$emb_mean, tolerance = 1e-5)
  expect_equal(emb_b1$emb_cls, emb_b3$emb_cls, tolerance = 1e-5)

  # tokens-only model fallback for cls pooling
  tok_only <- torch::nn_module(
    "TokOnly",
    initialize = function() {},
    forward = function(pixels, waves, gsd, time = NULL, latlon = NULL) {
      b <- pixels$size(1L)
      list(tokens = torch::torch_ones(c(b, 5L, 8L)), grid_size = c(2L, 2L))
    }
  )()
  emb_tok <- do.call(clay_embed, c(list(x = arr, model = tok_only), .clay_spec_args))
  expect_equal(dim(emb_tok$emb_cls), c(3L, 8L))
  expect_equal(dim(emb_tok$emb_mean), c(3L, 8L))

  # mean only -> as.matrix falls back correctly
  emb2 <- do.call(
    clay_embed,
    c(list(x = arr[1, , , , drop = FALSE], model = model,
           pooling = "mean"), .clay_spec_args)
  )
  expect_false(is.null(emb2$emb_mean))
  expect_null(emb2$emb_cls)
  m <- as.matrix(emb2)
  expect_equal(nrow(m), 1L)
  expect_equal(ncol(m), 8L)
})

test_that("clay_embed records weights_sha256 attribute when present", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  attr(model, "weights_sha256") <- "deadbeef"
  arr <- array(seq_len(4 * 16 * 16), dim = c(4, 16, 16))
  emb <- do.call(
    clay_embed,
    c(list(x = arr, model = model), .clay_spec_args)
  )
  expect_equal(emb$weights_sha256, "deadbeef")
})

test_that("clay_embed works on a list of rasters and on SpatRaster", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  spec <- clay_sensor_spec("sentinel-2-l2a")
  C <- length(spec$wavelength)
  rs <- lapply(1:2, function(i) .clay_raster(16, 16, C))
  emb <- clay_embed(rs, model = model, sensor = "sentinel-2-l2a")
  expect_equal(nrow(as.matrix(emb)), 2L)

  # single SpatRaster
  emb1 <- clay_embed(rs[[1]], model = model, sensor = "sentinel-2-l2a")
  expect_equal(nrow(as.matrix(emb1)), 1L)
})

# ---------------------------------------------------------------------------
# clay_embed_patches()
# ---------------------------------------------------------------------------

test_that("clay_embed_patches returns aligned patch raster", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  spec <- clay_sensor_spec("sentinel-2-l2a")
  C <- length(spec$wavelength)
  r <- .clay_raster(16, 16, C, crs = "EPSG:32614")
  terra::ext(r) <- c(500000, 500160, 2100000, 2100160)

  out <- clay_embed_patches(r, model = model, sensor = "sentinel-2-l2a")

  expect_true(inherits(out, "SpatRaster"))
  expect_equal(terra::nrow(out), 2L)
  expect_equal(terra::ncol(out), 2L)
  expect_equal(terra::nlyr(out), 2L * C) # D = 2*C
  expect_equal(as.vector(terra::ext(out)), as.vector(terra::ext(r)))
  expect_equal(terra::crs(out), terra::crs(r))
  expect_equal(
    names(out),
    paste0("clay_dim_", sprintf("%04d", seq_len(2L * C)))
  )

  # values must equal the model's patch tokens in row-major order
  prep <- clay_prepare_tensor(
    r, sensor = "sentinel-2-l2a", patch_size = 8L, device = "cpu"
  )
  zeros <- torch::torch_zeros(c(1L, 4L), dtype = torch::torch_float())
  mo <- torch::with_no_grad(
    model(prep$pixels, prep$waves, prep$gsd,
          time = zeros, latlon = zeros)
  )
  expected <- unname(as.matrix(mo$tokens[1L, 2L:mo$tokens$size(2L), ]))
  got <- unname(terra::values(out, mat = TRUE))
  expect_equal(dim(got), dim(expected))
  expect_equal(got, expected, tolerance = 1e-6)
})

test_that("clay_embed_patches supports n_pcs and array input", {
  .clay_skip_no_torch()
  model <- .clay_new_dummy_encoder()
  arr <- array(seq_len(4 * 16 * 16), dim = c(4, 16, 16))

  out <- do.call(
    clay_embed_patches,
    c(list(x = arr, model = model, n_pcs = 2L), .clay_spec_args)
  )
  expect_true(inherits(out, "SpatRaster"))
  expect_equal(terra::nrow(out), 2L)
  expect_equal(terra::ncol(out), 2L)
  expect_equal(terra::nlyr(out), 2L)
  expect_equal(names(out), c("clay_pc_01", "clay_pc_02"))
  # neutral local grid, no CRS
  expect_equal(unname(as.vector(terra::ext(out))), c(0, 2, 0, 2))
  expect_equal(terra::crs(out), "")
  expect_true(all(is.finite(terra::values(out, mat = TRUE))))

  # 8x8 single-patch raster: raw patches succeed (L = 1), PCA (L < 2) fails closed
  arr_8x8 <- array(runif(4 * 8 * 8), dim = c(4, 8, 8))
  p1 <- do.call(clay_embed_patches, c(list(x = arr_8x8, model = model), .clay_spec_args))
  expect_equal(c(terra::nrow(p1), terra::ncol(p1)), c(1L, 1L))
  expect_error(
    do.call(clay_embed_patches, c(list(x = arr_8x8, model = model, n_pcs = 1L), .clay_spec_args)),
    "at least 2 patch tokens"
  )
  expect_error(
    do.call(clay_embed_patches, c(list(x = arr, model = model, n_pcs = 1.5), .clay_spec_args)),
    "whole integer"
  )

  # batched input fails closed
  arr4 <- array(seq_len(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
  expect_error(
    do.call(
      clay_embed_patches,
      c(list(x = arr4, model = model), .clay_spec_args)
    ),
    "single chip|B = 1"
  )
})

# ---------------------------------------------------------------------------
# S3 methods for "clay_embeddings"
# ---------------------------------------------------------------------------

test_that("clay_embeddings S3 methods behave", {
  emb <- new_clay_embeddings(
    emb_mean = matrix(1:6, nrow = 2, ncol = 3),
    emb_cls = matrix(7:12, nrow = 2, ncol = 3),
    ids = c("a", "b"),
    sensor = "sentinel-2-l2a",
    gsd = 10,
    metadata_mode = "none"
  )
  expect_s3_class(emb, "clay_embeddings")
  expect_equal(dim(emb), c(2L, 3L))

  # as.matrix prefers mean, falls back to cls
  expect_equal(as.matrix(emb)[1, 1], 1)
  emb_cls_only <- new_clay_embeddings(
    emb_cls = matrix(7:12, nrow = 2, ncol = 3), ids = c("a", "b")
  )
  expect_equal(as.matrix(emb_cls_only)[1, 1], 7)
  expect_equal(as.matrix(emb_cls_only, pooling = "cls")[1, 1], 7)
  # mean-only object: default omitted pooling returns mean, explicit "cls" fails closed
  emb_mean_only <- new_clay_embeddings(
    emb_mean = matrix(1:6, nrow = 2, ncol = 3), ids = c("a", "b")
  )
  expect_equal(as.matrix(emb_mean_only)[1, 1], 1)
  expect_error(as.matrix(emb_mean_only, pooling = "cls"), class = "rlang_error")
  expect_error(as.data.frame(emb_mean_only, pooling = "cls"), class = "rlang_error")

  # as.data.frame: id column + emb_0001.. columns
  # (matrix fills column-major: emb_0001 = first column = c(1, 2))
  df <- as.data.frame(emb)
  expect_s3_class(df, "data.frame")
  expect_equal(names(df), c("id", "emb_0001", "emb_0002", "emb_0003"))
  expect_equal(df$id, c("a", "b"))
  expect_equal(df$emb_0001, c(1, 2))

  # pooling arg on as.data.frame (cls col 1 = c(7, 8))
  df_cls <- as.data.frame(emb, pooling = "cls")
  expect_equal(df_cls$emb_0001, c(7, 8))

  # print shows informative summary
  out <- capture.output(print(emb))
  expect_true(any(grepl("clay_embeddings", out)))
  expect_true(any(grepl("chips", out, ignore.case = TRUE)))
  expect_true(any(grepl("sentinel-2-l2a", out, fixed = TRUE)))
  expect_true(any(grepl("none", out, fixed = TRUE)))

  # empty object fails closed
  emb_empty <- new_clay_embeddings(ids = character(0))
  expect_error(dim(emb_empty), "no embeddings")
  expect_error(as.matrix(emb_empty), "no embeddings|embeddings")
})

test_that("new_clay_embeddings validates inputs", {
  expect_error(
    new_clay_embeddings(
      emb_mean = matrix(1:4, nrow = 2),
      emb_cls = matrix(1:6, nrow = 3),
      ids = 1:2
    ),
    "same number of rows"
  )
  expect_error(
    new_clay_embeddings(emb_mean = matrix(1:4, nrow = 2), ids = 1:3),
    "one entry per"
  )
  expect_error(
    new_clay_embeddings(metadata_mode = "bogus"),
    "arg|match.arg|should be one of"
  )
  expect_error(
    new_clay_embeddings(
      emb_mean = matrix(1:4, nrow = 2, ncol = 2),
      emb_cls = matrix(1:6, nrow = 2, ncol = 3)
    ),
    "same embedding dimension"
  )
  expect_error(
    new_clay_embeddings(emb_mean = matrix(c(1, NA_real_), nrow = 1)),
    "NA"
  )
})

test_that("audit regressions: non-square H!=W, named band alignment/subsetting, gsd override, lonlat aliases", {
  .clay_skip_no_torch()
  enc <- .clay_get_mini()

  # 1. Non-square 16 x 32 SpatRaster (h = 2, w = 4) orientation and patch alignment
  r_rect <- .clay_raster(16L, 32L, 4L, crs = "EPSG:32614")
  terra::ext(r_rect) <- c(500000, 500320, 2100000, 2100160)
  names(r_rect) <- c("blue", "green", "red", "nir")
  pr_rect <- clay_embed_patches(
    r_rect, model = enc, sensor = "sentinel-2-l2a",
    bands = c("blue", "green", "red", "nir"), n_pcs = 3L
  )
  expect_equal(c(terra::nrow(pr_rect), terra::ncol(pr_rect), terra::nlyr(pr_rect)), c(2L, 4L, 3L))
  expect_equal(as.vector(terra::ext(pr_rect)), as.vector(terra::ext(r_rect)))

  # 1-element raster list preserves CRS & extent in clay_embed_patches
  pr_list1 <- clay_embed_patches(
    list(r_rect), model = enc, sensor = "sentinel-2-l2a",
    bands = c("blue", "green", "red", "nir")
  )
  expect_equal(terra::crs(pr_list1), terra::crs(r_rect))
  expect_equal(as.vector(terra::ext(pr_list1)), as.vector(terra::ext(r_rect)))

  # 2. Named SpatRaster layer reordering and 10->4 band subsetting
  s_naip <- clay_sensor_spec("naip")
  r_naip <- terra::rast(
    nrows = 8L, ncols = 8L, nlyr = 4L,
    vals = matrix(rep(s_naip$mean, each = 64L), nrow = 64L, ncol = 4L)
  )
  names(r_naip) <- s_naip$band_names
  r_perm <- r_naip[[4:1]]
  p_orig <- clay_prepare_tensor(r_naip, sensor = "naip")
  p_perm <- clay_prepare_tensor(r_perm, sensor = "naip")
  expect_equal(as.numeric(p_orig$pixels), rep(0, 4 * 8 * 8), tolerance = 1e-6)
  expect_equal(as.numeric(p_perm$pixels), rep(0, 4 * 8 * 8), tolerance = 1e-6)

  # Subsetting 10-band Sentinel-2 SpatRaster via bands = c("blue","green","red","nir")
  s_s2 <- clay_sensor_spec("sentinel-2-l2a")
  r_s2 <- .clay_raster(16L, 16L, 10L)
  names(r_s2) <- s_s2$band_names
  emb_sub <- clay_embed(
    r_s2, model = enc, sensor = "sentinel-2-l2a",
    bands = c("blue", "green", "red", "nir")
  )
  expect_equal(dim(emb_sub), c(1L, 32L))

  # 3. GSD override and STAC chip gsd attribute propagation
  attr(r_s2, "gsd") <- 20
  emb_gsd20 <- clay_embed(r_s2, model = enc, sensor = "sentinel-2-l2a")
  expect_equal(emb_gsd20$gsd, 20)
  emb_gsd30 <- clay_embed(r_s2, model = enc, sensor = "sentinel-2-l2a", gsd = 30)
  expect_equal(emb_gsd30$gsd, 30)

  # 4. Canonical lonlat parser in clay_embed: latitude/longitude swap prevention & factor rejection
  arr1 <- array(1, dim = c(1L, 8L, 8L))
  e_df <- clay_embed(
    arr1, model = enc, sensor = "sentinel-2-l2a", bands = "blue",
    metadata = "full", datetime = "2024-01-01T12:00:00Z",
    lonlat = data.frame(latitude = 30, longitude = -80)
  )
  e_vec <- clay_embed(
    arr1, model = enc, sensor = "sentinel-2-l2a", bands = "blue",
    metadata = "full", datetime = "2024-01-01T12:00:00Z",
    lonlat = c(-80, 30)
  )
  expect_equal(e_df$emb_mean, e_vec$emb_mean, tolerance = 1e-6)
  expect_error(
    clay_embed(
      arr1, model = enc, sensor = "sentinel-2-l2a", bands = "blue",
      metadata = "full", datetime = "2024-01-01T12:00:00Z",
      lonlat = data.frame(lon = factor(-80), lat = factor(30))
    ),
    class = "rlang_error"
  )

  # 5. Extreme overflow inputs fail closed & named custom wavelengths retain names
  expect_error(
    clay_embed(arr1 * 1e35, model = enc, wavelengths = 0.5, mean = 0, std = 1, gsd = 1),
    class = "rlang_error"
  )
  expect_error(
    clay_prepare_tensor(arr1, wavelengths = 0.5, mean = 0, std = 0, gsd = 10),
    class = "rlang_error"
  )
  expect_error(
    clay_prepare_tensor(arr1, wavelengths = -0.5, mean = 0, std = 1, gsd = 10),
    class = "rlang_error"
  )
  p_named <- clay_prepare_tensor(arr1, wavelengths = c(red = 0.65), mean = 0, std = 1, gsd = 10)
  expect_identical(attr(p_named, "spec")$band_names, "red")
})
