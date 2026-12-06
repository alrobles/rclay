# End-to-end Clay v1.5 Golden Parity Gate against PyTorch claymodel v1.5.
# Skips cleanly on CRAN or when local 1.24 GB weights / golden fixtures are absent.

.golden_cosine_rows <- function(a, b) {
  num <- rowSums(a * b)
  den <- sqrt(rowSums(a * a)) * sqrt(rowSums(b * b))
  num / den
}

.golden_chw_to_spatraster <- function(chw_tensor) {
  # chw_tensor: (C, H, W) float32 -> SpatRaster (H, W, C)
  C <- chw_tensor$size(1L)
  H <- chw_tensor$size(2L)
  W <- chw_tensor$size(3L)
  # (C, H, W) -> (H, W, C) -> (H * W, C) row-major spatial order
  hw_c <- chw_tensor$permute(c(2L, 3L, 1L))$contiguous()$view(c(H * W, C))
  vals <- as.matrix(hw_c$to(device = "cpu", dtype = torch::torch_float()))
  r <- terra::rast(nrows = H, ncols = W, nlyr = C)
  terra::values(r) <- vals
  terra::crs(r) <- ""
  r
}

test_that("End-to-end SpatRaster -> clay_load_encoder -> clay_embed & clay_embed_patches match PyTorch Clay v1.5", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  golden_path <- Sys.getenv(
    "RCLAY_GOLDEN_PATH",
    unset = testthat::test_path("..", "fixtures_local", "golden_clay_v15.safetensors")
  )
  skip_if_not(file.exists(golden_path), "Local golden_clay_v15.safetensors fixture not present")

  cache_fp32 <- file.path(
    tools::R_user_dir("rclay", which = "cache"),
    "clay_v15_encoder_fp32.safetensors"
  )
  staging_fp32 <- testthat::test_path("..", "..", "weights_staging", "clay_v15_encoder_fp32.safetensors")
  weights_arg <- if (file.exists(cache_fp32)) {
    "v1.5"
  } else if (file.exists(staging_fp32)) {
    staging_fp32
  } else {
    skip("Clay v1.5 fp32 weights not present locally")
  }

  g <- safetensors::safe_load_file(golden_path, framework = "torch", device = "cpu")
  rasters <- lapply(1:3, function(i) .golden_chw_to_spatraster(g$pixels_raw[i, , , ]))

  enc <- clay_load_encoder(weights = weights_arg, device = "cpu")

  # 1. Default metadata = "none" across 3 Sentinel-2 chips via terra::SpatRaster
  emb_nometa <- clay_embed(
    rasters,
    model = enc,
    sensor = "sentinel-2-l2a",
    pooling = c("mean", "cls"),
    metadata = "none",
    batch_size = 2L
  )

  ref_cls_nometa <- as.matrix(g$emb_cls_nometa)
  ref_mean_nometa <- as.matrix(g$emb_mean_nometa)

  cos_cls_nometa <- .golden_cosine_rows(emb_nometa$emb_cls, ref_cls_nometa)
  cos_mean_nometa <- .golden_cosine_rows(emb_nometa$emb_mean, ref_mean_nometa)
  diff_cls_nometa <- max(abs(emb_nometa$emb_cls - ref_cls_nometa))
  diff_mean_nometa <- max(abs(emb_nometa$emb_mean - ref_mean_nometa))

  expect_true(all(cos_cls_nometa > 0.999999))
  expect_true(all(cos_mean_nometa > 0.999999))
  expect_lt(diff_cls_nometa, 1e-4)
  expect_lt(diff_mean_nometa, 1e-4)

  # 2. Full metadata = "full" with ISO-8601 UTC timestamps and WGS84 coordinates
  dts <- c(
    "2024-12-01T16:16:31.024000+00:00",
    "2024-10-10T17:12:31.024000+00:00",
    "2024-10-10T17:12:31.024000+00:00"
  )
  ll <- data.frame(
    lon = c(-84.41, -99.481667, -99.416667),
    lat = c(30.62, 27.533056, 27.794444)
  )

  emb_full <- clay_embed(
    rasters,
    model = enc,
    sensor = "sentinel-2-l2a",
    pooling = c("mean", "cls"),
    metadata = "full",
    datetime = dts,
    lonlat = ll,
    batch_size = 2L
  )

  ref_cls_full <- as.matrix(g$emb_cls_full)
  ref_mean_full <- as.matrix(g$emb_mean_full)

  cos_cls_full <- .golden_cosine_rows(emb_full$emb_cls, ref_cls_full)
  cos_mean_full <- .golden_cosine_rows(emb_full$emb_mean, ref_mean_full)
  diff_cls_full <- max(abs(emb_full$emb_cls - ref_cls_full))
  diff_mean_full <- max(abs(emb_full$emb_mean - ref_mean_full))

  expect_true(all(cos_cls_full > 0.999999))
  expect_true(all(cos_mean_full > 0.999999))
  expect_lt(diff_cls_full, 1e-4)
  expect_lt(diff_mean_full, 1e-4)

  # 3. Dense 32x32x1024 patch SpatRaster parity on Chip 1
  patch_rast <- clay_embed_patches(
    rasters[[1L]],
    model = enc,
    sensor = "sentinel-2-l2a",
    metadata = "none"
  )
  expect_equal(c(terra::nrow(patch_rast), terra::ncol(patch_rast), terra::nlyr(patch_rast)), c(32L, 32L, 1024L))
  got_patches <- unname(terra::values(patch_rast, mat = TRUE))
  ref_patches <- unname(as.matrix(g$stage_tokens_nometa$narrow(2L, 2L, 1024L)$squeeze(1L)))
  expect_true(all(.golden_cosine_rows(got_patches, ref_patches) > 0.999999))
  expect_lt(max(abs(got_patches - ref_patches)), 1e-4)

  # 4. Half-precision fp16 end-to-end check (cos > 0.999 vs fp32 PyTorch reference)
  cache_fp16 <- file.path(
    tools::R_user_dir("rclay", which = "cache"),
    "clay_v15_encoder_fp16.safetensors"
  )
  staging_fp16 <- testthat::test_path("..", "..", "weights_staging", "clay_v15_encoder_fp16.safetensors")
  fp16_arg <- if (file.exists(cache_fp16)) {
    "v1.5-fp16"
  } else if (file.exists(staging_fp16)) {
    staging_fp16
  } else {
    NULL
  }
  if (!is.null(fp16_arg)) {
    enc_fp16 <- clay_load_encoder(weights = fp16_arg, device = "cpu")
    emb_fp16 <- clay_embed(
      rasters[[1L]],
      model = enc_fp16,
      sensor = "sentinel-2-l2a",
      metadata = "none"
    )
    expect_gt(.golden_cosine_rows(emb_fp16$emb_mean, ref_mean_nometa[1L, , drop = FALSE]), 0.999)
    expect_gt(.golden_cosine_rows(emb_fp16$emb_cls, ref_cls_nometa[1L, , drop = FALSE]), 0.999)
  }
})
