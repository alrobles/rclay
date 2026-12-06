find_local_artifact <- function(rel_path, env_var = NULL) {
  candidates <- character(0)
  if (!is.null(env_var)) {
    ev <- Sys.getenv(env_var, unset = "")
    if (nzchar(ev)) {
      candidates <- c(candidates, ev)
    }
  }
  devel_root <- Sys.getenv("RCLAY_DEVEL_ROOT", unset = "")
  if (nzchar(devel_root)) {
    candidates <- c(candidates, file.path(devel_root, rel_path))
  }
  candidates <- c(
    candidates,
    testthat::test_path("..", "..", rel_path),
    file.path(getwd(), rel_path)
  )
  existing <- candidates[file.exists(candidates)]
  if (length(existing) > 0L) existing[[1L]] else ""
}

test_that("clay_weights_registry and clay_weights_path enforce SHA-256 fail-closed", {
  reg <- clay_weights_registry()
  expect_s3_class(reg, "data.frame")
  expect_equal(reg$id, c("v1.5", "v1.5-fp16"))
  expect_equal(
    reg$sha256,
    c(
      "56ecb91c7b522a845c59be0850fd566c0fa6197565d5c6bee701a6f51917e699",
      "48314268e9ea70170544a9a57cf48f15c5dbb9ca885d04af9abed559068abda8"
    )
  )
  expect_equal(reg$size_bytes, c(1245800832, 622914792))

  tmp_cache <- file.path(tempdir(), paste0("rclay-cache-test-", Sys.getpid()))
  dir.create(tmp_cache, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_cache, recursive = TRUE, force = TRUE), add = TRUE)

  corrupted_fp32 <- file.path(tmp_cache, "clay_v15_encoder_fp32.safetensors")
  writeBin(charToRaw("corrupted-partial-weights"), corrupted_fp32)
  expect_true(file.exists(corrupted_fp32))

  expect_error(
    clay_weights_path("v1.5", cache_dir = tmp_cache, verify_sha256 = TRUE),
    regexp = "SHA-256 checksum mismatch"
  )
  expect_false(file.exists(corrupted_fp32))

  corrupted_fp16 <- file.path(tmp_cache, "clay_v15_encoder_fp16.safetensors")
  writeBin(charToRaw("corrupted-fp16"), corrupted_fp16)
  expect_error(
    clay_weights_path("fp16", cache_dir = tmp_cache, verify_sha256 = TRUE),
    regexp = "48314268e9ea70170544a9a57cf48f15c5dbb9ca885d04af9abed559068abda8"
  )
  expect_false(file.exists(corrupted_fp16))

  expect_error(
    clay_weights_path("nonexistent-model-id", cache_dir = tmp_cache),
    regexp = "Unknown"
  )

  # verify_sha256 = FALSE returns NA_character_ rather than spoofing registry hash
  unverified_fp16 <- file.path(tmp_cache, "clay_v15_encoder_fp16.safetensors")
  writeBin(charToRaw("unverified-bytes"), unverified_fp16)
  info_unv <- .resolve_weights_info("v1.5-fp16", cache_dir = tmp_cache, verify_sha256 = FALSE)
  expect_identical(info_unv$sha256, NA_character_)

  # verify_sha256 = NA or non-logical fails closed ([DA-08])
  expect_error(clay_weights_path("v1.5-fp16", cache_dir = tmp_cache, verify_sha256 = NA), class = "rlang_error")
  expect_error(clay_weights_path("v1.5-fp16", cache_dir = tmp_cache, verify_sha256 = "TRUE"), class = "rlang_error")
})

test_that("clay_transformer matches exact 242-key schema and runs fast synthetic pass", {
  skip_if_not(torch::torch_is_installed())

  t0 <- proc.time()[["elapsed"]]
  tf_tiny <- clay_transformer(
    dim = 32L, depth = 2L, heads = 4L, dim_head = 8L, mlp_dim = 128L
  )
  tf_tiny$eval()
  sd_tiny <- tf_tiny$state_dict()
  expect_length(sd_tiny, 22L)
  expect_true(all(c(
    "norm.weight", "norm.bias",
    "layers.0.0.norm.weight", "layers.0.0.norm.bias",
    "layers.0.0.to_qkv.weight", "layers.0.0.to_out.weight",
    "layers.0.1.net.0.weight", "layers.0.1.net.0.bias",
    "layers.0.1.net.1.weight", "layers.0.1.net.1.bias",
    "layers.0.1.net.3.weight", "layers.0.1.net.3.bias"
  ) %in% names(sd_tiny)))

  torch::with_no_grad({
    x <- torch::torch_randn(c(2L, 17L, 32L))
    y <- tf_tiny(x)
  })
  elapsed <- proc.time()[["elapsed"]] - t0

  expect_equal(dim(y), c(2L, 17L, 32L))
  expect_true(torch::torch_isfinite(y)$all()$item())
  expect_lt(elapsed, 2.0)

  # Multi-layer structural key count check (2 + 10 * depth) + 1-head to_out presence ([DA-26])
  tf_3 <- clay_transformer(
    dim = 16L, depth = 3L, heads = 2L, dim_head = 8L, mlp_dim = 32L
  )
  expect_length(tf_3$state_dict(), 32L)
  attn_1h <- clay_attention(dim = 8L, heads = 1L, dim_head = 8L)
  expect_true("to_out.weight" %in% names(attn_1h$state_dict()))

  # Malformed scalar checkpoint rejected fast ([DA-02])
  bad_st <- tempfile(fileext = ".safetensors")
  on.exit(unlink(bad_st, force = TRUE), add = TRUE)
  fake_keys <- c("cls_token", paste0("dummy_", seq_len(264L)))
  safetensors::safe_save_file(
    stats::setNames(rep(list(torch::torch_tensor(1)), 265L), fake_keys),
    bad_st
  )
  expect_error(clay_load_encoder(bad_st, device = "cpu"), class = "rlang_error")
})

test_that("clay_synthetic_encoder forward pass and fail-closed guards work offline", {
  skip_if_not(torch::torch_is_installed())

  expect_error(clay_encoder_module(dim = 10L), regexp = "dim")
  expect_error(clay_encoder_module(dim = 14L), regexp = "dim")
  expect_error(clay_encoder_module(wave_dim = 6L), regexp = "divisible by 4")

  enc <- clay_synthetic_encoder()
  expect_false(enc$training)
  expect_equal(attr(enc, "clay_device"), "cpu")
  expect_equal(attr(enc, "weights_sha256"), "synthetic")
  expect_true(all(!vapply(enc$parameters, function(p) p$requires_grad, logical(1))))

  torch::with_no_grad({
    px_4b <- torch::torch_randn(c(2L, 4L, 32L, 32L))
    waves_4b <- c(0.49, 0.56, 0.665, 0.842)
    out_nm <- enc(px_4b, waves = waves_4b, gsd = 10.0)

    px_2b <- torch::torch_randn(c(1L, 2L, 16L, 24L))
    t_full <- torch::torch_zeros(c(1L, 4L))
    ll_full <- torch::torch_zeros(c(1L, 4L))
    out_fl <- enc(px_2b, waves = c(3.5, 4.0), gsd = 10.0, time = t_full, latlon = ll_full)

    # float64 pixels auto-align cleanly to encoder dtype
    px_f64 <- px_2b$to(dtype = torch::torch_double())
    out_f64 <- enc(px_f64, waves = c(3.5, 4.0), gsd = 10.0)
  })

  expect_equal(dim(out_nm$tokens), c(2L, 17L, 32L))
  expect_equal(dim(out_nm$cls), c(2L, 32L))
  expect_equal(dim(out_nm$mean), c(2L, 32L))
  expect_equal(out_nm$grid_size, c(4L, 4L))

  expect_equal(dim(out_fl$tokens), c(1L, 7L, 32L))
  expect_equal(dim(out_fl$cls), c(1L, 32L))
  expect_equal(dim(out_fl$mean), c(1L, 32L))
  expect_equal(out_fl$grid_size, c(2L, 3L))
  expect_equal(dim(out_f64$cls), c(1L, 32L))

  # Fail-closed checks: B == 0, integer dtype, non-multiple of 8, mismatched bands, NaN/Inf
  expect_error(
    enc(torch::torch_zeros(c(0L, 4L, 16L, 16L)), waves = waves_4b, gsd = 10.0),
    regexp = "Batch size"
  )
  expect_error(
    enc(torch::torch_ones(c(1L, 4L, 16L, 16L), dtype = torch::torch_int()), waves = waves_4b, gsd = 10.0),
    regexp = "floating-point"
  )
  expect_error(
    enc(torch::torch_randn(c(1L, 4L, 30L, 32L)), waves = waves_4b, gsd = 10.0),
    regexp = "multiples of patch size"
  )
  expect_error(
    enc(px_4b, waves = c(0.49, 0.56), gsd = 10.0),
    regexp = "Band count mismatch"
  )
  px_bad <- px_4b$clone()
  px_bad[1, 1, 1, 1] <- NaN
  expect_error(
    enc(px_bad, waves = waves_4b, gsd = 10.0),
    regexp = "non-finite"
  )
  bad_time <- torch::torch_tensor(matrix(c(NaN, 0, 0, 0), nrow = 1L))
  expect_error(
    enc(px_2b, waves = c(3.5, 4.0), gsd = 10.0, time = bad_time),
    regexp = "non-finite"
  )
  bad_latlon <- torch::torch_tensor(matrix(c(0, Inf, 0, 0), nrow = 1L))
  expect_error(
    enc(px_2b, waves = c(3.5, 4.0), gsd = 10.0, latlon = bad_latlon),
    regexp = "non-finite"
  )
})

test_that("Golden parity: ClayTransformer matches PyTorch Clay v1.5 within 1e-4 and cos > 0.999999", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  weights_fp32 <- find_local_artifact(
    "weights_staging/clay_v15_encoder_fp32.safetensors",
    env_var = "RCLAY_WEIGHTS_PATH"
  )
  golden_path <- find_local_artifact(
    "tests/fixtures_local/golden_clay_v15.safetensors",
    env_var = "RCLAY_GOLDEN_FIXTURE"
  )
  skip_if_not(nzchar(weights_fp32) && file.exists(weights_fp32))
  skip_if_not(nzchar(golden_path) && file.exists(golden_path))

  resolved_fp32 <- clay_weights_path(weights_fp32, verify_sha256 = TRUE)
  expect_true(file.exists(resolved_fp32))

  sd <- safetensors::safe_load_file(resolved_fp32, framework = "torch", device = "cpu")
  expect_length(sd, 265L)

  tf_sd <- sd[grep("^transformer\\.", names(sd))]
  names(tf_sd) <- sub("^transformer\\.", "", names(tf_sd))
  expect_length(tf_sd, 242L)

  tf <- clay_transformer()
  tf$load_state_dict(tf_sd, strict = TRUE)
  for (p in tf$parameters) {
    p$requires_grad_(FALSE)
  }
  tf$eval()

  golden <- safetensors::safe_load_file(golden_path, framework = "torch", device = "cpu")

  torch::with_no_grad({
    cls0 <- sd[["cls_token"]]$expand(c(1L, -1L, -1L))
    x0_nometa <- torch::torch_cat(
      list(cls0, golden[["stage_patches_encoded_nometa"]]),
      dim = 2L
    )

    blk0 <- tf$layers[[1L]]
    b0_got <- blk0[[1L]](x0_nometa) + x0_nometa
    b0_got <- blk0[[2L]](b0_got) + b0_got
    tokens_nometa_got <- tf(x0_nometa)

    x0_full <- torch::torch_cat(
      list(cls0, golden[["stage_patches_encoded_full"]]),
      dim = 2L
    )
    tokens_full_got <- tf(x0_full)
  })

  b0_ref <- golden[["stage_block0_nometa"]]
  b0_max_diff <- (b0_got - b0_ref)$abs()$max()$item()
  b0_min_cos <- torch::nnf_cosine_similarity(
    b0_got$flatten(start_dim = 1L, end_dim = 2L),
    b0_ref$flatten(start_dim = 1L, end_dim = 2L),
    dim = -1L
  )$min()$item()

  expect_lt(b0_max_diff, 1e-4)
  expect_gt(b0_min_cos, 0.999999)

  tok_ref <- golden[["stage_tokens_nometa"]]
  tok_max_diff <- (tokens_nometa_got - tok_ref)$abs()$max()$item()
  tok_min_cos <- torch::nnf_cosine_similarity(
    tokens_nometa_got$flatten(start_dim = 1L, end_dim = 2L),
    tok_ref$flatten(start_dim = 1L, end_dim = 2L),
    dim = -1L
  )$min()$item()

  expect_lt(tok_max_diff, 1e-4)
  expect_gt(tok_min_cos, 0.999999)

  # Verify pooled cls and mean on chip 1 for both nometa and full metadata
  cls_nm_got <- tokens_nometa_got[, 1L, ]
  mean_nm_got <- tokens_nometa_got[, 2L:tokens_nometa_got$size(2), , drop = FALSE]$mean(dim = 2L)
  expect_lt((cls_nm_got - golden[["emb_cls_nometa"]][1:1, ])$abs()$max()$item(), 1e-4)
  expect_lt((mean_nm_got - golden[["emb_mean_nometa"]][1:1, ])$abs()$max()$item(), 1e-4)

  cls_fl_got <- tokens_full_got[, 1L, ]
  mean_fl_got <- tokens_full_got[, 2L:tokens_full_got$size(2), , drop = FALSE]$mean(dim = 2L)
  expect_lt((cls_fl_got - golden[["emb_cls_full"]][1:1, ])$abs()$max()$item(), 1e-4)
  expect_lt((mean_fl_got - golden[["emb_mean_full"]][1:1, ])$abs()$max()$item(), 1e-4)
})
