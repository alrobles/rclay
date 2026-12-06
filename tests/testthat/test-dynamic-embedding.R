cosine_sim_1d <- function(a, b) {
  a_flat <- a$reshape(-1L)$to(dtype = torch::torch_double())
  b_flat <- b$reshape(-1L)$to(dtype = torch::torch_double())
  num <- torch::torch_dot(a_flat, b_flat)$item()
  den <- (a_flat$norm()$item() * b_flat$norm()$item())
  num / den
}

test_that("clay_dynamic_embedding state_dict matches Clay v1.5 22-tensor schema", {
  skip_if_not(torch::torch_is_installed())

  pe <- clay_dynamic_embedding(
    wave_dim = 16L,
    num_latent_tokens = 8L,
    patch_size = 8L,
    embed_dim = 32L
  )
  sd_names <- names(pe$state_dict())

  expected_names <- c(
    "fclayer.l1.weight",
    "fclayer.l1.bias",
    "fclayer.l2.weight",
    "fclayer.l2.bias",
    "weight_generator.weight_tokens",
    "weight_generator.bias_token",
    "weight_generator.encoder.layers.0.self_attn.in_proj_weight",
    "weight_generator.encoder.layers.0.self_attn.in_proj_bias",
    "weight_generator.encoder.layers.0.self_attn.out_proj.weight",
    "weight_generator.encoder.layers.0.self_attn.out_proj.bias",
    "weight_generator.encoder.layers.0.linear1.weight",
    "weight_generator.encoder.layers.0.linear1.bias",
    "weight_generator.encoder.layers.0.linear2.weight",
    "weight_generator.encoder.layers.0.linear2.bias",
    "weight_generator.encoder.layers.0.norm1.weight",
    "weight_generator.encoder.layers.0.norm1.bias",
    "weight_generator.encoder.layers.0.norm2.weight",
    "weight_generator.encoder.layers.0.norm2.bias",
    "weight_generator.fc_weight.weight",
    "weight_generator.fc_weight.bias",
    "weight_generator.fc_bias.weight",
    "weight_generator.fc_bias.bias"
  )

  expect_length(sd_names, 22L)
  expect_setequal(sd_names, expected_names)
})

test_that("synthetic DOFA dynamic embedding handles variable band counts (C = 1, 2, 4, 10)", {
  skip_if_not(torch::torch_is_installed())

  torch::torch_manual_seed(42L)
  pe <- clay_dynamic_embedding(
    wave_dim = 16L,
    num_latent_tokens = 8L,
    patch_size = 8L,
    embed_dim = 32L
  )
  pe$eval()

  wave_sets <- list(
    s1 = c(3.5, 4.0),
    naip = c(0.65, 0.56, 0.48, 0.84),
    s2 = c(0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19)
  )

  torch::with_no_grad({
    # Edge case: B = 1, C = 1, H = 8, W = 8 (L = 1)
    b1 <- torch::torch_randn(c(1L, 1L, 8L, 8L))
    out1 <- pe(b1, c(0.665))
    expect_equal(as.integer(out1$patches$shape), c(1L, 1L, 32L))
    expect_equal(as.integer(out1$dyn_weight$shape), c(32L, 1L, 8L, 8L))
    expect_equal(as.integer(out1$dyn_bias$shape), 32L)
    expect_true(out1$patches$isfinite()$all()$item())

    for (wv in wave_sets) {
      c_in <- length(wv)
      batch <- torch::torch_randn(c(2L, c_in, 16L, 24L))
      waves <- torch::torch_tensor(wv, dtype = torch::torch_float())

      out <- pe(batch, waves)

      expect_named(out, c("patches", "dyn_weight", "dyn_bias"))
      expect_equal(as.integer(out$patches$shape), c(2L, 6L, 32L))
      expect_equal(as.integer(out$dyn_weight$shape), c(32L, c_in, 8L, 8L))
      expect_equal(as.integer(out$dyn_bias$shape), 32L)
      expect_true(out$patches$isfinite()$all()$item())
      expect_true(out$dyn_weight$isfinite()$all()$item())
      expect_true(out$dyn_bias$isfinite()$all()$item())
    }
  })
})

test_that("clay_dynamic_embedding fails closed on invalid dimensions, band mismatch, and non-finite inputs", {
  skip_if_not(torch::torch_is_installed())

  pe <- clay_dynamic_embedding(
    wave_dim = 16L,
    num_latent_tokens = 8L,
    patch_size = 8L,
    embed_dim = 32L
  )

  # Non-4D batch
  expect_error(
    pe(torch::torch_randn(c(4L, 16L, 16L)), torch::torch_tensor(c(0.49, 0.56, 0.66, 0.84))),
    "4D"
  )

  # Non-multiple-of-8 height / width
  expect_error(
    pe(torch::torch_randn(c(1L, 4L, 18L, 16L)), torch::torch_tensor(c(0.49, 0.56, 0.66, 0.84))),
    "multiples of"
  )
  expect_error(
    pe(torch::torch_randn(c(1L, 4L, 16L, 15L)), torch::torch_tensor(c(0.49, 0.56, 0.66, 0.84))),
    "multiples of"
  )

  # Band count mismatch
  expect_error(
    pe(torch::torch_randn(c(1L, 4L, 16L, 16L)), torch::torch_tensor(c(0.49, 0.56, 0.66))),
    "Band count mismatch"
  )

  # Non-finite pixel values (NaN / Inf)
  bad_batch <- torch::torch_randn(c(1L, 2L, 16L, 16L))
  bad_batch[1, 1, 1, 1] <- NaN
  expect_error(
    pe(bad_batch, torch::torch_tensor(c(3.5, 4.0))),
    "non-finite"
  )

  inf_waves <- torch::torch_tensor(c(3.5, Inf))
  expect_error(
    pe(torch::torch_randn(c(1L, 2L, 16L, 16L)), inf_waves),
    "non-finite"
  )

  # Integer batch dtype rejected
  int_batch <- torch::torch_ones(c(1L, 2L, 16L, 16L), dtype = torch::torch_int())
  expect_error(
    pe(int_batch, c(3.5, 4.0)),
    "floating-point"
  )

  # 2D waves rejected
  expect_error(
    pe(torch::torch_randn(c(1L, 2L, 16L, 16L)), matrix(c(3.5, 4.0), nrow = 1L)),
    "1D"
  )
  expect_error(
    pe(torch::torch_randn(c(1L, 2L, 16L, 16L)), torch::torch_ones(c(1L, 2L))),
    "1D"
  )

  # Constructor whole-number / wave_dim invariants
  expect_error(clay_dynamic_embedding(wave_dim = 6L), "divisible by 4")
  expect_error(clay_dynamic_embedding(patch_size = 8.5), "single integer")
  expect_error(clay_dynamic_embedding(num_latent_tokens = 0L), "single integer")
})

test_that("Clay v1.5 golden parity holds for FCBlock, WavesTransformer, and DynamicEmbedding", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  weights_path <- Sys.getenv(
    "RCLAY_WEIGHTS_PATH",
    unset = testthat::test_path("..", "..", "weights_staging", "clay_v15_encoder_fp32.safetensors")
  )
  golden_path <- Sys.getenv(
    "RCLAY_GOLDEN_FIXTURE",
    unset = Sys.getenv(
      "RCLAY_GOLDEN_PATH",
      unset = testthat::test_path("..", "fixtures_local", "golden_clay_v15.safetensors")
    )
  )

  skip_if_not(file.exists(weights_path), "Local Clay v1.5 safetensors weights not staged.")
  skip_if_not(file.exists(golden_path), "Local Clay v1.5 golden fixture not available.")

  full_sd <- safetensors::safe_load_file(weights_path, framework = "torch", device = "cpu")
  pe_keys <- grep("^patch_embedding\\.", names(full_sd), value = TRUE)
  expect_length(pe_keys, 22L)

  pe_sd <- full_sd[pe_keys]
  names(pe_sd) <- sub("^patch_embedding\\.", "", names(pe_sd))

  pe <- clay_dynamic_embedding(
    wave_dim = 128L,
    num_latent_tokens = 128L,
    patch_size = 8L,
    embed_dim = 1024L
  )
  pe$load_state_dict(pe_sd, strict = TRUE)
  pe$eval()

  golden <- safetensors::safe_load_file(golden_path, framework = "torch", device = "cpu")

  torch::with_no_grad({
    waves <- golden$waves
    x1 <- golden$pixels_norm[1, , , , drop = FALSE]

    # Stage 1: 1D sincos + FCBlock
    w_sincos <- posemb_sincos_1d(waves, dim = 128L)
    expect_lt((w_sincos - golden$stage_sincos_1d)$abs()$max()$item(), 1e-5)
    expect_gt(cosine_sim_1d(w_sincos, golden$stage_sincos_1d), 0.999999)

    w_fc <- pe$fclayer(w_sincos)
    expect_lt((w_fc - golden$stage_fcblock)$abs()$max()$item(), 1e-5)
    expect_gt(cosine_sim_1d(w_fc, golden$stage_fcblock), 0.999999)

    # Stage 2: Full DynamicEmbedding forward (dyn_weight, dyn_bias, patches)
    out <- pe(x1, waves)

    diff_weight <- (out$dyn_weight - golden$stage_dyn_weight)$abs()$max()$item()
    diff_bias <- (out$dyn_bias - golden$stage_dyn_bias)$abs()$max()$item()
    diff_patches <- (out$patches - golden$stage_dyn_patches)$abs()$max()$item()

    expect_lt(diff_weight, 1e-5)
    expect_gt(cosine_sim_1d(out$dyn_weight, golden$stage_dyn_weight), 0.999999)

    expect_lt(diff_bias, 1e-5)
    expect_gt(cosine_sim_1d(out$dyn_bias, golden$stage_dyn_bias), 0.999999)

    expect_lt(diff_patches, 1e-5)
    expect_gt(cosine_sim_1d(out$patches, golden$stage_dyn_patches), 0.999999)
  })
})

test_that("clay_dynamic_embedding auto-aligns float64 and float16 inputs to module dtype", {
  skip_if_not(torch::torch_is_installed())
  pe <- clay_dynamic_embedding(wave_dim = 16L, num_latent_tokens = 8L, patch_size = 8L, embed_dim = 32L)
  pe$eval()
  torch::with_no_grad({
    x64 <- torch::torch_ones(c(1L, 2L, 8L, 8L), dtype = torch::torch_double())
    x16 <- torch::torch_ones(c(1L, 2L, 8L, 8L), dtype = torch::torch_half())
    o64 <- pe(x64, c(0.5, 0.8))
    o16 <- pe(x16, c(0.5, 0.8))
  })
  expect_equal(as.integer(o64$patches$size()), c(1L, 1L, 32L))
  expect_equal(as.integer(o16$patches$size()), c(1L, 1L, 32L))
})
