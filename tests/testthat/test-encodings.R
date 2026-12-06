test_that("posemb_sincos_1d matches Clay /63 convention and shapes", {
  skip_if_not(torch::torch_is_installed())

  waves_num <- c(0.493, 0.56, 0.665, 0.842)
  pe_num <- posemb_sincos_1d(waves_num, dim = 128L)
  expect_true(inherits(pe_num, "torch_tensor"))
  expect_identical(as.integer(pe_num$shape), c(4L, 128L))
  expect_true(pe_num$dtype == torch::torch_float())
  expect_true(pe_num$is_contiguous())

  waves_ten <- torch::torch_tensor(waves_num, dtype = torch::torch_float())
  pe_ten <- posemb_sincos_1d(waves_ten, dim = 128L)
  expect_lt(as.numeric((pe_num - pe_ten)$abs()$max()$item()), 1e-7)

  # Analytical check of (dim / 2 - 1) = 63 denominator and [sin, cos] ordering
  omega_ref <- 1.0 / (10000 ^ ((0:63) / 63))
  scaled_ref <- outer(waves_num, omega_ref)
  ref_mat <- cbind(sin(scaled_ref), cos(scaled_ref))
  got_mat <- as.matrix(pe_num$to(device = "cpu"))
  expect_lt(max(abs(got_mat - ref_mat)), 1e-6)

  # Edge case dim = 2L (half = 1L) should not divide by zero
  pe_d2 <- posemb_sincos_1d(c(0.5, 1.5), dim = 2L)
  expect_identical(as.integer(pe_d2$shape), c(2L, 2L))
  expect_false(as.logical(torch::torch_isnan(pe_d2)$any()$item()))
})

test_that("posemb_sincos_1d fails closed on invalid inputs", {
  skip_if_not(torch::torch_is_installed())

  expect_error(posemb_sincos_1d(c(0.5, 0.6), dim = 127L), "even integer")
  expect_error(posemb_sincos_1d(c(0.5, 0.6), dim = 0L), "even integer")
  expect_error(posemb_sincos_1d(c(0.5, 0.6), temperature = 0), "temperature")
  expect_error(posemb_sincos_1d(numeric(0)), "length >= 1")
  expect_error(posemb_sincos_1d(c(0.5, NA_real_)), "NA")
  expect_error(posemb_sincos_1d(c(0.5, NaN)), "NaN")
  expect_error(posemb_sincos_1d(c(0.5, Inf)), "Inf")
  expect_error(
    posemb_sincos_1d(torch::torch_ones(c(2L, 2L))),
    "1D"
  )
  expect_error(
    posemb_sincos_1d(torch::torch_tensor(c(0.5, NaN))),
    "NaN"
  )
})

test_that("posemb_sincos_2d_with_gsd matches Clay 2*omega/dim convention and shapes", {
  skip_if_not(torch::torch_is_installed())

  pe <- posemb_sincos_2d_with_gsd(h = 4L, w = 6L, dim = 16L, gsd = 10.0)
  expect_identical(as.integer(pe$shape), c(24L, 16L))
  expect_true(pe$dtype == torch::torch_float())
  expect_true(pe$is_contiguous())

  # Tensor gsd input produces identical output
  gsd_t <- torch::torch_tensor(10.0, dtype = torch::torch_float())
  pe_t <- posemb_sincos_2d_with_gsd(h = 4L, w = 6L, dim = 16L, gsd = gsd_t)
  expect_lt(as.numeric((pe - pe_t)$abs()$max()$item()), 1e-7)

  # Analytical check: row 0 (y = 0) has y.sin == 0 and y.cos == 1
  got <- as.matrix(pe$to(device = "cpu"))
  expect_equal(got[1:6, 9:12], matrix(0, nrow = 6, ncol = 4), tolerance = 1e-7)
  expect_equal(got[1:6, 13:16], matrix(1, nrow = 6, ncol = 4), tolerance = 1e-7)

  # Col 0 (indices 1, 7, 13, 19 for w = 6) has x == 0 -> x.sin == 0, x.cos == 1
  col0_rows <- c(1L, 7L, 13L, 19L)
  expect_equal(got[col0_rows, 1:4], matrix(0, nrow = 4, ncol = 4), tolerance = 1e-7)
  expect_equal(got[col0_rows, 5:8], matrix(1, nrow = 4, ncol = 4), tolerance = 1e-7)

  # Edge case dim = 4L (quarter = 1L) and 1x1 grid
  pe_min <- posemb_sincos_2d_with_gsd(h = 1L, w = 1L, dim = 4L, gsd = 1.0)
  expect_identical(as.integer(pe_min$shape), c(1L, 4L))
  expect_false(as.logical(torch::torch_isnan(pe_min)$any()$item()))
})

test_that("posemb_sincos_2d_with_gsd fails closed on invalid inputs", {
  skip_if_not(torch::torch_is_installed())

  expect_error(posemb_sincos_2d_with_gsd(0L, 4L, dim = 16L), "h")
  expect_error(posemb_sincos_2d_with_gsd(4L, 0L, dim = 16L), "w")
  expect_error(posemb_sincos_2d_with_gsd(4L, 4L, dim = 14L), "divisible by 4")
  expect_error(posemb_sincos_2d_with_gsd(4L, 4L, dim = 16L, gsd = 0), "gsd")
  expect_error(posemb_sincos_2d_with_gsd(4L, 4L, dim = 16L, gsd = -5), "gsd")
  expect_error(posemb_sincos_2d_with_gsd(4L, 4L, dim = 16L, gsd = NA_real_), "gsd")
  expect_error(
    posemb_sincos_2d_with_gsd(4L, 4L, dim = 16L, gsd = torch::torch_tensor(c(10, 20))),
    "1 element"
  )
})

test_that("clay_encode_metadata handles 'none' and 'full' modes with recycling", {
  skip_if_not(torch::torch_is_installed())

  nm <- clay_encode_metadata(batch_size = 3L)
  expect_named(nm, c("time", "latlon"))
  expect_identical(as.integer(nm$time$shape), c(3L, 4L))
  expect_identical(as.integer(nm$latlon$shape), c(3L, 4L))
  expect_equal(as.numeric(nm$time$abs()$max()$item()), 0)
  expect_equal(as.numeric(nm$latlon$abs()$max()$item()), 0)

  # Single ISO string with Z and length-2 lonlat recycled across batch_size = 3
  fl_vec <- clay_encode_metadata(
    batch_size = 3L,
    datetime = "2024-05-12T17:19:01.024000Z",
    lonlat = c(-103.6583, 19.2431),
    metadata = "full"
  )
  expect_identical(as.integer(fl_vec$time$shape), c(3L, 4L))
  expect_identical(as.integer(fl_vec$latlon$shape), c(3L, 4L))
  expect_equal(
    as.numeric(fl_vec$time[1, ]$to(device = "cpu")),
    as.numeric(fl_vec$time[3, ]$to(device = "cpu"))
  )

  # Equivalent representations: non-UTC POSIXct, non-UTC POSIXlt, and ISO string with offset
  posix_ct_nonutc <- as.POSIXct("2024-05-12 12:19:01", tz = "Etc/GMT+5")
  posix_lt_nonutc <- as.POSIXlt("2024-05-12 12:19:01", tz = "Etc/GMT+5")
  fl_posix <- clay_encode_metadata(
    batch_size = 1L,
    datetime = posix_ct_nonutc,
    lonlat = matrix(c(-103.6583, 19.2431), nrow = 1L),
    metadata = "full"
  )
  fl_posix_lt <- clay_encode_metadata(
    batch_size = 1L,
    datetime = posix_lt_nonutc,
    lonlat = data.frame(latitude = 19.2431, longitude = -103.6583),
    metadata = "full"
  )
  fl_xy <- clay_encode_metadata(
    batch_size = 1L,
    datetime = "2024-05-12T17:19:01Z",
    lonlat = data.frame(y = 19.2431, x = -103.6583),
    metadata = "full"
  )
  fl_offset <- clay_encode_metadata(
    batch_size = 1L,
    datetime = "2024-05-12T12:19:01-05:00",
    lonlat = data.frame(id = 1L, lon = -103.6583, lat = 19.2431, label = 1L),
    metadata = "full"
  )
  expect_lt(
    as.numeric((fl_vec$time[1:1, ] - fl_posix$time)$abs()$max()$item()),
    1e-7
  )
  expect_lt(
    as.numeric((fl_posix$time - fl_posix_lt$time)$abs()$max()$item()),
    1e-7
  )
  expect_lt(
    as.numeric((fl_posix$time - fl_offset$time)$abs()$max()$item()),
    1e-7
  )
  expect_lt(
    as.numeric((fl_posix$latlon - fl_offset$latlon)$abs()$max()$item()),
    1e-7
  )
  expect_lt(
    as.numeric((fl_posix$latlon - fl_posix_lt$latlon)$abs()$max()$item()),
    1e-7
  )
  expect_lt(
    as.numeric((fl_posix$latlon - fl_xy$latlon)$abs()$max()$item()),
    1e-7
  )
})

test_that("clay_encode_metadata fails closed on missing or invalid metadata", {
  skip_if_not(torch::torch_is_installed())

  expect_error(clay_encode_metadata(0L), "batch_size")
  expect_error(
    clay_encode_metadata(1L, datetime = NULL, lonlat = c(0, 0), metadata = "full"),
    "datetime"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "2024-05-12T00:00:00Z", lonlat = NULL, metadata = "full"),
    "lonlat"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = NA_character_, lonlat = c(0, 0), metadata = "full"),
    "NA"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "not-a-timestamp", lonlat = c(0, 0), metadata = "full"),
    "ISO-8601"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "2024-02-30T00:00:00Z", lonlat = c(0, 0), metadata = "full"),
    "calendar date"
  )
  expect_error(
    clay_encode_metadata(
      3L,
      datetime = c("2024-05-12T00:00:00Z", "2024-05-13T00:00:00Z"),
      lonlat = c(0, 0),
      metadata = "full"
    ),
    "length 1 or 3"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "2024-05-12T00:00:00Z", lonlat = c(0, 95), metadata = "full"),
    "Latitude"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "2024-05-12T00:00:00Z", lonlat = c(-181, 10), metadata = "full"),
    "Longitude"
  )
  expect_error(
    clay_encode_metadata(1L, datetime = "2024-05-12T00:00:00Z", lonlat = c(NA_real_, 10), metadata = "full"),
    "NA"
  )
  expect_error(
    clay_encode_metadata(
      1L,
      datetime = "2024-05-12T00:00:00Z",
      lonlat = data.frame(lat = 30.62, other = -84.41),
      metadata = "full"
    ),
    "both longitude and latitude"
  )
  expect_error(
    clay_encode_metadata(
      1L,
      datetime = "2024-05-12T00:00:00Z",
      lonlat = data.frame(y = 30.62, other = -84.41),
      metadata = "full"
    ),
    "both"
  )
})

test_that("encodings match PyTorch Clay v1.5 golden fixture (< 1e-6)", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  golden_path <- Sys.getenv(
    "RCLAY_GOLDEN_FIXTURE",
    unset = Sys.getenv(
      "RCLAY_GOLDEN_PATH",
      unset = testthat::test_path("..", "fixtures_local", "golden_clay_v15.safetensors")
    )
  )
  skip_if_not(file.exists(golden_path))

  g <- safetensors::safe_load_file(golden_path, framework = "torch")

  got_1d <- posemb_sincos_1d(g$waves, dim = 128L)
  expect_identical(as.integer(got_1d$shape), as.integer(g$stage_sincos_1d$shape))
  expect_lt(as.numeric((got_1d - g$stage_sincos_1d)$abs()$max()$item()), 1e-6)

  got_2d <- posemb_sincos_2d_with_gsd(h = 32L, w = 32L, dim = 1016L, gsd = g$gsd)
  expect_identical(as.integer(got_2d$shape), as.integer(g$stage_pos_2d$shape))
  expect_lt(as.numeric((got_2d - g$stage_pos_2d)$abs()$max()$item()), 1e-6)

  # Exact literals from geoseek-devel chips 1..3 and points.csv
  chip_datetimes <- c(
    "2024-12-01T16:16:31.024000+00:00",
    "2024-10-10T17:12:31.024000+00:00",
    "2024-10-10T17:12:31.024000+00:00"
  )
  chip_lonlat <- data.frame(
    lon = c(-84.41, -99.481667, -99.416667),
    lat = c(30.62, 27.533056, 27.794444)
  )

  got_meta <- clay_encode_metadata(
    batch_size = 3L,
    datetime = chip_datetimes,
    lonlat = chip_lonlat,
    metadata = "full"
  )
  expect_lt(as.numeric((got_meta$time - g$time_full)$abs()$max()$item()), 1e-6)
  expect_lt(as.numeric((got_meta$latlon - g$latlon_full)$abs()$max()$item()), 1e-6)
})
