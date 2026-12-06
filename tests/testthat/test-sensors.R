test_that("clay_sensors lists all 9 preconfigured sensors cleanly", {
  df <- clay_sensors()
  expect_s3_class(df, "data.frame")
  expect_named(df, c("sensor", "n_bands", "gsd", "is_sar", "bands"))
  expect_identical(nrow(df), 9L)

  expect_type(df$sensor, "character")
  expect_type(df$n_bands, "integer")
  expect_type(df$gsd, "double")
  expect_type(df$is_sar, "logical")
  expect_type(df$bands, "character")

  expected_sensors <- c(
    "sentinel-2-l2a",
    "planetscope-sr",
    "landsat-c2l1",
    "landsat-c2l2-sr",
    "naip",
    "linz",
    "sentinel-1-rtc",
    "modis",
    "satellogic-MSI-L1D"
  )
  expect_identical(df$sensor, expected_sensors)
  expect_identical(df$n_bands, c(10L, 8L, 6L, 6L, 4L, 3L, 2L, 7L, 4L))
  expect_equal(df$gsd, c(10, 5, 30, 30, 1, 0.5, 10, 500, 1))
  expect_identical(df$is_sar, df$sensor == "sentinel-1-rtc")
})

test_that("clay_sensor_spec returns canonical ordered specs for all 9 sensors", {
  sensors <- clay_sensors()

  for (i in seq_len(nrow(sensors))) {
    s <- sensors$sensor[[i]]
    spec <- clay_sensor_spec(s)

    expect_identical(spec$sensor, s)
    expect_identical(spec$n_bands, sensors$n_bands[[i]])
    expect_identical(length(spec$band_names), sensors$n_bands[[i]])
    expect_identical(spec$band_order, spec$band_names)
    expect_equal(spec$gsd, sensors$gsd[[i]])
    expect_identical(spec$is_sar, s == "sentinel-1-rtc")

    expect_identical(names(spec$mean), spec$band_names)
    expect_identical(names(spec$std), spec$band_names)
    expect_identical(names(spec$wavelength), spec$band_names)
    expect_true(all(is.finite(spec$mean)))
    expect_true(all(is.finite(spec$std) & spec$std > 0))
    expect_true(all(is.finite(spec$wavelength) & spec$wavelength > 0))

    if (spec$is_sar) {
      expect_identical(spec$rgb_indices, integer(0))
    } else {
      expect_identical(length(spec$rgb_indices), 3L)
      expect_true(all(spec$rgb_indices >= 1L & spec$rgb_indices <= spec$n_bands))
    }
  }

  s2 <- clay_sensor_spec("sentinel-2-l2a")
  expect_identical(s2$rgb_indices, c(3L, 2L, 1L))
  expect_equal(unname(s2$wavelength[c(1L, 10L)]), c(0.493, 2.19))

  s1 <- clay_sensor_spec("sentinel-1-rtc")
  expect_true(s1$is_sar)
  expect_identical(s1$band_names, c("vv", "vh"))
  expect_equal(unname(s1$mean), c(-12.113, -18.673))
})

test_that("clay_sensor_spec supports DOFA arbitrary band subsets and reordering", {
  s2_full <- clay_sensor_spec("sentinel-2-l2a")

  # Reordered 4-band RGBN subset by character names
  rgbn <- clay_sensor_spec("sentinel-2-l2a", bands = c("red", "green", "blue", "nir"))
  expect_identical(rgbn$band_names, c("red", "green", "blue", "nir"))
  expect_identical(rgbn$n_bands, 4L)
  expect_equal(rgbn$mean, s2_full$mean[c("red", "green", "blue", "nir")])
  expect_equal(rgbn$std, s2_full$std[c("red", "green", "blue", "nir")])
  expect_equal(rgbn$wavelength, s2_full$wavelength[c("red", "green", "blue", "nir")])
  expect_identical(rgbn$rgb_indices, c(1L, 2L, 3L))

  # Equivalent subset by 1-based integer indices (red=3, green=2, blue=1, nir=7)
  rgbn_idx <- clay_sensor_spec("sentinel-2-l2a", bands = c(3L, 2L, 1L, 7L))
  expect_identical(rgbn_idx, rgbn)

  # Non-RGB spectral subset drops rgb_indices cleanly to integer(0)
  swir_sub <- clay_sensor_spec("sentinel-2-l2a", bands = c("nir", "swir16", "swir22"))
  expect_identical(swir_sub$n_bands, 3L)
  expect_identical(swir_sub$rgb_indices, integer(0))
})

test_that("clay_sensor_spec fails closed on invalid sensor or band subsets", {
  expect_error(clay_sensor_spec("landsat-99"), "Unknown sensor")
  expect_error(clay_sensor_spec(""), "non-empty")
  expect_error(clay_sensor_spec(NA_character_), "non-empty")
  expect_error(clay_sensor_spec(c("naip", "linz")), "scalar")

  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = character(0)), "non-empty")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = c("blue", "thermal")), "Unknown band")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = c("blue", NA_character_)), "NA")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = c("blue", "blue")), "duplicate")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = 0L), "1..10")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = 11L), "1..10")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = 1.5), "integers")
  expect_error(clay_sensor_spec("sentinel-2-l2a", bands = c(1L, 1L)), "duplicate")
})
