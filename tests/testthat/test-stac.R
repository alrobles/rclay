# Offline, deterministic unit tests for rclay STAC helpers, plus a single
# network-guarded end-to-end retrieval test.

# -- clay_utm_epsg -----------------------------------------------------------

test_that("clay_utm_epsg maps coordinates to UTM EPSG codes", {
  expect_identical(clay_utm_epsg(-103.6583, 19.2431), 32613L) # 13N
  expect_identical(clay_utm_epsg(151.2093, -33.8688), 32756L) # 56S
  expect_identical(clay_utm_epsg(0, 0), 32631L) # 31N
  expect_identical(clay_utm_epsg(180, 10), 32660L) # antimeridian clamped to 60N
  expect_identical(clay_utm_epsg(180, -10), 32760L) # antimeridian clamped to 60S
  expect_identical(clay_utm_epsg(-180, 10), 32601L) # -180 -> 1N
  expect_type(clay_utm_epsg(c(0, -103.6583), c(0, 19.2431)), "integer")
  expect_length(clay_utm_epsg(c(0, -103.6583), c(0, 19.2431)), 2L)
})

test_that("clay_utm_epsg fails closed", {
  expect_error(clay_utm_epsg("a", 0), class = "rlang_error")
  expect_error(clay_utm_epsg(c(0, 1), 0), class = "rlang_error")
  expect_error(clay_utm_epsg(NA_real_, 0), class = "rlang_error")
  expect_error(clay_utm_epsg(0, 90.5), class = "rlang_error")
  expect_error(clay_utm_epsg(0, 90), class = "rlang_error")
  expect_error(clay_utm_epsg(0, -85), class = "rlang_error")
  expect_error(clay_utm_epsg(181, 0), class = "rlang_error")
})

# -- clay_stac_asset_map -----------------------------------------------------

test_that("clay_stac_asset_map returns collection and ordered assets", {
  s2 <- clay_stac_asset_map("sentinel-2-l2a")
  expect_identical(s2$collection, "sentinel-2-l2a")
  expect_length(s2$assets, 10L)
  expect_identical(s2$assets[3L], "B04")
  expect_identical(s2$bands[3L], "red")

  ls <- clay_stac_asset_map("landsat-c2l2-sr")
  expect_identical(ls$collection, "landsat-c2-l2")
  expect_identical(
    ls$assets,
    c("red", "green", "blue", "nir08", "swir16", "swir22")
  )

  naip <- clay_stac_asset_map("naip")
  expect_identical(naip$collection, "naip")

  # default argument
  expect_identical(clay_stac_asset_map()$collection, "sentinel-2-l2a")
})

test_that("clay_stac_asset_map aborts informatively on unknown sensors", {
  expect_error(clay_stac_asset_map("not-a-sensor"), class = "rlang_error")
  expect_error(clay_stac_asset_map(42), class = "rlang_error")
})

test_that("clay_stac_asset_map agrees with inst/extdata/metadata.yaml", {
  meta_path <- system.file("extdata", "metadata.yaml", package = "rclay", mustWork = TRUE)
  meta <- yaml::yaml.load_file(meta_path)
  s2 <- clay_stac_asset_map("sentinel-2-l2a")
  ls <- clay_stac_asset_map("landsat-c2l2-sr")
  expect_identical(s2$bands, meta[["sentinel-2-l2a"]]$band_order)
  expect_identical(ls$bands, meta[["landsat-c2l2-sr"]]$band_order)
  expect_equal(s2$gsd, meta[["sentinel-2-l2a"]]$gsd)
  expect_equal(ls$gsd, meta[["landsat-c2l2-sr"]]$gsd)
})

# -- clay_fetch_chip / clay_fetch_chips argument validation (offline) --------

test_that("clay_fetch_chip validates arguments before touching the network", {
  expect_error(clay_fetch_chip(NA_real_, 0), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 91), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, datetime = ""), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, max_cloud = -1), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, chip_size = -1L), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, max_zero_frac = 2), class = "rlang_error")
  expect_error(
    clay_fetch_chip(0, 0, max_zero_frac = 0.9, hard_zero_frac = 0.1),
    class = "rlang_error"
  )
  expect_error(clay_fetch_chip(0, 0, sensor = "bogus"), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, gsd = -5), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, cache_dir = 1), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, chip_size = 64.5), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, max_zero_frac = NA_real_), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, stac_url = ""), class = "rlang_error")
  expect_error(clay_fetch_chip(0, 0, sign_planetary_computer = NA), class = "rlang_error")
})

test_that("clay_fetch_chips validates its points input including sf CRS/geometry", {
  expect_error(clay_fetch_chips(data.frame(a = 1, b = 2)), class = "rlang_error")
  expect_error(
    clay_fetch_chips(data.frame(lon = numeric(0), lat = numeric(0))),
    class = "rlang_error"
  )
  if (requireNamespace("sf", quietly = TRUE)) {
    pts_nocrs <- sf::st_sf(id = 1L, geometry = sf::st_sfc(sf::st_point(c(0, 0))))
    expect_error(clay_fetch_chips(pts_nocrs), class = "rlang_error")
    line_sf <- sf::st_sf(
      id = 1L,
      geometry = sf::st_sfc(sf::st_linestring(rbind(c(0, 0), c(1, 1))), crs = 4326)
    )
    expect_error(clay_fetch_chips(line_sf), class = "rlang_error")
  }
})

# -- network end-to-end (guarded) --------------------------------------------

test_that("clay_fetch_chip retrieves an exact-size Sentinel-2 chip", {
  skip_on_cran()
  skip_if_offline()
  skip_if_not(requireNamespace("rstac", quietly = TRUE))

  chip <- clay_fetch_chip(-103.6583, 19.2431, chip_size = 64L, gsd = 20)
  expect_s4_class(chip, "SpatRaster")
  expect_equal(ncol(chip), 64L)
  expect_equal(nrow(chip), 64L)
  expect_true(is.character(attr(chip, "item_id")))
  expect_true(is.finite(attr(chip, "zero_frac")))
  expect_equal(attr(chip, "lonlat"), c(-103.6583, 19.2431))
})
