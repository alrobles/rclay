# =============================================================================
# rclay -- STAC chip retrieval on Microsoft Planetary Computer.
#
# Thin, fail-closed wrappers around {rstac} (search + signing) and {terra}
# (projected cropping onto a target UTM template). {rstac} and {sf} are
# Suggests-only and checked lazily via rlang::check_installed().
# =============================================================================

# -- Internal helpers --------------------------------------------------------

#' Null-coalescing helper (no {rlang} dependency)
#' @noRd
.clay_or <- function(a, b) if (is.null(a)) b else a

#' Scalar validation helpers
#' @noRd
.clay_check_lonlat_scalar <- function(lon, lat) {
  if (!is.numeric(lon) || length(lon) != 1L || !is.finite(lon)) {
    cli::cli_abort("{.arg lon} must be a single finite numeric value.")
  }
  if (!is.numeric(lat) || length(lat) != 1L || !is.finite(lat)) {
    cli::cli_abort("{.arg lat} must be a single finite numeric value.")
  }
  if (abs(lon) > 180) {
    cli::cli_abort("{.arg lon} must satisfy {.code abs(lon) <= 180} degrees.")
  }
  if (abs(lat) > 90) {
    cli::cli_abort("{.arg lat} must satisfy {.code abs(lat) <= 90} degrees.")
  }
  invisible(NULL)
}

# -- Public API --------------------------------------------------------------

#' UTM EPSG Code for a WGS84 Coordinate
#'
#' Vectorized helper mapping WGS84 `(lon, lat)` to the EPSG code of the
#' corresponding UTM zone (`326xx` for northern, `327xx` for southern
#' latitudes).
#'
#' @param lon Numeric vector of longitudes in decimal degrees,
#'   `abs(lon) <= 180`.
#' @param lat Numeric vector of latitudes in decimal degrees,
#'   `abs(lat) <= 90`.
#'
#' @return An integer vector of EPSG codes, the same length as `lon`.
#'
#' @details Fails closed via [cli::cli_abort()] on non-numeric, `NA`, `NaN`,
#'   `Inf`, mismatched lengths, or out-of-bounds coordinates.
#'
#' @export
#' @examples
#' clay_utm_epsg(c(-103.6583, 151.2093), c(19.2431, -33.8688))
clay_utm_epsg <- function(lon, lat) {
  if (!is.numeric(lon) || !is.numeric(lat)) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be numeric vectors.")
  }
  if (length(lon) != length(lat) || length(lon) < 1L) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be equal-length vectors (>= 1).")
  }
  if (anyNA(lon) || anyNA(lat) || any(!is.finite(lon)) || any(!is.finite(lat))) {
    cli::cli_abort(
      "{.arg lon} and {.arg lat} must not contain {.val NA}, {.val NaN}, or \\
       {.val Inf} values."
    )
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("{.arg lon} must satisfy {.code abs(lon) <= 180} degrees.")
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("{.arg lat} must satisfy {.code abs(lat) <= 90} degrees.")
  }
  if (any(lat < -80 | lat > 84)) {
    cli::cli_abort(
      "UTM zones are defined only for latitudes in [-80, 84] degrees (got {.val {lat[which(lat < -80 | lat > 84)[1L]]}})."
    )
  }

  zone <- pmin(as.integer(floor((lon + 180) / 6)) + 1L, 60L)
  base <- ifelse(lat < 0, 32700L, 32600L)
  as.integer(base + zone)
}

#' Map a Clay Sensor Name to a STAC Collection and Asset Keys
#'
#' Returns the STAC collection identifier, the ordered list of STAC asset keys
#' (aligned to the sensor's `band_order` in `inst/extdata/metadata.yaml`), and
#' the native ground sample distance for a supported Clay sensor.
#'
#' @param sensor Character scalar Clay sensor name, e.g. `"sentinel-2-l2a"`.
#'
#' @return A list with elements:
#'   * `collection` -- STAC collection id on Planetary Computer;
#'   * `assets` -- character vector of STAC asset keys, ordered to match
#'     `band_order`;
#'   * `bands` -- character vector of Clay band names in the same order;
#'   * `gsd` -- native ground sample distance (metres).
#'
#' @details Fails closed via [cli::cli_abort()] on unknown sensors, listing the
#'   supported collection names.
#'
#' @export
#' @examples
#' clay_stac_asset_map("sentinel-2-l2a")$assets
clay_stac_asset_map <- function(sensor = "sentinel-2-l2a") {
  if (!is.character(sensor) || length(sensor) != 1L || is.na(sensor)) {
    cli::cli_abort("{.arg sensor} must be a single character string.")
  }

  registry <- list(
    "sentinel-2-l2a" = list(
      collection = "sentinel-2-l2a",
      assets = c("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"),
      bands = c("blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"),
      gsd = 10
    ),
    "landsat-c2l2-sr" = list(
      collection = "landsat-c2-l2",
      assets = c("red", "green", "blue", "nir08", "swir16", "swir22"),
      bands = c("red", "green", "blue", "nir08", "swir16", "swir22"),
      gsd = 30
    ),
    "landsat-c2l1" = list(
      collection = "landsat-c2-l1",
      assets = c("red", "green", "blue", "nir08", "swir16", "swir22"),
      bands = c("red", "green", "blue", "nir08", "swir16", "swir22"),
      gsd = 30
    ),
    "naip" = list(
      collection = "naip",
      assets = "image",
      bands = c("red", "green", "blue", "nir"),
      gsd = 1
    ),
    "sentinel-1-rtc" = list(
      collection = "sentinel-1-rtc",
      assets = c("vv", "vh"),
      bands = c("vv", "vh"),
      gsd = 10
    )
  )

  if (!sensor %in% names(registry)) {
    cli::cli_abort(c(
      "Unsupported STAC collection for sensor {.val {sensor}}.",
      "i" = "STAC retrieval via {.fn clay_fetch_chip} supports: {.val {names(registry)}}.",
      "i" = "Other Clay sensors in {.fn clay_sensors} can be passed directly to {.fn clay_embed} as local {.cls SpatRaster}s."
    ))
  }

  registry[[sensor]]
}

#' Fetch a Single Spectral Chip from STAC
#'
#' Queries a STAC API (Microsoft Planetary Computer by default) for imagery at
#' a point, signs the asset URLs when required, and returns the requested bands
#' cropped and reprojected onto a target UTM grid of exact dimensions
#' `(chip_size, chip_size)` at resolution `gsd`.
#'
#' @param lon,lat Numeric scalars, WGS84 point location.
#' @param sensor Character scalar Clay sensor name (see [clay_stac_asset_map()]).
#' @param datetime Character scalar ISO-8601 datetime or interval, e.g.
#'   `"2024-01-01/2025-07-01"`.
#' @param max_cloud Numeric maximum acceptable `eo:cloud_cover` (percent).
#' @param chip_size Integer chip side length in pixels.
#' @param gsd Optional numeric output resolution in metres; defaults to the
#'   sensor's native resolution.
#' @param max_zero_frac Numeric. An item is accepted immediately when its
#'   zero/`NA` fraction is `<= max_zero_frac`.
#' @param hard_zero_frac Numeric. If no item satisfies `max_zero_frac`, the
#'   best item with a zero/`NA` fraction `<= hard_zero_frac` is returned.
#' @param stac_url Character scalar STAC API root URL.
#' @param sign_planetary_computer Logical; sign asset URLs via
#'   [rstac::items_sign_planetary_computer()] when `TRUE`.
#' @param cache_dir Optional character path; when supplied the returned chip is
#'   written to a uniquely keyed GeoTIFF inside `cache_dir` encoding the
#'   collection, item id, coordinates, GSD, and chip size.
#'
#' @return A `terra::SpatRaster` with one layer per sensor band
#'   (`length(spec$bands)`), carrying the attributes `item_id`, `datetime`,
#'   `cloud_cover`, `zero_frac`, `lonlat`, `gsd`, and `sensor`.
#'
#' @details Fails closed on invalid arguments, empty STAC responses, latitudes
#'   outside standard UTM `[-80, 84]` bounds, and items whose zero/`NA`
#'   fraction exceeds `hard_zero_frac`. Items lacking an `eo:cloud_cover`
#'   property (such as radar `sentinel-1-rtc`) are retained and sorted after
#'   items with explicit cloud cover percentages.
#'
#' @export
#' @examplesIf interactive() && requireNamespace("rstac", quietly = TRUE)
#' chip <- clay_fetch_chip(-103.6583, 19.2431, chip_size = 64L, gsd = 20)
clay_fetch_chip <- function(lon, lat, sensor = "sentinel-2-l2a",
                            datetime = "2024-01-01/2025-07-01",
                            max_cloud = 40, chip_size = 256L, gsd = NULL,
                            max_zero_frac = 0.05, hard_zero_frac = 0.50,
                            stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1",
                            sign_planetary_computer = TRUE,
                            cache_dir = NULL) {
  .clay_check_lonlat_scalar(lon, lat)

  if (!is.character(datetime) || length(datetime) != 1L || is.na(datetime) ||
    !nzchar(datetime)) {
    cli::cli_abort("{.arg datetime} must be a single non-empty ISO-8601 string.")
  }
  if (!is.numeric(max_cloud) || length(max_cloud) != 1L || !is.finite(max_cloud) ||
    max_cloud < 0) {
    cli::cli_abort("{.arg max_cloud} must be a single finite non-negative number.")
  }
  if (!is.numeric(chip_size) || length(chip_size) != 1L || !is.finite(chip_size) ||
    chip_size < 1 || chip_size != trunc(chip_size)) {
    cli::cli_abort("{.arg chip_size} must be a single positive whole integer.")
  }
  chip_size <- as.integer(chip_size)
  if (!is.numeric(max_zero_frac) || length(max_zero_frac) != 1L ||
    !is.finite(max_zero_frac) || max_zero_frac < 0 || max_zero_frac > 1) {
    cli::cli_abort("{.arg max_zero_frac} must be a finite number in {.val {0}}..{.val {1}}.")
  }
  if (!is.numeric(hard_zero_frac) || length(hard_zero_frac) != 1L ||
    !is.finite(hard_zero_frac) || hard_zero_frac < 0 || hard_zero_frac > 1) {
    cli::cli_abort("{.arg hard_zero_frac} must be a finite number in {.val {0}}..{.val {1}}.")
  }
  if (hard_zero_frac < max_zero_frac) {
    cli::cli_abort(
      "{.arg hard_zero_frac} ({.val {hard_zero_frac}}) must be \\
       >= {.arg max_zero_frac} ({.val {max_zero_frac}})."
    )
  }
  if (!is.character(stac_url) || length(stac_url) != 1L || is.na(stac_url) || !nzchar(stac_url)) {
    cli::cli_abort("{.arg stac_url} must be a single non-empty URL string.")
  }
  if (!is.logical(sign_planetary_computer) || length(sign_planetary_computer) != 1L ||
    is.na(sign_planetary_computer)) {
    cli::cli_abort("{.arg sign_planetary_computer} must be {.code TRUE} or {.code FALSE}.")
  }
  if (!is.null(cache_dir) &&
    (!is.character(cache_dir) || length(cache_dir) != 1L || is.na(cache_dir) || !nzchar(cache_dir))) {
    cli::cli_abort("{.arg cache_dir} must be a single non-empty path string or {.val NULL}.")
  }

  spec <- clay_stac_asset_map(sensor)
  gsd <- .clay_or(gsd, spec$gsd)
  if (!is.numeric(gsd) || length(gsd) != 1L || !is.finite(gsd) || gsd <= 0) {
    cli::cli_abort("{.arg gsd} must be a single positive finite number of metres.")
  }

  rlang::check_installed(
    "rstac",
    reason = "to query and sign STAC items via {rstac}."
  )

  # --- STAC search (with antimeridian split & bounded pagination) --------
  half_m <- chip_size * gsd / 2
  half_lat <- half_m / 110540
  half_lon <- half_m / (111320 * max(cos(lat * pi / 180), 1e-6))
  ymin_q <- max(lat - half_lat, -90)
  ymax_q <- min(lat + half_lat, 90)
  xmin_raw <- lon - half_lon
  xmax_raw <- lon + half_lon

  bboxes <- if (xmin_raw < -180) {
    list(c(xmin_raw + 360, ymin_q, 180, ymax_q), c(-180, ymin_q, min(xmax_raw, 180), ymax_q))
  } else if (xmax_raw > 180) {
    list(c(max(xmin_raw, -180), ymin_q, 180, ymax_q), c(-180, ymin_q, xmax_raw - 360, ymax_q))
  } else {
    list(c(xmin_raw, ymin_q, xmax_raw, ymax_q))
  }

  extract_clouds <- function(flist) {
    vapply(
      flist,
      function(f) {
        cc <- f$properties[["eo:cloud_cover"]]
        if (is.null(cc)) NA_real_ else as.numeric(cc)
      },
      numeric(1L)
    )
  }

  all_feats <- list()
  last_items <- NULL
  max_pages <- 3L
  exhausted_pages <- FALSE

  for (bb in bboxes) {
    page_items <- tryCatch(
      {
        req <- rstac::stac(stac_url)
        req <- rstac::stac_search(
          req,
          collections = spec$collection,
          bbox = bb,
          datetime = datetime,
          limit = 60L
        )
        rstac::post_request(req)
      },
      error = function(e) {
        cli::cli_abort(
          "STAC search request failed against {.url {stac_url}} for collection {.val {spec$collection}}.",
          parent = e
        )
      }
    )
    last_items <- page_items
    p_num <- 1L
    repeat {
      p_feats <- page_items$features
      if (!is.null(p_feats) && length(p_feats) > 0L) {
        all_feats <- c(all_feats, p_feats)
      }
      cur_clouds <- if (length(all_feats) > 0L) extract_clouds(all_feats) else numeric(0)
      has_good <- any(is.na(cur_clouds) | cur_clouds <= max_cloud)
      has_next <- tryCatch(
        any(vapply(page_items$links, function(lk) identical(lk$rel, "next"), logical(1L))),
        error = function(e) FALSE
      )
      if (has_good || !has_next) {
        break
      }
      if (p_num >= max_pages) {
        exhausted_pages <- TRUE
        break
      }
      next_items <- tryCatch(rstac::items_next(page_items), error = function(e) NULL)
      if (is.null(next_items) || length(next_items$features) == 0L) {
        break
      }
      page_items <- next_items
      last_items <- page_items
      p_num <- p_num + 1L
    }
  }

  if (length(all_feats) > 1L) {
    feat_ids <- vapply(all_feats, function(f) as.character(.clay_or(f$id, "")), character(1L))
    keep_u <- !duplicated(feat_ids) | !nzchar(feat_ids)
    all_feats <- all_feats[keep_u]
  }
  feats <- all_feats
  items <- last_items

  if (length(feats) == 0L) {
    cli::cli_abort(
      "STAC returned no items for collection {.val {spec$collection}} at \\
       ({.val {round(lon, 4)}}, {.val {round(lat, 4)}}) within {.val {datetime}}."
    )
  }

  clouds <- extract_clouds(feats)

  keep <- which(is.na(clouds) | clouds <= max_cloud)
  if (length(keep) == 0L) {
    if (isTRUE(exhausted_pages)) {
      cli::cli_abort(
        "No STAC items under {.arg max_cloud} = {.val {max_cloud}} within the first 3 STAC result pages \\
         (best cloud cover observed: {.val {if (all(is.na(clouds))) NA_real_ else round(min(clouds, na.rm = TRUE), 2)}})."
      )
    }
    cli::cli_abort(
      "No STAC items under {.arg max_cloud} = {.val {max_cloud}} \\
       (best cloud cover observed: {.val {if (all(is.na(clouds))) NA_real_ else round(min(clouds, na.rm = TRUE), 2)}})."
    )
  }
  keep <- keep[order(clouds[keep], na.last = TRUE)]
  feats <- feats[keep]
  clouds <- clouds[keep]

  # --- sign assets -------------------------------------------------------
  if (isTRUE(sign_planetary_computer)) {
    items$features <- feats
    items <- tryCatch(
      rstac::items_sign_planetary_computer(items),
      error = function(e) {
        cli::cli_abort(
          "Failed to sign Planetary Computer STAC assets via {.fn rstac::items_sign_planetary_computer}.",
          parent = e
        )
      }
    )
    feats <- items$features
  }

  # --- target UTM template ----------------------------------------------
  epsg <- clay_utm_epsg(lon, lat)
  pt <- terra::vect(
    data.frame(x = lon, y = lat),
    geom = c("x", "y"),
    crs = "EPSG:4326"
  )
  pt <- terra::project(pt, paste0("EPSG:", epsg))
  ctr <- terra::crds(pt)
  template <- terra::rast(
    ncols = chip_size, nrows = chip_size,
    xmin = ctr[1L] - half_m, xmax = ctr[1L] + half_m,
    ymin = ctr[2L] - half_m, ymax = ctr[2L] + half_m,
    crs = paste0("EPSG:", epsg)
  )

  # --- evaluate candidate items -----------------------------------------
  best <- NULL
  best_frac <- Inf
  best_i <- NA_integer_
  n_had_assets <- 0L
  n_read_ok <- 0L

  for (i in seq_along(feats)) {
    assets <- feats[[i]]$assets
    ok <- vapply(
      spec$assets,
      function(k) !is.null(assets[[k]]) && is.character(assets[[k]]$href) && nzchar(assets[[k]]$href),
      logical(1L)
    )
    if (!all(ok)) {
      next
    }
    n_had_assets <- n_had_assets + 1L

    stack <- tryCatch(
      {
        rasts <- lapply(spec$assets, function(k) {
          href <- assets[[k]]$href
          terra::rast(paste0("/vsicurl/", href))
        })
        proj <- lapply(rasts, function(r) terra::project(r, template, method = "bilinear"))
        terra::rast(proj)
      },
      error = function(e) NULL
    )
    if (is.null(stack) || terra::nlyr(stack) != length(spec$bands)) {
      next
    }
    n_read_ok <- n_read_ok + 1L

    vals <- terra::values(stack)
    zfrac <- mean(vals == 0 | is.na(vals))

    if (zfrac <= max_zero_frac) {
      best <- stack
      best_frac <- zfrac
      best_i <- i
      break
    }
    if (zfrac <= hard_zero_frac && zfrac < best_frac) {
      best <- stack
      best_frac <- zfrac
      best_i <- i
    }
  }

  if (is.null(best)) {
    if (n_had_assets == 0L) {
      cli::cli_abort(
        "No STAC candidate item contained all required band assets ({.val {spec$assets}}) \\
         at ({.val {round(lon, 4)}}, {.val {round(lat, 4)}})."
      )
    }
    if (n_read_ok == 0L) {
      cli::cli_abort(
        "Failed to read or reproject remote COG assets via GDAL /vsicurl/ for all \\
         {.val {n_had_assets}} candidate STAC item{?s} at ({.val {round(lon, 4)}}, {.val {round(lat, 4)}})."
      )
    }
    cli::cli_abort(
      "No STAC item satisfied {.arg hard_zero_frac} = {.val {hard_zero_frac}} \\
       at ({.val {round(lon, 4)}}, {.val {round(lat, 4)}})."
    )
  }

  names(best) <- spec$bands
  attr(best, "item_id") <- feats[[best_i]]$id
  attr(best, "datetime") <- feats[[best_i]]$properties[["datetime"]]
  attr(best, "cloud_cover") <- clouds[best_i]
  attr(best, "zero_frac") <- best_frac
  attr(best, "lonlat") <- c(lon, lat)
  attr(best, "gsd") <- as.numeric(gsd)
  attr(best, "sensor") <- sensor

  # --- optional cache ----------------------------------------------------
  if (!is.null(cache_dir)) {
    dir.create(cache_dir, showWarnings = FALSE, recursive = TRUE)
    raw_id <- as.character(.clay_or(feats[[best_i]]$id, "stac_item"))
    safe_id <- gsub("[^A-Za-z0-9._-]+", "_", basename(raw_id))
    if (!nzchar(safe_id) || safe_id %in% c(".", "..")) {
      safe_id <- "stac_item"
    }
    safe_col <- gsub("[^A-Za-z0-9._-]+", "_", spec$collection)
    cache_key <- sprintf(
      "%s_%s_lon%.5f_lat%.5f_gsd%s_s%d.tif",
      safe_col, safe_id, lon, lat, format(gsd, trim = TRUE, scientific = FALSE), chip_size
    )
    out_tif <- file.path(cache_dir, cache_key)
    terra::writeRaster(best, out_tif, overwrite = TRUE)
  }

  best
}

#' Fetch Spectral Chips for Multiple Points
#'
#' Batch wrapper around [clay_fetch_chip()] for a set of points given either as
#' an `sf` object or a `data.frame` with longitude/latitude columns.
#'
#' @param points An `sf` point object or `data.frame` in WGS84.
#' @param lon_col,lat_col Column names holding longitude/latitude when
#'   `points` is a `data.frame`.
#' @param id_col Optional column name with point identifiers (used as names of
#'   the result). Defaults to sequential ids.
#' @param ... Further arguments forwarded to [clay_fetch_chip()].
#'
#' @return A named `list` of `terra::SpatRaster` chips, one per input point.
#'
#' @export
#' @examplesIf interactive() && requireNamespace("rstac", quietly = TRUE)
#' pts <- data.frame(id = 1:2, lon = c(-103.65, -99.13), lat = c(19.24, 18.92))
#' chips <- clay_fetch_chips(pts, chip_size = 64L, gsd = 20)
clay_fetch_chips <- function(points, lon_col = "lon", lat_col = "lat",
                             id_col = NULL, ...) {
  if (inherits(points, "sf")) {
    rlang::check_installed("sf", reason = "to read `sf` point inputs.")
    if (nrow(points) < 1L) {
      cli::cli_abort("{.arg points} must contain at least one location.")
    }
    if (is.na(sf::st_crs(points))) {
      cli::cli_abort("{.arg points} must have a defined CRS (e.g. EPSG:4326).")
    }
    gtypes <- as.character(sf::st_geometry_type(points, by_geometry = TRUE))
    if (any(sf::st_is_empty(points)) || !all(gtypes == "POINT")) {
      cli::cli_abort("{.arg points} `sf` object must contain only non-empty {.val POINT} geometries.")
    }
    pts_wgs <- sf::st_transform(points, 4326)
    coords <- sf::st_coordinates(pts_wgs)
    lon <- coords[, 1L]
    lat <- coords[, 2L]
    ids <- if (!is.null(id_col) && id_col %in% names(points)) {
      as.character(points[[id_col]])
    } else {
      as.character(seq_len(nrow(points)))
    }
  } else {
    pts <- as.data.frame(points)
    if (!all(c(lon_col, lat_col) %in% names(pts))) {
      cli::cli_abort(
        "{.arg points} must contain columns {.val {lon_col}} and \\
         {.val {lat_col}} (or be an `sf` object)."
      )
    }
    lon <- pts[[lon_col]]
    lat <- pts[[lat_col]]
    ids <- if (!is.null(id_col) && id_col %in% names(pts)) {
      as.character(pts[[id_col]])
    } else {
      as.character(seq_len(nrow(pts)))
    }
  }

  if (length(lon) < 1L) {
    cli::cli_abort("{.arg points} must contain at least one location.")
  }

  out <- vector("list", length(lon))
  for (i in seq_along(lon)) {
    out[[i]] <- clay_fetch_chip(lon[i], lat[i], ...)
  }
  names(out) <- ids
  out
}
