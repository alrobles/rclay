# Internal helpers for Clay raster/tensor ingestion -------------------------

#' Infer the compute device of a Clay encoder
#'
#' @param model A `torch::nn_module` encoder (or any callable model object).
#' @return A device string (`"cpu"`, `"cuda"`, `"cuda:0"`, `"mps"`, ...).
#'   Falls back to `"cpu"` when the device cannot be inspected.
#' @noRd
.clay_model_device <- function(model) {
  device <- tryCatch({
    params <- model$parameters
    if (is.function(params)) params <- params()
    if (is.list(params) && length(params) > 0L) params[[1L]]$device else NULL
  }, error = function(e) NULL)
  if (is.null(device)) return("cpu")
  d <- tryCatch(as.character(device), error = function(e) NULL)
  if (is.null(d) || !nzchar(d)) "cpu" else d
}

#' Resolve patch size of a Clay encoder
#' @noRd
.clay_model_patch_size <- function(model) {
  ps <- tryCatch(model$patch_size, error = function(e) NULL)
  if (is.numeric(ps) && length(ps) == 1L && is.finite(ps) && ps >= 1 && ps == trunc(ps)) {
    as.integer(ps)
  } else {
    8L
  }
}

#' Extract the WGS84 centroid of a SpatRaster
#'
#' @param x A `terra::SpatRaster`.
#' @return A one-row `data.frame` with columns `lon`, `lat`, or `NULL` when
#'   the raster has no CRS or reprojection fails.
#' @noRd
.clay_centroid_wgs84 <- function(x) {
  crs_x <- tryCatch(terra::crs(x), error = function(e) "")
  if (length(crs_x) == 0L || is.na(crs_x) || !nzchar(crs_x)) {
    return(NULL)
  }
  e <- as.vector(terra::ext(x)) # xmin, xmax, ymin, ymax
  pt <- matrix(c(mean(e[1:2]), mean(e[3:4])), ncol = 2L)
  ll <- tryCatch({
    v <- terra::vect(pt, crs = crs_x)
    terra::crds(terra::project(v, "EPSG:4326"))
  }, error = function(err) NULL)
  if (is.null(ll) || nrow(ll) < 1L || !all(is.finite(ll[1, 1:2]))) return(NULL)
  lon_raw <- ll[1, 1]
  lat_raw <- ll[1, 2]
  if (abs(lat_raw) > 90) return(NULL)
  lon_w <- ((lon_raw + 180) %% 360) - 180
  if (lon_w == -180 && lon_raw > 0) lon_w <- 180
  data.frame(lon = lon_w, lat = lat_raw)
}

#' Normalize user-supplied lon/lat to a data.frame via canonical parser
#' @noRd
.clay_lonlat_df <- function(lonlat, B) {
  if (is.null(lonlat)) return(NULL)
  parsed <- .clay_parse_lonlat(lonlat, batch_size = as.integer(B), allow_recycle = TRUE)
  data.frame(lon = parsed$lon, lat = parsed$lat)
}

#' Build a custom sensor spec from explicit wavelengths
#'
#' @noRd
.clay_custom_spec <- function(wavelengths, bands, mean, std, gsd) {
  if (is.factor(wavelengths) || !is.numeric(wavelengths) || !is.null(dim(wavelengths))) {
    cli::cli_abort("{.arg wavelengths} must be a 1-D numeric vector of positive central wavelengths.")
  }
  raw_names <- names(wavelengths)
  wavelengths <- as.numeric(wavelengths)
  C <- length(wavelengths)
  if (C < 1L) {
    cli::cli_abort("{.arg wavelengths} must contain at least one band.")
  }
  if (!all(is.finite(wavelengths)) || !all(wavelengths > 0)) {
    cli::cli_abort("{.arg wavelengths} must be finite and strictly positive.")
  }
  if (is.null(mean) || is.null(std) || is.null(gsd)) {
    cli::cli_abort(c(
      "Custom sensor mode ({.arg wavelengths}) requires {.arg mean}, {.arg std} and {.arg gsd}.",
      "i" = "Provide vectors of length {C} matching the number of wavelengths."
    ))
  }
  if (is.factor(mean) || !is.numeric(mean) || is.factor(std) || !is.numeric(std) ||
      is.factor(gsd) || !is.numeric(gsd)) {
    cli::cli_abort("{.arg mean}, {.arg std}, and {.arg gsd} must be numeric.")
  }
  mean <- as.numeric(mean)
  std <- as.numeric(std)
  gsd <- as.numeric(gsd)
  if (length(mean) != C || length(std) != C) {
    cli::cli_abort(c(
      "{.arg mean} and {.arg std} must match the number of wavelengths.",
      "i" = "Got {length(wavelengths)} wavelengths, {length(mean)} mean values and {length(std)} std values."
    ))
  }
  if (length(gsd) < 1L || !all(is.finite(gsd)) || !all(gsd > 0)) {
    cli::cli_abort("{.arg gsd} must be finite and strictly positive (metres per pixel).")
  }
  if (length(gsd) == C) {
    if (!all(gsd == gsd[1L])) {
      cli::cli_abort("{.arg gsd} must be a scalar or constant across bands.")
    }
    gsd <- gsd[1L]
  } else if (length(gsd) != 1L) {
    cli::cli_abort("{.arg gsd} must be a scalar (metres per pixel).")
  }
  if (!all(is.finite(mean)) || !all(is.finite(std)) || !all(std > 0)) {
    cli::cli_abort(c(
      "Spectral parameters must be finite and {.arg std} strictly positive.",
      "i" = "Check {.arg wavelengths}, {.arg mean}, {.arg std} and {.arg gsd}."
    ))
  }
  if (!is.null(bands)) {
    if (!is.character(bands) || length(bands) != C || anyNA(bands) || !all(nzchar(bands))) {
      cli::cli_abort(
        "In custom {.arg wavelengths} mode, {.arg bands} must be {.code NULL} or a non-empty character vector of length {.val {C}}."
      )
    }
  }
  band_names <- raw_names
  if (is.null(band_names) || length(band_names) != C || anyNA(band_names) ||
      !all(nzchar(band_names))) {
    band_names <- if (!is.null(bands)) {
      bands
    } else {
      paste0("band_", seq_len(C))
    }
  }
  list(
    sensor = "custom",
    band_names = band_names,
    band_order = band_names,
    n_bands = C,
    gsd = gsd,
    mean = mean,
    std = std,
    wavelength = wavelengths,
    rgb_indices = integer(0),
    is_sar = FALSE
  )
}

#' Align or subset named SpatRaster layers to canonical sensor band order
#' @noRd
.clay_align_one_spatraster <- function(r, spec, full_order, has_bands_arg) {
  rn <- names(r)
  nl <- terra::nlyr(r)
  sel_names <- spec$band_names
  has_valid_names <- !is.null(rn) && length(rn) == nl &&
    !anyNA(rn) && all(nzchar(rn))
  if (has_valid_names && all(rn %in% full_order)) {
    if (anyDuplicated(rn) > 0L) {
      cli::cli_abort("Input {.cls SpatRaster} contains duplicate sensor band names: {.val {rn}}.")
    }
    missing_b <- setdiff(sel_names, rn)
    if (length(missing_b) > 0L) {
      cli::cli_abort(c(
        "Named {.cls SpatRaster} is missing required band{?s} {.val {missing_b}} for sensor {.val {spec$sensor}}.",
        "i" = "Raster layers: {.val {rn}}."
      ))
    }
    if (!identical(rn, sel_names)) {
      r <- r[[sel_names]]
    }
    return(r)
  }
  if (isTRUE(has_bands_arg) && nl == length(full_order) && nl != length(sel_names)) {
    idx <- match(sel_names, full_order)
    return(r[[idx]])
  }
  r
}

#' Convert a single terra::SpatRaster to a (1, C, H, W) float32 tensor
#'
#' @noRd
.clay_raster_to_bchw <- function(x, infer_lonlat = TRUE) {
  H <- terra::nrow(x)
  W <- terra::ncol(x)
  C <- terra::nlyr(x)
  vals <- terra::values(x, mat = TRUE)
  if (!is.matrix(vals)) vals <- as.matrix(vals)
  if (anyNA(vals)) {
    cli::cli_abort(c(
      "Input raster contains missing ({.code NA}) pixels.",
      "i" = "Clay fails closed on missing data; fill or mask nodata cells first."
    ))
  }
  if (!all(is.finite(vals))) {
    cli::cli_abort(c(
      "Input raster contains non-finite ({.code NaN}/{.code Inf}) pixels.",
      "i" = "Clay fails closed on non-finite data."
    ))
  }
  # terra::values(mat = TRUE) walks cells row-wise (top -> bottom, left ->
  # right), exactly like rasterio: view as (H, W, C) then permute to (C, H, W).
  pix <- torch::torch_tensor(vals, dtype = torch::torch_float())$view(c(H, W, C))$permute(c(3L, 1L, 2L))$unsqueeze(1L)$contiguous()
  ll <- if (isTRUE(infer_lonlat)) .clay_centroid_wgs84(x) else NULL
  list(pixels = pix, lonlat = ll)
}

#' Convert supported inputs to a (B, C, H, W) float32 CPU tensor
#'
#' @noRd
.clay_as_bchw <- function(x, infer_lonlat = TRUE) {
  if (inherits(x, "SpatRaster")) {
    return(.clay_raster_to_bchw(x, infer_lonlat = infer_lonlat))
  }
  if (is.list(x)) {
    if (length(x) == 0L ||
        !all(vapply(x, inherits, logical(1L), what = "SpatRaster"))) {
      cli::cli_abort(c(
        "Unsupported input type {.cls {class(x)[1]}}.",
        "i" = "Expected a {.cls terra::SpatRaster}, a list of {.cls SpatRaster}s,",
        "i" = "a numeric 3-D/4-D array, or a 3-D/4-D {.cls torch_tensor}."
      ))
    }
    rasters <- x
    dims <- vapply(rasters, function(r) {
      c(terra::nrow(r), terra::ncol(r), terra::nlyr(r))
    }, numeric(3L))
    if (any(dims != dims[, 1L])) {
      cli::cli_abort(c(
        "All rasters in the list must have identical dimensions (H, W, C).",
        "i" = "Found differing nrow/ncol/nlyr across list elements."
      ))
    }
    parts <- lapply(rasters, .clay_raster_to_bchw, infer_lonlat = infer_lonlat)
    pix <- torch::torch_cat(lapply(parts, `[[`, "pixels"), dim = 1L)
    if (!isTRUE(infer_lonlat)) {
      return(list(pixels = pix, lonlat = NULL))
    }
    ll_list <- lapply(parts, `[[`, "lonlat")
    is_null_ll <- vapply(ll_list, is.null, logical(1L))
    if (any(is_null_ll) && !all(is_null_ll)) {
      cli::cli_abort(c(
        "Cannot mix georeferenced and unreferenced {.cls SpatRaster} inputs in a list.",
        "i" = "Ensure every raster has a valid CRS or supply explicit {.arg lonlat}."
      ))
    }
    lonlat <- if (all(is_null_ll)) {
      NULL
    } else {
      do.call(rbind, ll_list)
    }
    return(list(pixels = pix, lonlat = lonlat))
  }
  if (is.array(x) && (is.numeric(x) || is.integer(x))) {
    nd <- length(dim(x))
    if (anyNA(x)) {
      cli::cli_abort("Input array contains {.code NA} values; Clay fails closed.")
    }
    if (!all(is.finite(x))) {
      cli::cli_abort("Input array contains {.code NaN}/{.code Inf} values; Clay fails closed.")
    }
    if (nd == 3L) {
      pix <- torch::torch_tensor(x, dtype = torch::torch_float())$unsqueeze(1L)$contiguous()
    } else if (nd == 4L) {
      pix <- torch::torch_tensor(x, dtype = torch::torch_float())$contiguous()
    } else {
      cli::cli_abort(c(
        "Numeric input must be a 3-D array {.code (C, H, W)} or 4-D array {.code (B, C, H, W)}.",
        "i" = "Got an array with {nd} dimensions."
      ))
    }
    return(list(pixels = pix, lonlat = NULL))
  }
  if (inherits(x, "torch_tensor")) {
    nd <- x$dim()
    if (nd == 3L) {
      pix <- x$unsqueeze(1L)
    } else if (nd == 4L) {
      pix <- x
    } else {
      cli::cli_abort(c(
        "Torch input must be 3-D {.code (C, H, W)} or 4-D {.code (B, C, H, W)}.",
        "i" = "Got a tensor with {nd} dimensions."
      ))
    }
    if (!isTRUE(torch::torch_isfinite(pix)$all()$item())) {
      cli::cli_abort("Input tensor contains {.code NA}/{.code NaN}/{.code Inf} values; Clay fails closed.")
    }
    pix <- pix$to(device = "cpu", dtype = torch::torch_float())$contiguous()
    return(list(pixels = pix, lonlat = NULL))
  }
  cli::cli_abort(c(
    "Unsupported input type {.cls {class(x)[1]}}.",
    "i" = "Expected a {.cls terra::SpatRaster}, a list of {.cls SpatRaster}s,",
    "i" = "a numeric 3-D/4-D array, or a 3-D/4-D {.cls torch_tensor}."
  ))
}

#' Convert a 2-D torch tensor to a numeric matrix
#'
#' @noRd
.clay_to_matrix <- function(t) {
  if (!inherits(t, "torch_tensor")) {
    if (is.matrix(t) && is.numeric(t)) return(t)
    cli::cli_abort("Cannot convert object of class {.cls {class(t)[1]}} to a matrix.")
  }
  t <- t$to(device = "cpu", dtype = torch::torch_float())$contiguous()
  m <- tryCatch(as.matrix(t), error = function(e) NULL)
  if (is.null(m) || !is.numeric(m)) {
    cli::cli_abort("Could not convert torch tensor to a numeric matrix.")
  }
  m
}

#' Extract the SHA-256 of the weights used by a model, if recorded
#'
#' @noRd
.clay_weights_sha256 <- function(model) {
  sha <- tryCatch(attr(model, "weights_sha256", exact = TRUE),
                 error = function(e) NULL)
  if (is.character(sha) && length(sha) == 1L && nzchar(sha)) return(sha)
  sha <- tryCatch(model$weights_sha256, error = function(e) NULL)
  if (is.character(sha) && length(sha) == 1L && nzchar(sha)) return(sha)
  NA_character_
}

#' Resolve patch grid (h, w) from model output or tensor dims
#'
#' @noRd
.clay_grid_hw <- function(grid_size, H, W, patch_size) {
  if (!is.null(grid_size)) {
    v <- tryCatch({
      if (inherits(grid_size, "torch_tensor")) {
        as.integer(as.numeric(as.matrix(grid_size)))
      } else {
        as.integer(grid_size)
      }
    }, error = function(e) NULL)
    if (!is.null(v) && length(v) >= 2L && all(v[1:2] > 0L)) {
      return(as.integer(v[1:2]))
    }
  }
  c(as.integer(H %/% patch_size), as.integer(W %/% patch_size))
}

#' Prepare Clay input tensors from rasters, arrays, or torch tensors
#'
#' Converts `x` into a normalized `(B, C, H, W)` float32 `torch` tensor plus
#' the wavelength (`waves`), ground sampling distance (`gsd`) and -- when `x`
#' is georeferenced -- WGS84 centroid coordinates needed by
#' `metadata = "full"` mode.
#'
#' Supported inputs:
#' * a single `terra::SpatRaster` `(H, W, C)`;
#' * a `list` of `terra::SpatRaster`s with identical `(H, W, C)`;
#' * a numeric `array` `(C, H, W)` or `(B, C, H, W)`;
#' * a `torch_tensor` `(C, H, W)` or `(B, C, H, W)`.
#'
#' `H` and `W` must be multiples of `patch_size` (default `8`, the Clay patch
#' size). Missing (`NA`/`NaN`) or infinite pixels abort with
#' [cli::cli_abort()] -- Clay fails closed and never imputes silently.
#'
#' Spectral parameters can come from a preconfigured `sensor` (resolved via
#' `clay_sensor_spec()`) or, when `wavelengths` is supplied, from explicit
#' `wavelengths`, `mean`, `std` and `gsd` vectors (custom sensor mode).
#'
#' For SAR sensors (`sentinel-1-rtc`) -- or whenever `input_scale = "linear"`
#' is requested -- linear radar intensity is converted to decibels,
#' `10 * log10(pmax(x, 1e-8))`, *before* per-band z-score normalization.
#' `input_scale = "db"` skips this transform.
#'
#' @param x Input raster(s), array, or tensor (see Details).
#' @param sensor Sensor name from the Clay metadata catalogue
#'   (e.g. `"sentinel-2-l2a"`, `"sentinel-1-rtc"`). Ignored when
#'   `wavelengths` is given.
#' @param bands Optional band subset passed to `clay_sensor_spec()`.
#' @param wavelengths Optional numeric vector of central wavelengths (custom
#'   sensor mode). When supplied, `mean`, `std` and `gsd` are required.
#' @param mean Per-band means for z-score normalization (custom mode).
#' @param std Per-band standard deviations for z-score normalization
#'   (custom mode; must be strictly positive).
#' @param gsd Ground sampling distance in metres (custom mode; scalar or
#'   constant across bands).
#' @param patch_size Patch edge length; `H` and `W` must be multiples of it.
#' @param input_scale Input intensity scale: `"auto"` (dB transform for SAR
#'   sensors only), `"linear"` (apply dB transform), or `"db"` (already in
#'   decibels; skip transform).
#' @param device Target device for the returned tensors (`"cpu"`, `"cuda"`,
#'   `"mps"`, ...). Conversion always happens on `"cpu"` first.
#'
#' @return A `list` with elements:
#'   * `pixels`: float32 `torch_tensor` `(B, C, H, W)`, z-score normalized,
#'     on `device`;
#'   * `waves`: float32 `torch_tensor` `(C,)` of wavelengths;
#'   * `gsd`: float32 `torch_tensor` scalar ground sampling distance;
#'   * `inferred_lonlat`: `NULL` or a `data.frame` `(B, 2)` with WGS84
#'     `lon`/`lat` centroids extracted from georeferenced rasters.
#'
#'   The resolved sensor specification is stored as the `"spec"` attribute.
#' @export
#' @examplesIf torch::torch_is_installed()
#' # Custom two-band sensor, 16x16 chips (multiple of patch_size = 8):
#' x <- array(runif(2 * 16 * 16), dim = c(2, 16, 16))
#' prep <- clay_prepare_tensor(
#'   x,
#'   wavelengths = c(0.56, 0.66),
#'   mean = c(0.1, 0.1), std = c(0.05, 0.05), gsd = 10
#' )
#' as.integer(prep$pixels$size()) # B=1, C=2, H=16, W=16
clay_prepare_tensor <- function(x,
                                sensor = "sentinel-2-l2a",
                                bands = NULL,
                                wavelengths = NULL,
                                mean = NULL,
                                std = NULL,
                                gsd = NULL,
                                patch_size = 8L,
                                input_scale = c("auto", "linear", "db"),
                                device = "cpu") {
  .clay_prepare_tensor_impl(
    x = x, sensor = sensor, bands = bands, wavelengths = wavelengths,
    mean = mean, std = std, gsd = gsd, patch_size = patch_size,
    input_scale = input_scale, device = device, infer_lonlat = TRUE
  )
}

.clay_prepare_tensor_impl <- function(x,
                                      sensor = "sentinel-2-l2a",
                                      bands = NULL,
                                      wavelengths = NULL,
                                      mean = NULL,
                                      std = NULL,
                                      gsd = NULL,
                                      patch_size = 8L,
                                      input_scale = c("auto", "linear", "db"),
                                      device = "cpu",
                                      infer_lonlat = TRUE) {
  .clay_require_torch()
  input_scale <- match.arg(input_scale)
  if (!is.numeric(patch_size) || length(patch_size) != 1L ||
      !is.finite(patch_size) || patch_size < 1 || patch_size != trunc(patch_size)) {
    cli::cli_abort("{.arg patch_size} must be a single positive whole integer.")
  }
  patch_size <- as.integer(patch_size)

  # Resolve spectral parameters -------------------------------------------
  if (!is.null(wavelengths)) {
    spec <- .clay_custom_spec(wavelengths, bands = bands, mean = mean,
                              std = std, gsd = gsd)
  } else {
    full_spec <- clay_sensor_spec(sensor, bands = NULL)
    spec <- if (is.null(bands)) full_spec else clay_sensor_spec(sensor, bands = bands)
    req_keys <- c("sensor", "mean", "std", "wavelength", "gsd", "is_sar")
    if (!is.list(spec) || !all(req_keys %in% names(spec))) {
      cli::cli_abort("Invalid sensor specification returned by {.fn clay_sensor_spec}.")
    }
    if (!is.logical(spec$is_sar) || length(spec$is_sar) != 1L || is.na(spec$is_sar)) {
      cli::cli_abort("Sensor specification {.field is_sar} must be {.code TRUE} or {.code FALSE}.")
    }
    for (nm in c("mean", "std", "wavelength")) {
      spec[[nm]] <- as.numeric(spec[[nm]])
    }
    if (!is.null(gsd)) {
      if (is.factor(gsd) || !is.numeric(gsd) || length(gsd) != 1L || !is.finite(gsd) || gsd <= 0) {
        cli::cli_abort("{.arg gsd} must be a single finite positive number (metres per pixel).")
      }
      spec$gsd <- as.numeric(gsd)
    } else if (inherits(x, "SpatRaster")) {
      g_attr <- attr(x, "gsd", exact = TRUE)
      if (is.numeric(g_attr) && length(g_attr) == 1L && is.finite(g_attr) && g_attr > 0) {
        spec$gsd <- as.numeric(g_attr)
      } else {
        spec$gsd <- as.numeric(spec$gsd)[1L]
      }
    } else if (is.list(x) && length(x) > 0L && all(vapply(x, inherits, logical(1L), what = "SpatRaster"))) {
      g_attrs <- lapply(x, attr, which = "gsd", exact = TRUE)
      has_g <- vapply(g_attrs, function(v) is.numeric(v) && length(v) == 1L && is.finite(v) && v > 0, logical(1L))
      if (any(has_g)) {
        if (!all(has_g) || length(unique(as.numeric(unlist(g_attrs)))) > 1L) {
          cli::cli_abort("All {.cls SpatRaster} chips in {.arg x} must share the same {.field gsd} attribute (or pass explicit {.arg gsd}).")
        }
        spec$gsd <- as.numeric(g_attrs[[1L]])
      } else {
        spec$gsd <- as.numeric(spec$gsd)[1L]
      }
    } else {
      spec$gsd <- as.numeric(spec$gsd)[1L]
    }

    if (length(spec$wavelength) < 1L ||
        length(spec$mean) != length(spec$wavelength) ||
        length(spec$std) != length(spec$wavelength)) {
      cli::cli_abort(c(
        "Sensor {.val {spec$sensor}} has inconsistent spectral vectors.",
        "i" = "mean/std/wavelength lengths must all match the band count."
      ))
    }
    if (!all(is.finite(spec$mean)) || !all(is.finite(spec$std)) ||
        !all(spec$std > 0) || !all(is.finite(spec$wavelength)) ||
        !all(spec$wavelength > 0) || !is.finite(spec$gsd) || spec$gsd <= 0) {
      cli::cli_abort(c(
        "Sensor {.val {spec$sensor}} spectral parameters must be finite",
        "and {.arg std}, {.arg wavelength}, and {.arg gsd} strictly positive."
      ))
    }

    # Align or subset named SpatRaster layers in preconfigured sensor mode
    if (inherits(x, "SpatRaster")) {
      x <- .clay_align_one_spatraster(x, spec, full_spec$band_names, !is.null(bands))
    } else if (is.list(x) && length(x) > 0L &&
               all(vapply(x, inherits, logical(1L), what = "SpatRaster"))) {
      x <- lapply(x, .clay_align_one_spatraster,
                  spec = spec, full_order = full_spec$band_names, has_bands_arg = !is.null(bands))
    }
  }
  C_spec <- length(spec$wavelength)

  # Convert input to (B, C, H, W) float32 CPU tensor ------------------------
  conv <- .clay_as_bchw(x, infer_lonlat = infer_lonlat)
  pixels <- conv$pixels
  lonlat <- conv$lonlat

  B <- pixels$size(1L)
  if (B < 1L) {
    cli::cli_abort("Batch size must be >= 1.")
  }
  C <- pixels$size(2L)
  H <- pixels$size(3L)
  W <- pixels$size(4L)

  if (C != C_spec) {
    cli::cli_abort(c(
      "Band count mismatch: input has {C} band(s) but sensor",
      "{.val {spec$sensor}} expects {C_spec}.",
      "i" = "Use {.arg bands} to subset bands or supply custom {.arg wavelengths}."
    ))
  }
  if (H < patch_size || W < patch_size ||
      H %% patch_size != 0L || W %% patch_size != 0L) {
    cli::cli_abort(c(
      "Input dimensions must be >= {.val {patch_size}} and multiples of it.",
      "i" = "Got H = {H}, W = {W}; nearest valid size: H = {ceiling(H / patch_size) * patch_size}, W = {ceiling(W / patch_size) * patch_size}."
    ))
  }

  # SAR linear intensity -> decibels (before z-score) ----------------------
  is_sar <- isTRUE(spec$is_sar)
  do_db <- (is_sar || identical(input_scale, "linear")) &&
    !identical(input_scale, "db")
  if (do_db) {
    if (is_sar && identical(input_scale, "auto") &&
        isTRUE((pixels < 0)$any()$item())) {
      cli::cli_warn(c(
        "Negative pixel values detected for SAR sensor {.val {spec$sensor}} with {.code input_scale = \"auto\"}.",
        "i" = "If backscatter values are already in decibels (dB), pass {.code input_scale = \"db\"} to avoid clamping at 1e-8."
      ))
    }
    pixels <- 10.0 * torch::torch_log10(torch::torch_clamp(pixels, min = 1e-8))
  }

  # Per-band z-score --------------------------------------------------------
  mean_t <- torch::torch_tensor(spec$mean, dtype = torch::torch_float())$view(c(1L, C, 1L, 1L))
  std_t <- torch::torch_tensor(spec$std, dtype = torch::torch_float())$view(c(1L, C, 1L, 1L))
  pixels <- (pixels - mean_t) / std_t

  waves_t <- torch::torch_tensor(spec$wavelength, dtype = torch::torch_float())
  gsd_t <- torch::torch_tensor(spec$gsd, dtype = torch::torch_float())

  if (!isTRUE(torch::torch_isfinite(pixels)$all()$item()) ||
      !isTRUE(torch::torch_isfinite(waves_t)$all()$item()) ||
      !isTRUE(torch::torch_isfinite(gsd_t)$all()$item())) {
    cli::cli_abort(
      "Normalized float32 tensors contain non-finite values (check input scale or extreme {.arg mean}/{.arg std}/{.arg gsd} values)."
    )
  }

  # Move to target device ---------------------------------------------------
  device <- as.character(device)[1L]
  pixels <- pixels$to(device = device)
  waves_t <- waves_t$to(device = device)
  gsd_t <- gsd_t$to(device = device)

  out <- list(
    pixels = pixels,
    waves = waves_t,
    gsd = gsd_t,
    inferred_lonlat = lonlat
  )
  attr(out, "spec") <- spec
  out
}

#' Extract Clay Embeddings from Raster Chips
#'
#' Runs a Clay v1.5 encoder over one or more image chips and returns pooled
#' `[CLS]` and/or mean-pooled patch embeddings as a `"clay_embeddings"`
#' object. Inference runs under `torch::with_no_grad()` and is chunked by
#' `batch_size` to bound memory.
#'
#' @inheritParams clay_prepare_tensor
#' @param model A Clay encoder `torch::nn_module` (e.g. from
#'   `clay_load_encoder()`) called as
#'   `model(pixels, waves, gsd, time = time, latlon = latlon)`.
#' @param pooling Poolings to compute: `"mean"`, `"cls"`, or both
#'   (default). At least one is required.
#' @param metadata Metadata mode: `"none"` (default; zeroes `time` and
#'   `latlon`, avoiding sun-synchronous longitude leakage) or `"full"`.
#' @param datetime Optional acquisition datetime(s) used when
#'   `metadata = "full"` (passed through to `clay_encode_metadata()`).
#' @param lonlat Optional WGS84 coordinates `(B, 2)` used when
#'   `metadata = "full"`. When `NULL`, centroids are inferred automatically
#'   from georeferenced `terra::SpatRaster` inputs.
#' @param batch_size Number of chips per forward pass.
#' @param ids Optional vector of length `B` identifying each chip.
#'
#' @return An object of class `"clay_embeddings"` (see [new_clay_embeddings()]).
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- clay_synthetic_encoder()
#' x <- array(runif(2 * 4 * 16 * 16), dim = c(2, 4, 16, 16))
#' emb <- clay_embed(
#'   x, model = mini,
#'   sensor = "sentinel-2-l2a",
#'   bands = c("blue", "green", "red", "nir")
#' )
#' dim(emb)
clay_embed <- function(x,
                       model,
                       sensor = "sentinel-2-l2a",
                       bands = NULL,
                       wavelengths = NULL,
                       mean = NULL,
                       std = NULL,
                       gsd = NULL,
                       pooling = c("mean", "cls"),
                       metadata = c("none", "full"),
                       datetime = NULL,
                       lonlat = NULL,
                       batch_size = 16L,
                       input_scale = c("auto", "linear", "db"),
                       ids = NULL) {
  .clay_require_torch()
  pooling <- unique(as.character(pooling))
  if (length(pooling) == 0L || !all(pooling %in% c("mean", "cls"))) {
    cli::cli_abort("{.arg pooling} must contain {.val mean} and/or {.val cls}.")
  }
  metadata <- match.arg(metadata)
  input_scale <- match.arg(input_scale)
  if (!is.numeric(batch_size) || length(batch_size) != 1L ||
      !is.finite(batch_size) || batch_size < 1 || batch_size != trunc(batch_size)) {
    cli::cli_abort("{.arg batch_size} must be a single positive whole integer.")
  }
  batch_size <- as.integer(batch_size)
  if (is.null(model)) {
    cli::cli_abort("{.arg model} must be a Clay encoder ({.cls nn_module}).")
  }

  device <- .clay_model_device(model)
  ps <- .clay_model_patch_size(model)
  need_inferred_ll <- identical(metadata, "full") && is.null(lonlat)
  prep <- .clay_prepare_tensor_impl(
    x, sensor = sensor, bands = bands, wavelengths = wavelengths,
    mean = mean, std = std, gsd = gsd, patch_size = ps,
    input_scale = input_scale, device = device,
    infer_lonlat = need_inferred_ll
  )

  pixels <- prep$pixels
  waves <- prep$waves
  gsd_t <- prep$gsd
  spec <- attr(prep, "spec")
  B <- pixels$size(1L)

  if (is.null(ids)) {
    ids <- seq_len(B)
  } else if (length(ids) != B) {
    cli::cli_abort(c(
      "{.arg ids} must have one entry per chip.",
      "i" = "Expected {B} ids, got {length(ids)}."
    ))
  }

  ll <- if (!is.null(lonlat)) {
    .clay_lonlat_df(lonlat, B)
  } else {
    prep$inferred_lonlat
  }
  meta <- clay_encode_metadata(
    B, datetime = datetime, lonlat = ll,
    metadata = metadata, device = device
  )
  if (!inherits(meta$time, "torch_tensor") || meta$time$dim() != 2L ||
      meta$time$size(1L) != B || meta$time$size(2L) != 4L ||
      !inherits(meta$latlon, "torch_tensor") || meta$latlon$dim() != 2L ||
      meta$latlon$size(1L) != B || meta$latlon$size(2L) != 4L) {
    cli::cli_abort("Encoded metadata tensors must have shape {.val (B, 4)}.")
  }

  want_cls <- "cls" %in% pooling
  want_mean <- "mean" %in% pooling
  cls_chunks <- list()
  mean_chunks <- list()

  torch::with_no_grad({
    for (start in seq(1L, B, by = batch_size)) {
      len <- min(batch_size, B - start + 1L)
      pix_chunk <- pixels$narrow(1L, start, len)
      t_chunk <- meta$time$narrow(1L, start, len)
      ll_chunk <- meta$latlon$narrow(1L, start, len)
      out <- model(pix_chunk, waves, gsd_t, time = t_chunk, latlon = ll_chunk)
      if (want_cls) {
        cl <- out$cls
        if (is.null(cl) && !is.null(out$tokens) && out$tokens$size(2L) >= 1L) {
          cl <- out$tokens$narrow(2L, 1L, 1L)$squeeze(2L)
        }
        if (is.null(cl)) {
          cli::cli_abort("Model output lacks both {.arg cls} and {.arg tokens}.")
        }
        cls_chunks[[length(cls_chunks) + 1L]] <- cl
      }
      if (want_mean) {
        mn <- out$mean
        if (is.null(mn) && !is.null(out$tokens)) {
          n_seq <- out$tokens$size(2L)
          mn <- torch::torch_mean(
            out$tokens$narrow(2L, 2L, n_seq - 1L), dim = 2L
          )
        }
        if (is.null(mn)) {
          cli::cli_abort("Model output lacks both {.arg mean} and patch {.arg tokens}.")
        }
        mean_chunks[[length(mean_chunks) + 1L]] <- mn
      }
    }
  })

  emb_cls <- if (want_cls) {
    .clay_to_matrix(torch::torch_cat(cls_chunks, dim = 1L))
  } else {
    NULL
  }
  emb_mean <- if (want_mean) {
    .clay_to_matrix(torch::torch_cat(mean_chunks, dim = 1L))
  } else {
    NULL
  }

  new_clay_embeddings(
    emb_mean = emb_mean,
    emb_cls = emb_cls,
    ids = ids,
    sensor = spec$sensor,
    gsd = spec$gsd,
    metadata_mode = metadata,
    weights_sha256 = .clay_weights_sha256(model)
  )
}

#' Extract Dense Patch Embeddings as a Raster
#'
#' Runs a Clay encoder on a single chip and returns the per-patch token
#' embeddings `(L, D)` -- where `L = (H/8) * (W/8)` in row-major spatial order --
#' as a `terra::SpatRaster` aligned to the input extent and CRS. This produces
#' a dense embedding surface at patch resolution without collapsing to
#' `[CLS]`/mean poolings.
#'
#' @inheritParams clay_embed
#' @param n_pcs Optional number of principal components. When supplied, the
#'   `(L, D)` patch matrix is reduced via `stats::prcomp()` (centered, not
#'   scaled) and the output raster has `n_pcs` layers named
#'   `clay_pc_01`, `clay_pc_02`, ...; otherwise it has `D` layers named
#'   `clay_dim_0001`, `clay_dim_0002`, ...
#'
#' @return A `terra::SpatRaster` with `nrows = H/8`, `ncols = W/8` and one
#'   layer per embedding dimension (or PC), sharing the input's extent and
#'   CRS. For non-`SpatRaster` inputs the output uses a neutral local grid
#'   (`xmin = 0`, `xmax = W/8`, `ymin = 0`, `ymax = H/8`) with no CRS.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- clay_synthetic_encoder()
#' r <- terra::rast(nrows = 16, ncols = 16, nlyr = 4, vals = runif(16 * 16 * 4))
#' pr <- clay_embed_patches(
#'   r, model = mini,
#'   sensor = "sentinel-2-l2a",
#'   bands = c("blue", "green", "red", "nir"),
#'   n_pcs = 2L
#' )
#' pr
clay_embed_patches <- function(x,
                               model,
                               sensor = "sentinel-2-l2a",
                               bands = NULL,
                               wavelengths = NULL,
                               mean = NULL,
                               std = NULL,
                               gsd = NULL,
                               n_pcs = NULL,
                               metadata = c("none", "full"),
                               datetime = NULL,
                               lonlat = NULL,
                               input_scale = c("auto", "linear", "db")) {
  .clay_require_torch()
  metadata <- match.arg(metadata)
  input_scale <- match.arg(input_scale)
  if (!is.null(n_pcs)) {
    if (!is.numeric(n_pcs) || length(n_pcs) != 1L ||
        !is.finite(n_pcs) || n_pcs < 1 || n_pcs != trunc(n_pcs)) {
      cli::cli_abort("{.arg n_pcs} must be a single positive whole integer.")
    }
    n_pcs <- as.integer(n_pcs)
  }
  if (is.null(model)) {
    cli::cli_abort("{.arg model} must be a Clay encoder ({.cls nn_module}).")
  }

  if (is.list(x) && length(x) == 1L && inherits(x[[1L]], "SpatRaster")) {
    x <- x[[1L]]
  }
  device <- .clay_model_device(model)
  ps <- .clay_model_patch_size(model)
  need_inferred_ll <- identical(metadata, "full") && is.null(lonlat)
  prep <- .clay_prepare_tensor_impl(
    x, sensor = sensor, bands = bands, wavelengths = wavelengths,
    mean = mean, std = std, gsd = gsd, patch_size = ps,
    input_scale = input_scale, device = device,
    infer_lonlat = need_inferred_ll
  )
  pixels <- prep$pixels
  if (pixels$size(1L) != 1L) {
    cli::cli_abort(c(
      "{.fun clay_embed_patches} expects a single chip (B = 1).",
      "i" = "Use {.fun clay_embed} for batched inputs."
    ))
  }

  ll <- if (!is.null(lonlat)) {
    .clay_lonlat_df(lonlat, 1L)
  } else {
    prep$inferred_lonlat
  }
  meta <- clay_encode_metadata(
    1L, datetime = datetime, lonlat = ll,
    metadata = metadata, device = device
  )

  out <- torch::with_no_grad(
    model(pixels, prep$waves, prep$gsd, time = meta$time, latlon = meta$latlon)
  )

  tokens <- out$tokens
  if (!inherits(tokens, "torch_tensor") || tokens$dim() != 3L || tokens$size(2L) < 2L) {
    cli::cli_abort("Model output {.field tokens} must be a 3-D tensor of shape {.val (1, 1 + L, D)} with {.code L >= 1}.")
  }
  n_seq <- tokens$size(2L)
  patch_tokens <- tokens$narrow(2L, 2L, n_seq - 1L)$squeeze(1L)
  patch_mat <- .clay_to_matrix(patch_tokens)

  hws <- .clay_grid_hw(out$grid_size, pixels$size(3L), pixels$size(4L), ps)
  h <- hws[1L]
  w <- hws[2L]
  if (nrow(patch_mat) != h * w) {
    cli::cli_abort(c(
      "Patch token count does not match the model grid size.",
      "i" = "Got {nrow(patch_mat)} patch tokens for a {h} x {w} grid ({h * w} expected)."
    ))
  }

  if (!is.null(n_pcs)) {
    if (nrow(patch_mat) < 2L) {
      cli::cli_abort(c(
        "PCA requires at least 2 patch tokens.",
        "i" = "Got {nrow(patch_mat)}; use a larger input raster."
      ))
    }
    pca <- stats::prcomp(patch_mat, center = TRUE, scale. = FALSE)
    nz_rank <- sum(pca$sdev > 1e-12)
    max_pcs <- min(nrow(patch_mat) - 1L, ncol(pca$x), nz_rank)
    if (max_pcs < 1L) {
      cli::cli_abort("Patch tokens have zero variance across spatial patches; cannot compute PCA.")
    }
    if (n_pcs > max_pcs) {
      cli::cli_abort(c(
        "{.arg n_pcs} exceeds the number of non-degenerate principal components.",
        "i" = "Maximum usable is {max_pcs} for a {nrow(patch_mat)} x {ncol(patch_mat)} patch matrix."
      ))
    }
    patch_mat <- pca$x[, seq_len(n_pcs), drop = FALSE]
    layer_names <- paste0("clay_pc_", sprintf("%02d", seq_len(n_pcs)))
  } else {
    layer_names <- paste0("clay_dim_", sprintf("%04d", seq_len(ncol(patch_mat))))
  }

  r_out <- terra::rast(nrows = h, ncols = w, nlyr = ncol(patch_mat))
  if (inherits(x, "SpatRaster")) {
    terra::ext(r_out) <- terra::ext(x)
    cx <- terra::crs(x)
    terra::crs(r_out) <- if (length(cx) == 0L || is.na(cx)) "" else cx
  } else {
    terra::ext(r_out) <- c(0, w, 0, h)
    terra::crs(r_out) <- ""
  }
  # terra::values<- expects (ncell, nlyr) in row-major cell order, which is
  # exactly Clay's (h, w) patch order (w varies fastest).
  terra::values(r_out) <- patch_mat
  names(r_out) <- layer_names
  r_out
}
