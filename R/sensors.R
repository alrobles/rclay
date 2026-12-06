#' List Preconfigured 'Clay' v1.5 Satellite Sensors
#'
#' Returns a summary table of all satellite and aerial sensors bundled in
#' `inst/extdata/metadata.yaml` for 'Clay' v1.5 inference.
#'
#' @return A `data.frame` with columns:
#' \describe{
#'   \item{sensor}{Character sensor identifier (e.g. `"sentinel-2-l2a"`).}
#'   \item{n_bands}{Integer number of preconfigured spectral/polarimetric bands.}
#'   \item{gsd}{Numeric default Ground Sample Distance in metres per pixel.}
#'   \item{is_sar}{Logical flag; `TRUE` for Synthetic Aperture Radar (`"sentinel-1-rtc"`).}
#'   \item{bands}{Character comma-separated band names in canonical `band_order`.}
#' }
#' @export
#' @examples
#' clay_sensors()
clay_sensors <- function() {
  meta <- .clay_read_metadata_yaml()
  sensor_names <- names(meta)

  n_bands <- integer(length(sensor_names))
  gsd <- numeric(length(sensor_names))
  is_sar <- logical(length(sensor_names))
  bands_chr <- character(length(sensor_names))

  for (i in seq_along(sensor_names)) {
    nm <- sensor_names[[i]]
    entry <- meta[[nm]]
    bo <- as.character(unlist(entry$band_order, use.names = FALSE))
    n_bands[[i]] <- length(bo)
    gsd[[i]] <- as.numeric(entry$gsd)
    is_sar[[i]] <- identical(nm, "sentinel-1-rtc")
    bands_chr[[i]] <- paste(bo, collapse = ", ")
  }

  data.frame(
    sensor = sensor_names,
    n_bands = n_bands,
    gsd = gsd,
    is_sar = is_sar,
    bands = bands_chr,
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

#' Retrieve 'Clay' v1.5 Band Normalization and Wavelength Specification
#'
#' Reads `inst/extdata/metadata.yaml` for a preconfigured sensor, orders `mean`,
#' `std`, and `wavelength` strictly according to `band_order`, converts
#' `rgb_indices` to 1-based R indices, and optionally subsets/reorders bands for
#' Dynamic One-For-All ('DOFA') arbitrary band inference.
#'
#' @param sensor Scalar character sensor name (see [clay_sensors()]).
#' @param bands Optional band subset/reordering: either a character vector of
#'   band names (e.g. `c("red", "green", "blue", "nir")`) or a 1-based integer
#'   vector of band positions in canonical `band_order`.
#'
#' @return A named list containing:
#' \describe{
#'   \item{sensor}{Character sensor identifier.}
#'   \item{band_names}{Character vector of selected band names in order.}
#'   \item{band_order}{Alias of `band_names` for specification compatibility.}
#'   \item{n_bands}{Integer count of selected bands.}
#'   \item{gsd}{Numeric default Ground Sample Distance (m/px).}
#'   \item{mean}{Named numeric vector of band means.}
#'   \item{std}{Named numeric vector of band standard deviations.}
#'   \item{wavelength}{Named numeric vector of central wavelengths.}
#'   \item{is_sar}{Logical flag (`TRUE` only for `"sentinel-1-rtc"`).}
#'   \item{rgb_indices}{1-based integer vector of RGB display band indices (or
#'     `integer(0)` when unavailable, such as SAR or subsets omitting RGB).}
#' }
#' @export
#' @examples
#' clay_sensor_spec("sentinel-2-l2a")
#' clay_sensor_spec("sentinel-2-l2a", bands = c("red", "green", "blue", "nir"))
clay_sensor_spec <- function(sensor, bands = NULL) {
  meta <- .clay_read_metadata_yaml()
  valid_sensors <- names(meta)

  if (!is.character(sensor) || length(sensor) != 1L || is.na(sensor) || !nzchar(sensor)) {
    cli::cli_abort(c(
      "{.arg sensor} must be a non-empty character scalar.",
      "i" = "Valid sensors: {.val {valid_sensors}}."
    ))
  }

  if (!sensor %in% valid_sensors) {
    cli::cli_abort(c(
      "Unknown sensor {.val {sensor}}.",
      "i" = "Valid sensors from {.fn clay_sensors}: {.val {valid_sensors}}."
    ))
  }

  spec <- meta[[sensor]]
  full_order <- as.character(unlist(spec$band_order, use.names = FALSE))

  full_mean <- stats::setNames(
    vapply(full_order, function(b) as.numeric(spec$bands$mean[[b]]), numeric(1L)),
    full_order
  )
  full_std <- stats::setNames(
    vapply(full_order, function(b) as.numeric(spec$bands$std[[b]]), numeric(1L)),
    full_order
  )
  full_wave <- stats::setNames(
    vapply(full_order, function(b) as.numeric(spec$bands$wavelength[[b]]), numeric(1L)),
    full_order
  )

  raw_rgb <- if (is.null(spec$rgb_indices)) {
    integer(0)
  } else {
    as.integer(unlist(spec$rgb_indices, use.names = FALSE)) + 1L
  }

  if (is.null(bands)) {
    sel_idx <- seq_along(full_order)
  } else if (is.character(bands)) {
    if (length(bands) < 1L || anyNA(bands)) {
      cli::cli_abort("{.arg bands} must be a non-empty vector without {.val NA}.")
    }
    bad <- setdiff(bands, full_order)
    if (length(bad) > 0L) {
      cli::cli_abort(c(
        "{cli::qty(bad)}Unknown band{?s} {.val {bad}} for sensor {.val {sensor}}.",
        "i" = "Available bands: {.val {full_order}}."
      ))
    }
    if (anyDuplicated(bands) > 0L) {
      cli::cli_abort("{.arg bands} must not contain duplicate band names.")
    }
    sel_idx <- match(bands, full_order)
  } else if (is.numeric(bands) && is.null(dim(bands))) {
    if (length(bands) < 1L || !all(is.finite(bands)) || any(bands != trunc(bands))) {
      cli::cli_abort("{.arg bands} indices must be finite 1-based integers without {.val NA}.")
    }
    sel_idx <- as.integer(bands)
    if (any(sel_idx < 1L | sel_idx > length(full_order))) {
      cli::cli_abort(
        "{.arg bands} indices for {.val {sensor}} must lie in 1..{.val {length(full_order)}}."
      )
    }
    if (anyDuplicated(sel_idx) > 0L) {
      cli::cli_abort("{.arg bands} must not contain duplicate band indices.")
    }
  } else {
    cli::cli_abort(
      "{.arg bands} must be {.code NULL}, a character vector of band names, or 1-based integer indices."
    )
  }

  sel_names <- full_order[sel_idx]
  if (length(raw_rgb) == 0L) {
    rgb_out <- integer(0)
  } else if (is.null(bands)) {
    rgb_out <- raw_rgb
  } else {
    rgb_names <- full_order[raw_rgb]
    mapped <- match(rgb_names, sel_names)
    rgb_out <- if (anyNA(mapped)) integer(0) else as.integer(mapped)
  }

  list(
    sensor = sensor,
    band_names = sel_names,
    band_order = sel_names,
    n_bands = length(sel_names),
    gsd = as.numeric(spec$gsd),
    mean = full_mean[sel_idx],
    std = full_std[sel_idx],
    wavelength = full_wave[sel_idx],
    is_sar = identical(sensor, "sentinel-1-rtc"),
    rgb_indices = rgb_out
  )
}

.clay_read_metadata_yaml <- function() {
  if (exists("metadata_yaml", envir = .rclay_env, inherits = FALSE)) {
    return(get("metadata_yaml", envir = .rclay_env, inherits = FALSE))
  }
  path <- system.file("extdata", "metadata.yaml", package = "rclay")
  if (!nzchar(path) || !file.exists(path)) {
    cli::cli_abort("Could not locate {.file inst/extdata/metadata.yaml} in package {.pkg rclay}.")
  }
  parsed <- yaml::read_yaml(path)
  assign("metadata_yaml", parsed, envir = .rclay_env)
  parsed
}
