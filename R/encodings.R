#' 1D Sine-Cosine Wavelength Positional Encoding ('DOFA')
#'
#' Computes the 1D sinusoidal positional encoding of central sensor wavelengths
#' used by the 'Clay' v1.5 Dynamic One-For-All ('DOFA') hypernetwork. Matches
#' `claymodel.utils.posemb_sincos_1d` bit-for-bit: frequencies divide by
#' `(dim / 2 - 1)` (63 for `dim = 128`) and concatenate all `sin` channels
#' before all `cos` channels.
#'
#' @param waves Numeric vector or 1D `torch_tensor` of length `C` giving band
#'   wavelengths (in micrometres for optical sensors or centimetres for SAR, as
#'   defined in `metadata.yaml`).
#' @param dim Even positive integer feature dimension (default `128L`).
#' @param temperature Positive numeric frequency base (default `10000`).
#'
#' @return A contiguous `float32` `torch_tensor` of shape `(C, dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' s2 <- clay_sensor_spec("sentinel-2-l2a")
#' pe1d <- posemb_sincos_1d(s2$wavelength, dim = 128L)
#' pe1d$shape
posemb_sincos_1d <- function(waves, dim = 128L, temperature = 10000) {
  .clay_require_torch()

  if (!is.numeric(dim) || length(dim) != 1L || !is.finite(dim) ||
      dim != trunc(dim) || dim < 2 || (as.integer(dim) %% 2L) != 0L) {
    cli::cli_abort("{.arg dim} must be a positive even integer, got {.val {dim}}.")
  }
  dim <- as.integer(dim)

  if (!is.numeric(temperature) || length(temperature) != 1L ||
      !is.finite(temperature) || temperature <= 0) {
    cli::cli_abort("{.arg temperature} must be a positive finite number.")
  }
  temperature <- as.numeric(temperature)

  if (inherits(waves, "torch_tensor")) {
    if (waves$ndim != 1L || waves$numel() < 1L) {
      cli::cli_abort(
        "{.arg waves} tensor must be 1D and non-empty, got shape {.val {waves$shape}}."
      )
    }
    has_bad <- as.logical(
      (torch::torch_isnan(waves) | torch::torch_isinf(waves))$any()$item()
    )
    if (isTRUE(has_bad)) {
      cli::cli_abort("{.arg waves} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
    }
    dev <- waves$device
    waves_t <- waves$to(dtype = torch::torch_float())
  } else if (is.numeric(waves) && is.null(dim(waves))) {
    if (length(waves) < 1L) {
      cli::cli_abort("{.arg waves} must have length >= 1.")
    }
    if (!all(is.finite(waves))) {
      cli::cli_abort("{.arg waves} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
    }
    dev <- "cpu"
    waves_t <- torch::torch_tensor(as.numeric(waves), dtype = torch::torch_float(), device = dev)
  } else {
    cli::cli_abort("{.arg waves} must be a numeric vector or 1D {.cls torch_tensor}.")
  }

  half <- as.integer(dim %/% 2L)
  if (half == 1L) {
    omega <- torch::torch_zeros(1L, device = dev, dtype = torch::torch_float())
  } else {
    omega <- torch::torch_arange(
      start = 0,
      end = half - 1L,
      device = dev,
      dtype = torch::torch_float()
    ) / (half - 1L)
  }
  omega <- 1.0 / (temperature ^ omega)
  scaled <- waves_t$view(c(-1L, 1L)) * omega$unsqueeze(1L)
  torch::torch_cat(list(scaled$sin(), scaled$cos()), dim = 2L)$contiguous()
}

#' 2D Sine-Cosine Spatial Positional Encoding Scaled by GSD
#'
#' Computes the 2D sinusoidal positional encoding scaled by Ground Sample
#' Distance (`gsd`) for a grid of `(h, w)` patches. Matches
#' `claymodel.utils.posemb_sincos_2d_with_gsd` bit-for-bit, including the
#' `2 * omega / dim` frequency exponent, `(quarter - 1)` denominator, and
#' `[x.sin, x.cos, y.sin, y.cos]` channel ordering.
#'
#' @param h Positive integer patch grid height (`H / 8`).
#' @param w Positive integer patch grid width (`W / 8`).
#' @param dim Positive integer feature dimension divisible by 4 (default `1016L`).
#' @param gsd Positive numeric scalar or 1-element `torch_tensor` giving Ground
#'   Sample Distance in metres per pixel (default `10.0`).
#' @param temperature Positive numeric frequency base (default `10000`).
#' @param device Optional `'LibTorch'` device (e.g. `"cpu"`, `"cuda"`, `"mps"`).
#'   If `NULL`, inferred from `gsd` when `gsd` is a `torch_tensor`, otherwise
#'   `"cpu"`.
#'
#' @return A contiguous `float32` `torch_tensor` of shape `(h * w, dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe2d <- posemb_sincos_2d_with_gsd(h = 32L, w = 32L, dim = 1016L, gsd = 10.0)
#' pe2d$shape
posemb_sincos_2d_with_gsd <- function(h,
                                      w,
                                      dim = 1016L,
                                      gsd = 10.0,
                                      temperature = 10000,
                                      device = NULL) {
  .clay_require_torch()

  if (!is.numeric(h) || length(h) != 1L || !is.finite(h) || h != trunc(h) || h < 1) {
    cli::cli_abort("{.arg h} must be an integer >= 1, got {.val {h}}.")
  }
  if (!is.numeric(w) || length(w) != 1L || !is.finite(w) || w != trunc(w) || w < 1) {
    cli::cli_abort("{.arg w} must be an integer >= 1, got {.val {w}}.")
  }
  if (!is.numeric(dim) || length(dim) != 1L || !is.finite(dim) ||
      dim != trunc(dim) || dim < 4 || (as.integer(dim) %% 4L) != 0L) {
    cli::cli_abort("{.arg dim} must be a positive integer divisible by 4, got {.val {dim}}.")
  }
  if (!is.numeric(temperature) || length(temperature) != 1L ||
      !is.finite(temperature) || temperature <= 0) {
    cli::cli_abort("{.arg temperature} must be a positive finite number.")
  }

  h <- as.integer(h)
  w <- as.integer(w)
  dim <- as.integer(dim)
  temperature <- as.numeric(temperature)

  if (is.null(device)) {
    device <- if (inherits(gsd, "torch_tensor")) gsd$device else "cpu"
  }

  if (inherits(gsd, "torch_tensor")) {
    if (gsd$numel() != 1L) {
      cli::cli_abort(
        "{.arg gsd} tensor must have exactly 1 element, got {.val {gsd$numel()}}."
      )
    }
    gsd_scalar <- as.numeric(gsd$to(device = "cpu", dtype = torch::torch_float())$item())
    if (!is.finite(gsd_scalar) || gsd_scalar <= 0) {
      cli::cli_abort("{.arg gsd} must be finite and > 0, got {.val {gsd_scalar}}.")
    }
    gsd_val <- gsd$to(device = device, dtype = torch::torch_float())$view(-1L)[1]
  } else if (is.numeric(gsd) && length(gsd) == 1L) {
    if (!is.finite(gsd) || gsd <= 0) {
      cli::cli_abort("{.arg gsd} must be finite and > 0, got {.val {gsd}}.")
    }
    gsd_val <- as.numeric(gsd)
  } else {
    cli::cli_abort("{.arg gsd} must be a positive numeric scalar or 1-element {.cls torch_tensor}.")
  }

  gy <- torch::torch_arange(
    start = 0,
    end = h - 1L,
    device = device,
    dtype = torch::torch_float()
  )$unsqueeze(2L)$expand(c(h, w))$reshape(c(-1L, 1L))

  gx <- torch::torch_arange(
    start = 0,
    end = w - 1L,
    device = device,
    dtype = torch::torch_float()
  )$unsqueeze(1L)$expand(c(h, w))$reshape(c(-1L, 1L))

  quarter <- as.integer(dim %/% 4L)
  if (quarter == 1L) {
    omega <- torch::torch_zeros(1L, device = device, dtype = torch::torch_float())
  } else {
    omega <- torch::torch_arange(
      start = 0,
      end = quarter - 1L,
      device = device,
      dtype = torch::torch_float()
    ) / (quarter - 1L)
  }

  omega <- (1.0 / (temperature ^ (2.0 * omega / dim))) * (gsd_val / 1.0)
  omega <- omega$unsqueeze(1L)

  x_scaled <- gx * omega
  y_scaled <- gy * omega
  torch::torch_cat(
    list(x_scaled$sin(), x_scaled$cos(), y_scaled$sin(), y_scaled$cos()),
    dim = 2L
  )$contiguous()
}

#' Encode 'Clay' Temporal and Geographic Metadata Tensors
#'
#' Builds the `(B, 4)` temporal (`[sin(week), cos(week), sin(hour), cos(hour)]`)
#' and `(B, 4)` geographic (`[sin(lat), cos(lat), sin(lon), cos(lon)]`) tensors
#' expected by the 'Clay' v1.5 encoder. By default (`metadata = "none"`), both
#' tensors are zeroed out to match 'Clay' joint metadata dropout and prevent
#' sun-synchronous 'UTC' longitude leakage in ecological modelling.
#'
#' @param batch_size Positive integer batch size `B`.
#' @param datetime Optional `POSIXt` vector or ISO-8601 character vector of
#'   length `1` or `batch_size`. Required when `metadata = "full"`.
#' @param lonlat Optional geographic coordinates in WGS84 decimal degrees: a
#'   numeric vector `c(lon, lat)`, a 2-column matrix `(B, 2)` (`[, 1] = lon`,
#'   `[, 2] = lat`), or a `data.frame` containing `lon`/`lat` columns (or
#'   2 columns `(lon, lat)`). Length/row `1` is recycled to `batch_size`.
#'   Required when `metadata = "full"`.
#' @param metadata Either `"none"` (default; zeroes both `time` and `latlon`) or
#'   `"full"`.
#' @param device Target `'LibTorch'` device (default `"cpu"`).
#'
#' @return A named list with elements `time` and `latlon`, each a contiguous
#'   `float32` `torch_tensor` of shape `(batch_size, 4L)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' clay_encode_metadata(batch_size = 2L, metadata = "none")
#' clay_encode_metadata(
#'   batch_size = 1L,
#'   datetime = "2024-12-01T16:16:31.024000+00:00",
#'   lonlat = c(-84.41, 30.62),
#'   metadata = "full"
#' )
clay_encode_metadata <- function(batch_size,
                                 datetime = NULL,
                                 lonlat = NULL,
                                 metadata = c("none", "full"),
                                 device = "cpu") {
  .clay_require_torch()
  metadata <- rlang::arg_match(metadata)

  if (!is.numeric(batch_size) || length(batch_size) != 1L ||
      !is.finite(batch_size) || batch_size != trunc(batch_size) ||
      batch_size < 1) {
    cli::cli_abort("{.arg batch_size} must be an integer >= 1, got {.val {batch_size}}.")
  }
  batch_size <- as.integer(batch_size)

  if (identical(metadata, "none")) {
    return(list(
      time = torch::torch_zeros(c(batch_size, 4L), dtype = torch::torch_float(), device = device),
      latlon = torch::torch_zeros(c(batch_size, 4L), dtype = torch::torch_float(), device = device)
    ))
  }

  if (is.null(datetime)) {
    cli::cli_abort("{.arg datetime} is required when {.code metadata = \"full\"}.")
  }
  if (is.null(lonlat)) {
    cli::cli_abort("{.arg lonlat} is required when {.code metadata = \"full\"}.")
  }

  dt_utc <- .clay_parse_datetime_utc(datetime, batch_size = batch_size)
  coords <- .clay_parse_lonlat(lonlat, batch_size = batch_size)

  dt_lt <- as.POSIXlt(dt_utc, tz = "UTC")
  iso_week <- .clay_iso_week_utc(dt_lt)
  if (anyNA(iso_week)) {
    cli::cli_abort("Failed to compute ISO week from {.arg datetime}.")
  }

  week_rad <- iso_week * 2.0 * pi / 52.0
  hour_rad <- (as.numeric(dt_lt$hour) + as.numeric(dt_lt$min) / 60.0) * 2.0 * pi / 24.0

  time_mat <- cbind(sin(week_rad), cos(week_rad), sin(hour_rad), cos(hour_rad))
  storage.mode(time_mat) <- "double"

  la <- coords$lat * pi / 180.0
  lo <- coords$lon * pi / 180.0
  latlon_mat <- cbind(sin(la), cos(la), sin(lo), cos(lo))
  storage.mode(latlon_mat) <- "double"

  list(
    time = torch::torch_tensor(time_mat, dtype = torch::torch_float(), device = device)$contiguous(),
    latlon = torch::torch_tensor(latlon_mat, dtype = torch::torch_float(), device = device)$contiguous()
  )
}

.clay_require_torch <- function() {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  invisible(TRUE)
}

.clay_parse_datetime_utc <- function(datetime, batch_size) {
  if (inherits(datetime, "POSIXt")) {
    dt <- as.POSIXct(datetime)
    attr(dt, "tzone") <- "UTC"
    n <- length(dt)
    if (n < 1L) {
      cli::cli_abort("{.arg datetime} must have length 1 or {.val {batch_size}}.")
    }
    if (anyNA(dt) || !all(is.finite(as.numeric(dt)))) {
      cli::cli_abort("{.arg datetime} must not contain {.val NA} or non-finite timestamps.")
    }
  } else if (is.character(datetime)) {
    n <- length(datetime)
    if (n < 1L) {
      cli::cli_abort("{.arg datetime} must have length 1 or {.val {batch_size}}.")
    }
    if (anyNA(datetime)) {
      cli::cli_abort("{.arg datetime} must not contain {.val NA}.")
    }
    dt <- .clay_parse_iso8601_vec(datetime)
  } else {
    cli::cli_abort(
      "{.arg datetime} must be an ISO-8601 character vector or {.cls POSIXt} object."
    )
  }

  if (length(dt) == 1L && batch_size > 1L) {
    dt <- rep(dt, batch_size)
  } else if (length(dt) != batch_size) {
    cli::cli_abort(
      "{.arg datetime} must have length 1 or {.val {batch_size}}, got {.val {length(dt)}}."
    )
  }
  dt
}

.clay_parse_iso8601_vec <- function(x) {
  x_trim <- trimws(x)
  pattern <- paste0(
    "^([0-9]{4}-[0-9]{2}-[0-9]{2})",
    "(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2}(?:\\.[0-9]+)?))?",
    "(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
  )
  m <- regexec(pattern, x_trim, perl = TRUE)
  parts <- regmatches(x_trim, m)

  out_num <- numeric(length(x_trim))
  for (i in seq_along(x_trim)) {
    p <- parts[[i]]
    if (length(p) == 0L) {
      cli::cli_abort(
        "Invalid ISO-8601 {.arg datetime} string at index {.val {i}}: {.val {x[[i]]}}."
      )
    }
    ymd <- p[[2L]]
    hh <- if (nzchar(p[[3L]])) as.integer(p[[3L]]) else 0L
    mm <- if (nzchar(p[[4L]])) as.integer(p[[4L]]) else 0L
    ss_num <- if (nzchar(p[[5L]])) as.numeric(p[[5L]]) else 0.0
    tz_tok <- p[[6L]]

    if (hh > 23L || mm > 59L || !is.finite(ss_num) || ss_num < 0 || ss_num >= 60) {
      cli::cli_abort(
        "Out-of-range time component in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
      )
    }

    ss_whole <- as.integer(floor(ss_num))
    ss_frac <- ss_num - ss_whole
    ts_str <- sprintf("%s %02d:%02d:%02d", ymd, hh, mm, ss_whole)
    base_ct <- as.POSIXct(ts_str, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
    if (is.na(base_ct) || !identical(format(base_ct, "%Y-%m-%d", tz = "UTC"), ymd)) {
      cli::cli_abort(
        "Invalid calendar date in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
      )
    }

    offset_sec <- 0.0
    if (nzchar(tz_tok) && !identical(tz_tok, "Z")) {
      tz_clean <- sub(":", "", tz_tok, fixed = TRUE)
      sgn <- if (substr(tz_clean, 1L, 1L) == "-") -1.0 else 1.0
      tz_h <- as.integer(substr(tz_clean, 2L, 3L))
      tz_m <- as.integer(substr(tz_clean, 4L, 5L))
      if (tz_h > 23L || tz_m > 59L) {
        cli::cli_abort(
          "Invalid UTC offset in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
        )
      }
      offset_sec <- sgn * (tz_h * 3600.0 + tz_m * 60.0)
    }

    out_num[[i]] <- as.numeric(base_ct) + ss_frac - offset_sec
  }

  as.POSIXct(out_num, origin = "1970-01-01", tz = "UTC")
}

.clay_iso_week_utc <- function(dt_lt) {
  # Portable, pure-arithmetic ISO-8601 week number (1..53) in UTC
  # independent of platform C library strftime("%V") support.
  yr <- as.integer(dt_lt$year) + 1900L
  yday1 <- as.integer(dt_lt$yday) + 1L
  iso_dow <- ifelse(as.integer(dt_lt$wday) == 0L, 7L, as.integer(dt_lt$wday))
  wk <- as.integer(floor((yday1 - iso_dow + 10L) / 7))

  is_leap <- function(y) (y %% 4L == 0L) & ((y %% 100L != 0L) | (y %% 400L == 0L))
  weeks_in_year <- function(y) {
    jan1 <- as.POSIXlt(sprintf("%04d-01-01 00:00:00", y), tz = "UTC")
    jan1_dow <- ifelse(as.integer(jan1$wday) == 0L, 7L, as.integer(jan1$wday))
    ifelse(jan1_dow == 4L | (jan1_dow == 3L & is_leap(y)), 53L, 52L)
  }

  idx_prev <- which(wk < 1L)
  if (length(idx_prev) > 0L) {
    wk[idx_prev] <- weeks_in_year(yr[idx_prev] - 1L)
  }
  idx_53 <- which(wk == 53L)
  if (length(idx_53) > 0L) {
    max_wk <- weeks_in_year(yr[idx_53])
    wk[idx_53] <- ifelse(max_wk < 53L, 1L, 53L)
  }
  as.integer(wk)
}

.clay_parse_lonlat <- function(lonlat, batch_size, allow_recycle = TRUE) {
  if (is.data.frame(lonlat)) {
    nr <- nrow(lonlat)
    if (nr < 1L) {
      cli::cli_abort("{.arg lonlat} data.frame must have at least 1 row.")
    }
    nms <- names(lonlat)
    nms_low <- if (is.null(nms)) character(ncol(lonlat)) else tolower(nms)
    geo_lon <- which(nms_low %in% c("lon", "lng", "long", "longitude"))
    geo_lat <- which(nms_low %in% c("lat", "latitude"))
    xy_lon <- which(nms_low == "x")
    xy_lat <- which(nms_low == "y")

    if (length(geo_lon) > 1L || length(geo_lat) > 1L) {
      cli::cli_abort(
        "{.arg lonlat} data.frame has ambiguous multiple longitude or latitude columns."
      )
    } else if (length(geo_lon) == 1L && length(geo_lat) == 1L) {
      lon <- lonlat[[geo_lon]]
      lat <- lonlat[[geo_lat]]
    } else if (length(geo_lon) == 1L || length(geo_lat) == 1L) {
      cli::cli_abort(
        "{.arg lonlat} data.frame must provide both longitude and latitude columns when named."
      )
    } else if (length(xy_lon) > 1L || length(xy_lat) > 1L) {
      cli::cli_abort(
        "{.arg lonlat} data.frame has ambiguous multiple {.field x} or {.field y} columns."
      )
    } else if (length(xy_lon) == 1L && length(xy_lat) == 1L) {
      lon <- lonlat[[xy_lon]]
      lat <- lonlat[[xy_lat]]
    } else if (length(xy_lon) == 1L || length(xy_lat) == 1L) {
      cli::cli_abort(
        "{.arg lonlat} data.frame must provide both {.field x} and {.field y} columns when named."
      )
    } else if (ncol(lonlat) == 2L && all(!nzchar(nms_low))) {
      lon <- lonlat[[1L]]
      lat <- lonlat[[2L]]
    } else if (ncol(lonlat) == 2L && !any(nms_low %in% c("lat", "latitude", "y", "lon", "lng", "long", "longitude", "x"))) {
      lon <- lonlat[[1L]]
      lat <- lonlat[[2L]]
    } else {
      cli::cli_abort(
        "{.arg lonlat} data.frame must have {.field lon}/{.field lat} columns or 2 unambiguous numeric coordinate columns."
      )
    }
    if (is.factor(lon) || is.factor(lat) || !is.numeric(lon) || !is.numeric(lat)) {
      cli::cli_abort("{.arg lonlat} coordinates must be numeric (not factors or strings).")
    }
    if (isTRUE(allow_recycle) && nr == 1L && batch_size > 1L) {
      lon <- rep(as.numeric(lon), batch_size)
      lat <- rep(as.numeric(lat), batch_size)
    } else if (nr != batch_size) {
      cli::cli_abort(
        "{.arg lonlat} data.frame must have {.val {batch_size}} row{?s} (got {.val {nr}})."
      )
    } else {
      lon <- as.numeric(lon)
      lat <- as.numeric(lat)
    }
  } else if (is.matrix(lonlat)) {
    if (!is.numeric(lonlat) || ncol(lonlat) != 2L || nrow(lonlat) < 1L) {
      cli::cli_abort("{.arg lonlat} matrix must be a numeric 2-column matrix (lon, lat).")
    }
    cn <- if (is.null(colnames(lonlat))) character(0) else tolower(colnames(lonlat))
    if (length(cn) == 2L) {
      if (cn[1L] %in% c("lat", "latitude", "y") && cn[2L] %in% c("lon", "lng", "long", "longitude", "x")) {
        lon_col_idx <- 2L
        lat_col_idx <- 1L
      } else {
        lon_col_idx <- 1L
        lat_col_idx <- 2L
      }
    } else {
      lon_col_idx <- 1L
      lat_col_idx <- 2L
    }
    nr <- nrow(lonlat)
    if (isTRUE(allow_recycle) && nr == 1L && batch_size > 1L) {
      lon <- rep(as.numeric(lonlat[1L, lon_col_idx]), batch_size)
      lat <- rep(as.numeric(lonlat[1L, lat_col_idx]), batch_size)
    } else if (nr != batch_size) {
      cli::cli_abort(
        "{.arg lonlat} matrix must have {.val {batch_size}} row{?s} (got {.val {nr}})."
      )
    } else {
      lon <- as.numeric(lonlat[, lon_col_idx])
      lat <- as.numeric(lonlat[, lat_col_idx])
    }
  } else if (is.numeric(lonlat) && !is.factor(lonlat) && is.null(dim(lonlat))) {
    if (length(lonlat) != 2L) {
      cli::cli_abort(
        "Numeric vector {.arg lonlat} must have length 2 {.code c(lon, lat)}, got length {.val {length(lonlat)}}."
      )
    }
    if (!isTRUE(allow_recycle) && batch_size != 1L) {
      cli::cli_abort(
        "{.arg lonlat} must provide one row per observation ({.val {batch_size}} rows required)."
      )
    }
    lon <- rep(as.numeric(lonlat[[1L]]), batch_size)
    lat <- rep(as.numeric(lonlat[[2L]]), batch_size)
  } else {
    cli::cli_abort(
      "{.arg lonlat} must be a length-2 numeric vector {.code c(lon, lat)}, 2-column matrix, or {.cls data.frame}."
    )
  }

  if (!all(is.finite(lon)) || !all(is.finite(lat))) {
    cli::cli_abort("{.arg lonlat} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("Latitude values in {.arg lonlat} must lie within [-90, 90].")
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("Longitude values in {.arg lonlat} must lie within [-180, 180].")
  }

  list(lon = lon, lat = lat)
}
