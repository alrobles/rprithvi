#' List Preconfigured 'Prithvi-EO-2.0' Satellite Sensor Specifications
#'
#' Returns a summary table of all 6-band Harmonized Landsat Sentinel-2 ('HLS')
#' and compatible surface-reflectance platforms bundled in
#' `inst/extdata/metadata.yaml`.
#'
#' @return A `data.frame` with columns `sensor`, `stac_collection`, `n_bands`,
#'   `gsd`, `nodata`, `bands`, `stac_assets`, and `description`.
#' @export
#' @examples
#' prithvi_sensors()
prithvi_sensors <- function() {
  meta <- .prithvi_read_metadata_yaml()
  nms <- names(meta)

  stac_col <- character(length(nms))
  n_bands <- integer(length(nms))
  gsd <- numeric(length(nms))
  nodata <- numeric(length(nms))
  bands_chr <- character(length(nms))
  assets_chr <- character(length(nms))
  desc_chr <- character(length(nms))

  for (i in seq_along(nms)) {
    entry <- meta[[nms[[i]]]]
    bo <- as.character(unlist(entry$band_order, use.names = FALSE))
    sa <- as.character(unlist(entry$stac_assets, use.names = FALSE))
    stac_col[[i]] <- as.character(entry$stac_collection)
    n_bands[[i]] <- length(bo)
    gsd[[i]] <- as.numeric(entry$gsd)
    nodata[[i]] <- as.numeric(entry$nodata)
    bands_chr[[i]] <- paste(bo, collapse = ", ")
    assets_chr[[i]] <- paste(sa, collapse = ", ")
    desc_chr[[i]] <- as.character(entry$description)
  }

  data.frame(
    sensor = nms,
    stac_collection = stac_col,
    n_bands = n_bands,
    gsd = gsd,
    nodata = nodata,
    bands = bands_chr,
    stac_assets = assets_chr,
    description = desc_chr,
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

#' Retrieve 'Prithvi-EO-2.0' 6-Band HLS Normalization Specification
#'
#' Reads `inst/extdata/metadata.yaml` for a preconfigured 6-band sensor
#' (`"hls2-s30"`, `"hls2-l30"`, `"sentinel-2-l2a"`, or `"landsat-c2l2-sr"`),
#' returning canonical band order, STAC asset codes, HLS V2 reflectance `mean`
#' and `std` vectors, central wavelengths, and 1-based RGB display indices.
#'
#' @param sensor Scalar character sensor identifier (default `"hls2-s30"`; see
#'   [prithvi_sensors()]).
#'
#' @return A named list with `sensor`, `description`, `stac_collection`,
#'   `band_names`, `band_order`, `stac_assets`, `n_bands`, `gsd`, `nodata`,
#'   `scale_factor`, `add_offset`, `mean`, `std`, `wavelength`, and
#'   `rgb_indices`.
#' @export
#' @examples
#' prithvi_sensor_spec("hls2-s30")
#' prithvi_sensor_spec("hls2-l30")
prithvi_sensor_spec <- function(sensor = "hls2-s30") {
  meta <- .prithvi_read_metadata_yaml()
  valid <- names(meta)

  if (!is.character(sensor) || length(sensor) != 1L || is.na(sensor) || !nzchar(sensor)) {
    cli::cli_abort(c(
      "{.arg sensor} must be a non-empty character scalar.",
      "i" = "Valid sensors: {.val {valid}}."
    ))
  }
  if (!sensor %in% valid) {
    cli::cli_abort(c(
      "Unknown sensor {.val {sensor}}.",
      "i" = "Valid sensors from {.fn prithvi_sensors}: {.val {valid}}."
    ))
  }

  spec <- meta[[sensor]]
  bo <- as.character(unlist(spec$band_order, use.names = FALSE))
  sa <- as.character(unlist(spec$stac_assets, use.names = FALSE))

  full_mean <- stats::setNames(
    vapply(bo, function(b) as.numeric(spec$bands$mean[[b]]), numeric(1L)),
    bo
  )
  full_std <- stats::setNames(
    vapply(bo, function(b) as.numeric(spec$bands$std[[b]]), numeric(1L)),
    bo
  )
  full_wave <- stats::setNames(
    vapply(bo, function(b) as.numeric(spec$bands$wavelength[[b]]), numeric(1L)),
    bo
  )
  rgb_idx <- if (is.null(spec$rgb_indices)) {
    integer(0)
  } else {
    as.integer(unlist(spec$rgb_indices, use.names = FALSE)) + 1L
  }

  list(
    sensor = sensor,
    description = as.character(spec$description),
    stac_collection = as.character(spec$stac_collection),
    band_names = bo,
    band_order = bo,
    stac_assets = sa,
    n_bands = length(bo),
    gsd = as.numeric(spec$gsd),
    nodata = as.numeric(spec$nodata),
    scale_factor = as.numeric(spec$scale_factor),
    add_offset = as.numeric(spec$add_offset),
    mean = full_mean,
    std = full_std,
    wavelength = full_wave,
    rgb_indices = rgb_idx
  )
}

.prithvi_read_metadata_yaml <- function() {
  if (exists("metadata_yaml", envir = .rprithvi_env, inherits = FALSE)) {
    return(get("metadata_yaml", envir = .rprithvi_env, inherits = FALSE))
  }
  path <- system.file("extdata", "metadata.yaml", package = "rprithvi")
  if (!nzchar(path) || !file.exists(path)) {
    cli::cli_abort("Could not locate {.file inst/extdata/metadata.yaml} in package {.pkg rprithvi}.")
  }
  parsed <- yaml::read_yaml(path)
  assign("metadata_yaml", parsed, envir = .rprithvi_env)
  parsed
}
