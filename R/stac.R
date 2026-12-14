# =============================================================================
# rprithvi -- Single-date and multi-temporal STAC chip retrieval on Microsoft
#             Planetary Computer (HLS-S30, HLS-L30, Sentinel-2, Landsat C2L2).
# =============================================================================

.prithvi_or <- function(a, b) {
  if (is.null(a) || (length(a) == 1L && is.na(a)[1L])) b else a
}

.prithvi_check_lonlat_scalar <- function(lon, lat) {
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

#' UTM EPSG Code for a WGS84 Coordinate
#'
#' Vectorized helper mapping WGS84 `(lon, lat)` coordinates to their UTM zone
#' EPSG code (`326xx` northern hemisphere, `327xx` southern hemisphere).
#'
#' @param lon Numeric vector of longitudes in decimal degrees (`[-180, 180]`).
#' @param lat Numeric vector of latitudes in decimal degrees (`[-80, 84]`).
#'
#' @return Integer vector of UTM EPSG codes.
#' @export
#' @examples
#' prithvi_utm_epsg(c(-103.6583, 151.2093), c(19.2431, -33.8688))
prithvi_utm_epsg <- function(lon, lat) {
  if (!is.numeric(lon) || !is.numeric(lat)) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be numeric vectors.")
  }
  if (length(lon) != length(lat) || length(lon) < 1L) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be equal-length vectors (>= 1).")
  }
  if (anyNA(lon) || anyNA(lat) || any(!is.finite(lon)) || any(!is.finite(lat))) {
    cli::cli_abort("{.arg lon} and {.arg lat} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("{.arg lon} must satisfy {.code abs(lon) <= 180} degrees.")
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("{.arg lat} must satisfy {.code abs(lat) <= 90} degrees.")
  }
  if (any(lat < -80 | lat > 84)) {
    cli::cli_abort("UTM zones are defined only for latitudes in [-80, 84] degrees.")
  }

  zone <- pmin(as.integer(floor((lon + 180) / 6)) + 1L, 60L)
  # Official MGRS / EPSG UTM zone exceptions: Southwest Norway (32V) and Svalbard (31X-37X)
  norway_32v <- (lat >= 56 & lat < 64) & (lon >= 3 & lon < 12)
  zone[norway_32v] <- 32L
  sval <- (lat >= 72 & lat <= 84)
  zone[sval & lon >= 0 & lon < 9] <- 31L
  zone[sval & lon >= 9 & lon < 21] <- 33L
  zone[sval & lon >= 21 & lon < 33] <- 35L
  zone[sval & lon >= 33 & lon < 42] <- 37L
  base <- ifelse(lat < 0, 32700L, 32600L)
  as.integer(base + zone)
}

#' Map a 'Prithvi-EO-2.0' Sensor to STAC Collection and 6-Band Asset Keys
#'
#' Returns the Planetary Computer STAC collection id, ordered 6-band asset keys,
#' canonical HLS band names (`blue`, `green`, `red`, `nir08`, `swir16`,
#' `swir22`), and native ground sample distance (`30` m).
#'
#' @param sensor Character scalar sensor name: `"hls2-s30"` (default),
#'   `"hls2-l30"`, `"sentinel-2-l2a"`, or `"landsat-c2l2-sr"`.
#'
#' @return A named list with `collection`, `assets`, `bands`, and `gsd`.
#' @export
#' @examples
#' prithvi_stac_asset_map("hls2-s30")
#' prithvi_stac_asset_map("hls2-l30")
prithvi_stac_asset_map <- function(sensor = "hls2-s30") {
  if (!is.character(sensor) || length(sensor) != 1L || is.na(sensor)) {
    cli::cli_abort("{.arg sensor} must be a single character string.")
  }
  valid <- prithvi_sensors()$sensor
  if (!sensor %in% valid) {
    cli::cli_abort(c(
      "Unsupported STAC sensor {.val {sensor}}.",
      "i" = "Supported sensors: {.val {valid}}."
    ))
  }
  sp <- prithvi_sensor_spec(sensor)
  list(
    collection = sp$stac_collection,
    assets = sp$stac_assets,
    bands = sp$band_names,
    gsd = sp$gsd
  )
}

#' Fetch Single-Date or Multi-Temporal 6-Band HLS Chips from STAC
#'
#' Queries a STAC API (Microsoft Planetary Computer by default) for 6-band
#' Harmonized Landsat Sentinel-2 (`hls2-s30`, `hls2-l30`) or Sentinel-2 /
#' Landsat surface-reflectance scenes at `(lon, lat)`, signs asset URLs, and
#' reprojects onto a co-registered UTM grid of `(chip_size, chip_size)` pixels
#' (default `224 x 224` at `30` m = `6.72 km` footprint). When `n_frames > 1L`,
#' selects `n_frames` chronologically ordered, temporally spread acquisitions
#' for native 3D multi-temporal 'Prithvi-EO-2.0' inference.
#'
#' @param lon,lat Numeric WGS84 point coordinates.
#' @param sensor Sensor identifier (default `"hls2-s30"`; see
#'   [prithvi_stac_asset_map()]).
#' @param datetime ISO-8601 datetime interval, e.g. `"2024-01-01/2025-07-01"`.
#' @param n_frames Positive integer number of temporal acquisitions to retrieve
#'   (`1L` default returns a single `terra::SpatRaster`; `> 1L` returns a
#'   chronologically ordered `list` of `n_frames` `SpatRaster`s).
#' @param max_cloud Numeric maximum acceptable `eo:cloud_cover` percent
#'   (default `40`).
#' @param chip_size Positive integer chip side length in pixels (default
#'   `224L`).
#' @param gsd Optional output resolution in meters (defaults to `30` m).
#' @param max_zero_frac Preferred maximum zero/`NA`/nodata fraction (default
#'   `0.05`).
#' @param hard_zero_frac Hard rejection threshold on zero/`NA`/nodata fraction
#'   (default `0.50`).
#' @param stac_url STAC API endpoint URL.
#' @param sign_planetary_computer Logical; sign assets via
#'   [rstac::items_sign_planetary_computer()] (default `TRUE`).
#' @param cache_dir Optional directory to cache fetched GeoTIFF chips.
#'
#' @return A 6-layer `terra::SpatRaster` when `n_frames == 1L`, or a
#'   chronologically sorted `list` of `n_frames` 6-layer `terra::SpatRaster`s
#'   when `n_frames > 1L`.
#' @export
#' @examplesIf interactive() && requireNamespace("rstac", quietly = TRUE)
#' chip <- prithvi_fetch_chip(-103.6583, 19.2431, sensor = "hls2-s30", chip_size = 64L)
prithvi_fetch_chip <- function(lon,
                               lat,
                               sensor = "hls2-s30",
                               datetime = "2024-01-01/2025-07-01",
                               n_frames = 1L,
                               max_cloud = 40,
                               chip_size = 224L,
                               gsd = NULL,
                               max_zero_frac = 0.05,
                               hard_zero_frac = 0.50,
                               stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1",
                               sign_planetary_computer = TRUE,
                               cache_dir = NULL) {
  .prithvi_check_lonlat_scalar(lon, lat)
  epsg <- prithvi_utm_epsg(lon, lat)
  n_frames <- .prithvi_check_pos_int(n_frames, "n_frames", min_val = 1L)
  chip_size <- .prithvi_check_pos_int(chip_size, "chip_size", min_val = 1L)

  if (!is.character(datetime) || length(datetime) != 1L || is.na(datetime) || !nzchar(datetime)) {
    cli::cli_abort("{.arg datetime} must be a single non-empty ISO-8601 string.")
  }
  if (!is.numeric(max_cloud) || length(max_cloud) != 1L || !is.finite(max_cloud) || max_cloud < 0) {
    cli::cli_abort("{.arg max_cloud} must be a single finite non-negative number.")
  }
  if (!is.numeric(max_zero_frac) || length(max_zero_frac) != 1L ||
      !is.finite(max_zero_frac) || max_zero_frac < 0 || max_zero_frac > 1) {
    cli::cli_abort("{.arg max_zero_frac} must be a finite number in 0..1.")
  }
  if (!is.numeric(hard_zero_frac) || length(hard_zero_frac) != 1L ||
      !is.finite(hard_zero_frac) || hard_zero_frac < max_zero_frac || hard_zero_frac > 1) {
    cli::cli_abort("{.arg hard_zero_frac} must lie in [{.arg max_zero_frac}, 1].")
  }
  if (!is.character(stac_url) || length(stac_url) != 1L || is.na(stac_url) || !nzchar(stac_url)) {
    cli::cli_abort("{.arg stac_url} must be a single non-empty URL string.")
  }
  if (!is.logical(sign_planetary_computer) || length(sign_planetary_computer) != 1L || is.na(sign_planetary_computer)) {
    cli::cli_abort("{.arg sign_planetary_computer} must be {.code TRUE} or {.code FALSE}.")
  }
  if (!is.null(cache_dir) &&
      (!is.character(cache_dir) || length(cache_dir) != 1L || is.na(cache_dir) || !nzchar(cache_dir))) {
    cli::cli_abort("{.arg cache_dir} must be a single non-empty path string or {.val NULL}.")
  }

  spec <- prithvi_stac_asset_map(sensor)
  full_spec <- prithvi_sensor_spec(sensor)
  gsd <- .prithvi_or(gsd, spec$gsd)
  if (!is.numeric(gsd) || length(gsd) != 1L || !is.finite(gsd) || gsd <= 0) {
    cli::cli_abort("{.arg gsd} must be a single positive finite number of meters.")
  }

  rlang::check_installed("rstac", reason = "to query and sign STAC items via {rstac}.")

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
    vapply(flist, function(f) {
      cc <- f$properties[["eo:cloud_cover"]]
      if (is.null(cc)) NA_real_ else as.numeric(cc)
    }, numeric(1L))
  }

  all_feats <- list()
  last_items <- NULL
  max_pages <- 3L

  for (bb in bboxes) {
    page_items <- tryCatch({
      req <- rstac::stac(stac_url)
      req <- rstac::stac_search(
        req,
        collections = spec$collection,
        bbox = bb,
        datetime = datetime,
        limit = 80L
      )
      rstac::post_request(req)
    }, error = function(e) {
      cli::cli_abort(
        "STAC search request failed against {.url {stac_url}} for collection {.val {spec$collection}}.",
        parent = e
      )
    })
    last_items <- page_items
    p_num <- 1L
    repeat {
      p_feats <- page_items$features
      if (!is.null(p_feats) && length(p_feats) > 0L) {
        all_feats <- c(all_feats, p_feats)
      }
      cur_clouds <- if (length(all_feats) > 0L) extract_clouds(all_feats) else numeric(0)
      n_good <- sum(is.na(cur_clouds) | cur_clouds <= max_cloud)
      has_next <- tryCatch(
        any(vapply(page_items$links, function(lk) identical(lk$rel, "next"), logical(1L))),
        error = function(e) FALSE
      )
      enough_single <- (n_frames == 1L) && (n_good >= 4L)
      if (enough_single || !has_next || p_num >= max_pages) {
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
    feat_ids <- vapply(all_feats, function(f) as.character(.prithvi_or(f$id, "")), character(1L))
    all_feats <- all_feats[!duplicated(feat_ids) | !nzchar(feat_ids)]
  }
  if (length(all_feats) == 0L) {
    cli::cli_abort(
      "STAC returned no items for collection {.val {spec$collection}} at ({round(lon, 4)}, {round(lat, 4)}) within {.val {datetime}}."
    )
  }

  clouds <- extract_clouds(all_feats)
  keep <- which(is.na(clouds) | clouds <= max_cloud)
  if (length(keep) < n_frames) {
    cli::cli_abort(
      "Found only {length(keep)} STAC item{?s} under {.arg max_cloud} = {max_cloud}, fewer than {.arg n_frames} = {n_frames}."
    )
  }
  keep <- keep[order(clouds[keep], na.last = TRUE)]
  feats <- all_feats[keep]
  clouds <- clouds[keep]

  if (isTRUE(sign_planetary_computer)) {
    items <- last_items
    items$features <- feats
    items <- tryCatch(
      rstac::items_sign_planetary_computer(items),
      error = function(e) {
        cli::cli_abort("Failed to sign Planetary Computer STAC assets.", parent = e)
      }
    )
    feats <- items$features
  }

  pt <- terra::vect(data.frame(x = lon, y = lat), geom = c("x", "y"), crs = "EPSG:4326")
  ctr <- terra::crds(terra::project(pt, paste0("EPSG:", epsg)))
  template <- terra::rast(
    ncols = chip_size, nrows = chip_size,
    xmin = ctr[1L] - half_m, xmax = ctr[1L] + half_m,
    ymin = ctr[2L] - half_m, ymax = ctr[2L] + half_m,
    crs = paste0("EPSG:", epsg)
  )
  buf_m <- max(4 * gsd, 120)
  tmpl_buf_poly <- terra::as.polygons(terra::ext(template) + buf_m, crs = terra::crs(template))

  cache_file_for <- function(raw_id) {
    if (is.null(cache_dir)) return(NULL)
    id_str <- as.character(.prithvi_or(raw_id, "stac_item"))
    safe_id <- gsub("[^A-Za-z0-9._-]+", "_", id_str)
    if (is.na(safe_id) || !nzchar(safe_id) || safe_id %in% c(".", "..")) safe_id <- "stac_item"
    if (nchar(safe_id) > 80L) safe_id <- substr(safe_id, 1L, 80L)
    id_hash <- substr(tolower(unname(cli::hash_sha256(id_str))), 1L, 8L)
    safe_col <- gsub("[^A-Za-z0-9._-]+", "_", spec$collection)
    cache_key <- sprintf(
      "%s_v2_%s_%s_lon%.5f_lat%.5f_gsd%s_s%d.tif",
      safe_col, safe_id, id_hash, lon, lat,
      format(gsd, trim = TRUE, scientific = FALSE), chip_size
    )
    file.path(cache_dir, cache_key)
  }

  attach_chip_attrs <- function(stack, feat, cc_val, zfrac) {
    names(stack) <- spec$bands
    attr(stack, "item_id") <- feat$id
    attr(stack, "datetime") <- feat$properties[["datetime"]]
    attr(stack, "cloud_cover") <- cc_val
    attr(stack, "zero_frac") <- zfrac
    attr(stack, "lonlat") <- c(lon, lat)
    attr(stack, "gsd") <- as.numeric(gsd)
    attr(stack, "sensor") <- sensor
    attr(stack, "radiometry") <- "hls_0_10000"
    stack
  }

  read_one_feat <- function(feat, cc_val) {
    cpath <- cache_file_for(feat$id)
    if (!is.null(cpath) && file.exists(cpath)) {
      cached <- tryCatch(terra::rast(cpath) * 1, error = function(e) NULL)
      if (!is.null(cached) &&
          terra::nlyr(cached) == length(spec$bands) &&
          terra::nrow(cached) == chip_size &&
          terra::ncol(cached) == chip_size) {
        cvals <- terra::values(cached)
        czfrac <- mean(is.na(cvals))
        if (czfrac <= hard_zero_frac) {
          cached <- attach_chip_attrs(cached, feat, cc_val, czfrac)
          return(list(
            chip = cached,
            zfrac = czfrac,
            datetime = as.character(.prithvi_or(feat$properties[["datetime"]], "")),
            from_cache = TRUE
          ))
        }
      }
    }

    assets <- feat$assets
    ok <- vapply(spec$assets, function(k) {
      !is.null(assets[[k]]) &&
        is.character(assets[[k]]$href) &&
        length(assets[[k]]$href) == 1L &&
        !is.na(assets[[k]]$href) &&
        grepl("^https?://", assets[[k]]$href, ignore.case = TRUE)
    }, logical(1L))
    if (!all(ok)) return(NULL)
    stack <- tryCatch({
      rasts <- lapply(spec$assets, function(k) {
        r_raw <- terra::rast(paste0("/vsicurl/", assets[[k]]$href), raw = TRUE)
        src_ext <- terra::ext(terra::project(tmpl_buf_poly, terra::crs(r_raw)))
        r_crop <- terra::crop(r_raw, src_ext, snap = "out")
        if (is.finite(full_spec$nodata)) {
          r_crop[r_crop == full_spec$nodata] <- NA
        }
        terra::project(r_crop, template, method = "bilinear")
      })
      terra::rast(rasts)
    }, error = function(e) NULL)
    if (is.null(stack) || terra::nlyr(stack) != length(spec$bands)) return(NULL)
    vals <- terra::values(stack)
    zfrac <- if (isTRUE(full_spec$nodata == 0)) {
      mean(is.na(vals) | vals == 0)
    } else {
      mean(is.na(vals) | vals == full_spec$nodata)
    }
    if (zfrac > hard_zero_frac) return(NULL)

    stack <- .prithvi_harmonize_stac_stack(
      stack = stack,
      sensor = sensor,
      full_spec = full_spec,
      feat_properties = .prithvi_or(feat$properties, list())
    )
    stack <- attach_chip_attrs(stack, feat, cc_val, zfrac)
    list(
      chip = stack,
      zfrac = zfrac,
      datetime = as.character(.prithvi_or(feat$properties[["datetime"]], "")),
      from_cache = FALSE
    )
  }

  maybe_cache <- function(chip, from_cache = FALSE) {
    if (!is.null(cache_dir) && !isTRUE(from_cache)) {
      cpath <- cache_file_for(attr(chip, "item_id", exact = TRUE))
      if (!is.null(cpath)) {
        tryCatch({
          dir.create(cache_dir, showWarnings = FALSE, recursive = TRUE)
          tmp_tif <- tempfile(pattern = "chip_", tmpdir = cache_dir, fileext = ".part.tif")
          on.exit(if (file.exists(tmp_tif)) unlink(tmp_tif, force = TRUE), add = TRUE)
          terra::writeRaster(chip, tmp_tif, overwrite = TRUE)
          if (!isTRUE(file.rename(tmp_tif, cpath))) {
            unlink(tmp_tif, force = TRUE)
            cli::cli_warn("Could not atomically promote cached STAC chip into {.file {cpath}}.")
          }
        }, error = function(e) {
          cli::cli_warn("Could not write STAC chip cache {.file {cpath}}: {conditionMessage(e)}")
        })
      }
    }
    chip
  }

  if (n_frames == 1L) {
    best <- NULL
    best_cached <- FALSE
    best_frac <- Inf
    for (i in seq_along(feats)) {
      res <- read_one_feat(feats[[i]], clouds[i])
      if (is.null(res)) next
      if (res$zfrac <= max_zero_frac) {
        best <- res$chip
        best_cached <- isTRUE(res$from_cache)
        break
      }
      if (res$zfrac < best_frac) {
        best <- res$chip
        best_cached <- isTRUE(res$from_cache)
        best_frac <- res$zfrac
      }
    }
    if (is.null(best)) {
      cli::cli_abort(
        "No STAC item satisfied {.arg hard_zero_frac} = {hard_zero_frac} at ({round(lon, 4)}, {round(lat, 4)})."
      )
    }
    return(maybe_cache(best, from_cache = best_cached))
  }

  # Multi-temporal sequence: partition chronologically across unique acquisition dates
  dts_chr <- vapply(feats, function(f) as.character(.prithvi_or(f$properties[["datetime"]], "")), character(1L))
  valid_dt <- which(nchar(trimws(dts_chr)) >= 10L)
  if (length(valid_dt) < n_frames) {
    cli::cli_abort("Fewer than {n_frames} timestamped STAC items available for multi-temporal retrieval.")
  }
  parsed_utc <- tryCatch(
    as.numeric(.prithvi_parse_iso8601_vec(dts_chr[valid_dt])),
    error = function(e) NULL
  )
  ord_t <- if (!is.null(parsed_utc) && !anyNA(parsed_utc)) {
    valid_dt[order(parsed_utc)]
  } else {
    valid_dt[order(dts_chr[valid_dt])]
  }
  dts_day <- substr(trimws(dts_chr[ord_t]), 1L, 10L)
  u_days <- unique(dts_day)
  if (length(u_days) < n_frames) {
    cli::cli_abort(
      "Found only {length(u_days)} distinct acquisition date{?s} under {.arg max_cloud} = {max_cloud}, fewer than {.arg n_frames} = {n_frames}."
    )
  }
  u_bins <- cut(seq_along(u_days), breaks = n_frames, labels = FALSE)
  bins <- u_bins[match(dts_day, u_days)]
  selected <- vector("list", n_frames)

  for (b in seq_len(n_frames)) {
    bin_idx <- ord_t[bins == b]
    # Order candidates in this temporal bin by cloud cover ascending
    bin_idx <- bin_idx[order(clouds[bin_idx], na.last = TRUE)]
    best_b <- NULL
    best_b_cached <- FALSE
    best_frac_b <- Inf
    for (ii in bin_idx) {
      res <- read_one_feat(feats[[ii]], clouds[ii])
      if (is.null(res)) next
      if (res$zfrac <= max_zero_frac) {
        best_b <- res$chip
        best_b_cached <- isTRUE(res$from_cache)
        break
      }
      if (res$zfrac < best_frac_b) {
        best_b <- res$chip
        best_b_cached <- isTRUE(res$from_cache)
        best_frac_b <- res$zfrac
      }
    }
    if (is.null(best_b)) {
      cli::cli_abort("Could not retrieve a valid low-nodata chip for temporal frame {b} of {n_frames}.")
    }
    selected[[b]] <- maybe_cache(best_b, from_cache = best_b_cached)
  }

  attr(selected, "multi_temporal") <- TRUE
  attr(selected, "datetimes") <- vapply(selected, function(r) as.character(attr(r, "datetime", exact = TRUE)), character(1L))
  selected
}

.prithvi_harmonize_stac_stack <- function(stack,
                                          sensor,
                                          full_spec = prithvi_sensor_spec(sensor),
                                          feat_properties = list()) {
  if (full_spec$scale_factor != 1.0 || full_spec$add_offset != 0.0) {
    stack <- stack * full_spec$scale_factor + full_spec$add_offset
  }
  if (identical(sensor, "sentinel-2-l2a")) {
    pb_raw <- feat_properties[["s2:processing_baseline"]]
    pb <- if (!is.null(pb_raw) && length(pb_raw) == 1L) {
      suppressWarnings(as.numeric(pb_raw))
    } else {
      NA_real_
    }
    boa_applied <- isTRUE(feat_properties[["earthsearch:boa_offset_applied"]])
    need_offset <- if (!is.na(pb)) {
      pb >= 4.0 && !boa_applied
    } else if (!boa_applied) {
      dt_chr <- trimws(as.character(.prithvi_or(feat_properties[["datetime"]], ""))[1L])
      !is.na(dt_chr) && nchar(dt_chr) >= 10L && substr(dt_chr, 1L, 10L) >= "2022-01-25"
    } else {
      FALSE
    }
    if (isTRUE(need_offset)) {
      stack <- stack - 1000.0
    }
  }
  stack
}

#' Fetch 6-Band HLS Chips Across Multiple Point Locations
#'
#' Batch wrapper around [prithvi_fetch_chip()] accepting `sf` `POINT` objects or
#' WGS84 `data.frame`s.
#'
#' @param points An `sf` point object or `data.frame` with longitude/latitude
#'   columns.
#' @param lon_col,lat_col Column names when `points` is a `data.frame`.
#' @param id_col Optional identifier column name.
#' @param ... Additional arguments forwarded to [prithvi_fetch_chip()].
#'
#' @return A named `list` of `SpatRaster`s (when `n_frames = 1L`) or a named
#'   `list` of `n_frames`-element `SpatRaster` lists (when `n_frames > 1L`).
#' @export
#' @examplesIf interactive() && requireNamespace("rstac", quietly = TRUE)
#' pts <- data.frame(id = 1:2, lon = c(-103.65, -99.13), lat = c(19.24, 18.92))
#' chips <- prithvi_fetch_chips(pts, chip_size = 64L)
prithvi_fetch_chips <- function(points,
                                lon_col = "lon",
                                lat_col = "lat",
                                id_col = NULL,
                                ...) {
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
    if (!is.null(id_col)) {
      if (!is.character(id_col) || length(id_col) != 1L || is.na(id_col) || !(id_col %in% names(points))) {
        cli::cli_abort("{.arg id_col} {.val {id_col}} is not a column in {.arg points}.")
      }
      ids <- as.character(points[[id_col]])
    } else {
      ids <- as.character(seq_len(nrow(points)))
    }
  } else {
    pts <- as.data.frame(points)
    if (!all(c(lon_col, lat_col) %in% names(pts))) {
      cli::cli_abort("{.arg points} must contain columns {.val {lon_col}} and {.val {lat_col}} (or be an {.cls sf} object).")
    }
    lon <- pts[[lon_col]]
    lat <- pts[[lat_col]]
    if (!is.null(id_col)) {
      if (!is.character(id_col) || length(id_col) != 1L || is.na(id_col) || !(id_col %in% names(pts))) {
        cli::cli_abort("{.arg id_col} {.val {id_col}} is not a column in {.arg points}.")
      }
      ids <- as.character(pts[[id_col]])
    } else {
      ids <- as.character(seq_len(nrow(pts)))
    }
  }

  if (length(lon) < 1L) {
    cli::cli_abort("{.arg points} must contain at least one location.")
  }
  if (anyNA(ids) || any(!nzchar(trimws(ids))) || anyDuplicated(ids) > 0L) {
    cli::cli_abort("{.arg id_col} in {.arg points} must contain unique, non-empty, non-NA identifiers.")
  }

  out <- vector("list", length(lon))
  for (i in seq_along(lon)) {
    out[[i]] <- prithvi_fetch_chip(lon[i], lat[i], ...)
  }
  names(out) <- ids
  out
}
