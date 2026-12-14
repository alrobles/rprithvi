# =============================================================================
# rprithvi -- Multi-temporal raster/tensor preparation and embedding extraction
#             for single-date (T = 1) and phenological (T >= 1) HLS imagery.
# =============================================================================

.prithvi_model_device <- function(model) {
  device <- tryCatch({
    params <- model$parameters
    if (is.function(params)) params <- params()
    if (is.list(params) && length(params) > 0L) params[[1L]]$device else NULL
  }, error = function(e) NULL)
  if (is.null(device)) return("cpu")
  d <- tryCatch(as.character(device), error = function(e) NULL)
  if (is.null(d) || !nzchar(d)) "cpu" else d
}

.prithvi_model_patch_size <- function(model) {
  ps <- tryCatch(model$patch_size, error = function(e) NULL)
  if (is.numeric(ps) && length(ps) == 3L && all(is.finite(ps)) && all(ps >= 1)) {
    return(as.integer(ps))
  }
  if (is.numeric(ps) && length(ps) == 1L && is.finite(ps) && ps >= 1) {
    p <- as.integer(ps)
    return(c(1L, p, p))
  }
  phw <- tryCatch(model$patch_hw, error = function(e) NULL)
  if (is.numeric(phw) && length(phw) == 1L && is.finite(phw) && phw >= 1) {
    p <- as.integer(phw)
    return(c(1L, p, p))
  }
  c(1L, 16L, 16L)
}

.prithvi_model_patch_hw <- function(model) {
  .prithvi_model_patch_size(model)[2L]
}

.prithvi_check_model_metadata_compat <- function(model, metadata) {
  if (identical(metadata, "none")) {
    return(invisible(TRUE))
  }
  mid <- .prithvi_model_id(model)
  mid_lbl <- if (is.na(mid)) "PrithviEncoder" else mid
  has_time <- isTRUE(tryCatch(model$temporal_encoding, error = function(e) FALSE))
  has_loc <- isTRUE(tryCatch(model$location_encoding, error = function(e) FALSE))
  if (metadata %in% c("full", "time") && !has_time) {
    cli::cli_abort(
      "Encoder {.val {mid_lbl}} has no temporal coordinate encoder ({.code temporal_encoding = FALSE}); pass {.code metadata = \"none\"} or load a {.val -tl} model."
    )
  }
  if (metadata %in% c("full", "location") && !has_loc) {
    cli::cli_abort(
      "Encoder {.val {mid_lbl}} has no location coordinate encoder ({.code location_encoding = FALSE}); pass {.code metadata = \"none\"} or load a {.val -tl} model."
    )
  }
  invisible(TRUE)
}

.prithvi_first_spatraster <- function(x) {
  if (inherits(x, "SpatRaster")) return(x)
  if (is.list(x) && length(x) > 0L) {
    if (inherits(x[[1L]], "SpatRaster")) return(x[[1L]])
    if (is.list(x[[1L]]) && length(x[[1L]]) > 0L && inherits(x[[1L]][[1L]], "SpatRaster")) {
      return(x[[1L]][[1L]])
    }
  }
  NULL
}

.prithvi_model_id <- function(model) {
  mid <- tryCatch(attr(model, "model_id", exact = TRUE), error = function(e) NULL)
  if (is.character(mid) && length(mid) == 1L && !is.na(mid) && nzchar(mid)) return(mid)
  NA_character_
}

.prithvi_weights_sha256 <- function(model) {
  sha <- tryCatch(attr(model, "weights_sha256", exact = TRUE), error = function(e) NULL)
  if (is.character(sha) && length(sha) == 1L && !is.na(sha) && nzchar(sha)) return(sha)
  NA_character_
}

.prithvi_centroid_wgs84 <- function(x) {
  crs_x <- tryCatch(terra::crs(x), error = function(e) "")
  if (length(crs_x) == 0L || is.na(crs_x) || !nzchar(crs_x)) {
    return(NULL)
  }
  e <- as.vector(terra::ext(x))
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

.prithvi_format_time_vec <- function(tv) {
  if (is.null(tv) || length(tv) < 1L || anyNA(tv)) return(NULL)
  if (inherits(tv, "POSIXt")) {
    return(format(as.POSIXct(tv, tz = "UTC"), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"))
  }
  if (inherits(tv, "Date")) {
    return(paste0(format(tv, "%Y-%m-%d"), "T00:00:00Z"))
  }
  tv_chr <- as.character(tv)
  if (all(!is.na(tv_chr) & nzchar(trimws(tv_chr)))) {
    return(tv_chr)
  }
  NULL
}

.prithvi_one_raster_datetime <- function(r,
                                         t_frames = 1L,
                                         dt_attr = NULL,
                                         nl_orig = NULL,
                                         tt_orig = NULL) {
  if (is.null(dt_attr)) {
    dt_attr <- attr(r, "datetime", exact = TRUE)
  }
  fmt_attr <- .prithvi_format_time_vec(dt_attr)
  if (!is.null(fmt_attr) && length(fmt_attr) == t_frames) {
    return(fmt_attr)
  }
  tt <- tt_orig
  if (is.null(tt)) {
    has_t <- tryCatch(isTRUE(terra::has.time(r)), error = function(e) FALSE)
    if (has_t) {
      tt <- tryCatch(terra::time(r), error = function(e) NULL)
    }
  }
  if (!is.null(tt) && length(tt) >= 1L) {
    if (length(tt) == t_frames && !anyNA(tt)) {
      return(.prithvi_format_time_vec(tt))
    }
    if (!is.null(nl_orig) && length(tt) == nl_orig && (nl_orig %% t_frames) == 0L) {
      step <- as.integer(nl_orig %/% t_frames)
      t_sub <- tt[(seq_len(t_frames) - 1L) * step + 1L]
      if (!anyNA(t_sub)) {
        fmt_all <- .prithvi_format_time_vec(tt)
        if (!is.null(fmt_all)) {
          for (fi in seq_len(t_frames)) {
            blk_t <- unique(fmt_all[((fi - 1L) * step + 1L):(fi * step)])
            if (length(blk_t) > 1L) {
              cli::cli_abort(
                "Conflicting {.fn terra::time} timestamps within temporal frame {.val {fi}}: {.val {blk_t}}."
              )
            }
          }
        }
        return(.prithvi_format_time_vec(t_sub))
      }
    }
    if (t_frames == 1L && !is.na(tt[1L])) {
      fmt_one <- .prithvi_format_time_vec(tt[!is.na(tt)])
      if (!is.null(fmt_one) && length(unique(fmt_one)) > 1L) {
        cli::cli_abort("Conflicting {.fn terra::time} timestamps across single-frame layers: {.val {unique(fmt_one)}}.")
      }
      return(.prithvi_format_time_vec(tt[1L]))
    }
  }
  if (!is.null(fmt_attr) && length(fmt_attr) == 1L && t_frames == 1L) {
    return(fmt_attr)
  }
  NULL
}

.prithvi_strip_frame_suffix <- function(v) {
  sub("(\\.[0-9]+|_[tTfF]?[0-9]+)+$", "", v)
}

.prithvi_known_band_vocab <- function(spec) {
  unique(c(
    spec$band_names,
    tolower(spec$stac_assets),
    "rededge1", "rededge2", "rededge3", "nir", "coastal_blue", "coastal",
    "b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b09", "b11", "b12"
  ))
}

.prithvi_align_6band_raster <- function(r, spec) {
  nl <- terra::nlyr(r)
  rn <- names(r)
  has_names <- !is.null(rn) && length(rn) == nl && !anyNA(rn) && all(nzchar(rn))
  canon <- spec$band_names # blue, green, red, nir08, swir16, swir22
  assets <- spec$stac_assets

  if (has_names) {
    rn_base_low <- tolower(.prithvi_strip_frame_suffix(rn))
    assets_up <- toupper(assets)
    rn_base_up <- toupper(.prithvi_strip_frame_suffix(rn))
    has_all_canon <- all(canon %in% rn_base_low)
    has_all_assets <- all(assets_up %in% rn_base_up)
    if (has_all_canon && has_all_assets && nl > length(canon)) {
      cli::cli_abort(
        "Input {.cls SpatRaster} mixes canonical HLS band names and STAC asset codes across {.val {nl}} layers: {.val {rn}}."
      )
    }
    # Match canonical names (supports subsetting 10-band Sentinel-2 to 6 HLS bands)
    if (has_all_canon) {
      if (anyDuplicated(rn_base_low[rn_base_low %in% canon]) > 0L) {
        cli::cli_abort("Input {.cls SpatRaster} contains duplicate HLS band names across layers: {.val {rn}}.")
      }
      idx <- match(canon, rn_base_low)
      return(r[[idx]])
    }
    # Match STAC asset codes (e.g. B02, B03, B04, B8A, B11, B12 or B02..B07)
    if (has_all_assets) {
      if (anyDuplicated(rn_base_up[rn_base_up %in% assets_up]) > 0L) {
        cli::cli_abort("Input {.cls SpatRaster} contains duplicate STAC band codes across layers: {.val {rn}}.")
      }
      idx <- match(assets_up, rn_base_up)
      return(r[[idx]])
    }
    # Partial named raster with missing HLS bands -> fail closed
    known_vocab <- .prithvi_known_band_vocab(spec)
    if (any(rn_base_low %in% known_vocab)) {
      missing_b <- setdiff(canon, rn_base_low)
      cli::cli_abort(c(
        "Named {.cls SpatRaster} is missing required 6-band HLS channel{?s}: {.val {missing_b}}.",
        "i" = "Prithvi-EO-2.0 requires {.val {canon}} (or STAC assets {.val {assets}})."
      ))
    }
  }
  r
}

.prithvi_try_align_named_6block <- function(r_blk, spec) {
  nl_b <- terra::nlyr(r_blk)
  rn <- names(r_blk)
  has_names <- !is.null(rn) && length(rn) == nl_b && !anyNA(rn) && all(nzchar(rn))
  if (!has_names) return(NULL)
  rn_base_low <- tolower(.prithvi_strip_frame_suffix(rn))
  rn_base_up <- toupper(.prithvi_strip_frame_suffix(rn))
  canon <- spec$band_names
  assets_up <- toupper(spec$stac_assets)
  if (!(all(canon %in% rn_base_low) || all(assets_up %in% rn_base_up))) {
    return(NULL)
  }
  tryCatch({
    out <- .prithvi_align_6band_raster(r_blk, spec)
    if (terra::nlyr(out) == spec$n_bands) out else NULL
  }, error = function(e) NULL)
}

.prithvi_raster_to_cthw <- function(r, spec, num_frames = NULL, na_action = "error", infer_lonlat = TRUE) {
  H <- terra::nrow(r)
  W <- terra::ncol(r)
  nl <- terra::nlyr(r)
  nl_orig <- nl
  C_req <- spec$n_bands # 6L
  dt_attr_orig <- attr(r, "datetime", exact = TRUE)
  tt_orig <- if (tryCatch(isTRUE(terra::has.time(r)), error = function(e) FALSE)) {
    tryCatch(terra::time(r), error = function(e) NULL)
  } else {
    NULL
  }

  if (!is.null(num_frames)) {
    t_frames <- as.integer(num_frames)
    if (t_frames == 1L) {
      r <- .prithvi_align_6band_raster(r, spec)
      nl <- terra::nlyr(r)
      if (nl != C_req) {
        cli::cli_abort(
          "Band count mismatch: input {.cls SpatRaster} has {.val {nl}} layer{?s}, expected {.val {C_req}} ({.val {spec$band_names}})."
        )
      }
    } else {
      if (nl < C_req * t_frames || (nl %% t_frames) != 0L) {
        cli::cli_abort(
          "Stacked multi-temporal {.cls SpatRaster} has {.val {nl}} layers, expected {.code 6 * num_frames = {C_req * t_frames}} (or {.val {t_frames}} named multi-band frames)."
        )
      }
      b_len <- as.integer(nl %/% t_frames)
      blks <- vector("list", t_frames)
      for (ti in seq_len(t_frames)) {
        r_blk <- r[[((ti - 1L) * b_len + 1L):(ti * b_len)]]
        if (b_len != C_req) {
          r_al <- .prithvi_try_align_named_6block(r_blk, spec)
          if (is.null(r_al)) {
            cli::cli_abort(
              "Stacked multi-temporal {.cls SpatRaster} has {.val {nl}} layers ({.val {b_len}} per frame), which cannot be aligned to 6 named HLS bands."
            )
          }
          blks[[ti]] <- r_al
        } else {
          r_al <- .prithvi_align_6band_raster(r_blk, spec)
          if (terra::nlyr(r_al) != C_req) {
            cli::cli_abort(
              "Frame {.val {ti}} of stacked {.cls SpatRaster} could not be aligned to {.val {C_req}} HLS bands."
            )
          }
          blks[[ti]] <- r_al
        }
      }
      r <- terra::rast(blks)
      nl <- terra::nlyr(r)
    }
  } else {
    if (nl == C_req) {
      r <- .prithvi_align_6band_raster(r, spec)
      t_frames <- 1L
    } else if (nl > C_req && (nl %% C_req) == 0L) {
      K <- as.integer(nl %/% C_req)
      blks <- lapply(seq_len(K), function(ti) {
        .prithvi_try_align_named_6block(r[[((ti - 1L) * C_req + 1L):(ti * C_req)]], spec)
      })
      if (all(!vapply(blks, is.null, logical(1L)))) {
        r <- terra::rast(blks)
        nl <- terra::nlyr(r)
        t_frames <- K
      } else {
        r_one <- .prithvi_align_6band_raster(r, spec)
        if (terra::nlyr(r_one) == C_req) {
          r <- r_one
          nl <- C_req
          t_frames <- 1L
        } else {
          t_frames <- K
        }
      }
    } else {
      r_one <- .prithvi_align_6band_raster(r, spec)
      if (terra::nlyr(r_one) == C_req) {
        r <- r_one
        nl <- C_req
        t_frames <- 1L
      } else {
        cli::cli_abort(c(
          "Band count mismatch: input {.cls SpatRaster} has {.val {nl}} layer{?s}, which is not a multiple of {.val {C_req}} HLS bands.",
          "i" = "Expected 6 bands ({.val {spec$band_names}}) per temporal frame."
        ))
      }
    }
  }

  vals <- terra::values(r, mat = TRUE)
  if (!is.matrix(vals)) vals <- as.matrix(vals)

  has_na <- anyNA(vals)
  has_nonfin <- any(!is.finite(vals) & !is.na(vals))
  if (has_nonfin) {
    cli::cli_abort("Input raster contains non-finite ({.code NaN}/{.code Inf}) pixels; Prithvi fails closed.")
  }
  if (has_na && identical(na_action, "error")) {
    cli::cli_abort(c(
      "Input raster contains missing ({.code NA}) pixels.",
      "i" = "Pass {.code na_action = \"prithvi_nodata\"} to apply upstream HLS nodata imputation ({.val 1e-4}), or pre-clean the raster."
    ))
  }

  na_mask_mat <- is.na(vals)
  if (any(na_mask_mat)) {
    vals[na_mask_mat] <- spec$nodata
  }

  # Row-major spatial view: (H, W, T * C) -> (H, W, T, C) -> (1, C, T, H, W)
  pix <- torch::torch_tensor(vals, dtype = torch::torch_float())$view(c(H, W, t_frames, C_req))$permute(c(4L, 3L, 1L, 2L))$unsqueeze(1L)$contiguous()
  mask_t <- if (any(na_mask_mat)) {
    torch::torch_tensor(na_mask_mat, dtype = torch::torch_bool())$view(c(H, W, t_frames, C_req))$permute(c(4L, 3L, 1L, 2L))$unsqueeze(1L)$contiguous()
  } else {
    NULL
  }

  ll <- if (isTRUE(infer_lonlat)) .prithvi_centroid_wgs84(r) else NULL
  dt <- .prithvi_one_raster_datetime(
    r,
    t_frames = t_frames,
    dt_attr = dt_attr_orig,
    nl_orig = nl_orig,
    tt_orig = tt_orig
  )
  list(pixels = pix, na_mask = mask_t, lonlat = ll, datetime = dt, num_frames = t_frames)
}

.prithvi_as_bcthw <- function(x,
                              spec,
                              num_frames = NULL,
                              multi_temporal = FALSE,
                              na_action = "error",
                              infer_lonlat = TRUE) {
  C_req <- spec$n_bands

  if (inherits(x, "SpatRaster")) {
    one <- .prithvi_raster_to_cthw(
      x, spec = spec, num_frames = num_frames,
      na_action = na_action, infer_lonlat = infer_lonlat
    )
    dt_list <- if (!is.null(one$datetime)) list(one$datetime) else NULL
    return(list(
      pixels = one$pixels,
      na_mask = one$na_mask,
      lonlat = one$lonlat,
      datetime = dt_list,
      num_frames = one$num_frames
    ))
  }

  if (is.list(x) && length(x) > 0L) {
    is_rast_vec <- vapply(x, inherits, logical(1L), what = "SpatRaster")
    is_nested_seq <- all(vapply(x, function(el) {
      is.list(el) && length(el) > 0L && all(vapply(el, inherits, logical(1L), what = "SpatRaster"))
    }, logical(1L)))

    # Normalize multi_temporal = TRUE flat list of T rasters into B = 1 nested list
    if (all(is_rast_vec) && isTRUE(multi_temporal)) {
      x <- list(x)
      is_nested_seq <- TRUE
      is_rast_vec <- FALSE
    }

    if (is_nested_seq) {
      B <- length(x)
      T_seq <- length(x[[1L]])
      if (!is.null(num_frames) && num_frames != T_seq) {
        cli::cli_abort("{.arg num_frames} ({num_frames}) does not match temporal sequence length ({T_seq}).")
      }
      b_pix <- vector("list", B)
      b_mask <- vector("list", B)
      has_any_mask <- FALSE
      ll_list <- vector("list", B)
      dt_list <- vector("list", B)
      ref_hw <- NULL

      for (b in seq_len(B)) {
        seq_b <- x[[b]]
        if (length(seq_b) != T_seq) {
          cli::cli_abort("All multi-temporal sequences in {.arg x} must share the same frame count ({T_seq}).")
        }
        if (T_seq > 1L) {
          for (ti in 2L:T_seq) {
            if (!terra::compareGeom(seq_b[[1L]], seq_b[[ti]], stopOnError = FALSE)) {
              cli::cli_abort(
                "All temporal frames within sequence {.val {b}} must share identical raster geometry (extent, resolution, and CRS)."
              )
            }
          }
        }
        f_parts <- lapply(seq_along(seq_b), function(ti) {
          .prithvi_raster_to_cthw(
            seq_b[[ti]], spec = spec, num_frames = 1L,
            na_action = na_action, infer_lonlat = (ti == 1L && isTRUE(infer_lonlat))
          )
        })
        hws <- vapply(f_parts, function(fp) c(fp$pixels$size(4L), fp$pixels$size(5L)), integer(2L))
        if (is.null(ref_hw)) ref_hw <- hws[, 1L]
        if (any(hws[1L, ] != ref_hw[1L]) || any(hws[2L, ] != ref_hw[2L])) {
          cli::cli_abort("All frames across sequences must share identical spatial dimensions (H, W).")
        }
        b_pix[[b]] <- torch::torch_cat(lapply(f_parts, `[[`, "pixels"), dim = 3L) # (1, 6, T, H, W)
        if (any(vapply(f_parts, function(fp) !is.null(fp$na_mask), logical(1L)))) {
          has_any_mask <- TRUE
          m_frames <- lapply(f_parts, function(fp) {
            if (!is.null(fp$na_mask)) fp$na_mask else torch::torch_zeros_like(fp$pixels, dtype = torch::torch_bool())
          })
          b_mask[[b]] <- torch::torch_cat(m_frames, dim = 3L)
        } else {
          b_mask[[b]] <- NULL
        }
        ll_list[[b]] <- f_parts[[1L]]$lonlat
        dts_b <- lapply(f_parts, `[[`, "datetime")
        dt_list[[b]] <- if (all(!vapply(dts_b, is.null, logical(1L)))) unlist(dts_b, use.names = FALSE) else NULL
      }

      pix_all <- torch::torch_cat(b_pix, dim = 1L)
      mask_all <- if (has_any_mask) {
        torch::torch_cat(lapply(seq_len(B), function(b) {
          if (!is.null(b_mask[[b]])) b_mask[[b]] else torch::torch_zeros_like(b_pix[[b]], dtype = torch::torch_bool())
        }), dim = 1L)
      } else {
        NULL
      }
      is_null_ll <- vapply(ll_list, is.null, logical(1L))
      if (isTRUE(infer_lonlat) && any(is_null_ll) && !all(is_null_ll)) {
        cli::cli_abort("Cannot mix georeferenced and unreferenced {.cls SpatRaster} sequences.")
      }
      ll_df <- if (!isTRUE(infer_lonlat) || all(is_null_ll)) NULL else do.call(rbind, ll_list)
      dt_out <- if (all(!vapply(dt_list, is.null, logical(1L)))) dt_list else NULL
      return(list(pixels = pix_all, na_mask = mask_all, lonlat = ll_df, datetime = dt_out, num_frames = T_seq))
    }

    if (all(is_rast_vec)) {
      parts <- lapply(x, .prithvi_raster_to_cthw,
                      spec = spec, num_frames = num_frames,
                      na_action = na_action, infer_lonlat = infer_lonlat)
      shapes <- vapply(parts, function(p) as.integer(p$pixels$shape[-1L]), integer(4L))
      if (any(shapes != shapes[, 1L])) {
        cli::cli_abort("All {.cls SpatRaster} elements in {.arg x} must share identical (C, T, H, W) dimensions.")
      }
      pix_all <- torch::torch_cat(lapply(parts, `[[`, "pixels"), dim = 1L)
      has_m <- vapply(parts, function(p) !is.null(p$na_mask), logical(1L))
      mask_all <- if (any(has_m)) {
        torch::torch_cat(lapply(parts, function(p) {
          if (!is.null(p$na_mask)) p$na_mask else torch::torch_zeros_like(p$pixels, dtype = torch::torch_bool())
        }), dim = 1L)
      } else {
        NULL
      }
      ll_list <- lapply(parts, `[[`, "lonlat")
      is_null_ll <- vapply(ll_list, is.null, logical(1L))
      if (isTRUE(infer_lonlat) && any(is_null_ll) && !all(is_null_ll)) {
        cli::cli_abort("Cannot mix georeferenced and unreferenced {.cls SpatRaster} inputs in a list.")
      }
      ll_df <- if (!isTRUE(infer_lonlat) || all(is_null_ll)) NULL else do.call(rbind, ll_list)
      dts <- lapply(parts, `[[`, "datetime")
      dt_out <- if (all(!vapply(dts, is.null, logical(1L)))) dts else NULL
      return(list(
        pixels = pix_all,
        na_mask = mask_all,
        lonlat = ll_df,
        datetime = dt_out,
        num_frames = parts[[1L]]$num_frames
      ))
    }
  }

  if (is.array(x) && (is.numeric(x) || is.integer(x))) {
    nd <- length(dim(x))
    has_nonfin <- any(is.nan(x) | is.infinite(x))
    if (has_nonfin) {
      cli::cli_abort("Input array contains {.code NaN}/{.code Inf} values; Prithvi fails closed.")
    }
    has_na <- anyNA(x)
    if (has_na && identical(na_action, "error")) {
      cli::cli_abort("Input array contains {.code NA} values; Prithvi fails closed (or pass {.code na_action = \"prithvi_nodata\"}).")
    }
    na_arr <- if (has_na) is.na(x) else NULL
    if (has_na) x[na_arr] <- spec$nodata

    pix <- torch::torch_tensor(x, dtype = torch::torch_float())
    mask_t <- if (has_na) torch::torch_tensor(na_arr, dtype = torch::torch_bool()) else NULL

    if (nd == 3L) {
      pix <- pix$unsqueeze(1L)$unsqueeze(3L)$contiguous() # (1, C, 1, H, W)
      if (!is.null(mask_t)) mask_t <- mask_t$unsqueeze(1L)$unsqueeze(3L)$contiguous()
    } else if (nd == 4L) {
      if (isTRUE(multi_temporal)) {
        pix <- pix$unsqueeze(1L)$contiguous() # (1, C, T, H, W)
        if (!is.null(mask_t)) mask_t <- mask_t$unsqueeze(1L)$contiguous()
      } else {
        pix <- pix$unsqueeze(3L)$contiguous() # (B, C, 1, H, W)
        if (!is.null(mask_t)) mask_t <- mask_t$unsqueeze(3L)$contiguous()
      }
    } else if (nd == 5L) {
      pix <- pix$contiguous()
      if (!is.null(mask_t)) mask_t <- mask_t$contiguous()
    } else {
      cli::cli_abort(
        "Numeric array input must be 3D {.code (C, H, W)}, 4D {.code (B, C, H, W)} / {.code (C, T, H, W)}, or 5D {.code (B, C, T, H, W)}."
      )
    }
    if (!is.null(num_frames) && pix$size(3L) != as.integer(num_frames)) {
      cli::cli_abort("{.arg num_frames} ({num_frames}) does not match tensor temporal dimension ({pix$size(3L)}).")
    }
    return(list(pixels = pix, na_mask = mask_t, lonlat = NULL, datetime = NULL, num_frames = pix$size(3L)))
  }

  if (inherits(x, "torch_tensor")) {
    nd <- x$ndim
    if (nd == 3L) {
      pix <- x$unsqueeze(1L)$unsqueeze(3L)
    } else if (nd == 4L) {
      pix <- if (isTRUE(multi_temporal)) x$unsqueeze(1L) else x$unsqueeze(3L)
    } else if (nd == 5L) {
      pix <- x
    } else {
      cli::cli_abort(
        "Torch tensor input must be 3D {.code (C, H, W)}, 4D {.code (B, C, H, W)} / {.code (C, T, H, W)}, or 5D {.code (B, C, T, H, W)}."
      )
    }
    pix <- pix$to(device = "cpu", dtype = torch::torch_float())$contiguous()
    is_nan <- torch::torch_isnan(pix)
    is_inf <- torch::torch_isinf(pix)
    if (isTRUE(is_inf$any()$item())) {
      cli::cli_abort("Input tensor contains {.code Inf} values; Prithvi fails closed.")
    }
    has_nan <- isTRUE(is_nan$any()$item())
    if (has_nan && identical(na_action, "error")) {
      cli::cli_abort("Input tensor contains {.code NA}/{.code NaN} values; Prithvi fails closed.")
    }
    mask_t <- if (has_nan) is_nan else NULL
    if (has_nan) {
      pix <- torch::torch_where(is_nan, torch::torch_tensor(spec$nodata, dtype = torch::torch_float()), pix)
    }
    if (!is.null(num_frames) && pix$size(3L) != as.integer(num_frames)) {
      cli::cli_abort("{.arg num_frames} ({num_frames}) does not match tensor temporal dimension ({pix$size(3L)}).")
    }
    return(list(pixels = pix, na_mask = mask_t, lonlat = NULL, datetime = NULL, num_frames = pix$size(3L)))
  }

  cli::cli_abort(c(
    "Unsupported input type {.cls {class(x)[1]}}.",
    "i" = "Expected a {.cls terra::SpatRaster}, list of {.cls SpatRaster}s, numeric 3D/4D/5D array, or 3D/4D/5D {.cls torch_tensor}."
  ))
}

.prithvi_to_matrix <- function(t) {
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

#' Prepare 'Prithvi-EO-2.0' Spatio-Temporal Tensors from Rasters or Arrays
#'
#' Converts single-date (`T = 1`) or multi-temporal (`T >= 1`) 6-band HLS
#' inputs into a z-score normalized 5D `(B, 6, T, H, W)` `float32`
#' `torch_tensor`, extracting WGS84 centroids and acquisition timestamps when
#' available.
#'
#' @param x Input data:
#'   * a `terra::SpatRaster` with `6` layers (`T = 1`) or `6 * T` stacked layers
#'     (or a named 10-band Sentinel-2 raster automatically subsetted to the 6
#'     HLS bands);
#'   * a `list` of `B` `SpatRaster`s (`multi_temporal = FALSE`), a `list` of
#'     `T` temporal `SpatRaster`s (`multi_temporal = TRUE`), or a nested `list`
#'     of `B` lists of `T` `SpatRaster`s;
#'   * a numeric `array` or `torch_tensor` of shape `(6, H, W)`, `(B, 6, H, W)`,
#'     `(6, T, H, W)` (`multi_temporal = TRUE`), or `(B, 6, T, H, W)`.
#' @param sensor Preconfigured sensor name from [prithvi_sensors()] (default
#'   `"hls2-s30"`).
#' @param mean,std Optional explicit length-6 numeric vectors overriding sensor
#'   `mean` and `std`.
#' @param gsd Optional positive scalar ground sample distance override (meters).
#' @param num_frames Optional expected temporal frame count `T`.
#' @param multi_temporal Logical; when `TRUE`, interprets a flat `list` of `T`
#'   `SpatRaster`s or a 4D `(6, T, H, W)` array/tensor as a single `B = 1`
#'   multi-temporal sequence of `T` frames (default `FALSE`; automatically set
#'   to `TRUE` when omitted and `attr(x, "multi_temporal")` is `TRUE`, e.g. from
#'   [prithvi_fetch_chip()] with `n_frames > 1`).
#' @param patch_hw Spatial patch edge length (`16L` default for tiny/100M/300M;
#'   `14L` for 600M), or length-3 integer vector `c(P_t, P_h, P_w)`. Spatio-temporal
#'   dimensions must be positive multiples of patch size.
#' @param input_scale Either `"hls"` (default; values already in `0..10000` HLS
#'   surface reflectance units) or `"raw_dn"` (applies sensor `scale_factor` and
#'   `add_offset`, e.g. for raw Landsat Collection-2 Level-2 integers).
#' @param na_action Missing-data policy: `"error"` (default; fail closed on `NA`)
#'   or `"prithvi_nodata"` (replaces `NA` and sensor `nodata` `-9999` values
#'   post-normalization with `1e-4`, matching upstream `inference.py`).
#' @param zero_is_nodata Logical; when `na_action = "prithvi_nodata"`, also
#'   treat exact `0` reflectance values as nodata (`1e-4`), matching `geoseek`
#'   STAC fill conventions (default `FALSE`).
#' @param device Target compute device (default `"cpu"`).
#'
#' @return A named list with `pixels` (`(B, 6, T, H, W)` `float32`
#'   `torch_tensor`), `num_frames`, `inferred_lonlat`, and `inferred_datetime`,
#'   carrying attribute `"spec"`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' x <- array(runif(6 * 4 * 32 * 32, 200, 3000), dim = c(1L, 6L, 4L, 32L, 32L))
#' prep <- prithvi_prepare_tensor(x, sensor = "hls2-s30", patch_hw = 16L)
#' as.integer(prep$pixels$shape)
prithvi_prepare_tensor <- function(x,
                                   sensor = "hls2-s30",
                                   mean = NULL,
                                   std = NULL,
                                   gsd = NULL,
                                   num_frames = NULL,
                                   multi_temporal = FALSE,
                                   patch_hw = 16L,
                                   input_scale = c("hls", "raw_dn"),
                                   na_action = c("error", "prithvi_nodata"),
                                   zero_is_nodata = FALSE,
                                   device = "cpu") {
  if (missing(multi_temporal) && isTRUE(attr(x, "multi_temporal", exact = TRUE))) {
    multi_temporal <- TRUE
  }
  .prithvi_prepare_tensor_impl(
    x = x,
    sensor = sensor,
    mean = mean,
    std = std,
    gsd = gsd,
    num_frames = num_frames,
    multi_temporal = multi_temporal,
    patch_hw = patch_hw,
    input_scale = input_scale,
    na_action = na_action,
    zero_is_nodata = zero_is_nodata,
    device = device,
    infer_lonlat = TRUE
  )
}

.prithvi_normalize_patch_size <- function(patch_hw) {
  if (is.numeric(patch_hw) && length(patch_hw) == 1L) {
    p <- .prithvi_check_pos_int(patch_hw, "patch_hw", min_val = 1L)
    return(c(1L, p, p))
  }
  if (is.numeric(patch_hw) && length(patch_hw) == 2L &&
      all(is.finite(patch_hw)) && all(patch_hw == trunc(patch_hw)) && all(patch_hw >= 1)) {
    return(c(1L, as.integer(patch_hw[1L]), as.integer(patch_hw[2L])))
  }
  if (is.numeric(patch_hw) && length(patch_hw) == 3L &&
      all(is.finite(patch_hw)) && all(patch_hw == trunc(patch_hw)) && all(patch_hw >= 1)) {
    return(as.integer(patch_hw))
  }
  cli::cli_abort("{.arg patch_hw} must be a positive integer or length-3 integer vector {.code c(P_t, P_h, P_w)}.")
}

.prithvi_prepare_tensor_impl <- function(x,
                                         sensor = "hls2-s30",
                                         mean = NULL,
                                         std = NULL,
                                         gsd = NULL,
                                         num_frames = NULL,
                                         multi_temporal = FALSE,
                                         patch_hw = 16L,
                                         input_scale = c("hls", "raw_dn"),
                                         na_action = c("error", "prithvi_nodata"),
                                         zero_is_nodata = FALSE,
                                         device = "cpu",
                                         infer_lonlat = TRUE) {
  .prithvi_require_torch()
  input_scale <- match.arg(input_scale)
  na_action <- match.arg(na_action)
  device <- .prithvi_check_device(device, "device")
  ps3 <- .prithvi_normalize_patch_size(patch_hw)
  if (!is.null(num_frames)) {
    num_frames <- .prithvi_check_pos_int(num_frames, "num_frames", min_val = 1L)
  }
  if (!is.logical(multi_temporal) || length(multi_temporal) != 1L || is.na(multi_temporal)) {
    cli::cli_abort("{.arg multi_temporal} must be {.code TRUE} or {.code FALSE}.")
  }
  if (!is.logical(zero_is_nodata) || length(zero_is_nodata) != 1L || is.na(zero_is_nodata)) {
    cli::cli_abort("{.arg zero_is_nodata} must be {.code TRUE} or {.code FALSE}.")
  }

  spec <- prithvi_sensor_spec(sensor)
  if (!is.null(mean) || !is.null(std)) {
    if (is.null(mean) || is.null(std) || !is.numeric(mean) || !is.numeric(std) ||
        length(mean) != 6L || length(std) != 6L ||
        !all(is.finite(mean)) || !all(is.finite(std)) || !all(std > 0)) {
      cli::cli_abort("Custom {.arg mean} and {.arg std} must both be finite length-6 numeric vectors with {.code std > 0}.")
    }
    spec$mean <- as.numeric(mean)
    spec$std <- as.numeric(std)
    spec$sensor <- "custom"
  }
  if (!is.null(gsd)) {
    if (!is.numeric(gsd) || length(gsd) != 1L || !is.finite(gsd) || gsd <= 0) {
      cli::cli_abort("{.arg gsd} must be a positive finite number.")
    }
    spec$gsd <- as.numeric(gsd)
  } else {
    first_r <- .prithvi_first_spatraster(x)
    if (!is.null(first_r)) {
      g_attr <- attr(first_r, "gsd", exact = TRUE)
      if (is.numeric(g_attr) && length(g_attr) == 1L && is.finite(g_attr) && g_attr > 0) {
        spec$gsd <- as.numeric(g_attr)
      }
    }
  }

  first_r_chk <- .prithvi_first_spatraster(x)
  if (identical(input_scale, "raw_dn") && !is.null(first_r_chk) &&
      identical(attr(first_r_chk, "radiometry", exact = TRUE), "hls_0_10000")) {
    cli::cli_abort(
      "Input {.cls SpatRaster} from {.fn prithvi_fetch_chip} is already harmonized to HLS reflectance ({.val 0..10000}); use {.code input_scale = \"hls\"}."
    )
  }

  conv <- .prithvi_as_bcthw(
    x = x,
    spec = spec,
    num_frames = num_frames,
    multi_temporal = multi_temporal,
    na_action = na_action,
    infer_lonlat = infer_lonlat
  )
  pixels <- conv$pixels
  na_mask <- conv$na_mask

  B <- pixels$size(1L)
  C <- pixels$size(2L)
  T_in <- pixels$size(3L)
  H <- pixels$size(4L)
  W <- pixels$size(5L)
  if (B < 1L) {
    cli::cli_abort("Input batch dimension {.code B} must be >= 1 (got {.val {B}}).")
  }

  if (C != 6L) {
    cli::cli_abort(c(
      "Band count mismatch: input has {.val {C}} channel{?s}, but 'Prithvi-EO-2.0' requires 6 HLS bands.",
      "i" = "Expected bands: {.val {spec$band_names}}."
    ))
  }
  if (T_in < ps3[1L] || (T_in %% ps3[1L] != 0L) ||
      H < ps3[2L] || W < ps3[3L] || (H %% ps3[2L] != 0L) || (W %% ps3[3L] != 0L)) {
    cli::cli_abort(c(
      "Spatio-temporal dimensions ({.val {T_in}}, {.val {H}}, {.val {W}}) must be positive multiples of patch size ({.val {ps3[1]}}, {.val {ps3[2]}}, {.val {ps3[3]}}).",
      "i" = "Nearest valid spatial size: {.val {ceiling(H / ps3[2]) * ps3[2]}} x {.val {ceiling(W / ps3[3]) * ps3[3]}}."
    ))
  }

  nodata_mask <- NULL
  if (identical(na_action, "prithvi_nodata")) {
    nodata_mask <- (pixels == -9999)
    if (is.finite(spec$nodata) && spec$nodata != 0) {
      nodata_mask <- nodata_mask | (pixels == spec$nodata)
    }
    if (isTRUE(zero_is_nodata) || (identical(input_scale, "raw_dn") && isTRUE(spec$nodata == 0))) {
      nodata_mask <- nodata_mask | (pixels == 0)
    }
    if (!is.null(na_mask)) {
      nodata_mask <- nodata_mask | na_mask
    }
  }

  if (identical(input_scale, "raw_dn") && (spec$scale_factor != 1.0 || spec$add_offset != 0.0)) {
    pixels <- pixels * spec$scale_factor + spec$add_offset
  }

  mean_t <- torch::torch_tensor(as.numeric(spec$mean), dtype = torch::torch_float())$view(c(1L, 6L, 1L, 1L, 1L))
  std_t <- torch::torch_tensor(as.numeric(spec$std), dtype = torch::torch_float())$view(c(1L, 6L, 1L, 1L, 1L))
  pixels <- (pixels - mean_t) / std_t

  if (!is.null(nodata_mask) && isTRUE(nodata_mask$any()$item())) {
    pixels <- torch::torch_where(
      nodata_mask,
      torch::torch_tensor(1e-4, dtype = torch::torch_float()),
      pixels
    )
  }

  if (!isTRUE(torch::torch_isfinite(pixels)$all()$item())) {
    cli::cli_abort("Normalized float32 tensor contains non-finite values.")
  }

  device <- as.character(device)[1L]
  if (!identical(device, "cpu")) {
    pixels <- pixels$to(device = device)
  }

  out <- list(
    pixels = pixels,
    num_frames = T_in,
    inferred_lonlat = conv$lonlat,
    inferred_datetime = conv$datetime
  )
  attr(out, "spec") <- spec
  out
}

#' Extract 'Prithvi-EO-2.0' Embeddings from Single-Date or Multi-Temporal Chips
#'
#' Runs a 'Prithvi-EO-2.0' Vision Transformer encoder (`tiny-TL`, `100M-TL`,
#' `300M`, `300M-TL`, `600M`, `600M-TL`, or [prithvi_synthetic_encoder()]) over
#' single-date (`T = 1`) or multi-temporal (`T >= 1`) HLS satellite imagery and
#' returns pooled `[CLS]` and/or mean-pooled spatio-temporal patch embeddings as
#' a `"prithvi_embeddings"` object.
#'
#' @inheritParams prithvi_prepare_tensor
#' @param model A `PrithviEncoder` `torch::nn_module` returned by
#'   [prithvi_load_encoder()] or [prithvi_synthetic_encoder()].
#' @param pooling Character vector of poolings to compute: `"mean"`, `"cls"`, or
#'   both (default `c("mean", "cls")`).
#' @param metadata Metadata injection mode: `"none"` (default; omits temporal
#'   and location coordinates across all models to prevent spatial/date shortcut
#'   leakage), `"full"`, `"time"`, or `"location"`. Note: coordinate encodings
#'   are active only on `-TL` architectures (`model$temporal_encoding` /
#'   `model$location_encoding`).
#' @param datetime Optional acquisition dates/timestamps used when `metadata` is
#'   `"full"` or `"time"` (inferred from `SpatRaster` attributes or
#'   `terra::time()` when `NULL`).
#' @param lonlat Optional WGS84 `(lon, lat)` coordinates used when `metadata` is
#'   `"full"` or `"location"` (inferred from georeferenced `SpatRaster`s when
#'   `NULL`).
#' @param batch_size Positive integer mini-batch size per forward pass (default
#'   `16L`; lowered automatically to `4L` on `xpu`/`mps` when unspecified).
#' @param ids Optional observation identifier vector of length `B`.
#'
#' @return An S3 object of class `"prithvi_embeddings"` (see
#'   [new_prithvi_embeddings()]).
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' x <- array(runif(2 * 6 * 3 * 32 * 32, 200, 3000), dim = c(2L, 6L, 3L, 32L, 32L))
#' emb <- prithvi_embed(x, model = mini, sensor = "hls2-s30")
#' dim(emb)
prithvi_embed <- function(x,
                          model,
                          sensor = "hls2-s30",
                          mean = NULL,
                          std = NULL,
                          gsd = NULL,
                          num_frames = NULL,
                          multi_temporal = FALSE,
                          pooling = c("mean", "cls"),
                          metadata = c("none", "full", "time", "location"),
                          datetime = NULL,
                          lonlat = NULL,
                          batch_size = 16L,
                          input_scale = c("hls", "raw_dn"),
                          na_action = c("error", "prithvi_nodata"),
                          zero_is_nodata = FALSE,
                          ids = NULL) {
  .prithvi_require_torch()
  bs_missing <- missing(batch_size)
  if (missing(multi_temporal) && isTRUE(attr(x, "multi_temporal", exact = TRUE))) {
    multi_temporal <- TRUE
  }
  pooling <- unique(as.character(pooling))
  if (length(pooling) == 0L || !all(pooling %in% c("mean", "cls"))) {
    cli::cli_abort("{.arg pooling} must contain {.val mean} and/or {.val cls}.")
  }
  metadata <- match.arg(metadata)
  input_scale <- match.arg(input_scale)
  na_action <- match.arg(na_action)
  batch_size <- .prithvi_check_pos_int(batch_size, "batch_size", min_val = 1L)
  if (is.null(model) || !inherits(model, "nn_module")) {
    cli::cli_abort("{.arg model} must be a 'Prithvi-EO-2.0' encoder ({.cls nn_module}).")
  }
  .prithvi_check_model_metadata_compat(model, metadata)

  device <- .prithvi_model_device(model)
  if (bs_missing && (startsWith(device, "xpu") || startsWith(device, "mps"))) {
    batch_size <- 4L
  }
  ps3 <- .prithvi_model_patch_size(model)
  need_ll <- (metadata %in% c("full", "location")) && is.null(lonlat)

  prep <- .prithvi_prepare_tensor_impl(
    x = x,
    sensor = sensor,
    mean = mean,
    std = std,
    gsd = gsd,
    num_frames = num_frames,
    multi_temporal = multi_temporal,
    patch_hw = ps3,
    input_scale = input_scale,
    na_action = na_action,
    zero_is_nodata = zero_is_nodata,
    device = "cpu",
    infer_lonlat = need_ll
  )

  pixels <- prep$pixels
  T_in <- prep$num_frames
  spec <- attr(prep, "spec")
  B <- pixels$size(1L)

  if (is.null(ids)) {
    nx <- if (is.list(x) && !isTRUE(multi_temporal)) names(x) else NULL
    if (!is.null(nx) && length(nx) == B && !anyNA(nx) && all(nzchar(nx)) && anyDuplicated(nx) == 0L) {
      ids <- as.character(nx)
    } else {
      ids <- seq_len(B)
    }
  } else if (length(ids) != B) {
    cli::cli_abort("{.arg ids} must have length {.val {B}} (got {.val {length(ids)}}).")
  }

  ll_use <- if (!is.null(lonlat)) lonlat else prep$inferred_lonlat
  dt_use <- if (!is.null(datetime)) datetime else prep$inferred_datetime
  meta <- prithvi_encode_metadata(
    batch_size = B,
    num_frames = T_in,
    datetime = dt_use,
    lonlat = ll_use,
    metadata = metadata,
    device = "cpu"
  )

  want_cls <- "cls" %in% pooling
  want_mean <- "mean" %in% pooling
  cls_chunks <- list()
  mean_chunks <- list()
  f32 <- torch::torch_float()

  was_training <- isTRUE(model$training)
  if (was_training) {
    model$eval()
    on.exit(model$train(TRUE), add = TRUE)
  }

  torch::with_no_grad({
    for (start in seq.int(1L, B, by = batch_size)) {
      len <- min(batch_size, B - start + 1L)
      pix_c <- pixels$narrow(1L, start, len)
      tc_c <- if (!is.null(meta$temporal_coords)) meta$temporal_coords$narrow(1L, start, len) else NULL
      lc_c <- if (!is.null(meta$location_coords)) meta$location_coords$narrow(1L, start, len) else NULL
      if (!identical(device, "cpu")) {
        pix_c <- pix_c$to(device = device)
        if (!is.null(tc_c)) tc_c <- tc_c$to(device = device)
        if (!is.null(lc_c)) lc_c <- lc_c$to(device = device)
      }
      out <- model(pix_c, temporal_coords = tc_c, location_coords = lc_c)
      if (want_cls) {
        cls_chunks[[length(cls_chunks) + 1L]] <- out$cls$to(device = "cpu", dtype = f32)$contiguous()
      }
      if (want_mean) {
        mean_chunks[[length(mean_chunks) + 1L]] <- out$mean$to(device = "cpu", dtype = f32)$contiguous()
      }
      rm(pix_c, tc_c, lc_c, out)
    }
  })

  emb_cls <- if (want_cls) .prithvi_to_matrix(torch::torch_cat(cls_chunks, dim = 1L)) else NULL
  emb_mean <- if (want_mean) .prithvi_to_matrix(torch::torch_cat(mean_chunks, dim = 1L)) else NULL

  new_prithvi_embeddings(
    emb_mean = emb_mean,
    emb_cls = emb_cls,
    ids = ids,
    model_id = .prithvi_model_id(model),
    num_frames = T_in,
    sensor = spec$sensor,
    gsd = spec$gsd,
    metadata_mode = metadata,
    weights_sha256 = .prithvi_weights_sha256(model)
  )
}

#' Extract Dense Patch Embeddings as a 'SpatRaster'
#'
#' Runs a 'Prithvi-EO-2.0' encoder on a single chip or single multi-temporal
#' sequence (`B = 1`, `T >= 1`) and returns the spatial patch representation on
#' grid `(H / P, W / P)` aligned to the input extent and CRS. For multi-temporal
#' sequences (`T > 1`), patch tokens `(T, H/P, W/P, D)` can either be averaged
#' across time (`temporal_pooling = "mean"`, yielding `D` layers) or
#' concatenated across time (`temporal_pooling = "concat"`, yielding `T * D`
#' layers matching TerraTorch `prepare_features_for_image_model`).
#'
#' @inheritParams prithvi_embed
#' @param n_pcs Optional positive integer number of principal components via
#'   `stats::prcomp(center = TRUE, scale. = FALSE)`.
#' @param temporal_pooling Temporal aggregation across `T` frames: `"mean"`
#'   (default; `(H/P, W/P, D)`) or `"concat"` (`(H/P, W/P, T * D)`).
#'
#' @return A `terra::SpatRaster` of dimension `(H / P, W / P)` sharing the
#'   spatial extent and CRS of `x`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' r <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 200, 3000))
#' pr <- prithvi_embed_patches(r, model = mini, n_pcs = 3L)
#' pr
prithvi_embed_patches <- function(x,
                                  model,
                                  sensor = "hls2-s30",
                                  mean = NULL,
                                  std = NULL,
                                  gsd = NULL,
                                  num_frames = NULL,
                                  multi_temporal = FALSE,
                                  n_pcs = NULL,
                                  temporal_pooling = c("mean", "concat"),
                                  metadata = c("none", "full", "time", "location"),
                                  datetime = NULL,
                                  lonlat = NULL,
                                  input_scale = c("hls", "raw_dn"),
                                  na_action = c("error", "prithvi_nodata"),
                                  zero_is_nodata = FALSE) {
  .prithvi_require_torch()
  if (missing(multi_temporal) && isTRUE(attr(x, "multi_temporal", exact = TRUE))) {
    multi_temporal <- TRUE
  }
  metadata <- match.arg(metadata)
  temporal_pooling <- match.arg(temporal_pooling)
  input_scale <- match.arg(input_scale)
  na_action <- match.arg(na_action)
  if (!is.null(n_pcs)) {
    n_pcs <- .prithvi_check_pos_int(n_pcs, "n_pcs", min_val = 1L)
  }
  if (is.null(model) || !inherits(model, "nn_module")) {
    cli::cli_abort("{.arg model} must be a 'Prithvi-EO-2.0' encoder ({.cls nn_module}).")
  }
  .prithvi_check_model_metadata_compat(model, metadata)

  # Unwrap 1-element list of SpatRaster when not multi_temporal
  if (is.list(x) && length(x) == 1L && inherits(x[[1L]], "SpatRaster") && !isTRUE(multi_temporal)) {
    x <- x[[1L]]
  }
  ref_rast <- .prithvi_first_spatraster(x)

  device <- .prithvi_model_device(model)
  ps3 <- .prithvi_model_patch_size(model)
  need_ll <- (metadata %in% c("full", "location")) && is.null(lonlat)

  prep <- .prithvi_prepare_tensor_impl(
    x = x,
    sensor = sensor,
    mean = mean,
    std = std,
    gsd = gsd,
    num_frames = num_frames,
    multi_temporal = multi_temporal,
    patch_hw = ps3,
    input_scale = input_scale,
    na_action = na_action,
    zero_is_nodata = zero_is_nodata,
    device = "cpu",
    infer_lonlat = need_ll
  )
  pixels <- prep$pixels
  if (pixels$size(1L) != 1L) {
    cli::cli_abort(c(
      "{.fun prithvi_embed_patches} expects a single location ({.code B = 1}).",
      "i" = "If {.arg x} is a multi-temporal list of {.cls SpatRaster} frames for one site, pass {.code multi_temporal = TRUE}."
    ))
  }
  if (!identical(device, "cpu")) {
    pixels <- pixels$to(device = device)
  }

  T_in <- prep$num_frames
  ll_use <- if (!is.null(lonlat)) lonlat else prep$inferred_lonlat
  dt_use <- if (!is.null(datetime)) datetime else prep$inferred_datetime
  meta <- prithvi_encode_metadata(
    batch_size = 1L,
    num_frames = T_in,
    datetime = dt_use,
    lonlat = ll_use,
    metadata = metadata,
    device = device
  )

  was_training <- isTRUE(model$training)
  if (was_training) {
    model$eval()
    on.exit(model$train(TRUE), add = TRUE)
  }

  out <- torch::with_no_grad(
    model(pixels, temporal_coords = meta$temporal_coords, location_coords = meta$location_coords)
  )
  tokens <- out$tokens
  grid_size <- out$grid_size # c(t_p, h_p, w_p)
  t_p <- as.integer(grid_size[1L])
  h_p <- as.integer(grid_size[2L])
  w_p <- as.integer(grid_size[3L])
  D <- tokens$size(3L)
  n_seq <- tokens$size(2L)

  patch_3d <- tokens$narrow(2L, 2L, n_seq - 1L)$squeeze(1L)$to(device = "cpu", dtype = torch::torch_float())$contiguous()
  # Shape: (t_p * h_p * w_p, D) -> view(t_p, h_p * w_p, D)
  patch_thd <- patch_3d$view(c(t_p, h_p * w_p, D))
  patch_spatial <- if (t_p == 1L) {
    patch_thd$squeeze(1L)
  } else if (identical(temporal_pooling, "mean")) {
    patch_thd$mean(dim = 1L)
  } else {
    # concat: (t_p, L_hw, D) -> (L_hw, t_p, D) -> (L_hw, t_p * D)
    patch_thd$permute(c(2L, 1L, 3L))$contiguous()$view(c(h_p * w_p, t_p * D))
  }
  patch_mat <- .prithvi_to_matrix(patch_spatial)

  if (!is.null(n_pcs)) {
    if (nrow(patch_mat) < 2L) {
      cli::cli_abort("PCA requires at least 2 spatial patch cells (got {nrow(patch_mat)}).")
    }
    pca <- stats::prcomp(patch_mat, center = TRUE, scale. = FALSE)
    nz_rank <- sum(pca$sdev > 1e-12)
    max_pcs <- min(nrow(patch_mat) - 1L, ncol(pca$x), nz_rank)
    if (max_pcs < 1L) {
      cli::cli_abort("Patch tokens have zero spatial variance; cannot compute PCA.")
    }
    if (n_pcs > max_pcs) {
      cli::cli_abort("{.arg n_pcs} ({n_pcs}) exceeds maximum usable rank ({max_pcs}).")
    }
    patch_mat <- pca$x[, seq_len(n_pcs), drop = FALSE]
    layer_names <- paste0("prithvi_pc_", sprintf("%02d", seq_len(n_pcs)))
  } else if (t_p > 1L && identical(temporal_pooling, "concat")) {
    t_rep <- rep(seq_len(t_p), each = D)
    d_rep <- rep(seq_len(D), times = t_p)
    layer_names <- sprintf("prithvi_t%d_dim_%04d", t_rep, d_rep)
  } else {
    layer_names <- paste0("prithvi_dim_", sprintf("%04d", seq_len(ncol(patch_mat))))
  }

  r_out <- terra::rast(nrows = h_p, ncols = w_p, nlyr = ncol(patch_mat))
  if (!is.null(ref_rast)) {
    terra::ext(r_out) <- terra::ext(ref_rast)
    cx <- terra::crs(ref_rast)
    terra::crs(r_out) <- if (length(cx) == 0L || is.na(cx)) "" else cx
  } else {
    terra::ext(r_out) <- c(0, w_p, 0, h_p)
    terra::crs(r_out) <- ""
  }
  terra::values(r_out) <- patch_mat
  names(r_out) <- layer_names
  r_out
}
