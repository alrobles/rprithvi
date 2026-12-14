#' 1D Sine-Cosine Positional Encoding ('Prithvi-EO-2.0')
#'
#' Computes the 1D sinusoidal positional encoding used by the 'Prithvi-EO-2.0'
#' temporal and geographic coordinate encoders. Matches upstream
#' `prithvi_mae._get_1d_sincos_embed_from_grid_torch` bit-for-bit: frequencies
#' divide `0:(embed_dim / 2 - 1)` by `embed_dim / 2` (rather than `half - 1`)
#' and concatenate all `sin` channels before all `cos` channels.
#'
#' @param pos Numeric vector or floating-point `torch_tensor` of positions to
#'   encode (length `M`).
#' @param embed_dim Positive even integer feature dimension.
#' @param temperature Positive numeric frequency base (default `10000`).
#'
#' @return A contiguous `torch_tensor` of shape `(M, embed_dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe <- posemb_sincos_1d_prithvi(c(0, 1, 2, 3), embed_dim = 64L)
#' as.integer(pe$shape)
posemb_sincos_1d_prithvi <- function(pos, embed_dim = 64L, temperature = 10000) {
  .prithvi_require_torch()
  embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 2L, multiple_of = 2L)
  if (!is.numeric(temperature) || length(temperature) != 1L ||
      !is.finite(temperature) || temperature <= 0) {
    cli::cli_abort("{.arg temperature} must be a positive finite number.")
  }
  temperature <- as.numeric(temperature)

  if (inherits(pos, "torch_tensor")) {
    if (pos$numel() < 1L) {
      cli::cli_abort("{.arg pos} tensor must be non-empty.")
    }
    if (!isTRUE(pos$dtype$is_floating_point)) {
      pos <- pos$to(dtype = torch::torch_float())
    }
    if (!isTRUE(torch::torch_isfinite(pos)$all()$item())) {
      cli::cli_abort("{.arg pos} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
    }
    dev <- pos$device
    dt <- pos$dtype
    pos_t <- pos$reshape(-1L)
  } else if (is.numeric(pos) && !is.factor(pos)) {
    if (length(pos) < 1L) {
      cli::cli_abort("{.arg pos} must have length >= 1.")
    }
    if (!all(is.finite(pos))) {
      cli::cli_abort("{.arg pos} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
    }
    dev <- "cpu"
    dt <- torch::torch_float()
    pos_t <- torch::torch_tensor(as.numeric(pos), dtype = dt, device = dev)$reshape(-1L)
    if (!isTRUE(torch::torch_isfinite(pos_t)$all()$item())) {
      cli::cli_abort("{.arg pos} contains values that overflow {.val float32}.")
    }
  } else {
    cli::cli_abort("{.arg pos} must be a numeric vector or {.cls torch_tensor}.")
  }

  half <- as.integer(embed_dim %/% 2L)
  comp_dt <- if (dt == torch::torch_float64()) torch::torch_float64() else torch::torch_float()
  pos_comp <- if (pos_t$dtype != comp_dt) pos_t$to(dtype = comp_dt) else pos_t
  omega <- torch::torch_arange(
    start = 0,
    end = half - 1L,
    device = dev,
    dtype = comp_dt
  ) / (as.numeric(embed_dim) / 2.0)
  omega <- 1.0 / (temperature ^ omega)
  scaled <- pos_comp$unsqueeze(2L) * omega$unsqueeze(1L)
  out <- torch::torch_cat(list(scaled$sin(), scaled$cos()), dim = 2L)
  if (out$dtype != dt) {
    out <- out$to(dtype = dt)
  }
  out$contiguous()
}

#' 3D Spatio-Temporal Sine-Cosine Positional Encoding ('Prithvi-EO-2.0')
#'
#' Computes the deterministic 3D sinusoidal positional encoding over
#' `(t_size, h_size, w_size)` patch grids matching
#' `prithvi_mae.get_3d_sincos_pos_embed` bit-for-bit. Partitions `embed_dim`
#' (`embed_dim %% 16 == 0`) into `(6/16, 6/16, 4/16)` channels for width,
#' height, and time respectively, evaluates trigonometric tables in IEEE-754
#' `float64` before casting to `float32`, concatenates `[w, h, t]` columns with
#' `w` varying fastest across tokens, and optionally prepends a zero `[CLS]`
#' row.
#'
#' @param grid_size Integer vector `c(t_size, h_size, w_size)` of positive grid
#'   extents.
#' @param embed_dim Positive integer embedding dimension divisible by `16`
#'   (default `1024L`).
#' @param add_cls_token Logical; whether to prepend a zero row for `[CLS]`
#'   (default `TRUE`).
#' @param device Target `'LibTorch'` device (default `"cpu"`).
#'
#' @return A contiguous `float32` `torch_tensor` of shape
#'   `(1, 1 + t*h*w, embed_dim)` when `add_cls_token = TRUE`, or
#'   `(1, t*h*w, embed_dim)` when `add_cls_token = FALSE`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe3d <- posemb_sincos_3d(c(4L, 14L, 14L), embed_dim = 192L)
#' as.integer(pe3d$shape)
posemb_sincos_3d <- function(grid_size,
                             embed_dim = 1024L,
                             add_cls_token = TRUE,
                             device = "cpu") {
  .prithvi_require_torch()
  embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 16L, multiple_of = 16L)
  if (!is.numeric(grid_size) || length(grid_size) != 3L ||
      any(!is.finite(grid_size)) || any(grid_size != trunc(grid_size)) ||
      any(grid_size < 1)) {
    cli::cli_abort("{.arg grid_size} must be a length-3 positive integer vector {.code c(t, h, w)}.")
  }
  if (!is.logical(add_cls_token) || length(add_cls_token) != 1L || is.na(add_cls_token)) {
    cli::cli_abort("{.arg add_cls_token} must be {.code TRUE} or {.code FALSE}.")
  }

  t_size <- as.integer(grid_size[[1L]])
  h_size <- as.integer(grid_size[[2L]])
  w_size <- as.integer(grid_size[[3L]])

  w_dim <- as.integer((embed_dim %/% 16L) * 6L)
  h_dim <- as.integer((embed_dim %/% 16L) * 6L)
  t_dim <- as.integer((embed_dim %/% 16L) * 4L)

  sincos_1d_f64 <- function(n_pos, d) {
    half <- as.integer(d %/% 2L)
    omega <- seq.int(0L, half - 1L) / (as.double(d) / 2.0)
    omega <- 1.0 / (10000.0 ^ omega)
    pos <- as.double(seq.int(0L, n_pos - 1L))
    ang <- outer(pos, omega, "*")
    cbind(sin(ang), cos(ang))
  }

  w_tbl <- sincos_1d_f64(w_size, w_dim)
  h_tbl <- sincos_1d_f64(h_size, h_dim)
  t_tbl <- sincos_1d_f64(t_size, t_dim)

  w_idx <- rep(seq_len(w_size), times = t_size * h_size)
  h_idx <- rep(rep(seq_len(h_size), each = w_size), times = t_size)
  t_idx <- rep(seq_len(t_size), each = h_size * w_size)

  pos_mat <- cbind(
    w_tbl[w_idx, , drop = FALSE],
    h_tbl[h_idx, , drop = FALSE],
    t_tbl[t_idx, , drop = FALSE]
  )
  if (isTRUE(add_cls_token)) {
    pos_mat <- rbind(matrix(0.0, nrow = 1L, ncol = embed_dim), pos_mat)
  }
  storage.mode(pos_mat) <- "double"

  torch::torch_tensor(
    pos_mat,
    dtype = torch::torch_float(),
    device = device
  )$unsqueeze(1L)$contiguous()
}

#' Interpolate 'Prithvi-EO-2.0' 3D Positional Encoding Across Arbitrary Grids
#'
#' Reproduces `prithvi_mae._interpolate_pos_encoding`: evaluates exact 3D
#' sinusoidal embeddings at `(t_patches, base_h, base_w)` and, whenever
#' `(h_patches, w_patches)` differs from `(base_h, base_w)`, applies per-frame
#' 2D bicubic interpolation (`align_corners = TRUE`) across spatial patch tokens.
#'
#' @param grid_size Target patch grid `c(t_patches, h_patches, w_patches)`.
#' @param base_hw Base pretraining spatial grid `c(base_h, base_w)` or scalar
#'   (`14L` for `patch_size = 16` at `224x224`; `16L` for `patch_size = 14`).
#' @param embed_dim Positive integer embedding dimension divisible by `16`.
#' @param device Target `'LibTorch'` device (default `"cpu"`).
#'
#' @return A contiguous `float32` `torch_tensor` of shape
#'   `(1, 1 + t_patches * h_patches * w_patches, embed_dim)`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe_interp <- prithvi_interpolate_pos_encoding(c(1L, 16L, 16L), base_hw = 14L, embed_dim = 192L)
#' as.integer(pe_interp$shape)
prithvi_interpolate_pos_encoding <- function(grid_size,
                                             base_hw = 14L,
                                             embed_dim = 1024L,
                                             device = "cpu") {
  .prithvi_require_torch()
  embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 16L, multiple_of = 16L)
  if (!is.numeric(grid_size) || length(grid_size) != 3L ||
      any(!is.finite(grid_size)) || any(grid_size != trunc(grid_size)) ||
      any(grid_size < 1)) {
    cli::cli_abort("{.arg grid_size} must be a length-3 positive integer vector {.code c(t, h, w)}.")
  }
  if (!is.numeric(base_hw) || !(length(base_hw) %in% c(1L, 2L)) ||
      any(!is.finite(base_hw)) || any(base_hw != trunc(base_hw)) || any(base_hw < 1)) {
    cli::cli_abort("{.arg base_hw} must be a positive integer scalar or length-2 vector.")
  }

  t_p <- as.integer(grid_size[[1L]])
  h_p <- as.integer(grid_size[[2L]])
  w_p <- as.integer(grid_size[[3L]])
  h_0 <- as.integer(base_hw[[1L]])
  w_0 <- as.integer(if (length(base_hw) == 2L) base_hw[[2L]] else base_hw[[1L]])

  if (h_p == h_0 && w_p == w_0) {
    return(posemb_sincos_3d(c(t_p, h_0, w_0), embed_dim = embed_dim, add_cls_token = TRUE, device = device))
  }

  # Compute bicubic interpolation on CPU float32 for guaranteed cross-backend parity
  pos_cpu <- posemb_sincos_3d(c(t_p, h_0, w_0), embed_dim = embed_dim, add_cls_token = TRUE, device = "cpu")
  cls_pos <- pos_cpu$narrow(2L, 1L, 1L)
  patch_pos <- pos_cpu$narrow(2L, 2L, t_p * h_0 * w_0)
  patch_4d <- patch_pos$reshape(c(t_p, h_0, w_0, embed_dim))$permute(c(1L, 4L, 2L, 3L))$contiguous()
  interp <- torch::nnf_interpolate(
    patch_4d,
    size = c(h_p, w_p),
    mode = "bicubic",
    align_corners = TRUE
  )
  patch_out <- interp$permute(c(1L, 3L, 4L, 2L))$contiguous()$view(c(1L, t_p * h_p * w_p, embed_dim))
  out <- torch::torch_cat(list(cls_pos, patch_out), dim = 2L)$contiguous()
  if (!identical(as.character(device), "cpu")) {
    out <- out$to(device = device)
  }
  out
}

#' 'Prithvi-EO-2.0-TL' Temporal Coordinate Encoder Module
#'
#' Encodes per-frame calendar `(year, julian_day)` tensors of shape `(B, T, 2)`
#' into `(B, T * tokens_per_frame, embed_dim)` using learned or unit scaling,
#' matching `prithvi_mae.TemporalEncoder` (`temporal_embed_enc.scale`).
#'
#' @param embed_dim Positive even integer embedding dimension.
#' @param trainable_scale Logical; when `TRUE` (default for `-TL` checkpoints),
#'   `scale` is registered as a learnable `nn_parameter` initialized at `0.1`;
#'   when `FALSE`, registered as a fixed `nn_buffer` of `1.0`.
#'
#' @return A `torch::nn_module` instance (`PrithviTemporalEncoder`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' te <- prithvi_temporal_encoder(embed_dim = 32L, trainable_scale = TRUE)
#' tc <- torch::torch_tensor(array(c(2024, 180), dim = c(1L, 1L, 2L)))
#' as.integer(te(tc, tokens_per_frame = 4L)$shape)
prithvi_temporal_encoder <- torch::nn_module(
  "PrithviTemporalEncoder",
  initialize = function(embed_dim = 1024L, trainable_scale = TRUE) {
    .prithvi_require_torch()
    embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 4L, multiple_of = 4L)
    self$embed_dim <- embed_dim
    self$year_embed_dim <- as.integer(embed_dim %/% 2L)
    self$julian_day_embed_dim <- as.integer(embed_dim - self$year_embed_dim)

    if (isTRUE(trainable_scale)) {
      self$scale <- torch::nn_parameter(torch::torch_full(1L, 0.1, dtype = torch::torch_float()))
    } else {
      self$scale <- torch::nn_buffer(torch::torch_ones(1L, dtype = torch::torch_float()))
    }
  },
  forward = function(temporal_coords, tokens_per_frame = NULL) {
    if (!inherits(temporal_coords, "torch_tensor") || temporal_coords$ndim != 3L ||
        temporal_coords$size(3L) != 2L) {
      cli::cli_abort("{.arg temporal_coords} must be a 3D {.cls torch_tensor} of shape {.val (B, T, 2)}.")
    }
    B <- temporal_coords$size(1L)
    T_frames <- temporal_coords$size(2L)
    ref <- self$scale
    tc_f32 <- temporal_coords$to(device = ref$device, dtype = torch::torch_float())
    if (!isTRUE(torch::torch_isfinite(tc_f32)$all()$item())) {
      cli::cli_abort("{.arg temporal_coords} contains non-finite values.")
    }

    yr <- posemb_sincos_1d_prithvi(
      tc_f32[, , 1L]$reshape(-1L),
      embed_dim = self$year_embed_dim
    )$reshape(c(B, T_frames, self$year_embed_dim))
    jd <- posemb_sincos_1d_prithvi(
      tc_f32[, , 2L]$reshape(-1L),
      embed_dim = self$julian_day_embed_dim
    )$reshape(c(B, T_frames, self$julian_day_embed_dim))

    emb <- ref$to(dtype = torch::torch_float()) * torch::torch_cat(list(yr, jd), dim = 3L)
    if (!is.null(tokens_per_frame)) {
      tpf <- .prithvi_check_pos_int(tokens_per_frame, "tokens_per_frame", min_val = 1L)
      emb <- torch::torch_repeat_interleave(emb, repeats = tpf, dim = 2L)
    }
    if (emb$dtype != ref$dtype) {
      emb <- emb$to(dtype = ref$dtype)
    }
    emb
  }
)

#' 'Prithvi-EO-2.0-TL' Geographic Location Encoder Module
#'
#' Encodes per-chip `(latitude, longitude)` tensors of shape `(B, 2)` (`lat` in
#' column 1, `lon` in column 2) into `(B, 1, embed_dim)`, matching
#' `prithvi_mae.LocationEncoder` (`location_embed_enc.scale`).
#'
#' @inheritParams prithvi_temporal_encoder
#'
#' @return A `torch::nn_module` instance (`PrithviLocationEncoder`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' le <- prithvi_location_encoder(embed_dim = 32L, trainable_scale = TRUE)
#' lc <- torch::torch_tensor(matrix(c(19.24, -103.65), nrow = 1L))
#' as.integer(le(lc)$shape)
prithvi_location_encoder <- torch::nn_module(
  "PrithviLocationEncoder",
  initialize = function(embed_dim = 1024L, trainable_scale = TRUE) {
    .prithvi_require_torch()
    embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 4L, multiple_of = 4L)
    self$embed_dim <- embed_dim
    self$lat_embed_dim <- as.integer(embed_dim %/% 2L)
    self$lon_embed_dim <- as.integer(embed_dim - self$lat_embed_dim)

    if (isTRUE(trainable_scale)) {
      self$scale <- torch::nn_parameter(torch::torch_full(1L, 0.1, dtype = torch::torch_float()))
    } else {
      self$scale <- torch::nn_buffer(torch::torch_ones(1L, dtype = torch::torch_float()))
    }
  },
  forward = function(location_coords) {
    if (!inherits(location_coords, "torch_tensor") || location_coords$ndim != 2L ||
        location_coords$size(2L) != 2L) {
      cli::cli_abort("{.arg location_coords} must be a 2D {.cls torch_tensor} of shape {.val (B, 2)} ({.code [lat, lon]}).")
    }
    B <- location_coords$size(1L)
    ref <- self$scale
    lc_f32 <- location_coords$to(device = ref$device, dtype = torch::torch_float())
    if (!isTRUE(torch::torch_isfinite(lc_f32)$all()$item())) {
      cli::cli_abort("{.arg location_coords} contains non-finite values.")
    }

    lat_emb <- posemb_sincos_1d_prithvi(
      lc_f32[, 1L]$reshape(-1L),
      embed_dim = self$lat_embed_dim
    )$reshape(c(B, 1L, self$lat_embed_dim))
    lon_emb <- posemb_sincos_1d_prithvi(
      lc_f32[, 2L]$reshape(-1L),
      embed_dim = self$lon_embed_dim
    )$reshape(c(B, 1L, self$lon_embed_dim))

    emb <- ref$to(dtype = torch::torch_float()) * torch::torch_cat(list(lat_emb, lon_emb), dim = 3L)
    if (emb$dtype != ref$dtype) {
      emb <- emb$to(dtype = ref$dtype)
    }
    emb
  }
)

#' Encode 'Prithvi-EO-2.0' Temporal and Geographic Metadata Tensors
#'
#' Builds the `(B, T, 2)` `temporal_coords` (`[year, julian_day]`) and `(B, 2)`
#' `location_coords` (`[lat, lon]`) tensors consumed by `-TL` 'Prithvi-EO-2.0'
#' encoders. By default (`metadata = "none"`), both entries are `NULL`, invoking
#' Prithvi's pretrained coordinate-dropout pathway and preventing geographic or
#' seasonal shortcut leakage during ecological evaluation.
#'
#' @param batch_size Positive integer batch size `B`.
#' @param num_frames Positive integer temporal sequence length `T` (default
#'   `1L`).
#' @param datetime Optional acquisition dates/timestamps:
#'   * ISO-8601 character vector, `Date`, or `POSIXt` of length `1`, `T`
#'     (recycled across `B`), `B` (when `T == 1`), or `B * T`;
#'   * a `list` of length `B`, each containing `T` timestamps; or
#'   * a numeric matrix `(T, 2)` / 3D array `(B, T, 2)` giving `[year, julian_day]`.
#'   Required when `metadata` is `"full"` or `"time"`.
#' @param lonlat Optional WGS84 coordinates in user-standard `(lon, lat)` order:
#'   length-2 numeric vector `c(lon, lat)`, 2-column matrix `(B, 2)`, or
#'   `data.frame` with `lon`/`lat` columns. Converted internally to Prithvi's
#'   `[lat, lon]` tensor layout. Required when `metadata` is `"full"` or
#'   `"location"`.
#' @param metadata One of `"none"` (default), `"full"`, `"time"`, or
#'   `"location"`.
#' @param device Target `'LibTorch'` device (default `"cpu"`).
#'
#' @return A named list `list(temporal_coords = ..., location_coords = ...)`
#'   where disabled components are `NULL`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' prithvi_encode_metadata(batch_size = 2L, num_frames = 4L, metadata = "none")
#' prithvi_encode_metadata(
#'   batch_size = 1L,
#'   num_frames = 2L,
#'   datetime = c("2024-03-15", "2024-08-20"),
#'   lonlat = c(-103.6583, 19.2431),
#'   metadata = "full"
#' )
prithvi_encode_metadata <- function(batch_size,
                                    num_frames = 1L,
                                    datetime = NULL,
                                    lonlat = NULL,
                                    metadata = c("none", "full", "time", "location"),
                                    device = "cpu") {
  .prithvi_require_torch()
  metadata <- rlang::arg_match(metadata)
  batch_size <- .prithvi_check_pos_int(batch_size, "batch_size", min_val = 1L)
  num_frames <- .prithvi_check_pos_int(num_frames, "num_frames", min_val = 1L)

  if (identical(metadata, "none")) {
    return(list(temporal_coords = NULL, location_coords = NULL))
  }

  want_time <- metadata %in% c("full", "time")
  want_loc <- metadata %in% c("full", "location")

  tc_tensor <- NULL
  if (want_time) {
    if (is.null(datetime)) {
      cli::cli_abort("{.arg datetime} is required when {.code metadata = {.val {metadata}}}.")
    }
    tc_arr <- .prithvi_parse_temporal_coords(datetime, batch_size = batch_size, num_frames = num_frames)
    tc_tensor <- torch::torch_tensor(tc_arr, dtype = torch::torch_float(), device = device)$contiguous()
  }

  lc_tensor <- NULL
  if (want_loc) {
    if (is.null(lonlat)) {
      cli::cli_abort("{.arg lonlat} is required when {.code metadata = {.val {metadata}}}.")
    }
    coords <- .prithvi_parse_lonlat(lonlat, batch_size = batch_size, allow_recycle = TRUE)
    # Swap (lon, lat) -> Prithvi LocationEncoder [lat, lon]
    latlon_mat <- cbind(as.double(coords$lat), as.double(coords$lon))
    lc_tensor <- torch::torch_tensor(latlon_mat, dtype = torch::torch_float(), device = device)$contiguous()
  }

  list(temporal_coords = tc_tensor, location_coords = lc_tensor)
}

.prithvi_parse_temporal_coords <- function(datetime, batch_size, num_frames) {
  if (inherits(datetime, "torch_tensor")) {
    if (datetime$ndim == 2L && datetime$size(2L) == 2L) {
      m <- as.matrix(datetime$to(device = "cpu", dtype = torch::torch_float()))
      arr <- array(0.0, dim = c(batch_size, num_frames, 2L))
      if (nrow(m) == num_frames) {
        for (b in seq_len(batch_size)) arr[b, , ] <- m
        return(.prithvi_validate_year_jday(arr))
      }
      if (num_frames == 1L && nrow(m) == batch_size) {
        arr[, 1L, ] <- m
        return(.prithvi_validate_year_jday(arr))
      }
      if (nrow(m) == 1L) {
        for (b in seq_len(batch_size)) {
          for (t in seq_len(num_frames)) arr[b, t, ] <- m[1L, ]
        }
        return(.prithvi_validate_year_jday(arr))
      }
    }
    if (datetime$ndim == 3L && datetime$size(2L) == num_frames && datetime$size(3L) == 2L) {
      if (datetime$size(1L) == 1L && batch_size > 1L) {
        datetime <- datetime$expand(c(batch_size, num_frames, 2L))
      } else if (datetime$size(1L) != batch_size) {
        cli::cli_abort("{.arg datetime} tensor batch size ({datetime$size(1L)}) must be 1 or {batch_size}.")
      }
      arr <- as.array(datetime$to(device = "cpu", dtype = torch::torch_float())$contiguous())
      return(.prithvi_validate_year_jday(arr))
    }
    cli::cli_abort("{.arg datetime} tensor must have shape {.val ({num_frames}, 2)} or {.val ({batch_size}, {num_frames}, 2)}.")
  }

  if (is.numeric(datetime) && !inherits(datetime, c("Date", "POSIXt"))) {
    dm <- dim(datetime)
    if (!is.null(dm) && length(dm) == 2L && dm[2L] == 2L) {
      arr <- array(0.0, dim = c(batch_size, num_frames, 2L))
      if (dm[1L] == num_frames) {
        for (b in seq_len(batch_size)) arr[b, , ] <- datetime
        return(.prithvi_validate_year_jday(arr))
      }
      if (num_frames == 1L && dm[1L] == batch_size) {
        arr[, 1L, ] <- datetime
        return(.prithvi_validate_year_jday(arr))
      }
      if (dm[1L] == 1L) {
        for (b in seq_len(batch_size)) {
          for (t in seq_len(num_frames)) arr[b, t, ] <- datetime[1L, ]
        }
        return(.prithvi_validate_year_jday(arr))
      }
    }
    if (!is.null(dm) && length(dm) == 3L && dm[2L] == num_frames && dm[3L] == 2L) {
      if (dm[1L] == batch_size) {
        return(.prithvi_validate_year_jday(datetime))
      }
      if (dm[1L] == 1L) {
        arr <- array(0.0, dim = c(batch_size, num_frames, 2L))
        for (b in seq_len(batch_size)) arr[b, , ] <- datetime[1L, , ]
        return(.prithvi_validate_year_jday(arr))
      }
    }
    cli::cli_abort("Numeric {.arg datetime} must be a {.code (T, 2)} or {.code (B, T, 2)} {.code [year, julian_day]} array.")
  }

  if (is.list(datetime) && !inherits(datetime, "POSIXlt")) {
    if (length(datetime) != batch_size) {
      cli::cli_abort("List {.arg datetime} must have length {.val {batch_size}} (got {.val {length(datetime)}}).")
    }
    arr <- array(0.0, dim = c(batch_size, num_frames, 2L))
    for (b in seq_len(batch_size)) {
      yj <- .prithvi_dates_to_yj(datetime[[b]], expected_len = num_frames)
      arr[b, , ] <- yj
    }
    return(.prithvi_validate_year_jday(arr))
  }

  total_needed <- batch_size * num_frames
  yj_raw <- .prithvi_dates_to_yj(datetime, expected_len = NULL)
  n_in <- nrow(yj_raw)
  arr <- array(0.0, dim = c(batch_size, num_frames, 2L))
  if (n_in == 1L) {
    for (b in seq_len(batch_size)) {
      for (t in seq_len(num_frames)) arr[b, t, ] <- yj_raw[1L, ]
    }
  } else if (n_in == num_frames && batch_size >= 1L) {
    for (b in seq_len(batch_size)) arr[b, , ] <- yj_raw
  } else if (num_frames == 1L && n_in == batch_size) {
    arr[, 1L, ] <- yj_raw
  } else if (n_in == total_needed) {
    idx <- 1L
    for (b in seq_len(batch_size)) {
      for (t in seq_len(num_frames)) {
        arr[b, t, ] <- yj_raw[idx, ]
        idx <- idx + 1L
      }
    }
  } else {
    cli::cli_abort(
      "{.arg datetime} length ({n_in}) must equal 1, {.arg num_frames} ({num_frames}), or {.code B * T} ({total_needed})."
    )
  }
  .prithvi_validate_year_jday(arr)
}

.prithvi_validate_year_jday <- function(arr) {
  storage.mode(arr) <- "double"
  if (anyNA(arr) || !all(is.finite(arr))) {
    cli::cli_abort("{.arg datetime} contains non-finite {.code [year, julian_day]} values.")
  }
  jdays <- arr[, , 2L]
  if (any(jdays < 1 | jdays > 366)) {
    cli::cli_abort("Julian day-of-year in {.arg datetime} must lie in [1, 366].")
  }
  arr
}

.prithvi_dates_to_yj <- function(x, expected_len = NULL) {
  if (inherits(x, "Date")) {
    if (length(x) < 1L || anyNA(x) || !all(is.finite(as.numeric(x)))) {
      cli::cli_abort("{.arg datetime} must not be empty or contain {.val NA}.")
    }
    dt_lt <- as.POSIXlt(as.POSIXct(format(x, "%Y-%m-%d"), format = "%Y-%m-%d", tz = "UTC"), tz = "UTC")
  } else if (inherits(x, "POSIXt")) {
    ct <- as.POSIXct(x)
    if (length(ct) < 1L || anyNA(ct) || !all(is.finite(as.numeric(ct)))) {
      cli::cli_abort("{.arg datetime} must not be empty or contain {.val NA}.")
    }
    attr(ct, "tzone") <- "UTC"
    dt_lt <- as.POSIXlt(ct, tz = "UTC")
  } else if (is.character(x)) {
    if (length(x) < 1L || anyNA(x)) {
      cli::cli_abort("{.arg datetime} must not be empty or contain {.val NA}.")
    }
    parsed <- .prithvi_parse_iso8601_parts(x)
    dt_lt <- as.POSIXlt(as.POSIXct(parsed$utc_whole_sec, origin = "1970-01-01", tz = "UTC"), tz = "UTC")
  } else {
    cli::cli_abort(
      "{.arg datetime} must be an ISO-8601 character vector, {.cls Date}, {.cls POSIXt}, or numeric {.code [year, julian_day]} array."
    )
  }

  if (!is.null(expected_len) && length(dt_lt$year) != expected_len) {
    cli::cli_abort("Expected {.val {expected_len}} timestamp{?s}, got {.val {length(dt_lt$year)}}.")
  }
  yr <- as.double(as.integer(dt_lt$year) + 1900L)
  jday <- as.double(as.integer(dt_lt$yday) + 1L)
  cbind(year = yr, julian_day = jday)
}

.prithvi_parse_iso8601_parts <- function(x) {
  x_trim <- trimws(x)
  pattern <- paste0(
    "^([0-9]{4}-[0-9]{2}-[0-9]{2})",
    "(?:[Tt ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(\\.[0-9]+)?)?",
    "([Zz]|[+-][0-9]{2}(?::?[0-9]{2})?)?)?$"
  )
  m <- regexec(pattern, x_trim, perl = TRUE)
  parts <- regmatches(x_trim, m)

  whole_sec <- numeric(length(x_trim))
  frac_sec <- numeric(length(x_trim))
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
    ss_whole <- if (nzchar(p[[5L]])) as.integer(p[[5L]]) else 0L
    ss_frac <- if (nzchar(p[[6L]])) as.numeric(paste0("0", p[[6L]])) else 0.0
    tz_tok <- p[[7L]]

    if (hh > 23L || mm > 59L || ss_whole < 0L || ss_whole > 59L ||
        !is.finite(ss_frac) || ss_frac < 0 || ss_frac >= 1) {
      cli::cli_abort(
        "Out-of-range time component in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
      )
    }

    ts_str <- sprintf("%s %02d:%02d:%02d", ymd, hh, mm, ss_whole)
    base_ct <- as.POSIXct(ts_str, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
    if (is.na(base_ct) || !identical(format(base_ct, "%Y-%m-%d", tz = "UTC"), ymd)) {
      cli::cli_abort(
        "Invalid calendar date in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
      )
    }

    offset_sec <- 0.0
    if (nzchar(tz_tok) && !(tz_tok %in% c("Z", "z"))) {
      tz_clean <- sub(":", "", tz_tok, fixed = TRUE)
      sgn <- if (substr(tz_clean, 1L, 1L) == "-") -1.0 else 1.0
      tz_h <- as.integer(substr(tz_clean, 2L, 3L))
      tz_m <- if (nchar(tz_clean) >= 5L) as.integer(substr(tz_clean, 4L, 5L)) else 0L
      if (tz_h > 23L || tz_m > 59L) {
        cli::cli_abort(
          "Invalid UTC offset in {.arg datetime} at index {.val {i}}: {.val {x[[i]]}}."
        )
      }
      offset_sec <- sgn * (tz_h * 3600.0 + tz_m * 60.0)
    }

    whole_sec[[i]] <- as.numeric(base_ct) - offset_sec
    frac_sec[[i]] <- ss_frac
  }

  list(utc_whole_sec = whole_sec, frac_sec = frac_sec)
}

.prithvi_parse_iso8601_vec <- function(x) {
  parsed <- .prithvi_parse_iso8601_parts(x)
  as.POSIXct(parsed$utc_whole_sec + parsed$frac_sec, origin = "1970-01-01", tz = "UTC")
}

.prithvi_parse_lonlat <- function(lonlat, batch_size, allow_recycle = TRUE) {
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
      cli::cli_abort("{.arg lonlat} data.frame has ambiguous multiple longitude or latitude columns.")
    } else if (length(geo_lon) == 1L && length(geo_lat) == 1L) {
      lon <- lonlat[[geo_lon]]
      lat <- lonlat[[geo_lat]]
    } else if (length(geo_lon) == 1L || length(geo_lat) == 1L) {
      cli::cli_abort("{.arg lonlat} data.frame must provide both longitude and latitude columns when named.")
    } else if (length(xy_lon) > 1L || length(xy_lat) > 1L) {
      cli::cli_abort("{.arg lonlat} data.frame has ambiguous multiple {.field x} or {.field y} columns.")
    } else if (length(xy_lon) == 1L && length(xy_lat) == 1L) {
      lon <- lonlat[[xy_lon]]
      lat <- lonlat[[xy_lat]]
    } else if (length(xy_lon) == 1L || length(xy_lat) == 1L) {
      cli::cli_abort("{.arg lonlat} data.frame must provide both {.field x} and {.field y} columns when named.")
    } else if (ncol(lonlat) == 2L &&
               !any(nms_low %in% c("lat", "latitude", "y", "lon", "lng", "long", "longitude", "x"))) {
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
      cli::cli_abort("{.arg lonlat} data.frame must have {.val {batch_size}} row{?s} (got {.val {nr}}).")
    } else {
      lon <- as.numeric(lon)
      lat <- as.numeric(lat)
    }
  } else if (is.matrix(lonlat)) {
    if (!is.numeric(lonlat) || ncol(lonlat) != 2L || nrow(lonlat) < 1L) {
      cli::cli_abort("{.arg lonlat} matrix must be a numeric 2-column matrix (lon, lat).")
    }
    cn <- if (is.null(colnames(lonlat))) character(0) else tolower(colnames(lonlat))
    lon_aliases <- c("lon", "lng", "long", "longitude", "x")
    lat_aliases <- c("lat", "latitude", "y")
    if (length(cn) == 2L && any(nzchar(cn))) {
      if (cn[1L] %in% lat_aliases && cn[2L] %in% lon_aliases) {
        lon_col_idx <- 2L
        lat_col_idx <- 1L
      } else if ((cn[1L] %in% lon_aliases && (cn[2L] %in% lat_aliases || !nzchar(cn[2L]))) ||
                 (!nzchar(cn[1L]) && cn[2L] %in% lat_aliases)) {
        lon_col_idx <- 1L
        lat_col_idx <- 2L
      } else if (any(cn %in% c(lon_aliases, lat_aliases))) {
        cli::cli_abort("{.arg lonlat} matrix has ambiguous coordinate column names {.val {colnames(lonlat)}}.")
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
      cli::cli_abort("{.arg lonlat} matrix must have {.val {batch_size}} row{?s} (got {.val {nr}}).")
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
      cli::cli_abort("{.arg lonlat} must provide one row per observation ({.val {batch_size}} rows required).")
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
