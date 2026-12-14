# =============================================================================
# rprithvi -- Honest GeoAI evaluation harness:
#             1. Four Spatial CV families (Hu 2023, GeoAI Handbook Ch. 10)
#             2. Coordinate/spectral baselines & TL ablation (prithvi_evaluate)
#             3. Residual Moran's I spatial autocorrelation (prithvi_moran_i)
#             4. Spatially aware Conformal Prediction UQ (prithvi_conformal)
#             5. Hill-number Geographic Diversity (^q D; prithvi_geo_diversity)
# =============================================================================

.prithvi_haversine_km <- function(lon1, lat1, lon2 = lon1, lat2 = lat1) {
  rad <- pi / 180
  p1 <- lat1 * rad
  p2 <- lat2 * rad
  dlon <- outer(lon1 * rad, lon2 * rad, "-")
  dlat <- outer(p1, p2, "-")
  a <- sin(dlat / 2)^2 + outer(cos(p1), cos(p2), "*") * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  6371.0088 * 2 * asin(sqrt(a))
}

.prithvi_coord_basis <- function(lon, lat) {
  lr <- lat * (pi / 180)
  nr <- lon * (pi / 180)
  ls <- as.numeric(scale(lat))
  ns <- as.numeric(scale(lon))
  ls[!is.finite(ls)] <- 0
  ns[!is.finite(ns)] <- 0
  cbind(
    lon_z = ns,
    lat_z = ls,
    lon_lat = ns * ls,
    lon2 = ns^2,
    lat2 = ls^2,
    sin_lat = sin(lr),
    cos_lat = cos(lr),
    sin_lon = sin(nr),
    cos_lon = cos(nr)
  )
}

.prithvi_check_wgs84_vecs <- function(lon, lat, min_len = 1L) {
  if (is.factor(lon) || is.factor(lat) || !is.numeric(lon) || !is.numeric(lat) ||
      length(lon) != length(lat) || length(lon) < min_len) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be equal-length numeric vectors of length >= {min_len}.")
  }
  if (anyNA(lon) || anyNA(lat) || any(!is.finite(lon)) || any(!is.finite(lat))) {
    cli::cli_abort("{.arg lon} and {.arg lat} must contain finite numeric coordinates.")
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("{.arg lon} values must lie within [-180, 180] degrees.")
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("{.arg lat} values must lie within [-90, 90] degrees.")
  }
  invisible(TRUE)
}

#' Generate Spatial Cross-Validation Splits Across Four Canonical Families
#'
#' Constructs `(train_idx, test_idx)` resampling splits implementing `"cluster"`
#' (unit-sphere chord k-means via [prithvi_spatial_folds()]), `"grid"`
#' (regular spatial bounding-box blocks), `"block_attr"` (grouped folds over
#' ecoregions or administrative units), `"sloo"` (buffered spatial folds
#' excluding training sites within `buffer_km` km of held-out test sites), and
#' `"random"` (non-spatial baseline).
#'
#' @param lon,lat Equal-length numeric WGS84 coordinate vectors (`>= 4`).
#' @param method Partitioning strategy: `"cluster"`, `"grid"`, `"block_attr"`,
#'   `"sloo"`, or `"random"`.
#' @param v Integer fold count (`>= 2L`, default `5L`).
#' @param buffer_km Non-negative exclusion buffer in km when `method = "sloo"`
#'   (default `5`).
#' @param group Grouping vector required when `method = "block_attr"`.
#' @param grid_nx,grid_ny Grid divisions when `method = "grid"` (defaults `3L`).
#' @param seed Optional integer random seed.
#'
#' @return An S3 list of class `"prithvi_cv_splits"` where each element is a
#'   named list `list(fold, train_idx, test_idx)`, carrying attributes
#'   `"method"` and `"buffer_km"`.
#' @export
#' @examples
#' lon <- runif(40, -73.05, -72.75)
#' lat <- runif(40, 41.25, 41.50)
#' sp <- prithvi_spatial_cv_splits(lon, lat, method = "sloo", v = 4L, buffer_km = 2)
#' print(sp)
prithvi_spatial_cv_splits <- function(lon,
                                      lat,
                                      method = c("cluster", "grid", "block_attr", "sloo", "random"),
                                      v = 5L,
                                      buffer_km = 5,
                                      group = NULL,
                                      grid_nx = 3L,
                                      grid_ny = 3L,
                                      seed = 42L) {
  method <- match.arg(method)
  .prithvi_check_wgs84_vecs(lon, lat, min_len = 4L)
  n <- length(lon)
  v <- .prithvi_check_pos_int(v, "v", min_val = 2L)
  if (v > n) {
    cli::cli_abort("{.arg v} ({v}) cannot exceed observation count ({n}).")
  }
  if (!is.numeric(buffer_km) || length(buffer_km) != 1L || !is.finite(buffer_km) || buffer_km < 0) {
    cli::cli_abort("{.arg buffer_km} must be a non-negative finite number.")
  }
  if (identical(method, "grid")) {
    grid_nx <- .prithvi_check_pos_int(grid_nx, "grid_nx", min_val = 2L)
    grid_ny <- .prithvi_check_pos_int(grid_ny, "grid_ny", min_val = 2L)
  }

  .prithvi_with_preserved_seed(seed, {
    if (identical(method, "cluster") || identical(method, "sloo")) {
      fold_id <- prithvi_spatial_folds(lon, lat, k = v, seed = seed)
    } else if (identical(method, "random")) {
      fold_id <- sample(rep(seq_len(v), length.out = n))
    } else if (identical(method, "grid")) {
      nx <- grid_nx
      ny <- grid_ny
      bx <- cut(lon, breaks = seq(min(lon) - 1e-8, max(lon) + 1e-8, length.out = nx + 1L), labels = FALSE)
      by <- cut(lat, breaks = seq(min(lat) - 1e-8, max(lat) + 1e-8, length.out = ny + 1L), labels = FALSE)
      cell_id <- as.integer(factor(paste(bx, by, sep = "_")))
      u_cells <- unique(cell_id)
      if (length(u_cells) < 2L) {
        cli::cli_abort("Grid partitioning produced fewer than 2 non-empty spatial cells.")
      }
      v_eff <- min(v, length(u_cells))
      if (v_eff < v) {
        cli::cli_warn("Grid partitioning produced only {length(u_cells)} non-empty spatial cells; reducing fold count from {v} to {v_eff}.")
      }
      cell_map <- stats::setNames(rep(seq_len(v_eff), length.out = length(u_cells))[sample.int(length(u_cells))], u_cells)
      fold_id <- as.integer(cell_map[as.character(cell_id)])
    } else {
      if (is.null(group) || length(group) != n || anyNA(group)) {
        cli::cli_abort("{.arg group} must be a non-NA vector of length {n} when {.code method = \"block_attr\"}.")
      }
      ug <- unique(as.character(group))
      if (length(ug) < 2L) {
        cli::cli_abort("{.arg group} must contain at least 2 distinct groups.")
      }
      v_eff <- min(v, length(ug))
      if (v_eff < v) {
        cli::cli_warn("{.arg group} contains only {length(ug)} distinct groups; reducing fold count from {v} to {v_eff}.")
      }
      g_map <- stats::setNames(rep(seq_len(v_eff), length.out = length(ug))[sample.int(length(ug))], ug)
      fold_id <- as.integer(g_map[as.character(group)])
    }

    d_km <- if (identical(method, "sloo") && buffer_km > 0) .prithvi_haversine_km(lon, lat) else NULL
    u_folds <- sort(unique(fold_id))
    splits <- lapply(u_folds, function(k) {
      te <- which(fold_id == k)
      if (!is.null(d_km)) {
        min_d_to_te <- apply(d_km[, te, drop = FALSE], 1L, min)
        tr <- which(fold_id != k & min_d_to_te > buffer_km)
        if (length(tr) < 2L) {
          cli::cli_abort("Exclusion {.arg buffer_km} = {buffer_km} km left fewer than 2 training points in fold {k}.")
        }
      } else {
        tr <- which(fold_id != k)
      }
      list(fold = k, train_idx = tr, test_idx = te)
    })

    structure(
      splits,
      class = "prithvi_cv_splits",
      method = method,
      buffer_km = if (identical(method, "sloo")) buffer_km else 0
    )
  })
}

#' @rdname prithvi_spatial_cv_splits
#' @param x A `"prithvi_cv_splits"` object.
#' @param ... Unused.
#' @export
print.prithvi_cv_splits <- function(x, ...) {
  mth <- attr(x, "method", exact = TRUE)
  buf <- attr(x, "buffer_km", exact = TRUE)
  cat(sprintf(
    "<prithvi_cv_splits> method=%s, folds=%d, buffer_km=%s\n",
    if (is.null(mth)) "unknown" else mth,
    length(x),
    if (is.null(buf)) "0" else format(buf)
  ))
  invisible(x)
}

#' Residual Spatial Autocorrelation Audit via Moran's I
#'
#' Computes global Moran's \eqn{I} on out-of-fold residuals over a
#' row-standardized `k`-nearest-neighbor great-circle spatial weights matrix
#' with Monte Carlo permutation testing.
#'
#' @param residuals Numeric vector of residuals.
#' @param lon,lat Numeric WGS84 coordinate vectors.
#' @param k Integer spatial nearest-neighbor count (default `5L`).
#' @param n_perm Non-negative integer Monte Carlo permutations (default `199L`).
#' @param seed Optional integer random seed.
#'
#' @return Named list (`moran_i`, `expected_i`, `p_value`, `k`, `n`).
#' @export
#' @examples
#' lon <- seq(-73.0, -72.7, length.out = 30)
#' lat <- seq(41.2, 41.5, length.out = 30)
#' prithvi_moran_i(sin(seq(0, 2 * pi, length.out = 30)), lon, lat, k = 4L)
prithvi_moran_i <- function(residuals, lon, lat, k = 5L, n_perm = 199L, seed = 42L) {
  if (is.factor(residuals) || !is.numeric(residuals)) {
    cli::cli_abort("{.arg residuals} must be numeric.")
  }
  n <- length(residuals)
  if (n < 4L || anyNA(residuals) || any(!is.finite(residuals))) {
    cli::cli_abort("{.arg residuals} must be a finite numeric vector of length >= 4.")
  }
  .prithvi_check_wgs84_vecs(lon, lat, min_len = 4L)
  if (length(lon) != n) {
    cli::cli_abort("{.arg residuals}, {.arg lon}, and {.arg lat} must have equal length ({n}).")
  }
  k <- .prithvi_check_pos_int(k, "k", min_val = 1L)
  n_perm <- .prithvi_check_pos_int(n_perm, "n_perm", min_val = 0L)
  k_use <- min(k, n - 1L)

  dmat <- .prithvi_haversine_km(lon, lat)
  diag(dmat) <- Inf
  W <- matrix(0, nrow = n, ncol = n)
  for (i in seq_len(n)) {
    nn <- order(dmat[i, ])[seq_len(k_use)]
    W[i, nn] <- 1 / k_use
  }

  z <- residuals - mean(residuals)
  max_abs <- max(abs(residuals))
  tol_ss <- if (max_abs > 0) (.Machine$double.eps * max_abs)^2 * n else 0
  if (sum(z^2) <= max(tol_ss, 1e-30)) {
    p_const <- if (n_perm > 0L && k_use < (n - 1L)) 1 else NA_real_
    if (n_perm > 0L && k_use >= (n - 1L)) {
      cli::cli_warn("{.arg k} ({k_use}) connects every observation to all {n - 1L} neighbors; Moran's I is identically {.val {-1 / (n - 1)}} and permutation {.field p_value} is undefined ({.val NA}).")
    }
    return(list(moran_i = 0, expected_i = -1 / (n - 1), p_value = p_const, k = k_use, n = n))
  }
  s0 <- sum(W)
  calc_i <- function(zv) as.numeric((n / s0) * sum(zv * as.vector(W %*% zv)) / sum(zv^2))
  obs_i <- calc_i(z)
  exp_i <- -1 / (n - 1)

  p_val <- NA_real_
  if (n_perm > 0L) {
    if (k_use >= (n - 1L)) {
      cli::cli_warn("{.arg k} ({k_use}) connects every observation to all {n - 1L} neighbors; Moran's I is identically {.val {exp_i}} and permutation {.field p_value} is undefined ({.val NA}).")
    } else {
      p_val <- .prithvi_with_preserved_seed(seed, {
        perm_i <- vapply(seq_len(n_perm), function(b) calc_i(sample(z)), numeric(1L))
        tol_cmp <- sqrt(.Machine$double.eps)
        (sum(abs(perm_i - exp_i) + tol_cmp >= abs(obs_i - exp_i)) + 1) / (n_perm + 1)
      })
    }
  }
  list(moran_i = obs_i, expected_i = exp_i, p_value = p_val, k = k_use, n = n)
}

#' Spatially Aware Split / Out-of-Fold Conformal Prediction Intervals
#'
#' Calibrates distribution-free `(1 - alpha)` prediction intervals from
#' out-of-fold regression residuals, optionally using `local_k` spatial nearest
#' calibration neighbors to capture spatial heteroscedasticity.
#'
#' @param oof_pred Numeric vector of out-of-fold point predictions.
#' @param y Numeric vector of observed calibration targets.
#' @param level Nominal coverage probability in `(0, 1)` (default `0.90`).
#' @param new_pred Optional numeric vector of point predictions at new sites.
#' @param coords_cal,coords_new Optional `(lon, lat)` coordinate matrices for
#'   locally adaptive conformal intervals.
#' @param local_k Optional integer local calibration neighborhood size
#'   (`>= 5L`).
#'
#' @return An S3 list of class `"prithvi_conformal"` with elements `level`,
#'   `q_hat`, `n_cal`, `mean_abs_error`, and `predictions` (`NULL` or a
#'   `data.frame` with columns `pred`, `lower`, `upper`, and `width`).
#' @export
#' @examples
#' set.seed(7)
#' y <- rnorm(50, mean = 30, sd = 4)
#' cf <- prithvi_conformal(y + rnorm(50, sd = 1.5), y, level = 0.90, new_pred = c(28, 35))
#' print(cf)
prithvi_conformal <- function(oof_pred,
                              y,
                              level = 0.90,
                              new_pred = NULL,
                              coords_cal = NULL,
                              coords_new = NULL,
                              local_k = NULL) {
  if (is.factor(oof_pred) || is.factor(y) || !is.numeric(oof_pred) || !is.numeric(y) ||
      length(oof_pred) != length(y) || length(y) < 3L) {
    cli::cli_abort("{.arg oof_pred} and {.arg y} must be equal-length numeric vectors of length >= 3.")
  }
  if (anyNA(oof_pred) || anyNA(y) || any(!is.finite(oof_pred)) || any(!is.finite(y))) {
    cli::cli_abort("{.arg oof_pred} and {.arg y} must be finite numeric vectors.")
  }
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) || level <= 0 || level >= 1) {
    cli::cli_abort("{.arg level} must lie strictly in (0, 1).")
  }
  if (!is.null(local_k)) {
    local_k <- .prithvi_check_pos_int(local_k, "local_k", min_val = 5L)
  }

  scores <- abs(y - oof_pred)
  n <- length(scores)
  raw_rank <- as.integer(ceiling((n + 1) * level))
  if (raw_rank > n) {
    min_n <- as.integer(ceiling(level / (1 - level)) - 1L)
    if (ceiling((min_n + 1) * level) > min_n) min_n <- min_n + 1L
    cli::cli_abort(
      "Calibration sample size ({n}) is too small to guarantee finite-sample conformal coverage at {.arg level} = {level} (need at least {min_n} calibration points)."
    )
  }
  k_rank <- raw_rank
  q_hat <- sort(scores)[k_rank]

  has_any_loc <- !is.null(local_k) || !is.null(coords_cal) || !is.null(coords_new)
  has_all_loc <- !is.null(local_k) && !is.null(coords_cal) && !is.null(coords_new)
  if (has_any_loc && (is.null(new_pred) || !has_all_loc)) {
    cli::cli_abort(
      "Locally adaptive conformal intervals require {.arg new_pred} together with all three of {.arg local_k}, {.arg coords_cal}, and {.arg coords_new}."
    )
  }

  pred_df <- NULL
  if (!is.null(new_pred)) {
    if (is.factor(new_pred) || !is.numeric(new_pred) || length(new_pred) < 1L ||
        anyNA(new_pred) || any(!is.finite(new_pred))) {
      cli::cli_abort("{.arg new_pred} must be a non-empty finite numeric vector.")
    }
    m <- length(new_pred)
    if (has_all_loc) {
      cc <- .prithvi_parse_lonlat(coords_cal, batch_size = n, allow_recycle = FALSE)
      cn <- .prithvi_parse_lonlat(coords_new, batch_size = m, allow_recycle = FALSE)
      lk <- min(local_k, n)
      lk_raw_rank <- as.integer(ceiling((lk + 1) * level))
      if (lk_raw_rank > lk) {
        min_lk <- as.integer(ceiling(level / (1 - level)) - 1L)
        if (ceiling((min_lk + 1) * level) > min_lk) min_lk <- min_lk + 1L
        cli::cli_abort(
          "Local neighborhood size {.arg local_k} ({lk}) is too small for finite-sample conformal coverage at {.arg level} = {level} (need {.code local_k >= {min_lk}})."
        )
      }
      d_km <- .prithvi_haversine_km(cn$lon, cn$lat, cc$lon, cc$lat)
      lk_rank <- lk_raw_rank
      half_w <- vapply(seq_len(m), function(i) {
        nn <- order(d_km[i, ])[seq_len(lk)]
        sort(scores[nn])[lk_rank]
      }, numeric(1L))
    } else {
      half_w <- rep(q_hat, m)
    }

    pred_df <- data.frame(
      pred = as.numeric(new_pred),
      lower = as.numeric(new_pred) - half_w,
      upper = as.numeric(new_pred) + half_w,
      width = 2 * half_w
    )
  }

  structure(
    list(
      level = level,
      q_hat = q_hat,
      n_cal = n,
      mean_abs_error = mean(scores),
      predictions = pred_df
    ),
    class = "prithvi_conformal"
  )
}

#' @rdname prithvi_conformal
#' @param x A `"prithvi_conformal"` object.
#' @param ... Unused.
#' @export
print.prithvi_conformal <- function(x, ...) {
  n_new <- if (is.null(x$predictions)) 0L else nrow(x$predictions)
  cat(sprintf(
    "<prithvi_conformal> level=%.2f, q_hat=%.4f, n_cal=%d, n_pred=%d\n",
    x$level, x$q_hat, as.integer(x$n_cal), as.integer(n_new)
  ))
  invisible(x)
}

#' Geographic Representation Diversity via Hill Numbers (\eqn{^q D})
#'
#' Quantifies geographic coverage, sampling bias, and spatial evenness across
#' ecoregions, spatial blocks, or land-cover strata using the Hill diversity
#' family (\eqn{^q D}; Hill 1973; Jost 2006).
#'
#' @param strata Vector of geographic stratum memberships (`>= 1`, no `NA`).
#' @param q Numeric vector of Hill sensitivity orders (default `c(0, 1, 2)`).
#'
#' @return An S3 list of class `"prithvi_geo_diversity"` with elements `hill`
#'   (`data.frame` of `q` and `hill_d`), `richness`, `shannon_effective`,
#'   `simpson_effective`, `evenness_ratio`, and `proportions`.
#' @export
#' @examples
#' balanced <- rep(c("cropland", "savanna", "forest", "wetland"), each = 25)
#' print(prithvi_geo_diversity(balanced))
prithvi_geo_diversity <- function(strata, q = c(0, 1, 2)) {
  if (length(strata) < 1L || anyNA(strata)) {
    cli::cli_abort("{.arg strata} must be a non-empty vector without {.val NA} values.")
  }
  if (!is.numeric(q) || length(q) < 1L || anyNA(q) || any(!is.finite(q)) || any(q < 0)) {
    cli::cli_abort("{.arg q} must be a vector of non-negative finite numbers.")
  }

  tab <- table(as.character(strata))
  p <- as.numeric(tab) / sum(tab)
  names(p) <- names(tab)
  p_pos <- p[p > 0]
  lp <- log(p_pos)

  calc_q <- function(qv) {
    if (abs(qv - 1.0) < 1e-6) {
      exp(-sum(p_pos * lp))
    } else if (abs(qv) < 1e-12) {
      as.numeric(length(p_pos))
    } else {
      a <- qv * lp
      m_a <- max(a)
      lse <- m_a + log(sum(exp(a - m_a)))
      exp(lse / (1 - qv))
    }
  }

  d_vals <- vapply(q, calc_q, numeric(1L))
  d0 <- as.numeric(length(p_pos))
  d1 <- exp(-sum(p_pos * log(p_pos)))
  d2 <- 1 / sum(p_pos^2)

  structure(
    list(
      hill = data.frame(q = as.numeric(q), hill_d = d_vals),
      richness = d0,
      shannon_effective = d1,
      simpson_effective = d2,
      evenness_ratio = if (d0 > 0) d1 / d0 else NA_real_,
      proportions = p
    ),
    class = "prithvi_geo_diversity"
  )
}

#' @rdname prithvi_geo_diversity
#' @param x A `"prithvi_geo_diversity"` object.
#' @param ... Unused.
#' @export
print.prithvi_geo_diversity <- function(x, ...) {
  cat(sprintf(
    "<prithvi_geo_diversity> richness=%.0f, shannon=%.3f, simpson=%.3f, evenness=%.3f\n",
    x$richness, x$shannon_effective, x$simpson_effective, x$evenness_ratio
  ))
  invisible(x)
}

.prithvi_oof_metrics <- function(y_true, y_pred, task) {
  if (identical(task, "regression")) {
    err <- y_true - y_pred
    rmse <- sqrt(mean(err^2))
    mae <- mean(abs(err))
    sst <- sum((y_true - mean(y_true))^2)
    r2 <- if (sst > 1e-12) 1 - sum(err^2) / sst else NA_real_
    rho <- suppressWarnings(stats::cor(y_true, y_pred, method = "spearman"))
    data.frame(rmse = rmse, mae = mae, r2 = r2, spearman = rho)
  } else {
    pos <- y_pred[y_true == 1]
    neg <- y_pred[y_true == 0]
    auc <- if (length(pos) > 0L && length(neg) > 0L) {
      r <- rank(c(pos, neg))
      (sum(r[seq_along(pos)]) - length(pos) * (length(pos) + 1) / 2) /
        (as.numeric(length(pos)) * as.numeric(length(neg)))
    } else {
      NA_real_
    }
    brier <- mean((y_true - y_pred)^2)
    acc <- mean((y_pred >= 0.5) == (y_true == 1))
    data.frame(roc_auc = auc, brier = brier, accuracy = acc)
  }
}

#' Honest Spatial Benchmark & Ablation Harness for 'Prithvi-EO-2.0' Embeddings
#'
#' Benchmarks frozen 'Prithvi-EO-2.0' embeddings (`emb`) against a smooth
#' coordinate-only baseline (`coord_only`), an optional spectral/climate
#' baseline (`domain_baseline`), and an optional temporal/location-enabled
#' `-TL` embedding (`emb_fullmeta`) across both `"random"` CV and spatially
#' blocked CV (`spatial_method`), auditing out-of-fold residual Moran's \eqn{I}.
#'
#' @param emb Frozen `"prithvi_embeddings"` (`metadata = "none"`) or `(N, D)`
#'   numeric matrix.
#' @param y Target vector of length `N` (regression numeric or binary
#'   `0/1`/factor).
#' @param lon,lat Numeric WGS84 coordinate vectors of length `N`.
#' @param task `"auto"`, `"regression"`, or `"binary"`.
#' @param spatial_method Spatial CV strategy (`"cluster"`, `"sloo"`, `"grid"`,
#'   or `"block_attr"`).
#' @param v Integer fold count (default `5L`).
#' @param buffer_km Exclusion buffer in km when `spatial_method = "sloo"`
#'   (default `5`).
#' @param group Optional grouping vector when `spatial_method = "block_attr"`.
#' @param domain_baseline Optional numeric matrix/`data.frame` of domain
#'   predictors (`N` rows).
#' @param emb_fullmeta Optional `"prithvi_embeddings"` or matrix extracted with
#'   `metadata = "full"` on a `-TL` encoder to audit geolocation/date leakage.
#' @param pooling Preferred pooling (`"mean"` or `"cls"`) when `emb` /
#'   `emb_fullmeta` are `"prithvi_embeddings"` objects.
#' @param arch Probe architecture (`"linear"` default or `"mlp"`).
#' @param epochs Probe training epochs per fold (default `120L`).
#' @param weight_decay Probe L2 weight decay (default `1e-2`).
#' @param seed Integer random seed (default `42L`).
#'
#' @return An S3 list of class `"prithvi_evaluation"` containing `task`,
#'   `spatial_method`, `summary` (`data.frame` comparing candidate models across
#'   random and spatial CV alongside residual Moran's \eqn{I}),
#'   `oof_predictions`, `y_num`, and `spatial_splits`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' set.seed(12)
#' lon <- runif(24, -73.05, -72.75)
#' lat <- runif(24, 41.25, 41.50)
#' X <- matrix(rnorm(24 * 16), nrow = 24, ncol = 16)
#' y <- 3 * X[, 1] - 2 * X[, 2] + rnorm(24, sd = 0.5)
#' ev <- prithvi_evaluate(X, y, lon = lon, lat = lat, v = 3L, epochs = 20L)
#' ev$summary
prithvi_evaluate <- function(emb,
                             y,
                             lon,
                             lat,
                             task = c("auto", "regression", "binary"),
                             spatial_method = c("cluster", "sloo", "grid", "block_attr"),
                             v = 5L,
                             buffer_km = 5,
                             group = NULL,
                             domain_baseline = NULL,
                             emb_fullmeta = NULL,
                             pooling = c("mean", "cls"),
                             arch = c("linear", "mlp"),
                             epochs = 120L,
                             weight_decay = 1e-2,
                             seed = 42L) {
  .prithvi_require_torch()
  pooling_missing <- missing(pooling)
  task <- match.arg(task)
  spatial_method <- match.arg(spatial_method)
  pooling <- match.arg(pooling)
  arch <- match.arg(arch)

  pref_pool <- if (!pooling_missing) {
    pooling
  } else if (!is.null(emb_fullmeta)) {
    .prithvi_resolve_shared_pooling(emb, emb_fullmeta, "emb", "emb_fullmeta")
  } else {
    NULL
  }

  X_prithvi <- .prithvi_as_embedding_matrix(emb, arg = "emb", preferred_pooling = pref_pool)
  N <- nrow(X_prithvi)
  if (length(y) != N || length(lon) != N || length(lat) != N) {
    cli::cli_abort("{.arg emb}, {.arg y}, {.arg lon}, and {.arg lat} must all have {N} observations.")
  }
  .prithvi_check_wgs84_vecs(lon, lat, min_len = 4L)

  tgt <- .prithvi_prepare_target(y, task = task)
  if (identical(tgt$task, "multiclass")) {
    cli::cli_abort("{.fun prithvi_evaluate} currently supports {.val regression} and {.val binary} tasks.")
  }

  candidates <- list(
    prithvi_nometa = X_prithvi,
    coord_only = .prithvi_coord_basis(lon, lat)
  )
  if (!is.null(domain_baseline)) {
    X_dom <- .prithvi_as_embedding_matrix(domain_baseline, arg = "domain_baseline")
    if (nrow(X_dom) != N) {
      cli::cli_abort("{.arg domain_baseline} must have {N} rows.")
    }
    candidates$domain_baseline <- X_dom
  }
  if (!is.null(emb_fullmeta)) {
    if (inherits(emb_fullmeta, "prithvi_embeddings") &&
        identical(emb_fullmeta$metadata_mode, "none")) {
      cli::cli_abort(
        "{.arg emb_fullmeta} has {.code metadata_mode = \"none\"}; extract {.arg emb_fullmeta} with {.code metadata = \"full\"} (or {.val time}/{.val location}) on a {.val -tl} encoder."
      )
    }
    X_full <- .prithvi_as_embedding_matrix(emb_fullmeta, arg = "emb_fullmeta", preferred_pooling = pref_pool)
    if (nrow(X_full) != N) {
      cli::cli_abort("{.arg emb_fullmeta} must have {N} rows.")
    }
    candidates$prithvi_fullmeta <- X_full
  }

  sp_splits <- prithvi_spatial_cv_splits(
    lon = lon, lat = lat, method = spatial_method,
    v = v, buffer_km = buffer_km, group = group, seed = seed
  )
  rnd_splits <- prithvi_spatial_cv_splits(
    lon = lon, lat = lat, method = "random",
    v = length(sp_splits), seed = seed
  )

  run_splits <- function(X_mat, splits, scheme_lbl) {
    oof <- rep(NA_real_, N)
    for (sp in splits) {
      y_tr <- tgt$y_num[sp$train_idx]
      if (identical(tgt$task, "binary") && length(unique(y_tr)) < 2L) {
        const_p <- as.numeric(y_tr[1L])
        cli::cli_warn(
          "CV fold {.val {sp$fold}} ({.val {scheme_lbl}}) contains a single training class ({.val {const_p}}); predicting constant empirical probability."
        )
        oof[sp$test_idx] <- rep(const_p, length(sp$test_idx))
      } else {
        fit <- prithvi_probe(
          x = X_mat[sp$train_idx, , drop = FALSE],
          y = y_tr,
          task = tgt$task,
          arch = arch,
          epochs = epochs,
          weight_decay = weight_decay,
          seed = seed
        )
        oof[sp$test_idx] <- as.numeric(
          predict.prithvi_probe(fit, X_mat[sp$test_idx, , drop = FALSE], type = "response")
        )
      }
    }
    oof
  }

  rows <- list()
  oof_spatial <- list()
  oof_random <- list()
  for (mname in names(candidates)) {
    X_m <- candidates[[mname]]

    oof_r <- run_splits(X_m, rnd_splits, "random")
    oof_random[[mname]] <- oof_r
    met_r <- .prithvi_oof_metrics(tgt$y_num, oof_r, tgt$task)
    mi_r <- prithvi_moran_i(tgt$y_num - oof_r, lon, lat, seed = seed)
    rows[[length(rows) + 1L]] <- cbind(
      data.frame(model = mname, cv_scheme = "random", stringsAsFactors = FALSE),
      met_r,
      data.frame(residual_moran_i = mi_r$moran_i, moran_p = mi_r$p_value)
    )

    oof_s <- run_splits(X_m, sp_splits, spatial_method)
    oof_spatial[[mname]] <- oof_s
    met_s <- .prithvi_oof_metrics(tgt$y_num, oof_s, tgt$task)
    mi_s <- prithvi_moran_i(tgt$y_num - oof_s, lon, lat, seed = seed)
    rows[[length(rows) + 1L]] <- cbind(
      data.frame(model = mname, cv_scheme = spatial_method, stringsAsFactors = FALSE),
      met_s,
      data.frame(residual_moran_i = mi_s$moran_i, moran_p = mi_s$p_value)
    )
  }

  summary_df <- do.call(rbind, rows)
  rownames(summary_df) <- NULL

  structure(
    list(
      task = tgt$task,
      spatial_method = spatial_method,
      summary = summary_df,
      oof_predictions = oof_spatial,
      oof_random = oof_random,
      y_num = tgt$y_num,
      spatial_splits = sp_splits
    ),
    class = "prithvi_evaluation"
  )
}

#' @rdname prithvi_evaluate
#' @param x A `"prithvi_evaluation"` object.
#' @param ... Unused.
#' @export
print.prithvi_evaluation <- function(x, ...) {
  cat(sprintf(
    "Prithvi-EO-2.0 Geospatial Evaluation Card (%s, spatial CV = %s)\n",
    x$task, x$spatial_method
  ))
  df <- x$summary
  num_cols <- vapply(df, is.numeric, logical(1L))
  df[num_cols] <- lapply(df[num_cols], round, digits = 4L)
  print(df, row.names = FALSE)
  invisible(x)
}
