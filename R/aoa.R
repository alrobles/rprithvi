# =============================================================================
# rprithvi -- Spatially calibrated Area of Applicability (AOA) and cosine
#             landscape similarity diagnostics (Meyer & Pebesma 2021).
# =============================================================================

.prithvi_with_preserved_seed <- function(seed, expr, preserve_torch = FALSE) {
  if (!is.null(seed)) {
    if (is.factor(seed) || !is.numeric(seed) || length(seed) != 1L ||
        !is.finite(seed) || seed != trunc(seed) || abs(seed) > .Machine$integer.max) {
      cli::cli_abort("{.arg seed} must be a single 32-bit whole integer or {.code NULL}.")
    }
    seed <- as.integer(seed)
  }
  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) {
    get(".Random.seed", envir = globalenv(), inherits = FALSE)
  } else {
    NULL
  }
  on.exit({
    if (has_seed) {
      assign(".Random.seed", old_seed, envir = globalenv())
    } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      rm(".Random.seed", envir = globalenv())
    }
  }, add = TRUE)

  if (isTRUE(preserve_torch) && torch::torch_is_installed()) {
    old_torch_rng <- torch::torch_get_rng_state()
    on.exit(torch::torch_set_rng_state(old_torch_rng), add = TRUE)
    if (torch::cuda_is_available()) {
      old_cuda_rng <- tryCatch(torch::cuda_get_rng_state(), error = function(e) NULL)
      if (!is.null(old_cuda_rng)) {
        on.exit(tryCatch(torch::cuda_set_rng_state(old_cuda_rng), error = function(e) NULL), add = TRUE)
      }
    }
    torch_ns <- asNamespace("torch")
    if (exists("xpu_is_available", envir = torch_ns, mode = "function", inherits = FALSE) &&
        isTRUE(tryCatch(get("xpu_is_available", envir = torch_ns)(), error = function(e) FALSE)) &&
        exists("xpu_get_rng_state", envir = torch_ns, mode = "function", inherits = FALSE) &&
        exists("xpu_set_rng_state", envir = torch_ns, mode = "function", inherits = FALSE)) {
      old_xpu_rng <- tryCatch(get("xpu_get_rng_state", envir = torch_ns)(), error = function(e) NULL)
      if (!is.null(old_xpu_rng)) {
        xpu_set_fn <- get("xpu_set_rng_state", envir = torch_ns)
        on.exit(tryCatch(xpu_set_fn(old_xpu_rng), error = function(e) NULL), add = TRUE)
      }
    }
    if (!is.null(seed)) {
      torch::torch_manual_seed(seed)
    }
  }

  if (!is.null(seed)) {
    set.seed(seed)
  }
  expr
}

.prithvi_as_embedding_matrix <- function(x, arg = "x", preferred_pooling = NULL) {
  if (inherits(x, "prithvi_embeddings")) {
    if (!is.null(preferred_pooling)) {
      x <- if (identical(preferred_pooling, "mean")) x$emb_mean else x$emb_cls
      if (is.null(x)) {
        cli::cli_abort(
          "Object {.arg {arg}} of class {.cls prithvi_embeddings} lacks required {.val {preferred_pooling}} pooling."
        )
      }
    } else if (!is.null(x$emb_mean)) {
      x <- x$emb_mean
    } else if (!is.null(x$emb_cls)) {
      x <- x$emb_cls
    } else {
      cli::cli_abort(
        "Object {.arg {arg}} of class {.cls prithvi_embeddings} contains neither {.field emb_mean} nor {.field emb_cls}."
      )
    }
  }
  if (is.factor(x)) {
    cli::cli_abort("{.arg {arg}} must be coercible to a numeric matrix (not a factor).")
  }
  if (!is.null(dim(x)) && length(dim(x)) != 2L) {
    cli::cli_abort(
      "{.arg {arg}} must be a 2D matrix, {.cls data.frame}, numeric vector, or {.cls prithvi_embeddings} object (got {length(dim(x))}D array)."
    )
  }
  m <- as.matrix(x)
  if (!is.numeric(m)) {
    cli::cli_abort("{.arg {arg}} must be coercible to a numeric matrix.")
  }
  storage.mode(m) <- "double"
  if (nrow(m) < 1L || ncol(m) < 1L) {
    cli::cli_abort("{.arg {arg}} must have at least one row and one column.")
  }
  if (anyNA(m) || any(!is.finite(m))) {
    cli::cli_abort("{.arg {arg}} must not contain {.val NA}, {.val NaN}, or {.val Inf} values.")
  }
  m
}

.prithvi_resolve_shared_pooling <- function(x, y, arg_x = "x", arg_y = "y") {
  if (!inherits(x, "prithvi_embeddings") || !inherits(y, "prithvi_embeddings")) {
    return(NULL)
  }
  if (!is.null(x$emb_mean) && !is.null(y$emb_mean)) return("mean")
  if (!is.null(x$emb_cls) && !is.null(y$emb_cls)) return("cls")
  cli::cli_abort(c(
    "{.arg {arg_x}} and {.arg {arg_y}} do not share a common pooling type ({.val mean} or {.val cls}).",
    "i" = "Compute matching poolings in {.fun prithvi_embed} before comparing {.cls prithvi_embeddings} objects."
  ))
}

.prithvi_l2_normalize_rows <- function(m, arg = "x") {
  storage.mode(m) <- "double"
  row_max <- apply(abs(m), 1L, max)
  bad_max <- !is.finite(row_max) | row_max <= 0
  if (any(bad_max)) {
    cli::cli_abort(
      "Rows of {.arg {arg}} include zero-norm or non-finite vectors at index {.val {which(bad_max)[1L]}}."
    )
  }
  m_scaled <- sweep(m, 1L, row_max, "/")
  nrm <- sqrt(rowSums(m_scaled * m_scaled))
  bad_nrm <- !is.finite(nrm) | nrm <= 0
  if (any(bad_nrm)) {
    cli::cli_abort(
      "Rows of {.arg {arg}} include zero-norm or non-finite vectors at index {.val {which(bad_nrm)[1L]}}."
    )
  }
  sweep(m_scaled, 1L, nrm, "/")
}

.prithvi_nn_dist <- function(A, B, chunk = 512L) {
  A <- as.matrix(A)
  B <- as.matrix(B)
  n <- nrow(A)
  b2 <- rowSums(B * B)
  out <- numeric(n)
  starts <- seq.int(1L, n, by = chunk)
  for (s in starts) {
    e <- min(s + chunk - 1L, n)
    as_sub <- A[s:e, , drop = FALSE]
    dd <- outer(rowSums(as_sub * as_sub), b2, "+") - 2 * tcrossprod(as_sub, B)
    dd <- pmax(dd, 0)
    out[s:e] <- sqrt(apply(dd, 1L, min))
  }
  out
}

#' Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates
#'
#' Projects `(lon, lat)` decimal degrees onto 3D unit-sphere `(x, y, z)`
#' Cartesian coordinates so Euclidean distances correspond to exact great-circle
#' chords across the antimeridian and high latitudes.
#'
#' @param lon,lat Equal-length numeric vectors of WGS84 longitudes and
#'   latitudes.
#'
#' @return Numeric `(N, 3)` matrix with columns `x`, `y`, `z`.
#' @export
#' @examples
#' prithvi_chord_coords(c(-103.6583, -99.1332), c(19.2431, 18.9218))
prithvi_chord_coords <- function(lon, lat) {
  if (!is.numeric(lon) || !is.numeric(lat)) {
    cli::cli_abort("{.arg lon} and {.arg lat} must be numeric vectors.")
  }
  if (length(lon) < 1L || length(lon) != length(lat)) {
    cli::cli_abort("{.arg lon} and {.arg lat} must have equal length >= 1.")
  }
  if (anyNA(lon) || anyNA(lat) || any(!is.finite(lon)) || any(!is.finite(lat))) {
    cli::cli_abort("{.arg lon} and {.arg lat} must not contain {.val NA}, {.val NaN}, or {.val Inf}.")
  }
  if (any(abs(lat) > 90)) {
    cli::cli_abort("{.arg lat} must satisfy {.code abs(lat) <= 90} degrees.")
  }
  if (any(abs(lon) > 180)) {
    cli::cli_abort("{.arg lon} must satisfy {.code abs(lon) <= 180} degrees.")
  }

  lon_c <- ifelse(lon == -180, 180, as.numeric(lon))
  lat_c <- as.numeric(lat)
  lon_r <- lon_c * pi / 180
  lat_r <- lat_c * pi / 180

  cx <- cos(lat_r) * cos(lon_r)
  cy <- cos(lat_r) * sin(lon_r)
  cz <- sin(lat_r)

  poles <- abs(lat_c) == 90
  if (any(poles)) {
    cx[poles] <- 0
    cy[poles] <- 0
    cz[poles] <- sign(lat_c[poles])
  }
  antimer <- !poles & (abs(lon_c) == 180)
  if (any(antimer)) {
    cy[antimer] <- 0
    cx[antimer] <- -cos(lat_r[antimer])
  }
  prime <- !poles & (lon_c == 0)
  if (any(prime)) cy[prime] <- 0
  equator <- lat_c == 0
  if (any(equator)) cz[equator] <- 0

  cbind(x = cx, y = cy, z = cz)
}

#' Spatially Balanced Folds via Unit-Sphere Chord k-Means
#'
#' Partitions sample locations into `k` spatial clusters over unit-sphere chord
#' coordinates while preserving the caller's global `.Random.seed`.
#'
#' @param lon,lat Equal-length numeric WGS84 coordinate vectors.
#' @param k Integer fold count (`>= 2L`, default `5L`).
#' @param seed Optional integer random seed (default `42L`).
#'
#' @return Integer fold vector of length `length(lon)` in `1..k`.
#' @export
#' @examples
#' lon <- runif(40, -105, -95)
#' lat <- runif(40, 15, 25)
#' table(prithvi_spatial_folds(lon, lat, k = 4L))
prithvi_spatial_folds <- function(lon, lat, k = 5L, seed = 42L) {
  coords <- prithvi_chord_coords(lon, lat)
  n <- nrow(coords)
  k <- .prithvi_check_pos_int(k, "k", min_val = 2L)
  if (n < k) {
    cli::cli_abort("Cannot build {.val {k}} folds from {.val {n}} observation{?s}.")
  }
  uniq_coords <- unique(coords)
  u <- nrow(uniq_coords)
  if (u < k) {
    cli::cli_abort("Cannot build {.val {k}} folds: only {.val {u}} unique coordinate{?s} available.")
  }
  if (u == k) {
    key_all <- sprintf("%.17g|%.17g|%.17g", coords[, 1L], coords[, 2L], coords[, 3L])
    key_u <- sprintf("%.17g|%.17g|%.17g", uniq_coords[, 1L], uniq_coords[, 2L], uniq_coords[, 3L])
    return(as.integer(match(key_all, key_u)))
  }

  .prithvi_with_preserved_seed(seed, {
    cl <- stats::kmeans(coords, centers = k, nstart = 20L, iter.max = 100L)
    as.integer(cl$cluster)
  })
}

#' Row-Wise Cosine Similarity Between 'Prithvi-EO-2.0' Embeddings
#'
#' Computes cosine similarity across numeric matrices or `"prithvi_embeddings"`
#' objects using overflow-safe L2 row normalization.
#'
#' @param x Numeric matrix `(N, D)` or `"prithvi_embeddings"` object.
#' @param y Optional numeric matrix `(M, D)` or `"prithvi_embeddings"` object.
#' @param query_idx Optional 1-based row index of `x` returning a similarity
#'   vector of length `N`.
#'
#' @return Numeric vector (when `query_idx` is set) or similarity matrix.
#' @export
#' @examples
#' m <- matrix(rnorm(20), nrow = 4)
#' prithvi_cosine_similarity(m, query_idx = 1L)
prithvi_cosine_similarity <- function(x, y = NULL, query_idx = NULL) {
  if (!is.null(y) && !is.null(query_idx)) {
    cli::cli_abort("Supply either {.arg y} or {.arg query_idx}, not both.")
  }
  shared_pool <- if (!is.null(y)) .prithvi_resolve_shared_pooling(x, y, "x", "y") else NULL
  xm <- .prithvi_as_embedding_matrix(x, "x", preferred_pooling = shared_pool)
  xn <- .prithvi_l2_normalize_rows(xm, "x")

  if (!is.null(query_idx)) {
    qi <- .prithvi_check_pos_int(query_idx, "query_idx", min_val = 1L)
    if (qi > nrow(xn)) {
      cli::cli_abort("{.arg query_idx} ({qi}) is out of range 1..{nrow(xn)}.")
    }
    return(as.numeric(xn %*% xn[qi, ]))
  }
  if (is.null(y)) {
    return(tcrossprod(xn))
  }

  ym <- .prithvi_as_embedding_matrix(y, "y", preferred_pooling = shared_pool)
  if (ncol(xm) != ncol(ym)) {
    cli::cli_abort("{.arg x} and {.arg y} must share the same column dimension ({ncol(xm)} vs {ncol(ym)}).")
  }
  yn <- .prithvi_l2_normalize_rows(ym, "y")
  tcrossprod(xn, yn)
}

#' Area of Applicability (AOA) for 'Prithvi-EO-2.0' Embeddings
#'
#' Implements the Dissimilarity Index (`DI`) and Area of Applicability (`AOA`)
#' diagnostic of Meyer and Pebesma (2021) \doi{10.1111/2041-210X.13650} over
#' standardized, optionally feature-weighted embeddings across cross-validation
#' folds.
#'
#' @param train_emb Numeric matrix `(N, D)` or `"prithvi_embeddings"` (`N >= 4`).
#' @param new_emb Optional numeric matrix `(M, D)` or `"prithvi_embeddings"` to
#'   evaluate against `train_emb`.
#' @param weights Optional numeric feature importance vector of length `D`.
#' @param folds Optional integer fold vector of length `N`.
#' @param lonlat Optional `(N, 2)` WGS84 `(lon, lat)` coordinates used to build
#'   spatial folds when `folds` is `NULL`.
#' @param k_folds Integer fold count when `folds` is `NULL` (default `5L`).
#' @param seed Optional integer random seed (default `42L`).
#'
#' @return An S3 object of class `"prithvi_aoa"` containing `di`, `aoa`,
#'   `threshold`, `d_bar`, `di_train`, `center`, `scale`, `weights`, and
#'   `train_weighted`.
#' @export
#' @examples
#' set.seed(42)
#' train <- matrix(rnorm(400), nrow = 100)
#' out <- prithvi_aoa(train, k_folds = 5L)
#' mean(out$aoa)
prithvi_aoa <- function(train_emb,
                        new_emb = NULL,
                        weights = NULL,
                        folds = NULL,
                        lonlat = NULL,
                        k_folds = 5L,
                        seed = 42L) {
  shared_pool <- if (!is.null(new_emb)) {
    .prithvi_resolve_shared_pooling(train_emb, new_emb, "train_emb", "new_emb")
  } else {
    NULL
  }
  X <- .prithvi_as_embedding_matrix(train_emb, "train_emb", preferred_pooling = shared_pool)
  n <- nrow(X)
  if (n < 4L) {
    cli::cli_abort("{.arg train_emb} must have at least 4 rows (got {n}).")
  }

  mu <- colMeans(X)
  sdv <- apply(X, 2L, stats::sd)
  if (any(!is.finite(mu)) || any(!is.finite(sdv))) {
    cli::cli_abort("Column standardization overflowed on {.arg train_emb}; check input magnitudes.")
  }
  sdv[sdv < 1e-12] <- 1
  x_std <- sweep(sweep(X, 2L, mu, "-"), 2L, sdv, "/")

  if (is.null(weights)) {
    w <- rep(1, ncol(X))
  } else {
    if (!is.numeric(weights) || length(weights) != ncol(X) || anyNA(weights) || any(!is.finite(weights))) {
      cli::cli_abort("{.arg weights} must be a finite numeric vector of length {ncol(X)}.")
    }
    w <- abs(as.numeric(weights))
    if (all(w == 0)) {
      cli::cli_abort("{.arg weights} must not be all zeros.")
    }
    w <- w / max(w)
    w <- w / mean(w)
  }
  xw <- sweep(x_std, 2L, w, "*")
  if (any(!is.finite(xw))) {
    cli::cli_abort("Weighted standardized {.arg train_emb} contains non-finite values.")
  }

  if (n <= 2000L) {
    d_bar <- mean(stats::dist(xw))
  } else {
    d_bar <- .prithvi_with_preserved_seed(seed, {
      n_anchor <- 4000L
      i <- sample.int(n, n_anchor, replace = TRUE)
      j <- ((i + sample.int(n - 1L, n_anchor, replace = TRUE) - 1L) %% n) + 1L
      mean(sqrt(rowSums((xw[i, , drop = FALSE] - xw[j, , drop = FALSE])^2)))
    })
  }
  if (!is.finite(d_bar) || d_bar <= 0) {
    cli::cli_abort("Mean pairwise training distance {.field d_bar} is zero or non-finite.")
  }

  if (is.null(folds)) {
    if (!is.null(lonlat)) {
      parsed_ll <- .prithvi_parse_lonlat(lonlat, batch_size = n, allow_recycle = FALSE)
      folds <- prithvi_spatial_folds(parsed_ll$lon, parsed_ll$lat, k = k_folds, seed = seed)
    } else {
      kf <- .prithvi_check_pos_int(k_folds, "k_folds", min_val = 2L)
      if (kf > n) {
        cli::cli_abort("{.arg k_folds} ({kf}) cannot exceed {.code nrow(train_emb)} ({n}).")
      }
      folds <- ((seq_len(n) - 1L) %% kf) + 1L
    }
  } else {
    if (is.factor(folds) || !is.numeric(folds) || length(folds) != n || anyNA(folds) ||
        any(!is.finite(folds)) || any(folds != trunc(folds)) ||
        any(abs(folds) > .Machine$integer.max)) {
      cli::cli_abort("{.arg folds} must be a finite integer vector of length {n}.")
    }
    folds <- as.integer(folds)
    if (length(unique(folds)) < 2L) {
      cli::cli_abort("{.arg folds} must contain at least 2 distinct folds.")
    }
  }

  di_train <- numeric(n)
  for (f in sort(unique(folds))) {
    te <- which(folds == f)
    tr <- which(folds != f)
    di_train[te] <- .prithvi_nn_dist(xw[te, , drop = FALSE], xw[tr, , drop = FALSE])
  }
  di_train <- di_train / d_bar

  q <- stats::quantile(di_train, probs = c(0.25, 0.75), names = FALSE)
  threshold <- q[2L] + 1.5 * (q[2L] - q[1L])

  if (!is.null(new_emb)) {
    xn <- .prithvi_as_embedding_matrix(new_emb, "new_emb", preferred_pooling = shared_pool)
    if (ncol(xn) != ncol(X)) {
      cli::cli_abort("{.arg new_emb} must have {ncol(X)} columns (got {ncol(xn)}).")
    }
    xn_std <- sweep(sweep(xn, 2L, mu, "-"), 2L, sdv, "/")
    xn_w <- sweep(xn_std, 2L, w, "*")
    if (any(!is.finite(xn_w))) {
      cli::cli_abort("Weighted standardized {.arg new_emb} contains non-finite values.")
    }
    di <- .prithvi_nn_dist(xn_w, xw) / d_bar
    aoa <- di <= threshold
  } else {
    di <- di_train
    aoa <- di_train <= threshold
  }

  structure(
    list(
      di = di,
      aoa = aoa,
      threshold = threshold,
      d_bar = d_bar,
      di_train = di_train,
      center = mu,
      scale = sdv,
      weights = w,
      train_weighted = xw
    ),
    class = "prithvi_aoa"
  )
}

#' Print a `prithvi_aoa` Object
#'
#' @param x A `"prithvi_aoa"` object returned by [prithvi_aoa()].
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @export
#' @examples
#' set.seed(1)
#' aoa <- prithvi_aoa(matrix(rnorm(120), nrow = 30), k_folds = 3L)
#' print(aoa)
print.prithvi_aoa <- function(x, ...) {
  n_tot <- length(x$aoa)
  n_in <- sum(x$aoa)
  pct <- if (n_tot > 0L) sprintf("%.1f%%", 100 * n_in / n_tot) else "NA"
  cat(
    "<prithvi_aoa> Area of Applicability",
    sprintf("  scored rows     : %d", n_tot),
    sprintf("  inside AOA      : %d (%s)", n_in, pct),
    sprintf("  threshold       : %.4f", x$threshold),
    sprintf("  d_bar           : %.4f", x$d_bar),
    sep = "\n"
  )
  invisible(x)
}
