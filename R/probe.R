# =============================================================================
# rprithvi -- Supervised linear & MLP probes (pooled and dense patch adaptation)
#             with optional geostatistical / spatial neighbor regularization.
# =============================================================================

.prithvi_spatial_edges <- function(coords, k = 4L) {
  coords <- as.matrix(coords)
  storage.mode(coords) <- "double"
  n <- nrow(coords)
  if (n < 2L || ncol(coords) < 2L) return(NULL)
  if (anyNA(coords) || any(!is.finite(coords))) {
    cli::cli_abort("{.arg coords} must contain finite numeric coordinates.")
  }
  k_use <- min(as.integer(k), n - 1L)
  dmat <- as.matrix(stats::dist(coords))
  diag(dmat) <- Inf
  src <- integer(n * k_use)
  dst <- integer(n * k_use)
  wgt <- numeric(n * k_use)
  idx <- 1L
  d1 <- apply(dmat, 1L, min)
  sigma <- stats::median(d1[is.finite(d1) & d1 > 0])
  if (!is.finite(sigma) || sigma <= 0) sigma <- 1.0

  for (i in seq_len(n)) {
    ord <- order(dmat[i, ])[seq_len(k_use)]
    rng <- idx:(idx + k_use - 1L)
    src[rng] <- i
    dst[rng] <- ord
    wgt[rng] <- exp(-dmat[i, ord] / sigma)
    idx <- idx + k_use
  }
  list(src = src, dst = dst, weight = wgt)
}

.prithvi_prepare_target <- function(y, task = c("auto", "regression", "binary", "multiclass")) {
  task <- match.arg(task)
  if (length(y) < 2L) {
    cli::cli_abort("{.arg y} must contain at least 2 observations.")
  }
  if (anyNA(y)) {
    cli::cli_abort("{.arg y} must not contain {.val NA} values (fail closed).")
  }

  if (identical(task, "auto")) {
    if (is.factor(y)) {
      y <- droplevels(y)
    }
    if (is.factor(y) || is.character(y) || is.logical(y)) {
      lv <- unique(as.character(y))
      task <- if (length(lv) == 2L) "binary" else "multiclass"
    } else if (is.numeric(y)) {
      if (any(!is.finite(y))) {
        cli::cli_abort("{.arg y} must not contain {.val NaN} or {.val Inf} values (fail closed).")
      }
      u <- sort(unique(y))
      if (length(u) == 2L && all(u %in% c(0, 1))) {
        task <- "binary"
      } else {
        task <- "regression"
      }
    } else {
      cli::cli_abort("Unsupported {.arg y} type {.cls {class(y)}}.")
    }
  }

  if (identical(task, "regression")) {
    if (!is.numeric(y) || any(!is.finite(y))) {
      cli::cli_abort("For {.code task = \"regression\"}, {.arg y} must be finite numeric.")
    }
    y_num <- as.numeric(y)
    y_mean <- mean(y_num)
    y_sd <- stats::sd(y_num)
    if (!is.finite(y_sd) || y_sd < 1e-12) y_sd <- 1.0
    list(
      task = "regression",
      y_num = y_num,
      y_scaled = (y_num - y_mean) / y_sd,
      y_mean = y_mean,
      y_sd = y_sd,
      levels = NULL,
      out_dim = 1L
    )
  } else if (identical(task, "binary")) {
    if (is.logical(y)) {
      if (length(unique(y)) != 2L) {
        cli::cli_abort("Binary classification requires both {.code TRUE} and {.code FALSE} classes in {.arg y}.")
      }
      f <- factor(ifelse(y, "1", "0"), levels = c("0", "1"))
    } else if (is.numeric(y)) {
      if (any(!is.finite(y))) cli::cli_abort("{.arg y} must be finite.")
      u <- sort(unique(y))
      if (length(u) != 2L) {
        cli::cli_abort("Binary classification requires exactly 2 distinct classes in {.arg y} (got {length(u)}).")
      }
      f <- factor(y, levels = u)
    } else {
      f <- droplevels(as.factor(y))
      if (nlevels(f) != 2L) {
        cli::cli_abort("Binary classification requires exactly 2 factor levels in {.arg y} (got {nlevels(f)}).")
      }
    }
    y01 <- as.numeric(as.integer(f) - 1L)
    list(
      task = "binary",
      y_num = y01,
      y_scaled = y01,
      y_mean = 0.0,
      y_sd = 1.0,
      levels = levels(f),
      out_dim = 1L
    )
  } else {
    if (is.numeric(y) && any(!is.finite(y))) {
      cli::cli_abort("For {.code task = \"multiclass\"}, numeric {.arg y} must not contain {.val NaN} or {.val Inf}.")
    }
    f <- droplevels(as.factor(y))
    if (nlevels(f) < 2L) {
      cli::cli_abort("Multiclass classification requires at least 2 classes in {.arg y}.")
    }
    yi <- as.integer(f)
    list(
      task = "multiclass",
      y_num = yi,
      y_scaled = yi,
      y_mean = 0.0,
      y_sd = 1.0,
      levels = levels(f),
      out_dim = as.integer(nlevels(f))
    )
  }
}

.prithvi_probe_module <- torch::nn_module(
  "PrithviProbeHead",
  initialize = function(in_dim, out_dim = 1L, arch = c("linear", "mlp"),
                        hidden_dim = 128L, dropout = 0.1) {
    arch <- match.arg(arch)
    self$in_dim <- as.integer(in_dim)
    self$out_dim <- as.integer(out_dim)
    self$arch <- arch
    if (identical(arch, "linear")) {
      self$net <- torch::nn_linear(self$in_dim, self$out_dim)
    } else {
      norm_in <- if (self$in_dim > 1L) torch::nn_layer_norm(self$in_dim) else torch::nn_identity()
      self$net <- torch::nn_sequential(
        norm_in,
        torch::nn_linear(self$in_dim, as.integer(hidden_dim)),
        torch::nn_gelu(),
        torch::nn_dropout(p = as.numeric(dropout)),
        torch::nn_linear(as.integer(hidden_dim), self$out_dim)
      )
    }
  },
  forward = function(x) {
    self$net(x)
  }
)

#' Fit a Supervised Probe on Frozen 'Prithvi-EO-2.0' Embeddings
#'
#' Trains a ridge-regularized linear or LayerNorm-GELU multilayer perceptron
#' probe on frozen `"prithvi_embeddings"`, numeric matrices, or dense
#' `terra::SpatRaster` patch grids in native `torch`, with optional
#' graph-Laplacian spatial smoothness regularization (`spatial_lambda > 0`).
#'
#' @param x Feature input: `"prithvi_embeddings"` object, numeric matrix
#'   `(N, D)`, `data.frame`, or multi-layer `terra::SpatRaster` of patch
#'   embeddings.
#' @param y Supervision target vector of length `N` (numeric, `0/1`/logical, or
#'   factor), or a single-layer `terra::SpatRaster` aligned with `x`.
#' @param task Task type: `"auto"` (default), `"regression"`, `"binary"`, or
#'   `"multiclass"`.
#' @param arch Probe architecture: `"linear"` (default) or `"mlp"`.
#' @param pooling Preferred pooling (`"mean"` or `"cls"`) when `x` is a
#'   `"prithvi_embeddings"` object.
#' @param hidden_dim Integer MLP hidden width (default `128L`).
#' @param dropout Numeric MLP dropout probability in `[0, 1)` (default `0.1`).
#' @param epochs Positive integer AdamW training epochs (default `150L`).
#' @param lr Positive numeric learning rate (`1e-2` for `"linear"`, `3e-3` for
#'   `"mlp"` when `NULL`).
#' @param weight_decay Non-negative L2 weight decay (default `1e-2`).
#' @param coords Optional `(N, 2)` spatial coordinates when
#'   `spatial_lambda > 0`.
#' @param spatial_lambda Non-negative weight on spatial neighbor smoothness
#'   loss (default `0`).
#' @param spatial_k Integer spatial nearest-neighbor count (default `4L`).
#' @param device Compute device (default `"cpu"`).
#' @param seed Optional integer random seed (restores caller's `.Random.seed`
#'   and `'LibTorch'` RNG state).
#'
#' @return An S3 list of class `"prithvi_probe"` containing `module` (the fitted
#'   `PrithviProbeHead` `nn_module` on CPU), `task`, `arch`, `pooling`,
#'   `in_dim`, `out_dim`, `feature_names`, `x_center`, `x_scale`, `y_mean`,
#'   `y_sd`, `levels`, `spatial_lambda`, `n_obs`, and `loss_history`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' set.seed(1)
#' X <- matrix(rnorm(60 * 32), nrow = 60, ncol = 32)
#' y <- 2.5 * X[, 1] - 1.2 * X[, 2] + rnorm(60, sd = 0.2)
#' fit <- prithvi_probe(X, y, arch = "linear", epochs = 80L, seed = 42L)
#' length(predict(fit, X[1:5, ]))
prithvi_probe <- function(x,
                          y,
                          task = c("auto", "regression", "binary", "multiclass"),
                          arch = c("linear", "mlp"),
                          pooling = c("mean", "cls"),
                          hidden_dim = 128L,
                          dropout = 0.1,
                          epochs = 150L,
                          lr = NULL,
                          weight_decay = 1e-2,
                          coords = NULL,
                          spatial_lambda = 0,
                          spatial_k = 4L,
                          device = "cpu",
                          seed = 42L) {
  .prithvi_require_torch()
  pooling_missing <- missing(pooling)
  task <- match.arg(task)
  arch <- match.arg(arch)
  pooling <- match.arg(pooling)
  if (pooling_missing && inherits(x, "prithvi_embeddings") &&
      is.null(x$emb_mean) && !is.null(x$emb_cls)) {
    pooling <- "cls"
  }
  hidden_dim <- .prithvi_check_pos_int(hidden_dim, "hidden_dim", min_val = 2L)
  epochs <- .prithvi_check_pos_int(epochs, "epochs", min_val = 1L)
  spatial_k <- .prithvi_check_pos_int(spatial_k, "spatial_k", min_val = 1L)

  if (!is.numeric(dropout) || length(dropout) != 1L || !is.finite(dropout) ||
      dropout < 0 || dropout >= 1) {
    cli::cli_abort("{.arg dropout} must be a finite number in [0, 1).")
  }
  if (!is.numeric(weight_decay) || length(weight_decay) != 1L ||
      !is.finite(weight_decay) || weight_decay < 0) {
    cli::cli_abort("{.arg weight_decay} must be a non-negative finite number.")
  }
  if (!is.numeric(spatial_lambda) || length(spatial_lambda) != 1L ||
      !is.finite(spatial_lambda) || spatial_lambda < 0) {
    cli::cli_abort("{.arg spatial_lambda} must be a non-negative finite number.")
  }
  if (is.null(lr)) {
    lr <- if (identical(arch, "linear")) 1e-2 else 3e-3
  }
  if (!is.numeric(lr) || length(lr) != 1L || !is.finite(lr) || lr <= 0) {
    cli::cli_abort("{.arg lr} must be a positive finite number.")
  }
  device <- .prithvi_check_device(device, "device")

  if (inherits(x, "SpatRaster")) {
    x_mat_raw <- terra::values(x, mat = TRUE)
    if (any(!is.finite(x_mat_raw) & !is.na(x_mat_raw))) {
      cli::cli_abort("Predictor {.cls SpatRaster} {.arg x} contains non-finite ({.code Inf}/{.code NaN}) values.")
    }
    if (inherits(y, "SpatRaster")) {
      if (terra::nlyr(y) != 1L) {
        cli::cli_abort("Target {.cls SpatRaster} {.arg y} must have exactly 1 layer.")
      }
      y1 <- y[[1L]]
      cx <- tryCatch(terra::crs(x[[1L]]), error = function(e) "")
      cy <- tryCatch(terra::crs(y1), error = function(e) "")
      has_cx <- length(cx) == 1L && !is.na(cx) && nzchar(cx)
      has_cy <- length(cy) == 1L && !is.na(cy) && nzchar(cy)
      if (has_cx != has_cy) {
        cli::cli_abort("CRS mismatch between predictor {.cls SpatRaster} {.arg x} and target {.cls SpatRaster} {.arg y} (one CRS is undefined).")
      }
      is_cat_y <- isTRUE(terra::is.factor(y1))
      is_bool_y <- isTRUE(tryCatch(terra::is.bool(y1), error = function(e) FALSE))
      cat_df <- if (is_cat_y) terra::cats(y1)[[1L]] else NULL
      act_cat <- if (is_cat_y) tryCatch(terra::activeCat(y1), error = function(e) 1L) else 1L
      raw_y_pre <- terra::values(y1, mat = TRUE)[, 1L]
      if (is.logical(raw_y_pre)) is_bool_y <- TRUE
      if (is.numeric(raw_y_pre) && any(!is.finite(raw_y_pre) & !is.na(raw_y_pre))) {
        cli::cli_abort("Target {.cls SpatRaster} {.arg y} contains non-finite ({.code Inf}/{.code NaN}) values.")
      }
      use_near <- is_cat_y || is_bool_y || task %in% c("binary", "multiclass")
      if (!use_near && identical(task, "auto") && is.numeric(raw_y_pre)) {
        u_pre <- unique(raw_y_pre[!is.na(raw_y_pre)])
        if (length(u_pre) == 2L && all(u_pre %in% c(0, 1))) {
          use_near <- TRUE
        }
      }
      if (!terra::compareGeom(x[[1L]], y1, stopOnError = FALSE)) {
        if (has_cx && has_cy && !terra::same.crs(x[[1L]], y1)) {
          y1 <- terra::project(y1, x[[1L]], method = if (use_near) "near" else "bilinear")
        } else {
          y1 <- terra::resample(y1, x[[1L]], method = if (use_near) "near" else "bilinear")
        }
      }
      y_codes <- as.vector(terra::values(y1, mat = TRUE)[, 1L])
      if (is_cat_y && !is.null(cat_df) && ncol(cat_df) >= 2L) {
        lbl_col <- if (is.numeric(act_cat) && length(act_cat) == 1L &&
                       act_cat >= 1L && (as.integer(act_cat) + 1L) <= ncol(cat_df)) {
          as.integer(act_cat) + 1L
        } else {
          2L
        }
        m_idx <- match(y_codes, cat_df[[1L]])
        lbls <- as.character(cat_df[[lbl_col]])
        y_vec_raw <- factor(lbls[m_idx], levels = unique(lbls))
      } else if (is_bool_y) {
        y_vec_raw <- as.logical(y_codes)
      } else {
        y_vec_raw <- y_codes
      }
    } else {
      if (is.numeric(y) && any(is.nan(y) | is.infinite(y))) {
        cli::cli_abort("{.arg y} contains non-finite ({.code Inf}/{.code NaN}) values.")
      }
      y_vec_raw <- y
    }
    if (is.numeric(y_vec_raw) && any(!is.finite(y_vec_raw) & !is.na(y_vec_raw))) {
      cli::cli_abort("{.arg y} contains non-finite ({.code Inf}/{.code NaN}) values.")
    }
    if (length(y_vec_raw) != nrow(x_mat_raw)) {
      cli::cli_abort("Length of {.arg y} ({length(y_vec_raw)}) must match {.code ncell(x)} ({nrow(x_mat_raw)}).")
    }
    xy_all <- terra::xyFromCell(x, seq_len(terra::ncell(x)))
    keep <- stats::complete.cases(x_mat_raw) & !is.na(y_vec_raw)
    if (sum(keep) < 2L) {
      cli::cli_abort("Fewer than 2 valid non-NA raster cells available to fit {.fun prithvi_probe}.")
    }
    X <- x_mat_raw[keep, , drop = FALSE]
    y <- y_vec_raw[keep]
    if (is.null(coords) && spatial_lambda > 0) {
      coords <- xy_all[keep, , drop = FALSE]
    }
  } else {
    X <- .prithvi_as_embedding_matrix(x, arg = "x", preferred_pooling = pooling)
    if (length(y) != nrow(X)) {
      cli::cli_abort("Row count mismatch: {.arg x} has {nrow(X)} row{?s}, while {.arg y} has length {length(y)}.")
    }
  }

  N <- nrow(X)
  D <- ncol(X)
  tgt <- .prithvi_prepare_target(y, task = task)

  x_center <- colMeans(X)
  x_scale <- apply(X, 2L, stats::sd)
  x_scale[!is.finite(x_scale) | x_scale < 1e-8] <- 1.0
  X_std <- sweep(sweep(X, 2L, x_center, "-"), 2L, x_scale, "/")

  edges <- NULL
  if (spatial_lambda > 0) {
    if (is.null(coords)) {
      cli::cli_abort("{.arg coords} must be supplied when {.code spatial_lambda > 0}.")
    }
    if (is.factor(coords) ||
        (is.data.frame(coords) && any(vapply(coords, function(cl) is.factor(cl) || !is.numeric(cl), logical(1L))))) {
      cli::cli_abort("{.arg coords} must be a 2-column numeric coordinate matrix or {.cls data.frame} (not factors).")
    }
    coords_mat <- as.matrix(coords)
    if (!is.numeric(coords_mat) || length(dim(coords_mat)) != 2L ||
        ncol(coords_mat) != 2L || nrow(coords_mat) != N) {
      cli::cli_abort("{.arg coords} must be a numeric 2-column matrix with {N} rows matching {.arg x}.")
    }
    edges <- .prithvi_spatial_edges(coords_mat, k = spatial_k)
  }

  .prithvi_with_preserved_seed(seed, {
    dev <- as.character(device)[1L]
    x_t <- torch::torch_tensor(X_std, dtype = torch::torch_float(), device = dev)
    if (identical(tgt$task, "multiclass")) {
      y_t <- torch::torch_tensor(as.integer(tgt$y_scaled), dtype = torch::torch_long(), device = dev)
    } else {
      y_t <- torch::torch_tensor(
        matrix(as.numeric(tgt$y_scaled), ncol = 1L),
        dtype = torch::torch_float(),
        device = dev
      )
    }

    src_t <- NULL
    dst_t <- NULL
    wgt_t <- NULL
    if (!is.null(edges)) {
      src_t <- torch::torch_tensor(edges$src, dtype = torch::torch_long(), device = dev)
      dst_t <- torch::torch_tensor(edges$dst, dtype = torch::torch_long(), device = dev)
      wgt_t <- torch::torch_tensor(edges$weight, dtype = torch::torch_float(), device = dev)$unsqueeze(2L)
    }

    mod <- .prithvi_probe_module(
      in_dim = D,
      out_dim = tgt$out_dim,
      arch = arch,
      hidden_dim = hidden_dim,
      dropout = dropout
    )$to(device = dev)
    mod$train()

    opt <- torch::optim_adamw(mod$parameters, lr = lr, weight_decay = weight_decay)
    loss_hist <- numeric(epochs)

    for (ep in seq_len(epochs)) {
      opt$zero_grad()
      logits <- mod(x_t)

      task_loss <- if (identical(tgt$task, "regression")) {
        torch::nnf_mse_loss(logits, y_t)
      } else if (identical(tgt$task, "binary")) {
        torch::nnf_binary_cross_entropy_with_logits(logits, y_t)
      } else {
        torch::nnf_cross_entropy(logits, y_t)
      }

      if (!is.null(src_t) && spatial_lambda > 0) {
        pred_smooth <- if (identical(tgt$task, "binary")) {
          torch::torch_sigmoid(logits)
        } else if (identical(tgt$task, "multiclass")) {
          torch::nnf_softmax(logits, dim = 2L)
        } else {
          logits
        }
        diff_sq <- (pred_smooth$index_select(1L, src_t) - pred_smooth$index_select(1L, dst_t))$pow(2)
        sp_loss <- torch::torch_mean(wgt_t * diff_sq)
        total_loss <- task_loss + spatial_lambda * sp_loss
      } else {
        total_loss <- task_loss
      }

      total_loss$backward()
      opt$step()
      loss_hist[ep] <- as.numeric(total_loss$item())
    }

    mod$eval()
    mod <- mod$to(device = "cpu")

    structure(
      list(
        module = mod,
        task = tgt$task,
        arch = arch,
        pooling = pooling,
        in_dim = D,
        out_dim = tgt$out_dim,
        feature_names = colnames(X),
        x_center = x_center,
        x_scale = x_scale,
        y_mean = tgt$y_mean,
        y_sd = tgt$y_sd,
        levels = tgt$levels,
        spatial_lambda = spatial_lambda,
        n_obs = N,
        loss_history = loss_hist
      ),
      class = "prithvi_probe"
    )
  }, preserve_torch = TRUE)
}

#' Predict with a Fitted 'Prithvi-EO-2.0' Probe
#'
#' @param object A `"prithvi_probe"` object returned by [prithvi_probe()].
#' @param newdata New predictor data (`"prithvi_embeddings"`, numeric matrix,
#'   `data.frame`, or `terra::SpatRaster` with `object$in_dim` layers).
#' @param type Output scale (`"response"` or `"class"`).
#' @param ... Unused.
#'
#' @return Numeric vector (regression or binary probability), probability matrix
#'   (multiclass `"response"`), factor vector (`type = "class"`), or
#'   `terra::SpatRaster` when `newdata` is a `SpatRaster`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' set.seed(2)
#' X <- matrix(rnorm(40 * 8), nrow = 40, ncol = 8)
#' y <- factor(ifelse(X[, 1] > 0, "present", "absent"))
#' fit <- prithvi_probe(X, y, task = "binary", epochs = 40L, seed = 1L)
#' predict(fit, X[1:4, ], type = "class")
predict.prithvi_probe <- function(object,
                                  newdata,
                                  type = c("response", "class"),
                                  ...) {
  .prithvi_require_torch()
  type <- match.arg(type)
  if (!inherits(object, "prithvi_probe")) {
    cli::cli_abort("{.arg object} must inherit from {.cls prithvi_probe}.")
  }
  if (identical(type, "class") && identical(object$task, "regression")) {
    cli::cli_abort("{.code type = \"class\"} is only valid for classification probes.")
  }

  if (inherits(newdata, "SpatRaster")) {
    return(prithvi_predict_raster(object, newdata, type = type))
  }
  if (is.numeric(newdata) && !is.factor(newdata) && is.null(dim(newdata)) &&
      length(newdata) == object$in_dim && object$in_dim > 1L) {
    newdata <- matrix(newdata, nrow = 1L)
  }

  X_new <- .prithvi_as_embedding_matrix(
    newdata, arg = "newdata", preferred_pooling = object$pooling
  )
  if (ncol(X_new) != object$in_dim) {
    cli::cli_abort(
      "Feature dimension mismatch: {.arg newdata} has {ncol(X_new)} columns, expected {object$in_dim}."
    )
  }

  X_std <- sweep(sweep(X_new, 2L, object$x_center, "-"), 2L, object$x_scale, "/")
  object$module$eval()
  logits <- torch::with_no_grad({
    x_t <- torch::torch_tensor(X_std, dtype = torch::torch_float(), device = "cpu")
    object$module(x_t)
  })

  if (identical(object$task, "regression")) {
    raw <- as.numeric(logits$squeeze(2L)$to(device = "cpu"))
    raw * object$y_sd + object$y_mean
  } else if (identical(object$task, "binary")) {
    probs <- as.numeric(torch::torch_sigmoid(logits)$squeeze(2L)$to(device = "cpu"))
    if (identical(type, "class")) {
      idx <- ifelse(probs >= 0.5, 2L, 1L)
      factor(object$levels[idx], levels = object$levels)
    } else {
      probs
    }
  } else {
    pmat <- as.matrix(torch::nnf_softmax(logits, dim = 2L)$to(device = "cpu"))
    colnames(pmat) <- object$levels
    if (identical(type, "class")) {
      idx <- max.col(pmat, ties.method = "first")
      factor(object$levels[idx], levels = object$levels)
    } else {
      pmat
    }
  }
}

#' Predict a Dense Wall-to-Wall Surface from 'Prithvi-EO-2.0' Patch Embeddings
#'
#' Applies a fitted `"prithvi_probe"` across every cell of a dense
#' patch-embedding `terra::SpatRaster` (from [prithvi_embed_patches()]),
#' optionally attaching conformal prediction bounds and Meyer-Pebesma Area of
#' Applicability (`di` and `aoa`) layers.
#'
#' @param probe A fitted `"prithvi_probe"` object.
#' @param patch_raster A `terra::SpatRaster` with `probe$in_dim` layers.
#' @param type Prediction type (`"response"` or `"class"`).
#' @param conformal Optional `"prithvi_conformal"` calibration object
#'   (regression tasks).
#' @param train_emb Optional training embedding matrix `(N_train, D)` used to
#'   append `di` and `aoa` layers via [prithvi_aoa()].
#' @param folds Optional spatial fold vector for `train_emb`.
#'
#' @return A `terra::SpatRaster` aligned to `patch_raster`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' r <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 200, 3000))
#' pr <- prithvi_embed_patches(r, model = mini)
#' y_r <- terra::rast(nrows = 2, ncols = 2, vals = c(10, 25, 40, 60))
#' terra::ext(y_r) <- terra::ext(pr)
#' fit <- prithvi_probe(pr, y_r, epochs = 40L, seed = 1L)
#' prithvi_predict_raster(fit, pr)
prithvi_predict_raster <- function(probe,
                                   patch_raster,
                                   type = c("response", "class"),
                                   conformal = NULL,
                                   train_emb = NULL,
                                   folds = NULL) {
  .prithvi_require_torch()
  type <- match.arg(type)
  if (!inherits(probe, "prithvi_probe")) {
    cli::cli_abort("{.arg probe} must inherit from {.cls prithvi_probe}.")
  }
  if (!inherits(patch_raster, "SpatRaster")) {
    cli::cli_abort("{.arg patch_raster} must be a {.cls SpatRaster}.")
  }
  if (terra::nlyr(patch_raster) != probe$in_dim) {
    cli::cli_abort(
      "{.arg patch_raster} has {terra::nlyr(patch_raster)} layers, expected {probe$in_dim}."
    )
  }

  if (!is.null(conformal)) {
    if (!inherits(conformal, "prithvi_conformal") || !identical(probe$task, "regression")) {
      cli::cli_abort("{.arg conformal} requires a {.cls prithvi_conformal} object on a regression probe.")
    }
  }

  vals <- terra::values(patch_raster, mat = TRUE)
  if (any(!is.finite(vals) & !is.na(vals))) {
    cli::cli_abort("{.arg patch_raster} contains non-finite ({.code Inf}/{.code NaN}) cells.")
  }
  ok <- stats::complete.cases(vals)
  ncell_tot <- nrow(vals)
  if (!any(ok)) {
    cli::cli_abort("{.arg patch_raster} contains no complete (non-NA) cells.")
  }

  preds_valid <- predict.prithvi_probe(probe, vals[ok, , drop = FALSE], type = type)

  out_vec <- NULL
  if (is.matrix(preds_valid)) {
    out_mat <- matrix(NA_real_, nrow = ncell_tot, ncol = ncol(preds_valid))
    out_mat[ok, ] <- preds_valid
    r_pred <- terra::rast(patch_raster, nlyrs = ncol(preds_valid))
    terra::values(r_pred) <- out_mat
    names(r_pred) <- paste0("prob_", colnames(preds_valid))
  } else {
    out_vec <- rep(NA_real_, ncell_tot)
    if (is.factor(preds_valid)) {
      out_vec[ok] <- as.integer(preds_valid)
      r_pred <- terra::rast(patch_raster, nlyrs = 1L)
      terra::values(r_pred) <- out_vec
      if (!is.null(probe$levels) && length(probe$levels) >= 1L) {
        levels(r_pred) <- data.frame(
          id = seq_along(probe$levels),
          class = as.character(probe$levels),
          stringsAsFactors = FALSE
        )
      }
      names(r_pred) <- "pred_class"
    } else {
      out_vec[ok] <- as.numeric(preds_valid)
      r_pred <- terra::rast(patch_raster, nlyrs = 1L)
      terra::values(r_pred) <- out_vec
      names(r_pred) <- "prediction"
    }
  }

  layers <- list(r_pred)

  if (!is.null(conformal)) {
    q_hat <- conformal$q_hat
    r_lo <- terra::rast(patch_raster, nlyrs = 1L)
    r_hi <- terra::rast(patch_raster, nlyrs = 1L)
    lo_vec <- rep(NA_real_, ncell_tot)
    hi_vec <- rep(NA_real_, ncell_tot)
    lo_vec[ok] <- out_vec[ok] - q_hat
    hi_vec[ok] <- out_vec[ok] + q_hat
    terra::values(r_lo) <- lo_vec
    terra::values(r_hi) <- hi_vec
    names(r_lo) <- "conformal_lower"
    names(r_hi) <- "conformal_upper"
    layers <- c(layers, list(r_lo, r_hi))
  }

  if (!is.null(train_emb)) {
    w_imp <- if (identical(probe$arch, "linear") && probe$out_dim == 1L) {
      w_raw <- abs(as.numeric(probe$module$net$weight$squeeze(1L)$to(device = "cpu")))
      if (all(w_raw == 0)) NULL else w_raw
    } else {
      NULL
    }
    tr_mat <- if (inherits(train_emb, "prithvi_embeddings")) {
      .prithvi_as_embedding_matrix(train_emb, "train_emb", preferred_pooling = probe$pooling)
    } else {
      train_emb
    }
    aoa_obj <- prithvi_aoa(
      train_emb = tr_mat,
      new_emb = vals[ok, , drop = FALSE],
      weights = w_imp,
      folds = folds
    )
    di_vec <- rep(NA_real_, ncell_tot)
    aoa_vec <- rep(NA_real_, ncell_tot)
    di_vec[ok] <- aoa_obj$di
    aoa_vec[ok] <- as.numeric(aoa_obj$aoa)
    r_di <- terra::rast(patch_raster, nlyrs = 1L)
    r_aoa <- terra::rast(patch_raster, nlyrs = 1L)
    terra::values(r_di) <- di_vec
    terra::values(r_aoa) <- aoa_vec
    names(r_di) <- "di"
    names(r_aoa) <- "aoa"
    layers <- c(layers, list(r_di, r_aoa))
  }

  do.call(c, layers)
}

#' @rdname prithvi_probe
#' @param ... Unused.
#' @export
print.prithvi_probe <- function(x, ...) {
  cat(sprintf(
    "<prithvi_probe> task=%s, arch=%s, n=%d, dim=%d, spatial_lambda=%s\n",
    x$task, x$arch, as.integer(x$n_obs), as.integer(x$in_dim), format(x$spatial_lambda)
  ))
  invisible(x)
}
