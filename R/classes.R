#' Construct a 'Prithvi-EO-2.0' Embeddings Object
#'
#' Creates an S3 object of class `"prithvi_embeddings"` holding pooled `[CLS]`
#' and/or mean-pooled spatio-temporal patch embedding matrices produced by
#' [prithvi_embed()], together with model, temporal, sensor, and checksum
#' provenance.
#'
#' @param emb_mean Optional numeric matrix `(B, D)` of mean-pooled patch
#'   embeddings (`NULL` when `"mean"` pooling was not requested).
#' @param emb_cls Optional numeric matrix `(B, D)` of `[CLS]` token embeddings
#'   (`NULL` when `"cls"` pooling was not requested).
#' @param ids Optional vector of length `B` identifying each embedded chip or
#'   multi-temporal sequence.
#' @param model_id Character scalar identifying the 'Prithvi-EO-2.0' variant
#'   (e.g. `"eo-2.0-300m"`, `"eo-2.0-tiny-tl"`, or `"synthetic"`).
#' @param num_frames Positive integer number of temporal frames `T` per sample
#'   (default `1L`).
#' @param sensor Character scalar sensor name (e.g. `"hls2-s30"` or `"custom"`).
#' @param gsd Numeric scalar ground sample distance in meters per pixel (or
#'   `NA_real_` when unknown).
#' @param metadata_mode Metadata mode used at inference: `"none"` (default),
#'   `"full"`, `"time"`, or `"location"`.
#' @param weights_sha256 Character scalar SHA-256 digest of the `.safetensors`
#'   weights used (`NA_character_` when unknown).
#'
#' @return An S3 list of class `"prithvi_embeddings"` with elements `emb_mean`
#'   (numeric matrix `(B, D)` or `NULL`), `emb_cls` (numeric matrix `(B, D)` or
#'   `NULL`), `ids`, `model_id`, `num_frames`, `sensor`, `gsd`, `metadata_mode`,
#'   and `weights_sha256`.
#' @export
#' @examples
#' emb <- new_prithvi_embeddings(
#'   emb_mean = matrix(rnorm(6), nrow = 2, ncol = 3),
#'   emb_cls  = matrix(rnorm(6), nrow = 2, ncol = 3),
#'   ids      = c("site_a", "site_b"),
#'   model_id = "eo-2.0-300m",
#'   num_frames = 4L,
#'   sensor   = "hls2-s30",
#'   gsd      = 30
#' )
#' print(emb)
#' as.matrix(emb)
#' as.data.frame(emb)
new_prithvi_embeddings <- function(emb_mean = NULL,
                                   emb_cls = NULL,
                                   ids = NULL,
                                   model_id = NA_character_,
                                   num_frames = 1L,
                                   sensor = NA_character_,
                                   gsd = NA_real_,
                                   metadata_mode = "none",
                                   weights_sha256 = NA_character_) {
  if (is.null(emb_mean) && is.null(emb_cls)) {
    cli::cli_abort("At least one of {.arg emb_mean} or {.arg emb_cls} must be a non-NULL numeric matrix.")
  }
  for (nm in c("emb_mean", "emb_cls")) {
    m <- if (identical(nm, "emb_mean")) emb_mean else emb_cls
    if (!is.null(m)) {
      if (!is.matrix(m) || !is.numeric(m)) {
        cli::cli_abort("{.arg {nm}} must be a numeric matrix or {.code NULL}.")
      }
      if (nrow(m) < 1L || ncol(m) < 1L) {
        cli::cli_abort("{.arg {nm}} must have at least 1 row and 1 column (got {nrow(m)} x {ncol(m)}).")
      }
      if (anyNA(m) || any(!is.finite(m))) {
        cli::cli_abort("{.arg {nm}} must not contain {.val NA}, {.val NaN}, or {.val Inf} values.")
      }
    }
  }
  if (!is.null(emb_mean) && !is.null(emb_cls)) {
    if (nrow(emb_mean) != nrow(emb_cls)) {
      cli::cli_abort(c(
        "{.arg emb_mean} and {.arg emb_cls} must have the same number of rows.",
        "i" = "emb_mean has {nrow(emb_mean)} rows, emb_cls has {nrow(emb_cls)}."
      ))
    }
    if (ncol(emb_mean) != ncol(emb_cls)) {
      cli::cli_abort(c(
        "{.arg emb_mean} and {.arg emb_cls} must share the same embedding dimension.",
        "i" = "emb_mean has {ncol(emb_mean)} columns, emb_cls has {ncol(emb_cls)}."
      ))
    }
  }

  n <- if (!is.null(emb_mean)) {
    nrow(emb_mean)
  } else if (!is.null(emb_cls)) {
    nrow(emb_cls)
  } else {
    NULL
  }
  if (!is.null(ids) && !is.null(n)) {
    if (length(ids) != n) {
      cli::cli_abort(c(
        "{.arg ids} must have one entry per embedded observation.",
        "i" = "Got {length(ids)} ids for {n} embeddings."
      ))
    }
    if (anyNA(ids)) {
      cli::cli_abort("{.arg ids} must not contain {.val NA} values.")
    }
  }
  if (!is.character(model_id) || length(model_id) != 1L) {
    cli::cli_abort("{.arg model_id} must be a scalar character string.")
  }
  num_frames <- .prithvi_check_pos_int(num_frames, "num_frames", min_val = 1L)
  if (!is.character(sensor) || length(sensor) != 1L) {
    cli::cli_abort("{.arg sensor} must be a scalar character string.")
  }
  if (!is.numeric(gsd) || length(gsd) != 1L ||
      (!is.na(gsd) && (!is.finite(gsd) || gsd <= 0))) {
    cli::cli_abort("{.arg gsd} must be {.code NA_real_} or a single positive finite number.")
  }
  metadata_mode <- match.arg(metadata_mode, c("none", "full", "time", "location"))
  if (!is.character(weights_sha256) || length(weights_sha256) != 1L) {
    cli::cli_abort("{.arg weights_sha256} must be a scalar character string.")
  }

  structure(
    list(
      emb_mean = emb_mean,
      emb_cls = emb_cls,
      ids = ids,
      model_id = model_id,
      num_frames = num_frames,
      sensor = sensor,
      gsd = gsd,
      metadata_mode = metadata_mode,
      weights_sha256 = weights_sha256
    ),
    class = "prithvi_embeddings"
  )
}

.prithvi_pick_embedding <- function(x, pooling = c("mean", "cls"), explicit = FALSE) {
  pooling <- match.arg(pooling)
  if (isTRUE(explicit)) {
    m <- if (identical(pooling, "mean")) x$emb_mean else x$emb_cls
    if (is.null(m)) {
      cli::cli_abort(c(
        "Requested pooling {.val {pooling}} is not present in this {.cls prithvi_embeddings} object.",
        "i" = "Include {.val {pooling}} in {.arg pooling} when calling {.fun prithvi_embed}."
      ))
    }
    return(m)
  }
  m <- if (identical(pooling, "mean")) {
    if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  } else {
    if (!is.null(x$emb_cls)) x$emb_cls else x$emb_mean
  }
  if (is.null(m)) {
    cli::cli_abort(c(
      "This {.cls prithvi_embeddings} object contains no embeddings.",
      "i" = "Request poolings {.val mean} and/or {.val cls} in {.fun prithvi_embed}."
    ))
  }
  m
}

#' Print 'Prithvi-EO-2.0' Embeddings
#'
#' @param x A `"prithvi_embeddings"` object.
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @export
#' @examples
#' emb <- new_prithvi_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b"), model_id = "eo-2.0-300m", sensor = "hls2-s30", gsd = 30
#' )
#' print(emb)
print.prithvi_embeddings <- function(x, ...) {
  m <- if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  n <- if (!is.null(x$ids)) {
    length(x$ids)
  } else if (!is.null(m)) {
    nrow(m)
  } else {
    NA_integer_
  }
  d <- if (!is.null(m)) ncol(m) else NA_integer_
  poolings <- c(
    if (!is.null(x$emb_mean)) "mean",
    if (!is.null(x$emb_cls)) "cls"
  )
  cat("Prithvi-EO-2.0 embeddings object (prithvi_embeddings)\n")
  cat(sprintf("  observations:    %s\n", format(n)))
  cat(sprintf("  temporal frames: %s\n", format(x$num_frames)))
  cat(sprintf("  embedding dim:   %s\n", format(d)))
  cat(sprintf("  poolings:        %s\n", paste(poolings, collapse = ", ")))
  cat(sprintf("  model:           %s\n", x$model_id))
  cat(sprintf("  sensor:          %s\n", x$sensor))
  cat(sprintf("  gsd:             %s m/px\n", format(x$gsd)))
  cat(sprintf("  metadata mode:   %s\n", x$metadata_mode))
  invisible(x)
}

#' Dimensions of 'Prithvi-EO-2.0' Embeddings
#'
#' @param x A `"prithvi_embeddings"` object.
#' @return An integer vector `c(n_observations, embedding_dim)`.
#' @export
#' @examples
#' emb <- new_prithvi_embeddings(emb_cls = matrix(rnorm(6), nrow = 2, ncol = 3))
#' dim(emb)
dim.prithvi_embeddings <- function(x) {
  m <- if (!is.null(x$emb_mean)) x$emb_mean else x$emb_cls
  if (is.null(m)) {
    cli::cli_abort("This {.cls prithvi_embeddings} object contains no embeddings.")
  }
  dim(m)
}

#' Coerce 'Prithvi-EO-2.0' Embeddings to a Matrix
#'
#' @param x A `"prithvi_embeddings"` object.
#' @param pooling Which pooling to return: `"mean"` (default when available) or
#'   `"cls"`.
#' @param ... Ignored.
#' @return A numeric matrix `(B, D)`.
#' @export
#' @examples
#' emb <- new_prithvi_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   emb_cls  = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b")
#' )
#' as.matrix(emb)
#' as.matrix(emb, pooling = "cls")
as.matrix.prithvi_embeddings <- function(x, pooling = c("mean", "cls"), ...) {
  .prithvi_pick_embedding(x, pooling = pooling, explicit = !missing(pooling))
}

#' Coerce 'Prithvi-EO-2.0' Embeddings to a Data Frame
#'
#' @param x A `"prithvi_embeddings"` object.
#' @param row.names `NULL` or character vector of row names.
#' @param optional Logical passed to [base::as.data.frame()].
#' @param pooling Which pooling to export (`"mean"` or `"cls"`).
#' @param ... Ignored.
#' @return A `data.frame` with column `id` followed by `emb_0001`..`emb_D`.
#' @export
#' @examples
#' emb <- new_prithvi_embeddings(
#'   emb_mean = matrix(rnorm(4), nrow = 2),
#'   ids = c("a", "b")
#' )
#' as.data.frame(emb)
as.data.frame.prithvi_embeddings <- function(x,
                                             row.names = NULL,
                                             optional = FALSE,
                                             pooling = c("mean", "cls"),
                                             ...) {
  m <- .prithvi_pick_embedding(x, pooling = pooling, explicit = !missing(pooling))
  ids <- if (!is.null(x$ids)) x$ids else seq_len(nrow(m))
  emb <- as.data.frame(m, check.names = !isTRUE(optional))
  names(emb) <- sprintf("emb_%04d", seq_len(ncol(m)))
  out <- cbind(data.frame(id = ids, check.names = !isTRUE(optional)), emb)
  if (!is.null(row.names)) {
    rownames(out) <- row.names
  }
  out
}
