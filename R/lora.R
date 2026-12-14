# =============================================================================
# rprithvi -- Parameter-Efficient Fine-Tuning via Low-Rank Adaptation ('LoRA')
#             for 'Prithvi-EO-2.0' Spatio-Temporal Vision Transformers.
# =============================================================================

#' Low-Rank Adaptation ('LoRA') Wrapper for `nn_linear`
#'
#' Wraps an existing `torch::nn_linear` projection (`attn$qkv`, `attn$proj`,
#' `mlp$fc1`, or `mlp$fc2`) with a trainable low-rank update
#' \eqn{\Delta W = (\alpha / r) B A} (Hu et al. 2022
#' \doi{10.48550/arXiv.2106.09685}) while freezing the pretrained base weight
#' and bias tensors and keeping master LoRA weights in `>= float32` precision.
#'
#' @param base_linear A `torch::nn_linear` module instance.
#' @param rank Positive integer low-rank bottleneck dimension `r` (default `4L`).
#' @param alpha Positive numeric scaling factor (default `8.0`).
#' @param dropout Numeric dropout probability in `[0, 1)` (default `0.0`).
#'
#' @return A `torch::nn_module` instance (`PrithviLoRALinear`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' base_fc <- torch::nn_linear(32L, 64L, bias = TRUE)
#' lora_fc <- prithvi_lora_linear(base_fc, rank = 4L, alpha = 8)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' max(abs(as.numeric((lora_fc(x) - base_fc(x))$cpu())))
prithvi_lora_linear <- torch::nn_module(
  "PrithviLoRALinear",
  initialize = function(base_linear, rank = 4L, alpha = 8.0, dropout = 0.0) {
    .prithvi_require_torch()
    if (inherits(base_linear, "PrithviLoRALinear")) {
      cli::cli_abort("{.arg base_linear} is already wrapped in {.cls PrithviLoRALinear}.")
    }
    if (!inherits(base_linear, "nn_module") || is.null(base_linear$weight) ||
        !inherits(base_linear$weight, "torch_tensor") || base_linear$weight$ndim != 2L) {
      cli::cli_abort("{.arg base_linear} must be a 2D {.cls nn_linear} module with a {.field weight} matrix.")
    }
    rank <- .prithvi_check_pos_int(rank, "rank", min_val = 1L)
    if (!is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha) || alpha <= 0) {
      cli::cli_abort("{.arg alpha} must be a positive finite number.")
    }
    if (!is.numeric(dropout) || length(dropout) != 1L || !is.finite(dropout) ||
        dropout < 0 || dropout >= 1) {
      cli::cli_abort("{.arg dropout} must be a finite number in [0, 1).")
    }

    w <- base_linear$weight
    dev <- w$device
    dt <- w$dtype
    out_features <- as.integer(w$size(1L))
    in_features <- as.integer(w$size(2L))

    self$in_features <- in_features
    self$out_features <- out_features
    self$rank <- rank
    self$alpha <- as.numeric(alpha)
    self$scaling <- as.numeric(alpha) / as.numeric(rank)

    self$weight <- torch::nn_parameter(w$detach()$clone(), requires_grad = FALSE)
    if (!is.null(base_linear$bias)) {
      self$bias <- torch::nn_parameter(base_linear$bias$detach()$clone(), requires_grad = FALSE)
    } else {
      self$bias <- NULL
    }

    master_dt <- if (dt == torch::torch_float64()) torch::torch_float64() else torch::torch_float()
    a_init <- torch::torch_empty(c(rank, in_features), dtype = master_dt, device = dev)
    torch::nn_init_kaiming_uniform_(a_init, a = sqrt(5))
    b_init <- torch::torch_zeros(c(out_features, rank), dtype = master_dt, device = dev)

    self$lora_A <- torch::nn_parameter(a_init, requires_grad = TRUE)
    self$lora_B <- torch::nn_parameter(b_init, requires_grad = TRUE)
    self$lora_dropout <- if (dropout > 0) torch::nn_dropout(p = as.numeric(dropout)) else NULL
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor")) {
      cli::cli_abort("{.arg x} in {.cls PrithviLoRALinear} must be a {.cls torch_tensor}.")
    }
    if (x$device != self$weight$device || x$dtype != self$weight$dtype) {
      x <- x$to(device = self$weight$device, dtype = self$weight$dtype)
    }
    base_out <- torch::nnf_linear(x, self$weight, self$bias)
    x_in <- if (!is.null(self$lora_dropout)) self$lora_dropout(x) else x
    if (x_in$dtype != self$lora_A$dtype) x_in <- x_in$to(dtype = self$lora_A$dtype)
    lora_delta <- (torch::torch_matmul(
      torch::torch_matmul(x_in, self$lora_A$t()),
      self$lora_B$t()
    ) * self$scaling)$to(dtype = base_out$dtype)
    base_out + lora_delta
  }
)

.prithvi_clone_encoder <- function(model) {
  req_fields <- c("img_size", "patch_size", "num_frames", "in_chans",
                  "embed_dim", "depth", "num_heads", "mlp_ratio",
                  "coords_encoding", "coords_scale_learn")
  if (!inherits(model, "nn_module") || !all(req_fields %in% names(model))) {
    cli::cli_abort("{.arg model} must be a {.cls PrithviEncoder} module.")
  }
  dev <- model$cls_token$device
  dt <- model$cls_token$dtype

  cloned <- prithvi_encoder_module(
    img_size = model$img_size,
    patch_size = model$patch_size,
    num_frames = model$num_frames,
    in_chans = model$in_chans,
    embed_dim = model$embed_dim,
    depth = model$depth,
    num_heads = model$num_heads,
    mlp_ratio = model$mlp_ratio,
    coords_encoding = model$coords_encoding,
    coords_scale_learn = model$coords_scale_learn
  )$to(device = dev, dtype = dt)

  for (b in seq_len(as.integer(model$depth))) {
    src_blk <- model$blocks[[b]]
    dst_blk <- cloned$blocks[[b]]
    if (inherits(src_blk$attn$qkv, "PrithviLoRALinear")) {
      dp <- if (!is.null(src_blk$attn$qkv$lora_dropout)) src_blk$attn$qkv$lora_dropout$p else 0
      dst_blk$attn$qkv <- prithvi_lora_linear(
        dst_blk$attn$qkv, rank = src_blk$attn$qkv$rank, alpha = src_blk$attn$qkv$alpha, dropout = dp
      )
    }
    if (inherits(src_blk$attn$proj, "PrithviLoRALinear")) {
      dp <- if (!is.null(src_blk$attn$proj$lora_dropout)) src_blk$attn$proj$lora_dropout$p else 0
      dst_blk$attn$proj <- prithvi_lora_linear(
        dst_blk$attn$proj, rank = src_blk$attn$proj$rank, alpha = src_blk$attn$proj$alpha, dropout = dp
      )
    }
    if (inherits(src_blk$mlp$fc1, "PrithviLoRALinear")) {
      dp <- if (!is.null(src_blk$mlp$fc1$lora_dropout)) src_blk$mlp$fc1$lora_dropout$p else 0
      dst_blk$mlp$fc1 <- prithvi_lora_linear(
        dst_blk$mlp$fc1, rank = src_blk$mlp$fc1$rank, alpha = src_blk$mlp$fc1$alpha, dropout = dp
      )
    }
    if (inherits(src_blk$mlp$fc2, "PrithviLoRALinear")) {
      dp <- if (!is.null(src_blk$mlp$fc2$lora_dropout)) src_blk$mlp$fc2$lora_dropout$p else 0
      dst_blk$mlp$fc2 <- prithvi_lora_linear(
        dst_blk$mlp$fc2, rank = src_blk$mlp$fc2$rank, alpha = src_blk$mlp$fc2$alpha, dropout = dp
      )
    }
  }
  if (cloned$norm$weight$dtype != model$norm$weight$dtype) {
    cloned$norm$to(dtype = model$norm$weight$dtype)
  }

  sd <- lapply(model$state_dict(), function(t) t$detach()$clone())
  cloned$load_state_dict(sd, strict = TRUE)

  src_params <- model$parameters
  dst_params <- cloned$parameters
  for (nm in intersect(names(src_params), names(dst_params))) {
    dst_params[[nm]]$requires_grad_(isTRUE(src_params[[nm]]$requires_grad))
  }

  for (anm in c("model_id", "weights_sha256", "prithvi_device", "prithvi_dtype", "lora_config")) {
    aval <- attr(model, anm, exact = TRUE)
    if (!is.null(aval)) attr(cloned, anm) <- aval
  }
  cloned$eval()
  cloned
}

#' Inject Low-Rank Adapters ('LoRA') into a 'Prithvi-EO-2.0' Encoder
#'
#' Freezes all pretrained parameters of a `PrithviEncoder` and injects trainable
#' [prithvi_lora_linear()] adapters into selected Vision Transformer linear
#' layers (`"qkv"`, `"proj"`, `"fc1"`, `"fc2"`) across `blocks`. By default
#' (`clone = TRUE`) deep-copies `model` first so the caller's frozen backbone is
#' never mutated.
#'
#' @param model A `PrithviEncoder` module (from [prithvi_load_encoder()] or
#'   [prithvi_synthetic_encoder()]).
#' @param rank Positive integer LoRA rank `r` (default `4L`).
#' @param alpha Positive numeric LoRA scaling factor (default `8.0`).
#' @param dropout Numeric LoRA dropout probability in `[0, 1)` (default `0.05`).
#' @param targets Subset of `c("qkv", "proj", "fc1", "fc2")` (default
#'   `c("qkv", "proj")`).
#' @param blocks Optional 1-based integer vector of Transformer blocks
#'   (`1..model$depth`) to adapt. Defaults (`NULL`) to the final 4 blocks
#'   (`max(1, depth - 3):depth`).
#' @param train_norm Logical; keep terminal `norm` LayerNorm trainable (default
#'   `TRUE`).
#' @param clone Logical; deep-copy `model` before adapter injection (default
#'   `TRUE`).
#'
#' @return The LoRA-adapted `PrithviEncoder` carrying attribute `"lora_config"`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' lora_enc <- prithvi_inject_lora(mini, rank = 2L, alpha = 4)
#' prithvi_lora_summary(lora_enc)
prithvi_inject_lora <- function(model,
                                rank = 4L,
                                alpha = 8.0,
                                dropout = 0.05,
                                targets = c("qkv", "proj"),
                                blocks = NULL,
                                train_norm = TRUE,
                                clone = TRUE) {
  .prithvi_require_torch()
  if (!inherits(model, "nn_module") || is.null(model$blocks)) {
    cli::cli_abort("{.arg model} must be a {.cls PrithviEncoder} module.")
  }
  rank <- .prithvi_check_pos_int(rank, "rank", min_val = 1L)
  targets <- unique(match.arg(targets, choices = c("qkv", "proj", "fc1", "fc2"), several.ok = TRUE))
  depth <- as.integer(model$depth)

  if (is.null(blocks)) {
    blocks <- seq.int(max(1L, depth - 3L), depth)
  } else {
    if (!is.numeric(blocks) || length(blocks) < 1L || anyNA(blocks) ||
        any(blocks != trunc(blocks)) || any(blocks < 1L | blocks > depth)) {
      cli::cli_abort("{.arg blocks} must be integer indices within {.val 1:{depth}}.")
    }
    blocks <- sort(unique(as.integer(blocks)))
  }

  enc <- if (isTRUE(clone)) .prithvi_clone_encoder(model) else model
  prev_cfg <- attr(enc, "lora_config", exact = TRUE)

  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  # Preserve trainable state on any pre-existing LoRA adapters (e.g. incremental clone = FALSE calls)
  for (b_all in seq_len(depth)) {
    blk_all <- enc$blocks[[b_all]]
    for (lin_mod in list(blk_all$attn$qkv, blk_all$attn$proj, blk_all$mlp$fc1, blk_all$mlp$fc2)) {
      if (inherits(lin_mod, "PrithviLoRALinear")) {
        lin_mod$lora_A$requires_grad_(TRUE)
        lin_mod$lora_B$requires_grad_(TRUE)
      }
    }
  }

  for (b in blocks) {
    blk <- enc$blocks[[b]]
    if ("qkv" %in% targets) {
      if (inherits(blk$attn$qkv, "PrithviLoRALinear")) {
        cli::cli_abort("Block {b} {.field attn$qkv} already has a LoRA adapter.")
      }
      blk$attn$qkv <- prithvi_lora_linear(blk$attn$qkv, rank = rank, alpha = alpha, dropout = dropout)
    }
    if ("proj" %in% targets) {
      if (inherits(blk$attn$proj, "PrithviLoRALinear")) {
        cli::cli_abort("Block {b} {.field attn$proj} already has a LoRA adapter.")
      }
      blk$attn$proj <- prithvi_lora_linear(blk$attn$proj, rank = rank, alpha = alpha, dropout = dropout)
    }
    if ("fc1" %in% targets) {
      if (inherits(blk$mlp$fc1, "PrithviLoRALinear")) {
        cli::cli_abort("Block {b} {.field mlp$fc1} already has a LoRA adapter.")
      }
      blk$mlp$fc1 <- prithvi_lora_linear(blk$mlp$fc1, rank = rank, alpha = alpha, dropout = dropout)
    }
    if ("fc2" %in% targets) {
      if (inherits(blk$mlp$fc2, "PrithviLoRALinear")) {
        cli::cli_abort("Block {b} {.field mlp$fc2} already has a LoRA adapter.")
      }
      blk$mlp$fc2 <- prithvi_lora_linear(blk$mlp$fc2, rank = rank, alpha = alpha, dropout = dropout)
    }
  }

  if (isTRUE(train_norm)) {
    if (enc$norm$weight$dtype != torch::torch_float64()) {
      enc$norm$to(dtype = torch::torch_float())
    }
    enc$norm$weight$requires_grad_(TRUE)
    enc$norm$bias$requires_grad_(TRUE)
  }

  all_blocks <- if (!is.null(prev_cfg)) sort(unique(c(as.integer(prev_cfg$blocks), blocks))) else blocks
  all_targets <- if (!is.null(prev_cfg)) unique(c(as.character(prev_cfg$targets), targets)) else targets
  stats_df <- prithvi_lora_summary(enc)
  attr(enc, "lora_config") <- list(
    rank = rank,
    alpha = as.numeric(alpha),
    dropout = as.numeric(dropout),
    targets = all_targets,
    blocks = all_blocks,
    first_trainable_block = min(all_blocks),
    train_norm = isTRUE(train_norm),
    trainable_params = stats_df$trainable_params,
    total_params = stats_df$total_params,
    trainable_pct = stats_df$trainable_pct
  )
  enc
}

#' Summarize Trainable vs. Frozen Parameters of a 'Prithvi-EO-2.0' Encoder
#'
#' @param model A `torch::nn_module` (such as the output of
#'   [prithvi_inject_lora()]).
#'
#' @return One-row `data.frame` with `trainable_params`, `frozen_params`,
#'   `total_params`, and `trainable_pct`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' prithvi_lora_summary(prithvi_inject_lora(mini, rank = 2L))
prithvi_lora_summary <- function(model) {
  .prithvi_require_torch()
  if (!inherits(model, "nn_module")) {
    cli::cli_abort("{.arg model} must be a {.cls nn_module}.")
  }
  params <- model$parameters
  if (length(params) == 0L) {
    return(data.frame(
      trainable_params = 0,
      frozen_params = 0,
      total_params = 0,
      trainable_pct = 0
    ))
  }
  n_el <- vapply(params, function(p) as.numeric(p$numel()), numeric(1L))
  req <- vapply(params, function(p) isTRUE(p$requires_grad), logical(1L))
  tr <- sum(n_el[req])
  fr <- sum(n_el[!req])
  tot <- tr + fr
  data.frame(
    trainable_params = tr,
    frozen_params = fr,
    total_params = tot,
    trainable_pct = if (tot > 0) 100 * tr / tot else 0
  )
}

.prithvi_enforce_lora_trainable <- function(enc, train_norm = TRUE) {
  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  depth <- as.integer(enc$depth)
  for (b_all in seq_len(depth)) {
    blk_all <- enc$blocks[[b_all]]
    for (lin_mod in list(blk_all$attn$qkv, blk_all$attn$proj, blk_all$mlp$fc1, blk_all$mlp$fc2)) {
      if (inherits(lin_mod, "PrithviLoRALinear")) {
        lin_mod$lora_A$requires_grad_(TRUE)
        lin_mod$lora_B$requires_grad_(TRUE)
      }
    }
  }
  if (isTRUE(train_norm)) {
    if (enc$norm$weight$dtype != torch::torch_float64()) {
      enc$norm$to(dtype = torch::torch_float())
    }
    enc$norm$weight$requires_grad_(TRUE)
    enc$norm$bias$requires_grad_(TRUE)
  }
  enc
}

.prithvi_forward_prefix_frozen <- function(enc, pixels, temporal_coords, location_coords, first_block) {
  torch::with_no_grad({
    dt <- enc$cls_token$dtype
    dev <- enc$cls_token$device
    pix <- pixels$to(device = dev, dtype = dt)
    B <- pix$size(1L)
    ps <- enc$patch_size
    t_p <- as.integer(pix$size(3L) %/% ps[1L])
    h_p <- as.integer(pix$size(4L) %/% ps[2L])
    w_p <- as.integer(pix$size(5L) %/% ps[3L])

    x <- enc$patch_embed(pix)
    pos <- enc$interpolate_pos_encoding(t_p, h_p, w_p)$to(device = dev, dtype = dt)
    x <- x + pos$narrow(2L, 2L, t_p * h_p * w_p)

    if (!is.null(temporal_coords) && !isTRUE(enc$temporal_encoding)) {
      cli::cli_abort("Encoder has {.code temporal_encoding = FALSE}; cannot inject {.arg temporal_coords}.")
    }
    if (!is.null(location_coords) && !isTRUE(enc$location_encoding)) {
      cli::cli_abort("Encoder has {.code location_encoding = FALSE}; cannot inject {.arg location_coords}.")
    }
    if (isTRUE(enc$temporal_encoding) && !is.null(temporal_coords)) {
      t_enc <- enc$temporal_embed_enc(temporal_coords$to(device = dev), tokens_per_frame = h_p * w_p)
      x <- x + t_enc$to(dtype = dt)
    }
    if (isTRUE(enc$location_encoding) && !is.null(location_coords)) {
      l_enc <- enc$location_embed_enc(location_coords$to(device = dev))
      x <- x + l_enc$to(dtype = dt)
    }

    cls_tok <- (enc$cls_token + pos$narrow(2L, 1L, 1L))$expand(c(B, 1L, enc$embed_dim))
    seq <- torch::torch_cat(list(cls_tok, x), dim = 2L)

    if (first_block > 1L) {
      for (i in seq_len(first_block - 1L)) {
        seq <- enc$blocks[[i]](seq)
      }
    }
    list(hidden = seq$detach(), grid_size = c(t_p, h_p, w_p))
  })
}

.prithvi_forward_trainable_suffix <- function(enc, hidden, first_block) {
  seq <- hidden
  depth <- length(enc$blocks)
  for (i in seq.int(first_block, depth)) {
    seq <- enc$blocks[[i]](seq)
  }
  tokens <- if (seq$dtype != enc$norm$weight$dtype) {
    enc$norm(seq$to(dtype = enc$norm$weight$dtype))$to(dtype = seq$dtype)
  } else {
    enc$norm(seq)
  }
  n_seq <- tokens$size(2L)
  patch_toks <- tokens$narrow(2L, 2L, n_seq - 1L)
  mean_toks <- if (patch_toks$dtype == torch::torch_half() || patch_toks$dtype == torch::torch_bfloat16()) {
    patch_toks$to(dtype = torch::torch_float())$mean(dim = 2L)$to(dtype = tokens$dtype)
  } else {
    patch_toks$mean(dim = 2L)
  }
  list(
    tokens = tokens,
    cls = tokens$narrow(2L, 1L, 1L)$squeeze(2L),
    mean = mean_toks
  )
}

#' Fine-Tune a 'Prithvi-EO-2.0' Encoder End-to-End with 'LoRA' Adapters
#'
#' Adapts any single-date (`T = 1`) or multi-temporal (`T >= 1`)
#' 'Prithvi-EO-2.0' backbone end-to-end in native `torch` using Low-Rank
#' Adaptation (`LoRA`) jointly with a prediction head, supporting both
#' observation-level (`mode = "pooled"`) and dense wall-to-wall spatial patch
#' (`mode = "patches"`) regression or classification while caching frozen prefix
#' activations across epochs.
#'
#' @param x Single-date or multi-temporal HLS inputs (accepted by
#'   [prithvi_prepare_tensor()]).
#' @param y Supervision targets:
#'   * `mode = "pooled"`: vector of length `B`;
#'   * `mode = "patches"`: a `terra::SpatRaster`, list of `B` single-layer
#'     `SpatRaster`s, or numeric matrix `(B, L_hw)` where `L_hw = (H/P) * (W/P)`
#'     (`NA` permitted on masked cells).
#' @param model A `PrithviEncoder` module.
#' @param mode Supervision granularity: `"pooled"` (default) or `"patches"`.
#' @param task `"auto"`, `"regression"`, `"binary"`, or `"multiclass"`.
#' @param pooling Pooling when `mode = "pooled"` (`"mean"` or `"cls"`).
#' @param temporal_pooling Temporal patch aggregation across `T` frames when
#'   `mode = "patches"`: `"mean"` (`D` features per spatial patch) or `"concat"`
#'   (`T * D` features per spatial patch).
#' @param sensor Sensor identifier in [prithvi_sensors()] (default `"hls2-s30"`).
#' @param num_frames,multi_temporal,input_scale,na_action,zero_is_nodata Forwarded to
#'   [prithvi_prepare_tensor()].
#' @param metadata,datetime,lonlat Forwarded to [prithvi_encode_metadata()].
#' @param rank,alpha,dropout,targets,blocks LoRA parameters forwarded to
#'   [prithvi_inject_lora()] when `model` is not yet adapted (defaults to final
#'   2 blocks for fast adaptation).
#' @param clone Logical; deep-copy `model` before adaptation/training so the
#'   caller's encoder (even if already LoRA-adapted) is never mutated in-place
#'   (default `TRUE`).
#' @param epochs Positive integer training epochs (default `25L`).
#' @param lr Learning rate for `optim_adamw` (default `2e-3`).
#' @param weight_decay Weight decay for `optim_adamw` (default `1e-2`).
#' @param batch_size Mini-batch size (default `4L`).
#' @param seed Optional integer random seed (preserves both R `.Random.seed` and
#'   `'LibTorch'` RNG state).
#'
#' @return An S3 list of class `"prithvi_finetuned"` containing `encoder` (the
#'   LoRA-adapted `PrithviEncoder`), `head` (`nn_linear`), `mode`, `task`,
#'   `pooling`, `temporal_pooling`, `num_frames`, `patch_tokens_t`,
#'   `head_in_dim`, `sensor`, `input_scale`, `metadata`, `na_action`,
#'   `zero_is_nodata`, `y_mean`, `y_sd`, `levels`, `out_dim`, `lora_summary`,
#'   `lora_config`, and `loss_history`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' chips <- array(runif(6 * 6 * 2 * 32 * 32, 200, 3000), dim = c(6L, 6L, 2L, 32L, 32L))
#' y <- c(12.5, 18.0, 25.4, 30.1, 41.2, 50.0)
#' ft <- prithvi_finetune(chips, y, model = mini, rank = 2L, epochs = 10L, seed = 42L)
#' predict(ft, chips[1:2, , , , , drop = FALSE])
prithvi_finetune <- function(x,
                             y,
                             model,
                             mode = c("pooled", "patches"),
                             task = c("auto", "regression", "binary", "multiclass"),
                             pooling = c("mean", "cls"),
                             temporal_pooling = c("mean", "concat"),
                             sensor = "hls2-s30",
                             num_frames = NULL,
                             multi_temporal = FALSE,
                             metadata = c("none", "full", "time", "location"),
                             datetime = NULL,
                             lonlat = NULL,
                             input_scale = c("hls", "raw_dn"),
                             na_action = c("error", "prithvi_nodata"),
                             zero_is_nodata = FALSE,
                             rank = 4L,
                             alpha = 8.0,
                             dropout = 0.05,
                             targets = c("qkv", "proj"),
                             blocks = NULL,
                             clone = TRUE,
                             epochs = 25L,
                             lr = 2e-3,
                             weight_decay = 1e-2,
                             batch_size = 4L,
                             seed = 42L) {
  .prithvi_require_torch()
  if (missing(multi_temporal) && isTRUE(attr(x, "multi_temporal", exact = TRUE))) {
    multi_temporal <- TRUE
  }
  mode <- match.arg(mode)
  task <- match.arg(task)
  pooling <- match.arg(pooling)
  temporal_pooling <- match.arg(temporal_pooling)
  metadata <- match.arg(metadata)
  input_scale <- match.arg(input_scale)
  na_action <- match.arg(na_action)
  if (!is.logical(clone) || length(clone) != 1L || is.na(clone)) {
    cli::cli_abort("{.arg clone} must be {.code TRUE} or {.code FALSE}.")
  }
  if (is.null(model) || !inherits(model, "nn_module") || is.null(model$blocks)) {
    cli::cli_abort("{.arg model} must be a {.cls PrithviEncoder} module.")
  }
  .prithvi_check_model_metadata_compat(model, metadata)
  epochs <- .prithvi_check_pos_int(epochs, "epochs", min_val = 1L)
  batch_size <- .prithvi_check_pos_int(batch_size, "batch_size", min_val = 1L)
  if (!is.numeric(lr) || length(lr) != 1L || !is.finite(lr) || lr <= 0) {
    cli::cli_abort("{.arg lr} must be a positive finite number.")
  }
  if (!is.numeric(weight_decay) || length(weight_decay) != 1L ||
      !is.finite(weight_decay) || weight_decay < 0) {
    cli::cli_abort("{.arg weight_decay} must be a non-negative finite number.")
  }

  ps3 <- .prithvi_model_patch_size(model)
  prep <- .prithvi_prepare_tensor_impl(
    x = x,
    sensor = sensor,
    num_frames = num_frames,
    multi_temporal = multi_temporal,
    patch_hw = ps3,
    input_scale = input_scale,
    na_action = na_action,
    zero_is_nodata = zero_is_nodata,
    device = "cpu",
    infer_lonlat = (metadata %in% c("full", "location")) && is.null(lonlat)
  )
  pixels_cpu <- prep$pixels # (B, 6, T, H, W)
  B <- pixels_cpu$size(1L)
  T_in <- pixels_cpu$size(3L)
  H_px <- pixels_cpu$size(4L)
  W_px <- pixels_cpu$size(5L)
  t_p <- as.integer(T_in %/% ps3[1L])
  h_p <- as.integer(H_px %/% ps3[2L])
  w_p <- as.integer(W_px %/% ps3[3L])
  L_hw <- h_p * w_p

  dev_pre <- .prithvi_model_device(model)
  ll_use <- if (!is.null(lonlat)) lonlat else prep$inferred_lonlat
  dt_use <- if (!is.null(datetime)) datetime else prep$inferred_datetime
  meta <- prithvi_encode_metadata(
    batch_size = B,
    num_frames = t_p,
    datetime = dt_use,
    lonlat = ll_use,
    metadata = metadata,
    device = dev_pre
  )

  if (identical(mode, "pooled")) {
    if (length(y) != B) {
      cli::cli_abort("In {.code mode = \"pooled\"}, {.arg y} length ({length(y)}) must match batch size ({B}).")
    }
    tgt <- .prithvi_prepare_target(y, task = task)
    y_mat <- matrix(tgt$y_scaled, nrow = B, ncol = 1L)
    valid_mask <- matrix(TRUE, nrow = B, ncol = 1L)
  } else {
    if (inherits(y, "SpatRaster")) {
      y_list <- list(y)
    } else if (is.list(y) && length(y) > 0L && all(vapply(y, inherits, logical(1L), what = "SpatRaster"))) {
      y_list <- y
    } else {
      y_list <- NULL
    }

    if (!is.null(y_list)) {
      if (length(y_list) != B) {
        cli::cli_abort("In {.code mode = \"patches\"}, got {length(y_list)} target raster(s) for {B} observation(s).")
      }
      is_any_cat <- any(vapply(y_list, function(yr) isTRUE(terra::is.factor(yr[[1L]])), logical(1L)))
      raw_cells <- vector("list", B)
      for (b in seq_len(B)) {
        if (terra::nlyr(y_list[[b]]) != 1L) {
          cli::cli_abort(
            "Patch target {.cls SpatRaster} {.arg y} element {.val {b}} must have exactly 1 layer (got {.val {terra::nlyr(y_list[[b]])}})."
          )
        }
        yr1 <- y_list[[b]][[1L]]
        is_cat_b <- isTRUE(terra::is.factor(yr1))
        is_bool_b <- isTRUE(tryCatch(terra::is.bool(yr1), error = function(e) FALSE))
        cat_df_b <- if (is_cat_b) terra::cats(yr1)[[1L]] else NULL
        act_cat_b <- if (is_cat_b) tryCatch(terra::activeCat(yr1), error = function(e) 1L) else 1L
        v_pre <- terra::values(yr1, mat = TRUE)[, 1L]
        if (is.logical(v_pre)) is_bool_b <- TRUE
        if (is.numeric(v_pre) && any(!is.finite(v_pre) & !is.na(v_pre))) {
          cli::cli_abort("Target {.cls SpatRaster} {.arg y} contains non-finite ({.code Inf}/{.code NaN}) cells.")
        }
        use_near <- is_cat_b || is_bool_b || is_any_cat || task %in% c("binary", "multiclass")
        if (!use_near && identical(task, "auto") && is.numeric(v_pre)) {
          u_pre <- unique(v_pre[!is.na(v_pre)])
          if (length(u_pre) == 2L && all(u_pre %in% c(0, 1))) {
            use_near <- TRUE
          }
        }
        if (terra::nrow(yr1) != h_p || terra::ncol(yr1) != w_p) {
          tmpl <- terra::rast(nrows = h_p, ncols = w_p, ext = terra::ext(yr1), crs = terra::crs(yr1))
          yr1 <- terra::resample(yr1, tmpl, method = if (use_near) "near" else "bilinear")
        }
        codes_b <- as.vector(terra::values(yr1, mat = TRUE)[, 1L])
        if (is_cat_b && !is.null(cat_df_b) && ncol(cat_df_b) >= 2L) {
          lbl_col_b <- if (is.numeric(act_cat_b) && length(act_cat_b) == 1L &&
                           act_cat_b >= 1L && (as.integer(act_cat_b) + 1L) <= ncol(cat_df_b)) {
            as.integer(act_cat_b) + 1L
          } else {
            2L
          }
          m_idx <- match(codes_b, cat_df_b[[1L]])
          raw_cells[[b]] <- as.character(cat_df_b[[lbl_col_b]])[m_idx]
        } else if (is_any_cat) {
          raw_cells[[b]] <- ifelse(is.na(codes_b), NA_character_, as.character(codes_b))
        } else if (is_bool_b) {
          raw_cells[[b]] <- as.logical(codes_b)
        } else {
          raw_cells[[b]] <- as.numeric(codes_b)
        }
      }
      raw_mat <- do.call(rbind, raw_cells)
    } else if (is.matrix(y)) {
      if (nrow(y) != B || ncol(y) != L_hw) {
        cli::cli_abort("Patch target matrix {.arg y} must have shape ({B}, {L_hw}).")
      }
      raw_mat <- y
    } else if ((is.numeric(y) || is.character(y) || is.factor(y) || is.logical(y)) &&
               B == 1L && length(y) == L_hw) {
      raw_mat <- matrix(if (is.factor(y)) as.character(y) else y, nrow = 1L, ncol = L_hw)
    } else {
      cli::cli_abort(
        "In {.code mode = \"patches\"}, {.arg y} must be a {.cls SpatRaster}, list of {.cls SpatRaster}s, or ({B} x {L_hw}) matrix."
      )
    }

    if (is.numeric(raw_mat) && any(!is.finite(raw_mat) & !is.na(raw_mat))) {
      cli::cli_abort("Patch targets {.arg y} contain non-finite ({.code Inf}/{.code NaN}) values.")
    }
    valid_mask <- matrix(!is.na(raw_mat), nrow = B, ncol = L_hw)
    if (sum(valid_mask) < 2L) {
      cli::cli_abort("At least 2 finite non-NA patch targets are required for {.fun prithvi_finetune}.")
    }
    tgt <- .prithvi_prepare_target(raw_mat[valid_mask], task = task)
    y_mat <- matrix(0, nrow = B, ncol = L_hw)
    y_mat[valid_mask] <- tgt$y_scaled
  }

  head_in_dim <- if (identical(mode, "patches") && t_p > 1L && identical(temporal_pooling, "concat")) {
    as.integer(t_p * model$embed_dim)
  } else {
    as.integer(model$embed_dim)
  }

  .prithvi_with_preserved_seed(seed, {
    has_lora <- !is.null(attr(model, "lora_config", exact = TRUE))
    if (!has_lora) {
      if (is.null(blocks)) {
        blocks <- seq.int(max(1L, as.integer(model$depth) - 1L), as.integer(model$depth))
      }
      enc <- prithvi_inject_lora(
        model,
        rank = rank,
        alpha = alpha,
        dropout = dropout,
        targets = targets,
        blocks = blocks,
        clone = clone
      )
    } else {
      enc <- if (isTRUE(clone)) .prithvi_clone_encoder(model) else model
      prev_cfg <- attr(enc, "lora_config", exact = TRUE)
      enc <- .prithvi_enforce_lora_trainable(enc, train_norm = isTRUE(prev_cfg$train_norm))
    }

    lora_cfg <- attr(enc, "lora_config", exact = TRUE)
    first_block <- as.integer(lora_cfg$first_trainable_block)
    dev <- .prithvi_model_device(enc)
    dt <- enc$cls_token$dtype

    enc$eval()
    prefix_chunks <- list()
    for (s in seq.int(1L, B, by = batch_size)) {
      len_c <- min(batch_size, B - s + 1L)
      tc_c <- if (!is.null(meta$temporal_coords)) meta$temporal_coords$narrow(1L, s, len_c) else NULL
      lc_c <- if (!is.null(meta$location_coords)) meta$location_coords$narrow(1L, s, len_c) else NULL
      pf <- .prithvi_forward_prefix_frozen(
        enc = enc,
        pixels = pixels_cpu$narrow(1L, s, len_c),
        temporal_coords = tc_c,
        location_coords = lc_c,
        first_block = first_block
      )
      prefix_chunks[[length(prefix_chunks) + 1L]] <- pf$hidden$to(device = "cpu")
    }
    prefix_all_cpu <- torch::torch_cat(prefix_chunks, dim = 1L)
    rm(prefix_chunks)

    head_mod <- torch::nn_linear(head_in_dim, tgt$out_dim)$to(device = dev, dtype = torch::torch_float())
    enc_trainable <- Filter(function(p) isTRUE(p$requires_grad), enc$parameters)
    opt <- torch::optim_adamw(c(enc_trainable, head_mod$parameters), lr = lr, weight_decay = weight_decay)

    enc$train()
    head_mod$train()
    loss_hist <- numeric(epochs)
    D_emb <- as.integer(enc$embed_dim)

    for (ep in seq_len(epochs)) {
      perm <- sample.int(B)
      ep_loss <- 0.0
      n_batches <- 0L

      for (s in seq.int(1L, B, by = batch_size)) {
        b_idx <- perm[s:min(B, s + batch_size - 1L)]
        b_len <- length(b_idx)
        idx_t <- torch::torch_tensor(as.integer(b_idx), dtype = torch::torch_long(), device = "cpu")
        hid_b <- prefix_all_cpu$index_select(1L, idx_t)$to(device = dev, dtype = dt)

        opt$zero_grad()
        suf <- .prithvi_forward_trainable_suffix(enc, hid_b, first_block = first_block)

        if (identical(mode, "pooled")) {
          feat <- if (identical(pooling, "mean")) suf$mean else suf$cls
          logits <- head_mod(feat$to(dtype = torch::torch_float()))
          yb_vals <- y_mat[b_idx, 1L]
          if (identical(tgt$task, "multiclass")) {
            yb <- torch::torch_tensor(as.integer(yb_vals), dtype = torch::torch_long(), device = dev)
            loss <- torch::nnf_cross_entropy(logits, yb)
          } else {
            yb <- torch::torch_tensor(matrix(yb_vals, ncol = 1L), dtype = torch::torch_float(), device = dev)
            loss <- if (identical(tgt$task, "regression")) {
              torch::nnf_mse_loss(logits, yb)
            } else {
              torch::nnf_binary_cross_entropy_with_logits(logits, yb)
            }
          }
        } else {
          n_seq <- suf$tokens$size(2L)
          ptok <- suf$tokens$narrow(2L, 2L, n_seq - 1L)$to(dtype = torch::torch_float())$contiguous() # (b_len, t_p * L_hw, D)
          ptok_4d <- ptok$view(c(b_len, t_p, L_hw, D_emb))
          ptok_sp <- if (t_p == 1L) {
            ptok_4d$squeeze(2L)
          } else if (identical(temporal_pooling, "mean")) {
            ptok_4d$mean(dim = 2L)
          } else {
            ptok_4d$permute(c(1L, 3L, 2L, 4L))$contiguous()$view(c(b_len, L_hw, t_p * D_emb))
          }
          logits_all <- head_mod(ptok_sp) # (b_len, L_hw, out_dim)
          mask_b <- as.vector(t(valid_mask[b_idx, , drop = FALSE]))
          if (!any(mask_b)) next
          flat_logits <- logits_all$reshape(c(-1L, tgt$out_dim))
          keep_idx <- torch::torch_tensor(which(mask_b), dtype = torch::torch_long(), device = dev)
          logits_sel <- flat_logits$index_select(1L, keep_idx)
          yb_flat <- as.vector(t(y_mat[b_idx, , drop = FALSE]))[mask_b]

          if (identical(tgt$task, "multiclass")) {
            yb <- torch::torch_tensor(as.integer(yb_flat), dtype = torch::torch_long(), device = dev)
            loss <- torch::nnf_cross_entropy(logits_sel, yb)
          } else {
            yb <- torch::torch_tensor(matrix(yb_flat, ncol = 1L), dtype = torch::torch_float(), device = dev)
            loss <- if (identical(tgt$task, "regression")) {
              torch::nnf_mse_loss(logits_sel, yb)
            } else {
              torch::nnf_binary_cross_entropy_with_logits(logits_sel, yb)
            }
          }
        }

        loss$backward()
        opt$step()
        ep_loss <- ep_loss + as.numeric(loss$item())
        n_batches <- n_batches + 1L
      }

      loss_hist[ep] <- if (n_batches > 0L) ep_loss / n_batches else NA_real_
    }

    enc$eval()
    head_mod$eval()
    .prithvi_release_device_cache(dev)

    structure(
      list(
        encoder = enc,
        head = head_mod,
        mode = mode,
        task = tgt$task,
        pooling = pooling,
        temporal_pooling = temporal_pooling,
        num_frames = T_in,
        patch_tokens_t = t_p,
        head_in_dim = head_in_dim,
        sensor = sensor,
        input_scale = input_scale,
        metadata = metadata,
        na_action = na_action,
        zero_is_nodata = zero_is_nodata,
        y_mean = tgt$y_mean,
        y_sd = tgt$y_sd,
        levels = tgt$levels,
        out_dim = tgt$out_dim,
        lora_summary = prithvi_lora_summary(enc),
        lora_config = attr(enc, "lora_config", exact = TRUE),
        loss_history = loss_hist
      ),
      class = "prithvi_finetuned"
    )
  }, preserve_torch = TRUE)
}

#' Predict with a 'LoRA' Fine-Tuned 'Prithvi-EO-2.0' Model
#'
#' @param object A `"prithvi_finetuned"` object returned by
#'   [prithvi_finetune()].
#' @param newdata Single-date or multi-temporal HLS inputs matching `object`.
#' @param type Output scale: `"response"` (default; continuous values or class
#'   probabilities) or `"class"` (predicted factor classes or categorical
#'   `SpatRaster` for classification tasks).
#' @param mode Prediction granularity (`"pooled"` or `"patches"`; defaults to
#'   `object$mode`).
#' @param multi_temporal Logical forwarded to [prithvi_prepare_tensor()].
#' @param batch_size Mini-batch size (default `4L`).
#' @param datetime,lonlat Optional metadata overrides when
#'   `object$metadata != "none"`.
#' @param ... Unused.
#'
#' @return Numeric vector, probability matrix, or factor vector
#'   (`mode = "pooled"`), or a `terra::SpatRaster` / list of `SpatRaster`s
#'   (`mode = "patches"`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' chips <- array(runif(4 * 6 * 1 * 32 * 32, 200, 3000), dim = c(4L, 6L, 1L, 32L, 32L))
#' y <- factor(c("absent", "present", "absent", "present"))
#' ft <- prithvi_finetune(chips, y, model = mini, rank = 2L, epochs = 6L, seed = 1L)
#' predict(ft, chips[1:2, , , , , drop = FALSE], type = "class")
predict.prithvi_finetuned <- function(object,
                                      newdata,
                                      type = c("response", "class"),
                                      mode = object$mode,
                                      multi_temporal = FALSE,
                                      batch_size = 4L,
                                      datetime = NULL,
                                      lonlat = NULL,
                                      ...) {
  .prithvi_require_torch()
  if (missing(multi_temporal) && isTRUE(attr(newdata, "multi_temporal", exact = TRUE))) {
    multi_temporal <- TRUE
  }
  type <- match.arg(type)
  mode <- match.arg(mode, choices = c("pooled", "patches"))
  if (identical(type, "class") && identical(object$task, "regression")) {
    cli::cli_abort("{.code type = \"class\"} is only valid for classification models.")
  }
  batch_size <- .prithvi_check_pos_int(batch_size, "batch_size", min_val = 1L)

  enc <- object$encoder
  head_mod <- object$head
  enc$eval()
  head_mod$eval()
  dev <- .prithvi_model_device(enc)
  dt <- enc$cls_token$dtype
  ps3 <- .prithvi_model_patch_size(enc)
  D_emb <- as.integer(enc$embed_dim)
  head_in <- as.integer(.prithvi_or(object$head_in_dim, head_mod$in_features))

  if (identical(mode, "pooled") && head_in != D_emb) {
    cli::cli_abort(
      "Cannot predict {.code mode = \"pooled\"} using a concatenated multi-temporal patch head ({.code head_in_dim = {head_in} != embed_dim = {D_emb}})."
    )
  }

  prep <- .prithvi_prepare_tensor_impl(
    x = newdata,
    sensor = object$sensor,
    multi_temporal = multi_temporal,
    patch_hw = ps3,
    input_scale = .prithvi_or(object$input_scale, "hls"),
    na_action = object$na_action,
    zero_is_nodata = object$zero_is_nodata,
    device = "cpu",
    infer_lonlat = (object$metadata %in% c("full", "location")) && is.null(lonlat)
  )
  pixels_cpu <- prep$pixels
  B <- pixels_cpu$size(1L)
  T_in <- pixels_cpu$size(3L)
  H_px <- pixels_cpu$size(4L)
  W_px <- pixels_cpu$size(5L)
  t_p <- as.integer(T_in %/% ps3[1L])
  h_p <- as.integer(H_px %/% ps3[2L])
  w_p <- as.integer(W_px %/% ps3[3L])
  L_hw <- h_p * w_p

  exp_tp <- as.integer(.prithvi_or(object$patch_tokens_t, object$num_frames))
  if (identical(mode, "patches") && identical(object$temporal_pooling, "concat") &&
      head_in != D_emb && t_p != exp_tp) {
    cli::cli_abort(
      "Concatenated multi-temporal patch head expects {.val {exp_tp}} temporal patch frame(s), got {.val {t_p}}."
    )
  }
  if (identical(mode, "patches") && head_in == D_emb &&
      identical(object$temporal_pooling, "concat") && t_p > 1L) {
    # Fitted on T=1 (or pooled D_emb head): average across t_p rather than mismatching D_emb head
    eff_temp_pool <- "mean"
  } else {
    eff_temp_pool <- object$temporal_pooling
  }

  ll_use <- if (!is.null(lonlat)) lonlat else prep$inferred_lonlat
  dt_use <- if (!is.null(datetime)) datetime else prep$inferred_datetime
  meta <- prithvi_encode_metadata(
    batch_size = B,
    num_frames = t_p,
    datetime = dt_use,
    lonlat = ll_use,
    metadata = object$metadata,
    device = dev
  )

  decode_logits <- function(logits_cpu, want_class = FALSE) {
    if (identical(object$task, "regression")) {
      as.numeric(logits_cpu$squeeze(-1L)) * object$y_sd + object$y_mean
    } else if (identical(object$task, "binary")) {
      probs <- as.numeric(torch::torch_sigmoid(logits_cpu)$squeeze(-1L))
      if (isTRUE(want_class)) {
        idx <- ifelse(probs >= 0.5, 2L, 1L)
        factor(object$levels[idx], levels = object$levels)
      } else {
        probs
      }
    } else {
      pmat <- as.matrix(torch::nnf_softmax(logits_cpu, dim = -1L))
      colnames(pmat) <- object$levels
      if (isTRUE(want_class)) {
        idx <- max.col(pmat, ties.method = "first")
        factor(object$levels[idx], levels = object$levels)
      } else {
        pmat
      }
    }
  }

  torch::with_no_grad({
    if (identical(mode, "pooled")) {
      chunks <- list()
      for (s in seq.int(1L, B, by = batch_size)) {
        len_c <- min(batch_size, B - s + 1L)
        tc_c <- if (!is.null(meta$temporal_coords)) meta$temporal_coords$narrow(1L, s, len_c) else NULL
        lc_c <- if (!is.null(meta$location_coords)) meta$location_coords$narrow(1L, s, len_c) else NULL
        out <- enc(
          pixels_cpu$narrow(1L, s, len_c)$to(device = dev, dtype = dt),
          temporal_coords = tc_c,
          location_coords = lc_c
        )
        feat <- if (identical(object$pooling, "mean")) out$mean else out$cls
        lg <- head_mod(feat$to(device = dev, dtype = torch::torch_float()))$to(device = "cpu")
        chunks[[length(chunks) + 1L]] <- lg
      }
      return(decode_logits(torch::torch_cat(chunks, dim = 1L), want_class = identical(type, "class")))
    }

    is_nested_seq <- is.list(newdata) && length(newdata) > 0L && all(vapply(newdata, function(el) {
      is.list(el) && length(el) > 0L && all(vapply(el, inherits, logical(1L), what = "SpatRaster"))
    }, logical(1L)))

    rasters_in <- if (inherits(newdata, "SpatRaster")) {
      list(newdata)
    } else if (is.list(newdata) && isTRUE(multi_temporal) && length(newdata) > 0L && inherits(newdata[[1L]], "SpatRaster")) {
      list(newdata[[1L]])
    } else if (is_nested_seq) {
      lapply(newdata, `[[`, 1L)
    } else if (is.list(newdata) && length(newdata) > 0L && all(vapply(newdata, inherits, logical(1L), what = "SpatRaster"))) {
      newdata
    } else {
      NULL
    }

    out_rasters <- vector("list", B)
    for (b in seq_len(B)) {
      tc_b <- if (!is.null(meta$temporal_coords)) meta$temporal_coords$narrow(1L, b, 1L) else NULL
      lc_b <- if (!is.null(meta$location_coords)) meta$location_coords$narrow(1L, b, 1L) else NULL
      out <- enc(
        pixels_cpu$narrow(1L, b, 1L)$to(device = dev, dtype = dt),
        temporal_coords = tc_b,
        location_coords = lc_b
      )
      n_seq <- out$tokens$size(2L)
      ptok <- out$tokens$narrow(2L, 2L, n_seq - 1L)$squeeze(1L)$to(device = dev, dtype = torch::torch_float())
      ptok_3d <- ptok$view(c(t_p, L_hw, D_emb))
      ptok_sp <- if (t_p == 1L) {
        ptok_3d$squeeze(1L)
      } else if (identical(eff_temp_pool, "mean")) {
        ptok_3d$mean(dim = 1L)
      } else {
        ptok_3d$permute(c(2L, 1L, 3L))$contiguous()$view(c(L_hw, t_p * D_emb))
      }
      lg <- head_mod(ptok_sp)$to(device = "cpu")
      vals <- decode_logits(lg, want_class = identical(type, "class"))

      n_lyrs <- if (is.matrix(vals)) ncol(vals) else 1L
      r_b <- terra::rast(nrows = h_p, ncols = w_p, nlyrs = n_lyrs)
      if (!is.null(rasters_in)) {
        terra::ext(r_b) <- terra::ext(rasters_in[[b]])
        cx <- terra::crs(rasters_in[[b]])
        terra::crs(r_b) <- if (length(cx) == 0L || is.na(cx)) "" else cx
      } else {
        terra::ext(r_b) <- c(0, w_p, 0, h_p)
        terra::crs(r_b) <- ""
      }
      if (is.factor(vals)) {
        terra::values(r_b) <- as.integer(vals)
        if (!is.null(object$levels) && length(object$levels) >= 1L) {
          levels(r_b) <- data.frame(
            id = seq_along(object$levels),
            class = as.character(object$levels),
            stringsAsFactors = FALSE
          )
        }
        names(r_b) <- "pred_class"
      } else {
        terra::values(r_b) <- vals
        names(r_b) <- if (is.matrix(vals)) paste0("prob_", colnames(vals)) else "prediction"
      }
      out_rasters[[b]] <- r_b
    }

    is_single_3d <- (is.array(newdata) && length(dim(newdata)) == 3L) ||
      (inherits(newdata, "torch_tensor") && newdata$ndim == 3L)
    if (B == 1L && (inherits(newdata, "SpatRaster") || isTRUE(multi_temporal) ||
                    is_single_3d || (is_nested_seq && length(newdata) == 1L))) {
      out_rasters[[1L]]
    } else {
      if (is.list(newdata) && !isTRUE(multi_temporal) && !is.null(names(newdata)) &&
          length(names(newdata)) == B) {
        names(out_rasters) <- names(newdata)
      }
      out_rasters
    }
  })
}

#' @rdname prithvi_finetune
#' @param ... Unused.
#' @export
print.prithvi_finetuned <- function(x, ...) {
  s <- x$lora_summary
  cat(sprintf(
    "<prithvi_finetuned> mode=%s, task=%s, T=%d, rank=%d, blocks=%s, trainable=%s (%.3f%%)\n",
    x$mode,
    x$task,
    as.integer(x$num_frames),
    as.integer(x$lora_config$rank),
    paste(x$lora_config$blocks, collapse = ","),
    format(s$trainable_params, big.mark = ","),
    s$trainable_pct
  ))
  invisible(x)
}
