#' 'Prithvi-EO-2.0' Spatio-Temporal Vision Transformer Encoder Module
#'
#' Native `torch::nn_module` implementation of `PrithviViT` (`prithvi_mae.py`),
#' supporting all six official 'IBM' / 'NASA' 'Prithvi-EO-2.0' architectures
#' (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`, `600M`, `600M-TL`) across arbitrary
#' `T >= 1` temporal frame counts and arbitrary spatial multiples of
#' `patch_size`.
#'
#' @param img_size Integer scalar or length-2 vector giving the reference
#'   pretraining spatial size in pixels (default `224L`), used to anchor the
#'   base 2D positional grid `(img_size / P_h, img_size / P_w)` prior to bicubic
#'   interpolation.
#' @param patch_size Integer scalar (`P -> c(1L, P, P)`) or length-3 integer
#'   vector `c(P_t, P_h, P_w)` (default `c(1L, 16L, 16L)`; `c(1L, 14L, 14L)` for
#'   `600M` variants).
#' @param num_frames Positive integer reference temporal frame count (default
#'   `4L`); inference dynamically accepts any `T >= 1` divisible by `P_t`.
#' @param in_chans Positive integer spectral band count (default `6L` for HLS).
#' @param embed_dim Positive integer hidden dimension divisible by `16` and by
#'   `num_heads` (default `1024L`).
#' @param depth Positive integer number of Transformer blocks (default `24L`).
#' @param num_heads Positive integer number of attention heads (default `16L`).
#' @param mlp_ratio Positive numeric MLP hidden ratio (default `4.0`).
#' @param coords_encoding Character vector subset of `c("time", "location")`
#'   enabling [prithvi_temporal_encoder()] and/or [prithvi_location_encoder()]
#'   (default `character(0)` for non-`-TL` models; `c("time", "location")` for
#'   `-TL` models).
#' @param coords_scale_learn Logical; whether coordinate scales are learnable
#'   `nn_parameter` scalars matching `-TL` checkpoints (default `TRUE`).
#'
#' @return A `torch::nn_module` instance (`PrithviEncoder`) whose `$forward()`
#'   accepts 4D `(B, C, H, W)` or 5D `(B, C, T, H, W)` tensors and returns a
#'   named list with `tokens` (`(B, 1 + t*h*w, embed_dim)`), `cls`
#'   (`(B, embed_dim)`), `mean` (`(B, embed_dim)` averaged over spatio-temporal
#'   patch tokens excluding `[CLS]`), and `grid_size` (`c(t, h, w)`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' enc <- prithvi_synthetic_encoder()
#' enc$embed_dim
prithvi_encoder_module <- torch::nn_module(
  "PrithviEncoder",
  initialize = function(img_size = 224L,
                        patch_size = c(1L, 16L, 16L),
                        num_frames = 4L,
                        in_chans = 6L,
                        embed_dim = 1024L,
                        depth = 24L,
                        num_heads = 16L,
                        mlp_ratio = 4.0,
                        coords_encoding = character(0),
                        coords_scale_learn = TRUE) {
    .prithvi_require_torch()
    embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 16L, multiple_of = 16L)
    depth <- .prithvi_check_pos_int(depth, "depth", min_val = 1L)
    num_heads <- .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
    if (embed_dim %% num_heads != 0L) {
      cli::cli_abort("{.arg embed_dim} ({embed_dim}) must be divisible by {.arg num_heads} ({num_heads}).")
    }
    in_chans <- .prithvi_check_pos_int(in_chans, "in_chans", min_val = 1L)
    num_frames <- .prithvi_check_pos_int(num_frames, "num_frames", min_val = 1L)
    if (!is.numeric(mlp_ratio) || length(mlp_ratio) != 1L || !is.finite(mlp_ratio) || mlp_ratio <= 0) {
      cli::cli_abort("{.arg mlp_ratio} must be a positive finite number.")
    }

    if (is.numeric(img_size) && length(img_size) == 1L) {
      s <- .prithvi_check_pos_int(img_size, "img_size", min_val = 1L)
      img_size <- c(s, s)
    } else if (is.numeric(img_size) && length(img_size) == 2L &&
               all(is.finite(img_size)) && all(img_size == trunc(img_size)) && all(img_size >= 1)) {
      img_size <- as.integer(img_size)
    } else {
      cli::cli_abort("{.arg img_size} must be a positive integer or length-2 integer vector.")
    }

    if (is.numeric(patch_size) && length(patch_size) == 1L) {
      p <- .prithvi_check_pos_int(patch_size, "patch_size", min_val = 1L)
      patch_size <- c(1L, p, p)
    } else if (is.numeric(patch_size) && length(patch_size) == 3L &&
               all(is.finite(patch_size)) && all(patch_size == trunc(patch_size)) && all(patch_size >= 1)) {
      patch_size <- as.integer(patch_size)
    } else {
      cli::cli_abort("{.arg patch_size} must be a positive integer or length-3 integer vector {.code c(P_t, P_h, P_w)}.")
    }

    if (img_size[1L] < patch_size[2L] || img_size[2L] < patch_size[3L]) {
      cli::cli_abort("{.arg img_size} ({img_size[1]}x{img_size[2]}) must be >= spatial {.arg patch_size} ({patch_size[2]}x{patch_size[3]}).")
    }

    coords_encoding <- if (is.null(coords_encoding)) character(0) else unique(as.character(coords_encoding))
    bad_ce <- setdiff(coords_encoding, c("time", "location"))
    if (length(bad_ce) > 0L) {
      cli::cli_abort("Unsupported {.arg coords_encoding} value{?s}: {.val {bad_ce}} (allowed: {.val time}, {.val location}).")
    }
    temporal_encoding <- "time" %in% coords_encoding
    location_encoding <- "location" %in% coords_encoding
    if (temporal_encoding && patch_size[1L] != 1L) {
      cli::cli_abort("With temporal encoding enabled, {.code patch_size[1]} must be 1 (got {patch_size[1]}).")
    }

    self$img_size <- img_size
    self$patch_size <- patch_size
    self$patch_hw <- as.integer(patch_size[2L])
    self$base_hw <- as.integer(c(img_size[1L] %/% patch_size[2L], img_size[2L] %/% patch_size[3L]))
    self$num_frames <- num_frames
    self$in_chans <- in_chans
    self$embed_dim <- embed_dim
    self$dim <- embed_dim
    self$depth <- depth
    self$num_heads <- num_heads
    self$heads <- num_heads
    self$mlp_ratio <- as.numeric(mlp_ratio)
    self$coords_encoding <- coords_encoding
    self$coords_scale_learn <- isTRUE(coords_scale_learn)
    self$temporal_encoding <- temporal_encoding
    self$location_encoding <- location_encoding

    self$patch_embed <- prithvi_patch_embed(
      patch_size = patch_size,
      in_chans = in_chans,
      embed_dim = embed_dim,
      bias = TRUE
    )
    if (temporal_encoding) {
      self$temporal_embed_enc <- prithvi_temporal_encoder(
        embed_dim = embed_dim,
        trainable_scale = isTRUE(coords_scale_learn)
      )
    }
    if (location_encoding) {
      self$location_embed_enc <- prithvi_location_encoder(
        embed_dim = embed_dim,
        trainable_scale = isTRUE(coords_scale_learn)
      )
    }

    self$cls_token <- torch::nn_parameter(torch::torch_randn(c(1L, 1L, embed_dim)) * 0.02)
    self$blocks <- torch::nn_module_list(
      lapply(seq_len(depth), function(i) {
        prithvi_block(
          dim = embed_dim,
          num_heads = num_heads,
          mlp_ratio = mlp_ratio,
          qkv_bias = TRUE
        )
      })
    )
    self$norm <- torch::nn_layer_norm(embed_dim, eps = 1e-5)
  },
  interpolate_pos_encoding = function(t_patches, h_patches, w_patches) {
    prithvi_interpolate_pos_encoding(
      grid_size = c(as.integer(t_patches), as.integer(h_patches), as.integer(w_patches)),
      base_hw = self$base_hw,
      embed_dim = self$embed_dim,
      device = self$cls_token$device
    )
  },
  forward = function(pixels, temporal_coords = NULL, location_coords = NULL) {
    if (!inherits(pixels, "torch_tensor") || !(pixels$ndim %in% c(4L, 5L))) {
      cli::cli_abort(
        "{.arg pixels} must be a 4D {.val (B, C, H, W)} or 5D {.val (B, C, T, H, W)} {.cls torch_tensor}."
      )
    }
    if (!isTRUE(pixels$dtype$is_floating_point)) {
      cli::cli_abort("{.arg pixels} must be a floating-point {.cls torch_tensor}.")
    }
    if (pixels$ndim == 4L) {
      pixels <- pixels$unsqueeze(3L)
    }

    B <- pixels$size(1L)
    C <- pixels$size(2L)
    T_in <- pixels$size(3L)
    H <- pixels$size(4L)
    W <- pixels$size(5L)
    if (B < 1L) {
      cli::cli_abort("Batch size {.val {B}} must be >= 1.")
    }
    if (C != self$in_chans) {
      cli::cli_abort(
        "Band count mismatch: {.arg pixels} has {.val {C}} channel{?s}, expected {.val {self$in_chans}}."
      )
    }

    ps <- self$patch_size
    if (T_in < ps[1L] || H < ps[2L] || W < ps[3L] ||
        (T_in %% ps[1L] != 0L) || (H %% ps[2L] != 0L) || (W %% ps[3L] != 0L)) {
      cli::cli_abort(c(
        "Spatio-temporal dimensions {.val ({T_in}, {H}, {W})} must be positive multiples of patch size {.val ({ps[1]}, {ps[2]}, {ps[3]})}.",
        "i" = "Nearest valid spatial size: {.val {max(ps[2], as.integer(ceiling(H / ps[2])) * ps[2])}} x {.val {max(ps[3], as.integer(ceiling(W / ps[3])) * ps[3])}}."
      ))
    }

    if (!isTRUE(torch::torch_isfinite(pixels)$all()$item())) {
      cli::cli_abort("{.arg pixels} contains non-finite values ({.val NA}, {.val NaN}, or {.val Inf}).")
    }

    model_dev <- self$cls_token$device
    model_dt <- self$cls_token$dtype
    if (pixels$device != model_dev || pixels$dtype != model_dt) {
      pixels <- pixels$to(device = model_dev, dtype = model_dt)
      if (!isTRUE(torch::torch_isfinite(pixels)$all()$item())) {
        cli::cli_abort("{.arg pixels} contains values that overflow {.val {as.character(model_dt)}}.")
      }
    }

    t_p <- as.integer(T_in %/% ps[1L])
    h_p <- as.integer(H %/% ps[2L])
    w_p <- as.integer(W %/% ps[3L])

    x <- self$patch_embed(pixels)
    pos <- self$interpolate_pos_encoding(t_p, h_p, w_p)
    if (pos$device != model_dev || pos$dtype != model_dt) {
      pos <- pos$to(device = model_dev, dtype = model_dt)
    }
    x <- x + pos$narrow(2L, 2L, t_p * h_p * w_p)

    if (!is.null(temporal_coords) && !isTRUE(self$temporal_encoding)) {
      cli::cli_abort(
        "This 'Prithvi-EO-2.0' encoder has no temporal coordinate encoder ({.code temporal_encoding = FALSE}); pass {.code temporal_coords = NULL} ({.code metadata = \"none\"}) or load a {.val -tl} model."
      )
    }
    if (!is.null(location_coords) && !isTRUE(self$location_encoding)) {
      cli::cli_abort(
        "This 'Prithvi-EO-2.0' encoder has no location coordinate encoder ({.code location_encoding = FALSE}); pass {.code location_coords = NULL} ({.code metadata = \"none\"}) or load a {.val -tl} model."
      )
    }

    if (isTRUE(self$temporal_encoding) && !is.null(temporal_coords)) {
      if (!inherits(temporal_coords, "torch_tensor") || temporal_coords$ndim != 3L ||
          temporal_coords$size(2L) != t_p || temporal_coords$size(3L) != 2L ||
          !(temporal_coords$size(1L) %in% c(1L, B))) {
        cli::cli_abort(
          "{.arg temporal_coords} must be a 3D {.cls torch_tensor} of shape {.val ({B}, {t_p}, 2)}."
        )
      }
      tc <- if (temporal_coords$size(1L) == 1L && B > 1L) {
        temporal_coords$expand(c(B, t_p, 2L))
      } else {
        temporal_coords
      }
      t_enc <- self$temporal_embed_enc(tc, tokens_per_frame = h_p * w_p)
      if (t_enc$dtype != model_dt) t_enc <- t_enc$to(dtype = model_dt)
      x <- x + t_enc
    }

    if (isTRUE(self$location_encoding) && !is.null(location_coords)) {
      if (!inherits(location_coords, "torch_tensor") || location_coords$ndim != 2L ||
          location_coords$size(2L) != 2L || !(location_coords$size(1L) %in% c(1L, B))) {
        cli::cli_abort(
          "{.arg location_coords} must be a 2D {.cls torch_tensor} of shape {.val ({B}, 2)} ({.code [lat, lon]})."
        )
      }
      lc <- if (location_coords$size(1L) == 1L && B > 1L) {
        location_coords$expand(c(B, 2L))
      } else {
        location_coords
      }
      l_enc <- self$location_embed_enc(lc)
      if (l_enc$dtype != model_dt) l_enc <- l_enc$to(dtype = model_dt)
      x <- x + l_enc
    }

    cls_tok <- (self$cls_token + pos$narrow(2L, 1L, 1L))$expand(c(B, 1L, self$embed_dim))
    seq <- torch::torch_cat(list(cls_tok, x), dim = 2L)

    for (i in seq_len(length(self$blocks))) {
      seq <- self$blocks[[i]](seq)
    }
    tokens <- if (seq$dtype != self$norm$weight$dtype) {
      self$norm(seq$to(dtype = self$norm$weight$dtype))$to(dtype = seq$dtype)
    } else {
      self$norm(seq)
    }

    if (!isTRUE(torch::torch_isfinite(tokens)$all()$item())) {
      cli::cli_abort("Encoder forward pass produced non-finite output tokens.")
    }

    n_seq <- tokens$size(2L)
    patch_toks <- tokens$narrow(2L, 2L, n_seq - 1L)
    mean_pooled <- if (patch_toks$dtype == torch::torch_half() || patch_toks$dtype == torch::torch_bfloat16()) {
      patch_toks$to(dtype = torch::torch_float())$mean(dim = 2L)$to(dtype = tokens$dtype)
    } else {
      patch_toks$mean(dim = 2L)
    }
    list(
      tokens = tokens,
      cls = tokens$narrow(2L, 1L, 1L)$squeeze(2L),
      mean = mean_pooled,
      grid_size = c(t_p, h_p, w_p)
    )
  }
)

#' Create a Tiny Synthetic 'Prithvi-EO-2.0' Encoder for Offline Testing
#'
#' Instantiates a compact, frozen [prithvi_encoder_module()] (`embed_dim = 32L`,
#' `depth = 2L`, `num_heads = 4L`, `img_size = 32L`, `patch_size = 16L` by
#' default) so unit tests and 'CRAN' examples execute offline in milliseconds
#' without downloading pretrained checkpoints.
#'
#' @param embed_dim Positive integer embedding dimension divisible by `16` and
#'   `num_heads` (default `32L`).
#' @param depth Positive integer Transformer block count (default `2L`).
#' @param num_heads Positive integer attention head count (default `4L`).
#' @param patch_size Integer scalar or length-3 vector (default `16L`).
#' @param img_size Integer reference spatial size (default `32L`).
#' @param in_chans Integer spectral band count (default `6L`).
#' @param coords_encoding Character vector subset of `c("time", "location")`
#'   (default `c("time", "location")` so `-TL` metadata paths can be tested
#'   offline).
#' @param device Target compute device (default `"cpu"`).
#'
#' @return A frozen `PrithviEncoder` `torch::nn_module` in `eval()` mode on
#'   `device`, carrying attributes `"model_id"` (`"synthetic"`),
#'   `"weights_sha256"` (`"synthetic"`), `"prithvi_device"`, and
#'   `"prithvi_dtype"`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' mini <- prithvi_synthetic_encoder()
#' mini$embed_dim
prithvi_synthetic_encoder <- function(embed_dim = 32L,
                                      depth = 2L,
                                      num_heads = 4L,
                                      patch_size = 16L,
                                      img_size = 32L,
                                      in_chans = 6L,
                                      coords_encoding = c("time", "location"),
                                      device = "cpu") {
  .prithvi_require_torch()
  device <- .prithvi_check_device(device, "device")

  enc <- prithvi_encoder_module(
    img_size = img_size,
    patch_size = patch_size,
    num_frames = 4L,
    in_chans = in_chans,
    embed_dim = embed_dim,
    depth = depth,
    num_heads = num_heads,
    mlp_ratio = 4.0,
    coords_encoding = coords_encoding,
    coords_scale_learn = TRUE
  )
  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  enc$eval()
  enc$to(device = device)
  attr(enc, "model_id") <- "synthetic"
  attr(enc, "weights_sha256") <- "synthetic"
  attr(enc, "prithvi_device") <- device
  attr(enc, "prithvi_dtype") <- "fp32"
  enc
}
