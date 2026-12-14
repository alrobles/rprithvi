#' 3D Spatio-Temporal Patch Embedding Module ('Prithvi-EO-2.0')
#'
#' Projects 5D `(B, C, T, H, W)` multi-temporal satellite cubes into flattened
#' `(B, t * h * w, embed_dim)` patch token sequences using a non-overlapping
#' `torch::nn_conv3d` layer (`patch_embed.proj.{weight,bias}`), matching
#' `prithvi_mae.PatchEmbed` bit-for-bit.
#'
#' @param patch_size Integer scalar (spatial patch size `P`, expanded to
#'   `c(1L, P, P)`) or length-3 integer vector `c(P_t, P_h, P_w)` (default
#'   `c(1L, 16L, 16L)`).
#' @param in_chans Positive integer number of spectral bands (default `6L` for
#'   HLS V2).
#' @param embed_dim Positive integer token dimension (default `1024L`).
#' @param bias Logical; include conv3d bias term (default `TRUE`).
#'
#' @return A `torch::nn_module` instance (`PrithviPatchEmbed`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' pe <- prithvi_patch_embed(patch_size = c(1L, 16L, 16L), in_chans = 6L, embed_dim = 32L)
#' x <- torch::torch_randn(c(2L, 6L, 4L, 32L, 32L))
#' as.integer(pe(x)$shape)
prithvi_patch_embed <- torch::nn_module(
  "PrithviPatchEmbed",
  initialize = function(patch_size = c(1L, 16L, 16L),
                        in_chans = 6L,
                        embed_dim = 1024L,
                        bias = TRUE) {
    .prithvi_require_torch()
    in_chans <- .prithvi_check_pos_int(in_chans, "in_chans", min_val = 1L)
    embed_dim <- .prithvi_check_pos_int(embed_dim, "embed_dim", min_val = 1L)
    if (is.numeric(patch_size) && length(patch_size) == 1L) {
      p <- .prithvi_check_pos_int(patch_size, "patch_size", min_val = 1L)
      patch_size <- c(1L, p, p)
    } else if (is.numeric(patch_size) && length(patch_size) == 3L &&
               all(is.finite(patch_size)) && all(patch_size == trunc(patch_size)) &&
               all(patch_size >= 1)) {
      patch_size <- as.integer(patch_size)
    } else {
      cli::cli_abort("{.arg patch_size} must be a positive integer or length-3 integer vector {.code c(P_t, P_h, P_w)}.")
    }

    self$patch_size <- patch_size
    self$in_chans <- in_chans
    self$embed_dim <- embed_dim
    self$proj <- torch::nn_conv3d(
      in_channels = in_chans,
      out_channels = embed_dim,
      kernel_size = patch_size,
      stride = patch_size,
      bias = isTRUE(bias)
    )
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 5L) {
      cli::cli_abort("{.arg x} must be a 5D {.cls torch_tensor} of shape {.val (B, C, T, H, W)}.")
    }
    B <- x$size(1L)
    if (B < 1L) {
      cli::cli_abort("Batch size {.val {B}} in {.cls PrithviPatchEmbed} must be >= 1.")
    }
    if (!isTRUE(x$dtype$is_floating_point) || !isTRUE(torch::torch_isfinite(x)$all()$item())) {
      cli::cli_abort("{.arg x} in {.cls PrithviPatchEmbed} must be a finite floating-point {.cls torch_tensor}.")
    }
    C <- x$size(2L)
    T_in <- x$size(3L)
    H <- x$size(4L)
    W <- x$size(5L)
    ps <- self$patch_size

    if (C != self$in_chans) {
      cli::cli_abort(
        "Channel mismatch in {.cls PrithviPatchEmbed}: input has {.val {C}} channel{?s}, expected {.val {self$in_chans}}."
      )
    }
    if (T_in < ps[1L] || H < ps[2L] || W < ps[3L] ||
        (T_in %% ps[1L] != 0L) || (H %% ps[2L] != 0L) || (W %% ps[3L] != 0L)) {
      cli::cli_abort(c(
        "Spatio-temporal dimensions {.val ({T_in}, {H}, {W})} must be positive multiples of {.arg patch_size} {.val ({ps[1]}, {ps[2]}, {ps[3]})}.",
        "i" = "Nearest valid spatial size: {.val {max(ps[2], as.integer(ceiling(H / ps[2])) * ps[2])}} x {.val {max(ps[3], as.integer(ceiling(W / ps[3])) * ps[3])}}."
      ))
    }

    w_ref <- self$proj$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    out <- self$proj(x) # (B, D, t, h, w)
    out$flatten(start_dim = 3L)$transpose(2L, 3L)$contiguous() # (B, t*h*w, D)
  }
)
