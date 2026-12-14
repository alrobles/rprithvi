#' Multi-Head Self-Attention Layer for 'Prithvi-EO-2.0'
#'
#' Implements the `timm` Vision Transformer multi-head self-attention module
#' used in `PrithviViT` (`blocks.{i}.attn`), with bias enabled on both `qkv` and
#' `proj` linear projections for 1-to-1 `state_dict` compatibility.
#'
#' @param dim Positive integer token embedding dimension (divisible by
#'   `num_heads`).
#' @param num_heads Positive integer number of attention heads.
#' @param qkv_bias Logical; include bias on `qkv` projection (default `TRUE`).
#'
#' @return A `torch::nn_module` instance (`PrithviAttention`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' attn <- prithvi_attention(dim = 32L, num_heads = 4L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' as.integer(attn(x)$shape)
prithvi_attention <- torch::nn_module(
  "PrithviAttention",
  initialize = function(dim = 1024L, num_heads = 16L, qkv_bias = TRUE) {
    .prithvi_require_torch()
    dim <- .prithvi_check_pos_int(dim, "dim", min_val = 1L)
    num_heads <- .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
    if (dim %% num_heads != 0L) {
      cli::cli_abort("{.arg dim} ({dim}) must be divisible by {.arg num_heads} ({num_heads}).")
    }
    head_dim <- as.integer(dim %/% num_heads)

    self$dim <- dim
    self$num_heads <- num_heads
    self$head_dim <- head_dim
    self$scale <- as.numeric(head_dim) ^ -0.5

    self$qkv <- torch::nn_linear(dim, dim * 3L, bias = isTRUE(qkv_bias))
    self$proj <- torch::nn_linear(dim, dim, bias = TRUE)
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3L) != self$dim) {
      cli::cli_abort("{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}.")
    }
    B <- x$size(1L)
    N <- x$size(2L)
    if (B < 1L || N < 1L) {
      cli::cli_abort("Batch size and sequence length must be >= 1.")
    }
    w_ref <- self$qkv$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }

    qkv <- self$qkv(x)$chunk(3L, dim = -1L)
    q <- qkv[[1L]]$view(c(B, N, self$num_heads, self$head_dim))$permute(c(1L, 3L, 2L, 4L))
    k <- qkv[[2L]]$view(c(B, N, self$num_heads, self$head_dim))$permute(c(1L, 3L, 2L, 4L))
    v <- qkv[[3L]]$view(c(B, N, self$num_heads, self$head_dim))$permute(c(1L, 3L, 2L, 4L))

    if ("torch_scaled_dot_product_attention" %in% getNamespaceExports("torch")) {
      out <- torch::torch_scaled_dot_product_attention(q, k, v, scale = self$scale)
    } else {
      dots <- torch::torch_matmul(q, k$transpose(-1L, -2L)) * self$scale
      attn <- torch::nnf_softmax(dots, dim = -1L)
      out <- torch::torch_matmul(attn, v)
    }

    out <- out$transpose(2L, 3L)$contiguous()$view(c(B, N, self$dim))
    self$proj(out)
  }
)

#' Two-Layer GELU Multilayer Perceptron for 'Prithvi-EO-2.0'
#'
#' Matches `timm` Vision Transformer `Mlp` (`blocks.{i}.mlp.{fc1,fc2}`).
#'
#' @param dim Positive integer input and output dimension.
#' @param hidden_dim Positive integer intermediate dimension (`4 * dim`).
#'
#' @return A `torch::nn_module` instance (`PrithviMlp`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' mlp <- prithvi_mlp(dim = 32L, hidden_dim = 128L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' as.integer(mlp(x)$shape)
prithvi_mlp <- torch::nn_module(
  "PrithviMlp",
  initialize = function(dim = 1024L, hidden_dim = 4096L) {
    .prithvi_require_torch()
    dim <- .prithvi_check_pos_int(dim, "dim", min_val = 1L)
    hidden_dim <- .prithvi_check_pos_int(hidden_dim, "hidden_dim", min_val = 1L)

    self$dim <- dim
    self$hidden_dim <- hidden_dim
    self$fc1 <- torch::nn_linear(dim, hidden_dim, bias = TRUE)
    self$act <- torch::nn_gelu()
    self$fc2 <- torch::nn_linear(hidden_dim, dim, bias = TRUE)
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3L) != self$dim) {
      cli::cli_abort("{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}.")
    }
    w_ref <- self$fc1$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    self$fc2(self$act(self$fc1(x)))
  }
)

#' Pre-Norm Vision Transformer Block for 'Prithvi-EO-2.0'
#'
#' Implements one Pre-Norm Vision Transformer block (`norm1 -> attn -> residual`,
#' `norm2 -> mlp -> residual`) using `nn_layer_norm(eps = 1e-5)` to match
#' `PrithviViT` (`norm_layer = torch.nn.LayerNorm`) and exact `blocks.{i}.*`
#' `state_dict` keys.
#'
#' @param dim Positive integer token dimension.
#' @param num_heads Positive integer attention head count.
#' @param mlp_ratio Positive numeric MLP expansion ratio (default `4.0`).
#' @param qkv_bias Logical; enable bias on `qkv` (default `TRUE`).
#'
#' @return A `torch::nn_module` instance (`PrithviBlock`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' blk <- prithvi_block(dim = 32L, num_heads = 4L)
#' x <- torch::torch_randn(c(2L, 5L, 32L))
#' as.integer(blk(x)$shape)
prithvi_block <- torch::nn_module(
  "PrithviBlock",
  initialize = function(dim = 1024L, num_heads = 16L, mlp_ratio = 4.0, qkv_bias = TRUE) {
    .prithvi_require_torch()
    dim <- .prithvi_check_pos_int(dim, "dim", min_val = 1L)
    num_heads <- .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
    if (!is.numeric(mlp_ratio) || length(mlp_ratio) != 1L || !is.finite(mlp_ratio) || mlp_ratio <= 0) {
      cli::cli_abort("{.arg mlp_ratio} must be a positive finite number.")
    }
    hidden_dim <- as.integer(round(dim * as.numeric(mlp_ratio)))

    self$dim <- dim
    self$num_heads <- num_heads
    self$mlp_ratio <- as.numeric(mlp_ratio)
    self$norm1 <- torch::nn_layer_norm(dim, eps = 1e-5)
    self$attn <- prithvi_attention(dim = dim, num_heads = num_heads, qkv_bias = qkv_bias)
    self$norm2 <- torch::nn_layer_norm(dim, eps = 1e-5)
    self$mlp <- prithvi_mlp(dim = dim, hidden_dim = hidden_dim)
  },
  forward = function(x) {
    if (!inherits(x, "torch_tensor") || x$ndim != 3L || x$size(3L) != self$dim) {
      cli::cli_abort("{.arg x} must be a 3D {.cls torch_tensor} of shape {.val (B, N, {self$dim})}.")
    }
    w_ref <- self$attn$qkv$weight
    if (x$device != w_ref$device || x$dtype != w_ref$dtype) {
      x <- x$to(device = w_ref$device, dtype = w_ref$dtype)
    }
    n1 <- if (x$dtype != self$norm1$weight$dtype) {
      self$norm1(x$to(dtype = self$norm1$weight$dtype))$to(dtype = x$dtype)
    } else {
      self$norm1(x)
    }
    x <- x + self$attn(n1)

    n2 <- if (x$dtype != self$norm2$weight$dtype) {
      self$norm2(x$to(dtype = self$norm2$weight$dtype))$to(dtype = x$dtype)
    } else {
      self$norm2(x)
    }
    x + self$mlp(n2)
  }
)
