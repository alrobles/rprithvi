.rprithvi_env <- new.env(parent = emptyenv())

#' Detect Default Compute Device for 'Prithvi-EO-2.0' Inference
#'
#' Selects the active `getOption("rprithvi.device")` override when set,
#' otherwise `"cuda"` if a 'CUDA' GPU is available, `"xpu"` if an 'Intel' 'XPU'
#' backend is available, `"mps"` on 'Apple Silicon' when 'Metal Performance
#' Shaders' are available, or `"cpu"` otherwise.
#'
#' @return A scalar character string (`"cuda"`, `"xpu"`, `"mps"`, or `"cpu"`).
#' @export
#' @examplesIf torch::torch_is_installed()
#' prithvi_default_device()
prithvi_default_device <- function() {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  opt_dev <- getOption("rprithvi.device")
  if (is.character(opt_dev) && length(opt_dev) == 1L && !is.na(opt_dev) && nzchar(opt_dev)) {
    return(opt_dev)
  }
  if (torch::cuda_is_available()) {
    return("cuda")
  }
  torch_ns <- asNamespace("torch")
  if (exists("xpu_is_available", envir = torch_ns, mode = "function", inherits = FALSE)) {
    xpu_fn <- get("xpu_is_available", envir = torch_ns, inherits = FALSE)
    if (isTRUE(xpu_fn())) {
      return("xpu")
    }
  }
  if (torch::backends_mps_is_available()) {
    return("mps")
  }
  "cpu"
}

.prithvi_require_torch <- function() {
  if (!torch::torch_is_installed()) {
    cli::cli_abort(c(
      "{.pkg torch} 'C++' 'LibTorch' binaries are not installed.",
      "i" = "Run {.run torch::install_torch()} first."
    ))
  }
  invisible(TRUE)
}

.prithvi_check_pos_int <- function(val, arg, min_val = 1L, multiple_of = NULL) {
  if (is.factor(val) || !is.numeric(val) || length(val) != 1L ||
      !is.finite(val) || val != trunc(val) || val < min_val ||
      val > .Machine$integer.max) {
    cli::cli_abort(
      "{.arg {arg}} must be a single whole integer >= {.val {min_val}}, got {.val {val}}."
    )
  }
  ival <- as.integer(val)
  if (!is.null(multiple_of) && (ival %% as.integer(multiple_of)) != 0L) {
    cli::cli_abort(
      "{.arg {arg}} must be a multiple of {.val {multiple_of}}, got {.val {ival}}."
    )
  }
  ival
}

.prithvi_check_device <- function(device, arg = "device") {
  if (!is.character(device) || length(device) != 1L || is.na(device) || !nzchar(trimws(device))) {
    cli::cli_abort("{.arg {arg}} must be a non-empty character scalar (e.g. {.val cpu}, {.val cuda}, {.val xpu}, or {.val mps}).")
  }
  dev <- trimws(device)
  if (!grepl("^(cpu|cuda|xpu|mps)(:[0-9]+)?$", dev)) {
    cli::cli_abort(
      "Unsupported {.arg {arg}} {.val {device}}; expected {.val cpu}, {.val cuda}, {.val xpu}, or {.val mps} (with optional {.code :index})."
    )
  }
  dev
}

# Release unreachable R6/C++ tensors and flush device caching allocators safely.
.prithvi_release_device_cache <- function(device = NULL) {
  base::gc(verbose = FALSE)
  base::gc(verbose = FALSE)
  if (!torch::torch_is_installed()) {
    return(invisible(NULL))
  }
  dev <- if (is.character(device) && length(device) == 1L && !is.na(device)) device else ""
  torch_ns <- asNamespace("torch")
  if (startsWith(dev, "xpu") &&
      exists("xpu_empty_cache", envir = torch_ns, mode = "function", inherits = FALSE)) {
    fn <- get("xpu_empty_cache", envir = torch_ns, inherits = FALSE)
    tryCatch(fn(), error = function(e) NULL)
  } else if (startsWith(dev, "cuda") && torch::cuda_is_available()) {
    tryCatch(torch::cuda_empty_cache(), error = function(e) NULL)
  }
  invisible(NULL)
}
