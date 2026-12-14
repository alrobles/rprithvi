#' Catalog of Official 'Prithvi-EO-2.0' Architecture Configurations
#'
#' Returns the architectural hyperparameters, tensor counts, and parameter
#' counts for all six official 'IBM' / 'NASA' 'Prithvi-EO-2.0' Vision
#' Transformer encoders (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`, `600M`,
#' `600M-TL`).
#'
#' @return A `data.frame` with columns `model_id`, `embed_dim`, `depth`,
#'   `num_heads`, `patch_hw`, `has_tl`, `num_tensors`, `num_params`, and
#'   `upstream_repo`.
#' @export
#' @examples
#' prithvi_models()
prithvi_models <- function() {
  data.frame(
    model_id = c(
      "eo-2.0-tiny-tl",
      "eo-2.0-100m-tl",
      "eo-2.0-300m",
      "eo-2.0-300m-tl",
      "eo-2.0-600m",
      "eo-2.0-600m-tl"
    ),
    embed_dim = c(192L, 768L, 1024L, 1024L, 1280L, 1280L),
    depth = c(12L, 12L, 24L, 24L, 32L, 32L),
    num_heads = c(3L, 12L, 16L, 16L, 16L, 16L),
    patch_hw = c(16L, 16L, 16L, 16L, 14L, 14L),
    has_tl = c(TRUE, TRUE, FALSE, TRUE, FALSE, TRUE),
    num_tensors = c(151L, 151L, 293L, 295L, 389L, 391L),
    num_params = c(
      5634050,
      86237186,
      303886336,
      303886338,
      631188480,
      631188482
    ),
    upstream_repo = c(
      "ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL",
      "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL",
      "ibm-nasa-geospatial/Prithvi-EO-2.0-300M",
      "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL",
      "ibm-nasa-geospatial/Prithvi-EO-2.0-600M",
      "ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL"
    ),
    stringsAsFactors = FALSE
  )
}

#' Registry of Official 'Prithvi-EO-2.0' 'SafeTensors' Encoder Weights
#'
#' Returns 'Hugging Face' download URLs, byte sizes, storage precision, and
#' pinned 'SHA-256' digests for all twelve zero-pickle `.safetensors` exports
#' (`fp32` and `fp16` across all six 'Prithvi-EO-2.0' models).
#'
#' @return A `data.frame` with columns `id`, `model_id`, `filename`, `dtype`,
#'   `url`, `sha256`, and `size_bytes`.
#' @export
#' @examples
#' prithvi_weights_registry()
prithvi_weights_registry <- function() {
  base_url <- "https://huggingface.co/alrobles/prithvi-eo-2.0-safetensors/resolve/main"
  filenames <- c(
    "prithvi_eo_2_0_tiny_tl_encoder_fp32.safetensors",
    "prithvi_eo_2_0_tiny_tl_encoder_fp16.safetensors",
    "prithvi_eo_2_0_100m_tl_encoder_fp32.safetensors",
    "prithvi_eo_2_0_100m_tl_encoder_fp16.safetensors",
    "prithvi_eo_2_0_300m_encoder_fp32.safetensors",
    "prithvi_eo_2_0_300m_encoder_fp16.safetensors",
    "prithvi_eo_2_0_300m_tl_encoder_fp32.safetensors",
    "prithvi_eo_2_0_300m_tl_encoder_fp16.safetensors",
    "prithvi_eo_2_0_600m_encoder_fp32.safetensors",
    "prithvi_eo_2_0_600m_encoder_fp16.safetensors",
    "prithvi_eo_2_0_600m_tl_encoder_fp32.safetensors",
    "prithvi_eo_2_0_600m_tl_encoder_fp16.safetensors"
  )
  data.frame(
    id = c(
      "eo-2.0-tiny-tl",
      "eo-2.0-tiny-tl-fp16",
      "eo-2.0-100m-tl",
      "eo-2.0-100m-tl-fp16",
      "eo-2.0-300m",
      "eo-2.0-300m-fp16",
      "eo-2.0-300m-tl",
      "eo-2.0-300m-tl-fp16",
      "eo-2.0-600m",
      "eo-2.0-600m-fp16",
      "eo-2.0-600m-tl",
      "eo-2.0-600m-tl-fp16"
    ),
    model_id = rep(
      c(
        "eo-2.0-tiny-tl",
        "eo-2.0-100m-tl",
        "eo-2.0-300m",
        "eo-2.0-300m-tl",
        "eo-2.0-600m",
        "eo-2.0-600m-tl"
      ),
      each = 2L
    ),
    filename = filenames,
    dtype = rep(c("float32", "float16"), times = 6L),
    url = paste0(base_url, "/", filenames),
    sha256 = c(
      "ffb5daf9cf42f8c92637623c5e3600fd03e1bcbca743a0c0d5cd072c4f38921d",
      "309b026df361c491e1557ae77af552cd6a7d90351555b70ed1709720e09123a5",
      "cf0636a710031040f225583236bd4d3f6efe54b2261770f19b4dee6fd7c4373c",
      "d25c422ab22c29d2cdc86d739ebb3e1661fa797a36e8e5996c68de478f5a4c88",
      "288b98f6f5b861b7779df33a764eef2a36d480938023c2e6889e50833dbb7eaa",
      "bc54df18b25220b5bcaae0fe044a84b86c4b273f2d8b9e142ce29526026310ef",
      "19a08b408fbf8558f41c33c41df86e6e25bd41fe86d21b54ceec32789edf7116",
      "46db21f6a5f6f53b6a2761906084a188abc0cc6c306109719187fb919e35b1d7",
      "8cc10f074c3aadbeb2067572268bd9e8d665ed999e871a5bd8b5101b5b100b08",
      "c030b7014d34a2444320ffc3873e0b8b325a270d5a1c64e8d1a3ff35be271925",
      "21eb3bebd942c934353e7c22e9dee34bcfaa93b17efeb815c9c5b1ffee58b7c2",
      "da3db9c8795f78dc461482a3e9dce94dab9acdc6195b5ef2d367de39667fc3d9"
    ),
    size_bytes = c(
      22550040,
      11281780,
      344962992,
      172488532,
      1215573456,
      607800616,
      1215573656,
      607800812,
      2524791568,
      1262414272,
      2524791768,
      1262414468
    ),
    stringsAsFactors = FALSE
  )
}

.prithvi_weight_aliases <- function() {
  c(
    "eo-2.0-tiny-tl" = "eo-2.0-tiny-tl",
    "tiny-tl" = "eo-2.0-tiny-tl",
    "tiny" = "eo-2.0-tiny-tl",
    "eo-2.0-tiny-tl-fp16" = "eo-2.0-tiny-tl-fp16",
    "tiny-tl-fp16" = "eo-2.0-tiny-tl-fp16",
    "tiny-fp16" = "eo-2.0-tiny-tl-fp16",
    "eo-2.0-100m-tl" = "eo-2.0-100m-tl",
    "100m-tl" = "eo-2.0-100m-tl",
    "100m" = "eo-2.0-100m-tl",
    "eo-2.0-100m-tl-fp16" = "eo-2.0-100m-tl-fp16",
    "100m-tl-fp16" = "eo-2.0-100m-tl-fp16",
    "100m-fp16" = "eo-2.0-100m-tl-fp16",
    "eo-2.0-300m" = "eo-2.0-300m",
    "300m" = "eo-2.0-300m",
    "v2.0" = "eo-2.0-300m",
    "fp32" = "eo-2.0-300m",
    "eo-2.0-300m-fp16" = "eo-2.0-300m-fp16",
    "300m-fp16" = "eo-2.0-300m-fp16",
    "fp16" = "eo-2.0-300m-fp16",
    "eo-2.0-300m-tl" = "eo-2.0-300m-tl",
    "300m-tl" = "eo-2.0-300m-tl",
    "eo-2.0-300m-tl-fp16" = "eo-2.0-300m-tl-fp16",
    "300m-tl-fp16" = "eo-2.0-300m-tl-fp16",
    "eo-2.0-600m" = "eo-2.0-600m",
    "600m" = "eo-2.0-600m",
    "eo-2.0-600m-fp16" = "eo-2.0-600m-fp16",
    "600m-fp16" = "eo-2.0-600m-fp16",
    "eo-2.0-600m-tl" = "eo-2.0-600m-tl",
    "600m-tl" = "eo-2.0-600m-tl",
    "eo-2.0-600m-tl-fp16" = "eo-2.0-600m-tl-fp16",
    "600m-tl-fp16" = "eo-2.0-600m-tl-fp16"
  )
}

.resolve_prithvi_weights_info <- function(weights = "eo-2.0-300m",
                                          cache_dir = getOption("rprithvi.cache_dir"),
                                          verify_sha256 = TRUE,
                                          quiet = FALSE) {
  if (!is.character(weights) || length(weights) != 1L || is.na(weights) || !nzchar(weights)) {
    cli::cli_abort("{.arg weights} must be a non-empty character scalar.")
  }
  if (!is.logical(verify_sha256) || length(verify_sha256) != 1L || is.na(verify_sha256)) {
    cli::cli_abort("{.arg verify_sha256} must be {.code TRUE} or {.code FALSE}.")
  }
  if (!is.logical(quiet) || length(quiet) != 1L || is.na(quiet)) {
    cli::cli_abort("{.arg quiet} must be {.code TRUE} or {.code FALSE}.")
  }

  reg <- prithvi_weights_registry()
  aliases <- .prithvi_weight_aliases()

  if (weights %in% names(aliases)) {
    canonical_id <- unname(aliases[[weights]])
    row <- reg[reg$id == canonical_id, , drop = FALSE]

    if (is.null(cache_dir)) {
      cache_dir <- tools::R_user_dir("rprithvi", which = "cache")
    }
    if (!is.character(cache_dir) || length(cache_dir) != 1L || is.na(cache_dir) || !nzchar(cache_dir)) {
      cli::cli_abort("{.arg cache_dir} must be a non-empty character path or {.code NULL}.")
    }

    dest_path <- file.path(cache_dir, row$filename)

    if (file.exists(dest_path)) {
      if (isTRUE(verify_sha256)) {
        actual_sha <- tolower(unname(cli::hash_file_sha256(dest_path)))
        if (!identical(actual_sha, row$sha256)) {
          unlink(dest_path, force = TRUE)
          cli::cli_abort(c(
            "SHA-256 checksum mismatch for cached weights {.file {dest_path}} (corrupted file removed).",
            "x" = "Expected: {.val {row$sha256}}",
            "x" = "Actual:   {.val {actual_sha}}"
          ))
        }
      } else {
        actual_sha <- NA_character_
      }
      actual_sz <- file.info(dest_path)$size
      if (is.na(actual_sz) || actual_sz != row$size_bytes) {
        unlink(dest_path, force = TRUE)
        cli::cli_abort(c(
          "Byte-size mismatch for cached weights {.file {dest_path}} (corrupted file removed).",
          "x" = "Expected: {.val {row$size_bytes}} bytes",
          "x" = "Actual:   {.val {actual_sz}} bytes"
        ))
      }
      return(list(
        path = normalizePath(dest_path, mustWork = TRUE),
        sha256 = actual_sha,
        model_id = row$model_id,
        from_cache = TRUE
      ))
    }

    dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
    tmp_path <- paste0(dest_path, ".part.", Sys.getpid())
    on.exit({
      if (file.exists(tmp_path)) {
        unlink(tmp_path, force = TRUE)
      }
    }, add = TRUE)

    if (!isTRUE(quiet)) {
      cli::cli_inform(
        "Downloading {.val {canonical_id}} weights ({round(row$size_bytes / (1024^2), 1)} MiB) to {.file {dest_path}}..."
      )
    }

    tryCatch(
      curl::curl_download(url = row$url, destfile = tmp_path, quiet = isTRUE(quiet)),
      error = function(e) {
        if (file.exists(tmp_path)) {
          unlink(tmp_path, force = TRUE)
        }
        cli::cli_abort(
          c(
            "Failed to download 'Prithvi-EO-2.0' weights from {.url {row$url}}.",
            "x" = conditionMessage(e)
          ),
          parent = e
        )
      }
    )

    if (isTRUE(verify_sha256)) {
      actual_sha <- tolower(unname(cli::hash_file_sha256(tmp_path)))
      if (!identical(actual_sha, row$sha256)) {
        unlink(tmp_path, force = TRUE)
        cli::cli_abort(c(
          "SHA-256 checksum mismatch after downloading {.file {row$filename}} (partial file removed).",
          "x" = "Expected: {.val {row$sha256}}",
          "x" = "Actual:   {.val {actual_sha}}"
        ))
      }
    } else {
      actual_sha <- NA_character_
    }

    actual_tmp_sz <- file.info(tmp_path)$size
    if (is.na(actual_tmp_sz) || actual_tmp_sz != row$size_bytes) {
      unlink(tmp_path, force = TRUE)
      cli::cli_abort(c(
        "Byte-size mismatch after downloading {.file {row$filename}} (partial file removed).",
        "x" = "Expected: {.val {row$size_bytes}} bytes",
        "x" = "Actual:   {.val {actual_tmp_sz}} bytes"
      ))
    }

    renamed <- file.rename(tmp_path, dest_path)
    if (!isTRUE(renamed)) {
      if (file.exists(tmp_path)) {
        unlink(tmp_path, force = TRUE)
      }
      cli::cli_abort("Failed to atomically rename verified weights into {.file {dest_path}}.")
    }

    return(list(
      path = normalizePath(dest_path, mustWork = TRUE),
      sha256 = actual_sha,
      model_id = row$model_id,
      from_cache = TRUE
    ))
  }

  # Direct path to a local .safetensors file
  if (file.exists(weights) && !dir.exists(weights)) {
    if (!grepl("\\.safetensors$", weights, ignore.case = TRUE)) {
      cli::cli_abort("Local weights file {.file {weights}} must have a {.val .safetensors} extension.")
    }
    norm_path <- normalizePath(weights, mustWork = TRUE)
    sha <- if (isTRUE(verify_sha256)) {
      tolower(unname(cli::hash_file_sha256(norm_path)))
    } else {
      NA_character_
    }
    return(list(path = norm_path, sha256 = sha, model_id = NA_character_, from_cache = FALSE))
  }

  cli::cli_abort(c(
    "Unknown {.arg weights} identifier or missing file {.val {weights}}.",
    "i" = "See {.fn prithvi_weights_registry} for valid identifiers (e.g. {.val eo-2.0-300m}, {.val eo-2.0-300m-fp16}, {.val eo-2.0-tiny-tl}), or pass an existing {.val .safetensors} path."
  ))
}

#' Resolve, Cache, and Verify 'Prithvi-EO-2.0' 'SafeTensors' Weights
#'
#' Resolves a registry identifier (see [prithvi_weights_registry()]) or an
#' existing local `.safetensors` path. Missing registry files are downloaded
#' atomically into `tools::R_user_dir("rprithvi", which = "cache")` and verified
#' against their pinned 'SHA-256' digest.
#'
#' @param weights Character scalar; registry key (e.g. `"eo-2.0-300m"`,
#'   `"eo-2.0-300m-fp16"`, `"eo-2.0-tiny-tl"`, `"eo-2.0-600m-tl"`) or path to an
#'   existing `.safetensors` file.
#' @param cache_dir Character scalar or `NULL`; cache directory defaulting to
#'   `getOption("rprithvi.cache_dir")`, falling back to
#'   `tools::R_user_dir("rprithvi", which = "cache")`.
#' @param verify_sha256 Logical scalar; verify 'SHA-256' checksum (default
#'   `TRUE`).
#' @param quiet Logical scalar; suppress download progress messages (default
#'   `FALSE`).
#'
#' @return Normalized file path (`character(1)`) to the `.safetensors` weights.
#' @export
#' @examplesIf interactive() && torch::torch_is_installed()
#' prithvi_weights_path("eo-2.0-tiny-tl-fp16")
prithvi_weights_path <- function(weights = "eo-2.0-300m",
                                 cache_dir = getOption("rprithvi.cache_dir"),
                                 verify_sha256 = TRUE,
                                 quiet = FALSE) {
  .resolve_prithvi_weights_info(
    weights = weights,
    cache_dir = cache_dir,
    verify_sha256 = verify_sha256,
    quiet = quiet
  )$path
}

.prithvi_read_safetensors_meta <- function(path) {
  con <- file(path, "rb")
  on.exit(tryCatch(close(con), error = function(e) NULL), add = TRUE)
  st <- safetensors::safetensors$new(con, framework = "torch")
  meta <- st$metadata[["__metadata__"]]
  if (is.list(meta)) meta else list()
}

.prithvi_parse_meta_img_size <- function(val, arg = "img_size") {
  if (is.null(val)) return(NULL)
  if (is.character(val) && length(val) == 1L && nzchar(val)) {
    toks <- strsplit(trimws(val), "[,xX ]+", perl = TRUE)[[1L]]
    nums <- suppressWarnings(as.numeric(toks))
    if (length(nums) %in% c(1L, 2L) && all(is.finite(nums))) {
      val <- nums
    } else {
      cli::cli_abort("Invalid {.field {arg}} metadata {.val {val}} in SafeTensors header.")
    }
  }
  if (is.numeric(val) && length(val) == 1L) {
    s <- .prithvi_check_pos_int(val, arg, min_val = 1L)
    return(c(s, s))
  }
  if (is.numeric(val) && length(val) == 2L &&
      all(is.finite(val)) && all(val == trunc(val)) && all(val >= 1)) {
    return(as.integer(val))
  }
  cli::cli_abort("{.arg {arg}} must be a positive integer or length-2 integer vector.")
}

.prithvi_infer_arch_from_sd <- function(sd,
                                        path,
                                        model_id = NULL,
                                        st_meta = list(),
                                        num_heads = NULL,
                                        img_size = NULL) {
  cat_df <- prithvi_models()

  if (is.null(sd[["cls_token"]]) || sd[["cls_token"]]$ndim != 3L ||
      is.null(sd[["patch_embed.proj.weight"]]) || sd[["patch_embed.proj.weight"]]$ndim != 5L) {
    cli::cli_abort(
      "Invalid 'Prithvi-EO-2.0' checkpoint {.file {path}}: missing {.val cls_token} or {.val patch_embed.proj.weight}."
    )
  }

  d <- as.integer(sd[["cls_token"]]$size(3L))
  pw <- sd[["patch_embed.proj.weight"]]
  if (as.integer(pw$size(1L)) != d) {
    cli::cli_abort(
      "Invalid 'Prithvi-EO-2.0' checkpoint {.file {path}}: {.val cls_token} dim ({d}) != {.val patch_embed.proj.weight} out_channels ({pw$size(1L)})."
    )
  }
  in_chans <- as.integer(pw$size(2L))
  patch_size <- as.integer(c(pw$size(3L), pw$size(4L), pw$size(5L)))
  has_time <- "temporal_embed_enc.scale" %in% names(sd)
  has_loc <- "location_embed_enc.scale" %in% names(sd)
  coords_encoding <- c(if (has_time) "time", if (has_loc) "location")
  tl_extra <- as.integer(has_time) + as.integer(has_loc)
  n_tens <- length(sd)

  if ((is.null(model_id) || is.na(model_id)) &&
      is.character(st_meta[["model_id"]]) && length(st_meta[["model_id"]]) == 1L &&
      st_meta[["model_id"]] %in% cat_df$model_id) {
    model_id <- st_meta[["model_id"]]
  }

  if (!is.null(model_id) && !is.na(model_id)) {
    if (!model_id %in% cat_df$model_id) {
      cli::cli_abort("Unknown {.arg model_id} {.val {model_id}}; valid choices: {.val {cat_df$model_id}}.")
    }
    row <- cat_df[cat_df$model_id == model_id, , drop = FALSE]
    if (!is.null(num_heads)) {
      nh_chk <- .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
      if (nh_chk != as.integer(row$num_heads)) {
        cli::cli_abort(
          "{.arg num_heads} ({nh_chk}) disagrees with catalog architecture {.val {model_id}} ({row$num_heads} heads)."
        )
      }
    }
    heads_use <- as.integer(row$num_heads)
    if (!is.null(img_size)) {
      img_chk <- .prithvi_parse_meta_img_size(img_size)
      if (!identical(img_chk, c(224L, 224L))) {
        cli::cli_abort(
          "{.arg img_size} ({img_chk[1]}x{img_chk[2]}) disagrees with catalog architecture {.val {model_id}} (224x224)."
        )
      }
    }
    img_use <- .prithvi_parse_meta_img_size(st_meta[["img_size"]])
    if (is.null(img_use)) img_use <- c(224L, 224L)
    return(list(
      model_id = as.character(row$model_id),
      embed_dim = as.integer(row$embed_dim),
      depth = as.integer(row$depth),
      num_heads = heads_use,
      img_size = img_use,
      patch_size = c(1L, as.integer(row$patch_hw), as.integer(row$patch_hw)),
      in_chans = 6L,
      mlp_ratio = 4.0,
      coords_encoding = if (isTRUE(row$has_tl)) c("time", "location") else character(0),
      num_tensors = as.integer(row$num_tensors)
    ))
  }

  rem <- n_tens - 5L - tl_extra
  if (rem < 12L || (rem %% 12L) != 0L) {
    cli::cli_abort(
      "Cannot infer 'Prithvi-EO-2.0' block depth from {.val {n_tens}} tensors in {.file {path}}."
    )
  }
  depth <- as.integer(rem %/% 12L)

  fc1_w <- sd[["blocks.0.mlp.fc1.weight"]]
  if (is.null(fc1_w) || fc1_w$ndim != 2L) {
    cli::cli_abort(
      "Invalid 'Prithvi-EO-2.0' checkpoint {.file {path}}: missing 2D {.val blocks.0.mlp.fc1.weight}."
    )
  }
  mlp_ratio <- as.numeric(fc1_w$size(1L)) / as.numeric(d)

  hit <- which(
    cat_df$embed_dim == d &
      cat_df$depth == depth &
      in_chans == 6L &
      patch_size[1L] == 1L &
      cat_df$patch_hw == patch_size[2L] &
      patch_size[2L] == patch_size[3L] &
      abs(mlp_ratio - 4.0) < 1e-6 &
      (has_time == has_loc) &
      cat_df$has_tl == (has_time && has_loc) &
      cat_df$num_tensors == n_tens
  )

  if (length(hit) == 1L && is.null(st_meta[["num_heads"]])) {
    row <- cat_df[hit, , drop = FALSE]
    if (!is.null(num_heads)) {
      nh_chk <- .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
      if (nh_chk != as.integer(row$num_heads)) {
        return(list(
          model_id = "custom",
          embed_dim = d,
          depth = depth,
          num_heads = if (d %% nh_chk == 0L) nh_chk else cli::cli_abort(
            "Checkpoint {.arg embed_dim} ({d}) in {.file {path}} is not divisible by {.arg num_heads} ({nh_chk})."
          ),
          img_size = .prithvi_or(.prithvi_parse_meta_img_size(img_size), c(224L, 224L)),
          patch_size = patch_size,
          in_chans = in_chans,
          mlp_ratio = mlp_ratio,
          coords_encoding = coords_encoding,
          num_tensors = n_tens
        ))
      }
    }
    img_use <- .prithvi_parse_meta_img_size(img_size)
    if (is.null(img_use)) img_use <- .prithvi_parse_meta_img_size(st_meta[["img_size"]])
    if (is.null(img_use)) img_use <- c(224L, 224L)
    return(list(
      model_id = as.character(row$model_id),
      embed_dim = as.integer(row$embed_dim),
      depth = as.integer(row$depth),
      num_heads = as.integer(row$num_heads),
      img_size = img_use,
      patch_size = patch_size,
      in_chans = in_chans,
      mlp_ratio = mlp_ratio,
      coords_encoding = coords_encoding,
      num_tensors = n_tens
    ))
  }

  # Custom / synthetic non-catalog PrithviViT checkpoint: fail closed if num_heads unknown
  heads_use <- if (!is.null(num_heads)) {
    .prithvi_check_pos_int(num_heads, "num_heads", min_val = 1L)
  } else if (!is.null(st_meta[["num_heads"]])) {
    h_num <- suppressWarnings(as.numeric(st_meta[["num_heads"]]))
    .prithvi_check_pos_int(h_num, "num_heads", min_val = 1L)
  } else {
    cli::cli_abort(c(
      "Cannot unambiguously determine {.arg num_heads} for custom/non-catalog checkpoint {.file {path}}.",
      "i" = "Pass {.code num_heads = ...} (and optionally {.code img_size = ...}) to {.fn prithvi_load_encoder}, or save {.field num_heads} in SafeTensors {.field __metadata__}."
    ))
  }
  if (d %% heads_use != 0L) {
    cli::cli_abort(
      "Checkpoint {.arg embed_dim} ({d}) in {.file {path}} is not divisible by {.arg num_heads} ({heads_use})."
    )
  }
  img_use <- .prithvi_parse_meta_img_size(img_size)
  if (is.null(img_use)) img_use <- .prithvi_parse_meta_img_size(st_meta[["img_size"]])
  if (is.null(img_use)) img_use <- c(224L, 224L)

  mid_meta <- st_meta[["model_id"]]
  mid_use <- if (is.character(mid_meta) && length(mid_meta) == 1L && nzchar(mid_meta)) mid_meta else "custom"

  list(
    model_id = mid_use,
    embed_dim = d,
    depth = depth,
    num_heads = heads_use,
    img_size = img_use,
    patch_size = patch_size,
    in_chans = in_chans,
    mlp_ratio = mlp_ratio,
    coords_encoding = coords_encoding,
    num_tensors = n_tens
  )
}

#' Load a Pretrained 'Prithvi-EO-2.0' Vision Transformer Encoder
#'
#' Resolves and verifies any of the six official 'Prithvi-EO-2.0' `.safetensors`
#' checkpoints (`tiny-TL`, `100M-TL`, `300M`, `300M-TL`, `600M`, `600M-TL` in
#' `fp32` or `fp16`) or a local `.safetensors` file, validates exact `state_dict`
#' key membership, tensor shapes, storage precision, and finiteness, freezes all
#' parameters, and moves the encoder to `device` in `eval()` mode.
#'
#' @inheritParams prithvi_weights_path
#' @param model_id Optional explicit architecture identifier from
#'   [prithvi_models()] when loading a custom local `.safetensors` path.
#'   Automatically inferred from catalog metadata or tensor shapes when `NULL`.
#' @param num_heads Optional positive integer attention head count required when
#'   loading a custom non-catalog `.safetensors` file whose header lacks
#'   `num_heads` in `__metadata__`.
#' @param img_size Optional positive integer scalar or length-2 vector giving
#'   the pretraining reference spatial size for custom `.safetensors` files
#'   (defaults to header `img_size` metadata or `224L`).
#' @param device Target compute device (`"cuda"`, `"xpu"`, `"mps"`, or `"cpu"`).
#'   Defaults to [prithvi_default_device()].
#' @param dtype Compute precision: `"fp32"` (default; exact IEEE-754 single
#'   precision), `"fp16"`, or `"bf16"`.
#'
#' @return A frozen [prithvi_encoder_module()] instance in `eval()` mode on
#'   `device`, carrying attributes `"model_id"`, `"weights_sha256"`,
#'   `"prithvi_device"`, and `"prithvi_dtype"`.
#' @export
#' @examplesIf interactive() && torch::torch_is_installed()
#' enc <- prithvi_load_encoder("eo-2.0-tiny-tl-fp16", device = "cpu")
prithvi_load_encoder <- function(weights = "eo-2.0-300m",
                                 model_id = NULL,
                                 num_heads = NULL,
                                 img_size = NULL,
                                 device = prithvi_default_device(),
                                 dtype = c("fp32", "fp16", "bf16"),
                                 cache_dir = getOption("rprithvi.cache_dir"),
                                 verify_sha256 = TRUE,
                                 quiet = FALSE) {
  .prithvi_require_torch()
  dtype <- match.arg(dtype)
  device <- .prithvi_check_device(device, "device")
  if (!is.null(model_id) &&
      (!is.character(model_id) || length(model_id) != 1L || is.na(model_id) || !nzchar(model_id))) {
    cli::cli_abort("{.arg model_id} must be a non-empty character scalar or {.code NULL}.")
  }

  info <- .resolve_prithvi_weights_info(
    weights = weights,
    cache_dir = cache_dir,
    verify_sha256 = verify_sha256,
    quiet = quiet
  )

  loaded_pkg <- tryCatch({
    meta_hdr <- .prithvi_read_safetensors_meta(info$path)
    sd_raw <- safetensors::safe_load_file(info$path, framework = "torch", device = "cpu")
    max_off <- attr(sd_raw, "max_offset", exact = TRUE)
    fsz <- file.info(info$path)$size
    if (!is.null(max_off) && (is.na(fsz) || as.numeric(fsz) != as.numeric(max_off))) {
      stop(sprintf(
        "SafeTensors byte-length mismatch (file has %.0f bytes, header ends at %.0f bytes).",
        as.numeric(fsz), as.numeric(max_off)
      ), call. = FALSE)
    }
    list(meta = meta_hdr, sd = sd_raw)
  }, error = function(e) {
    if (isTRUE(info$from_cache) && is.na(info$sha256) && file.exists(info$path)) {
      unlink(info$path, force = TRUE)
    }
    cli::cli_abort(
      c(
        "Failed to parse SafeTensors checkpoint {.file {info$path}}.",
        "x" = conditionMessage(e)
      ),
      parent = e
    )
  })
  st_meta <- loaded_pkg$meta
  sd <- loaded_pkg$sd
  rm(loaded_pkg)

  # Strip optional deterministic pos_embed if a raw user-exported file included it
  if ("pos_embed" %in% names(sd)) {
    sd[["pos_embed"]] <- NULL
  }

  resolved_mid <- if (!is.null(model_id)) model_id else info$model_id
  arch <- .prithvi_infer_arch_from_sd(
    sd,
    path = info$path,
    model_id = resolved_mid,
    st_meta = st_meta,
    num_heads = num_heads,
    img_size = img_size
  )

  enc <- prithvi_encoder_module(
    img_size = arch$img_size,
    patch_size = arch$patch_size,
    num_frames = 4L,
    in_chans = arch$in_chans,
    embed_dim = as.integer(arch$embed_dim),
    depth = as.integer(arch$depth),
    num_heads = as.integer(arch$num_heads),
    mlp_ratio = as.numeric(arch$mlp_ratio),
    coords_encoding = arch$coords_encoding,
    coords_scale_learn = TRUE
  )

  target_sd <- enc$state_dict()
  expected_keys <- names(target_sd)
  exp_shapes <- lapply(target_sd, function(t) as.integer(t$shape))
  rm(target_sd)

  if (length(sd) != length(expected_keys) || !setequal(names(sd), expected_keys)) {
    cli::cli_abort(c(
      "Invalid 'Prithvi-EO-2.0' encoder checkpoint {.file {info$path}}: state_dict key mismatch.",
      "i" = "Expected {.val {length(expected_keys)}} tensors for {.val {arch$model_id}}, got {.val {length(sd)}} (missing: {.val {length(setdiff(expected_keys, names(sd)))}}, unexpected: {.val {length(setdiff(names(sd), expected_keys))}})."
    ))
  }

  f32 <- torch::torch_float()
  f16 <- torch::torch_half()
  bf16 <- torch::torch_bfloat16()
  for (k in expected_keys) {
    tk <- sd[[k]]
    if (!inherits(tk, "torch_tensor") || !(tk$dtype == f32 || tk$dtype == f16 || tk$dtype == bf16)) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} must have dtype {.val float32}, {.val float16}, or {.val bfloat16}."
      )
    }
    exp_shape <- exp_shapes[[k]]
    got_shape <- as.integer(tk$shape)
    if (!identical(got_shape, exp_shape)) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} has shape {.val {paste(got_shape, collapse = 'x')}}, expected {.val {paste(exp_shape, collapse = 'x')}}."
      )
    }
    tk32 <- if (tk$dtype != f32) tk$to(dtype = f32) else tk
    if (!isTRUE(torch::torch_isfinite(tk32)$all()$item())) {
      cli::cli_abort(
        "Checkpoint tensor {.val {k}} in {.file {info$path}} contains non-finite values."
      )
    }
    sd[[k]] <- tk32
  }

  enc$load_state_dict(sd[expected_keys], strict = TRUE)
  rm(sd, tk, tk32)
  base::gc(verbose = FALSE)
  base::gc(verbose = FALSE)

  for (p in enc$parameters) {
    p$requires_grad_(FALSE)
  }
  enc$eval()
  target_dtype <- switch(
    dtype,
    fp32 = torch::torch_float(),
    fp16 = torch::torch_half(),
    bf16 = torch::torch_bfloat16()
  )
  enc$to(device = device, dtype = target_dtype)
  if (!identical(dtype, "fp32")) {
    for (p_nm in names(enc$parameters)) {
      if (!isTRUE(torch::torch_isfinite(enc$parameters[[p_nm]])$all()$item())) {
        cli::cli_abort(
          "Parameter {.val {p_nm}} overflowed when casting checkpoint {.file {info$path}} to {.val {dtype}}."
        )
      }
    }
  }
  if (!identical(device, "cpu") || !identical(dtype, "fp32")) {
    base::gc(verbose = FALSE)
  }

  attr(enc, "model_id") <- as.character(arch$model_id)
  attr(enc, "weights_sha256") <- info$sha256
  attr(enc, "prithvi_device") <- device
  attr(enc, "prithvi_dtype") <- dtype
  enc
}
