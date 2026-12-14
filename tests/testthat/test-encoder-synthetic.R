test_that("pure-R catalog, weights registry, cache corruption guards, and S3 classes work offline", {
  cat_df <- prithvi_models()
  expect_equal(nrow(cat_df), 6L)
  reg_df <- prithvi_weights_registry()
  expect_equal(nrow(reg_df), 12L)
  expect_true(all(nchar(reg_df$sha256) == 64L))

  # "100m-fp16" shorthand alias resolves cleanly ([TM-12])
  aliases <- rprithvi:::.prithvi_weight_aliases()
  expect_equal(unname(aliases[["100m-fp16"]]), "eo-2.0-100m-tl-fp16")

  # S3 constructor enforces non-empty matrices and valid positive/NA gsd ([CR-08]/[GS-11])
  expect_error(new_prithvi_embeddings(), "At least one")
  expect_error(new_prithvi_embeddings(emb_mean = matrix(numeric(0), nrow = 0, ncol = 4)), "at least 1 row")
  expect_error(new_prithvi_embeddings(emb_mean = matrix(1:4, nrow = 2), gsd = -5), "positive finite")

  e_s3 <- new_prithvi_embeddings(
    emb_mean = matrix(1:6, nrow = 2, ncol = 3),
    emb_cls = matrix(7:12, nrow = 2, ncol = 3),
    ids = c("s1", "s2"),
    model_id = "eo-2.0-300m",
    num_frames = 4L,
    sensor = "hls2-s30",
    gsd = 30
  )
  expect_equal(dim(e_s3), c(2L, 3L))
  expect_output(print(e_s3), "Prithvi-EO-2.0 embeddings")

  # SHA-256 and byte-size corruption guards remove tampered cache files ([TM-06])
  tmp_cache <- tempfile("prithvi_cache_")
  dir.create(tmp_cache)
  on.exit(unlink(tmp_cache, recursive = TRUE, force = TRUE), add = TRUE)
  fake_wt <- file.path(tmp_cache, "prithvi_eo_2_0_tiny_tl_encoder_fp16.safetensors")
  writeLines("corrupted", fake_wt)
  expect_error(
    prithvi_weights_path("eo-2.0-tiny-tl-fp16", cache_dir = tmp_cache, verify_sha256 = TRUE),
    "SHA-256 checksum mismatch"
  )
  expect_false(file.exists(fake_wt))

  writeLines("truncated", fake_wt)
  expect_error(
    prithvi_weights_path("eo-2.0-tiny-tl-fp16", cache_dir = tmp_cache, verify_sha256 = FALSE),
    "Byte-size mismatch"
  )
  expect_false(file.exists(fake_wt))
})

test_that("synthetic Prithvi encoder runs 4D/5D inputs and enforces fail-closed guards", {
  skip_if_not(torch::torch_is_installed())

  mini <- prithvi_synthetic_encoder(embed_dim = 32L, depth = 2L, num_heads = 4L, patch_size = 16L, img_size = 32L)
  expect_equal(mini$embed_dim, 32L)
  expect_equal(attr(mini, "model_id"), "synthetic")

  # 4D single-frame input (B=2, C=6, H=32, W=32) -> 1 + 4 = 5 tokens
  x4 <- torch::torch_randn(c(2L, 6L, 32L, 32L))
  out4 <- mini(x4)
  expect_equal(as.integer(out4$tokens$shape), c(2L, 5L, 32L))
  expect_equal(as.integer(out4$cls$shape), c(2L, 32L))
  expect_equal(as.integer(out4$mean$shape), c(2L, 32L))
  expect_equal(out4$grid_size, c(1L, 2L, 2L))

  # 5D multi-temporal input (B=2, C=6, T=3, H=48, W=32) -> bicubic pos interp (3x2 = 6 per frame -> 1 + 18 = 19 tokens)
  x5 <- torch::torch_randn(c(2L, 6L, 3L, 48L, 32L))
  tc <- torch::torch_tensor(array(c(2024, 2024, 2024, 30, 120, 240), dim = c(1L, 3L, 2L)), dtype = torch::torch_float())
  lc <- torch::torch_tensor(matrix(c(19.2, -103.6), nrow = 1L), dtype = torch::torch_float())
  out5 <- mini(x5, temporal_coords = tc, location_coords = lc)
  expect_equal(as.integer(out5$tokens$shape), c(2L, 19L, 32L))
  expect_equal(out5$grid_size, c(3L, 3L, 2L))

  # Fail-closed checks: dimensions, bands, and non-TL metadata ([TM-02])
  expect_error(mini(torch::torch_randn(c(1L, 6L, 30L, 32L))), "multiples of patch size")
  expect_error(mini(torch::torch_randn(c(1L, 4L, 32L, 32L))), "Band count mismatch")

  mini_notl <- prithvi_synthetic_encoder(coords_encoding = character(0))
  expect_error(mini_notl(x4, temporal_coords = tc[, 1:1, ]), "no temporal coordinate encoder")
  expect_error(mini_notl(x4, location_coords = lc), "no location coordinate encoder")
  arr_in <- array(runif(6 * 32 * 32, 200, 3000), dim = c(1L, 6L, 1L, 32L, 32L))
  expect_error(
    prithvi_embed(arr_in, model = mini_notl, metadata = "full", datetime = "2024-06-01", lonlat = c(-103, 19)),
    "no temporal coordinate encoder"
  )

  # Local .safetensors loading: fail closed when num_heads unknown; exact parity when supplied or in __metadata__ ([TM-01]/[CR-02])
  tf <- tempfile(fileext = ".safetensors")
  tf_meta <- tempfile(fileext = ".safetensors")
  tf_bf16 <- tempfile(fileext = ".safetensors")
  on.exit(unlink(c(tf, tf_meta, tf_bf16), force = TRUE), add = TRUE)

  safetensors::safe_save_file(mini$state_dict(), tf)
  expect_error(prithvi_load_encoder(tf, device = "cpu"), "num_heads")

  loaded_arg <- prithvi_load_encoder(tf, num_heads = 4L, img_size = 32L, device = "cpu")
  expect_equal(loaded_arg$num_heads, 4L)
  expect_equal(loaded_arg$img_size, c(32L, 32L))
  torch::with_no_grad({
    expect_equal(as.numeric((loaded_arg(x5)$tokens - mini(x5)$tokens)$abs()$max()$item()), 0)
  })

  safetensors::safe_save_file(
    mini$state_dict(),
    tf_meta,
    metadata = list(num_heads = "4", img_size = "32", model_id = "synthetic_mini")
  )
  loaded_meta <- prithvi_load_encoder(tf_meta, device = "cpu")
  expect_equal(loaded_meta$num_heads, 4L)
  expect_equal(attr(loaded_meta, "model_id"), "synthetic_mini")
  torch::with_no_grad({
    expect_equal(as.numeric((loaded_meta(x5)$tokens - mini(x5)$tokens)$abs()$max()$item()), 0)
  })

  # bfloat16 storage .safetensors loads cleanly ([TM-06])
  sd_bf16 <- lapply(mini$state_dict(), function(t) t$to(dtype = torch::torch_bfloat16()))
  safetensors::safe_save_file(sd_bf16, tf_bf16, metadata = list(num_heads = "4", img_size = "32"))
  loaded_bf16 <- prithvi_load_encoder(tf_bf16, device = "cpu")
  expect_equal(loaded_bf16$num_heads, 4L)
})
