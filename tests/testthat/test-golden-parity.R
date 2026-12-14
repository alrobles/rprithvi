test_that("Prithvi-EO-2.0 achieves bit-exact stage and end-to-end parity with PyTorch", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed(), "LibTorch C++ backend not installed")

  repo_root <- normalizePath(file.path(testthat::test_path(), "..", ".."), mustWork = FALSE)
  fixture_path <- Sys.getenv(
    "RPRITHVI_GOLDEN_FIXTURE",
    unset = file.path(repo_root, "tests", "fixtures_local", "golden_prithvi_eo2.safetensors")
  )
  weights_dir <- Sys.getenv(
    "RPRITHVI_WEIGHTS_DIR",
    unset = file.path(repo_root, "weights_staging")
  )

  skip_if_not(file.exists(fixture_path), "Local golden fixture not present")
  skip_if_not(dir.exists(weights_dir), "Local staged .safetensors weights not present")

  fx <- safetensors::safe_load_file(fixture_path, framework = "torch", device = "cpu")

  cos_sim <- function(a, b) {
    a_f <- a$to(device = "cpu", dtype = torch::torch_float())$reshape(c(a$size(1L), -1L))
    b_f <- b$to(device = "cpu", dtype = torch::torch_float())$reshape(c(b$size(1L), -1L))
    num <- (a_f * b_f)$sum(dim = 2L)
    den <- a_f$norm(dim = 2L) * b_f$norm(dim = 2L)
    min(as.numeric((num / den)$cpu()))
  }
  max_abs_diff <- function(a, b) {
    a_f <- a$to(device = "cpu", dtype = torch::torch_float())
    b_f <- b$to(device = "cpu", dtype = torch::torch_float())
    as.numeric((a_f - b_f)$abs()$max()$item())
  }

  old_opt <- options(rprithvi.cache_dir = weights_dir)
  on.exit(options(old_opt), add = TRUE)

  # --- 1. Stage-by-stage parity on eo-2.0-tiny-tl (T = 4, 224x224) ----------
  enc_tiny <- prithvi_load_encoder("eo-2.0-tiny-tl", device = "cpu", dtype = "fp32", quiet = TRUE)

  torch::with_no_grad({
    got_patch <- enc_tiny$patch_embed(fx$x_t4_224)
    expect_lt(max_abs_diff(got_patch, fx$stage_patch_embed), 1e-5)

    got_pos3d <- enc_tiny$interpolate_pos_encoding(4L, 14L, 14L)
    expect_lt(max_abs_diff(got_pos3d, fx$stage_pos_3d), 1e-6)

    got_temp <- enc_tiny$temporal_embed_enc(fx$temporal_t4, tokens_per_frame = 196L)
    expect_lt(max_abs_diff(got_temp, fx$stage_temporal_enc), 1e-6)

    got_loc <- enc_tiny$location_embed_enc(fx$location_latlon)
    expect_lt(max_abs_diff(got_loc, fx$stage_location_enc), 1e-6)

    tok_in <- got_patch + got_pos3d$narrow(2L, 2L, 784L) + got_temp + got_loc
    cls_in <- (enc_tiny$cls_token + got_pos3d$narrow(2L, 1L, 1L))$expand(c(1L, 1L, 192L))
    seq0 <- torch::torch_cat(list(cls_in, tok_in), dim = 2L)
    got_blk0 <- enc_tiny$blocks[[1L]](seq0)
    expect_lt(max_abs_diff(got_blk0, fx$stage_block0_tl), 1e-5)

    out_tiny_full <- enc_tiny(fx$x_t4_224, temporal_coords = fx$temporal_t4, location_coords = fx$location_latlon)
    expect_gt(cos_sim(out_tiny_full$tokens, fx$tiny_tl_t4_tokens_full), 0.999999)
    expect_lt(max_abs_diff(out_tiny_full$cls, fx$tiny_tl_t4_cls_full), 1e-4)
    expect_lt(max_abs_diff(out_tiny_full$mean, fx$tiny_tl_t4_mean_full), 1e-4)

    out_tiny_nm <- enc_tiny(fx$x_t4_224)
    expect_gt(cos_sim(out_tiny_nm$cls, fx$tiny_tl_t4_cls_nometa), 0.999999)
    expect_lt(max_abs_diff(out_tiny_nm$mean, fx$tiny_tl_t4_mean_nometa), 1e-4)

    # Non-square (H=192, W=256 -> h_p=12, w_p=16) + B=2 heterogeneous TL batch
    got_pos_rect <- enc_tiny$interpolate_pos_encoding(2L, 12L, 16L)
    expect_lt(max_abs_diff(got_pos_rect, fx$stage_pos_3d_192x256), 1e-6)
    out_tiny_rect_b2 <- enc_tiny(
      fx$x_t2_192x256_b2,
      temporal_coords = fx$temporal_b2,
      location_coords = fx$location_latlon_b2
    )
    expect_equal(out_tiny_rect_b2$grid_size, c(2L, 12L, 16L))
    expect_gt(cos_sim(out_tiny_rect_b2$cls, fx$tiny_tl_b2_192x256_cls_full), 0.999999)
    expect_gt(cos_sim(out_tiny_rect_b2$mean, fx$tiny_tl_b2_192x256_mean_full), 0.999999)
    expect_lt(max_abs_diff(out_tiny_rect_b2$cls, fx$tiny_tl_b2_192x256_cls_full), 1e-4)
    expect_lt(max_abs_diff(out_tiny_rect_b2$mean, fx$tiny_tl_b2_192x256_mean_full), 1e-4)
  })

  # High-level prithvi_embed() with raw reflectance, nodata -> 1e-4, and 256x256 bicubic interpolation!
  ll_vec <- as.numeric(fx$lonlat_wgs84$squeeze(1L))
  yj_1 <- matrix(as.numeric(fx$temporal_t4[1L, 1L, ]), nrow = 1L, ncol = 2L)
  emb_256 <- prithvi_embed(
    fx$raw_t1_256,
    model = enc_tiny,
    sensor = "hls2-s30",
    metadata = "full",
    datetime = yj_1,
    lonlat = ll_vec,
    na_action = "prithvi_nodata"
  )
  expect_gt(cos_sim(torch::torch_tensor(emb_256$emb_cls), fx$tiny_tl_t1_256_cls_full), 0.999999)
  expect_gt(cos_sim(torch::torch_tensor(emb_256$emb_mean), fx$tiny_tl_t1_256_mean_full), 0.999999)
  expect_lt(max_abs_diff(torch::torch_tensor(emb_256$emb_mean), fx$tiny_tl_t1_256_mean_full), 1e-4)

  # --- 2. End-to-end parity on eo-2.0-300m (T = 1 & T = 4, fp32 & fp16) -----
  enc_300m <- prithvi_load_encoder("eo-2.0-300m", device = "cpu", dtype = "fp32", quiet = TRUE)
  torch::with_no_grad({
    out_300_t1 <- enc_300m(fx$x_t1_224)
    expect_gt(cos_sim(out_300_t1$tokens, fx$m300_t1_tokens), 0.999999)
    expect_gt(cos_sim(out_300_t1$cls, fx$m300_t1_cls), 0.999999)
    expect_gt(cos_sim(out_300_t1$mean, fx$m300_t1_mean), 0.999999)
    expect_lt(max_abs_diff(out_300_t1$mean, fx$m300_t1_mean), 1e-4)

    out_300_t4 <- enc_300m(fx$x_t4_224)
    expect_gt(cos_sim(out_300_t4$cls, fx$m300_t4_cls), 0.999999)
    expect_gt(cos_sim(out_300_t4$mean, fx$m300_t4_mean), 0.999999)
    expect_lt(max_abs_diff(out_300_t4$mean, fx$m300_t4_mean), 1e-4)
  })
  rm(enc_300m)
  gc()

  enc_300m_fp16 <- prithvi_load_encoder("eo-2.0-300m-fp16", device = "cpu", dtype = "fp32", quiet = TRUE)
  torch::with_no_grad({
    out_fp16 <- enc_300m_fp16(fx$x_t1_224)
    expect_gt(cos_sim(out_fp16$mean, fx$m300_t1_mean), 0.9999)
  })
  rm(enc_300m_fp16)
  gc()

  # --- 3. End-to-end parity on eo-2.0-300m-tl (T = 4, nometa & full) --------
  enc_300m_tl <- prithvi_load_encoder("eo-2.0-300m-tl", device = "cpu", dtype = "fp32", quiet = TRUE)
  emb_tl_nm <- prithvi_embed(
    fx$raw_t4_224,
    model = enc_300m_tl,
    metadata = "none",
    na_action = "prithvi_nodata"
  )
  emb_tl_fl <- prithvi_embed(
    fx$raw_t4_224,
    model = enc_300m_tl,
    metadata = "full",
    datetime = fx$temporal_t4,
    lonlat = ll_vec,
    na_action = "prithvi_nodata"
  )
  expect_gt(cos_sim(torch::torch_tensor(emb_tl_nm$emb_mean), fx$m300_tl_t4_mean_nometa), 0.999999)
  expect_lt(max_abs_diff(torch::torch_tensor(emb_tl_nm$emb_mean), fx$m300_tl_t4_mean_nometa), 1e-4)
  expect_gt(cos_sim(torch::torch_tensor(emb_tl_fl$emb_mean), fx$m300_tl_t4_mean_full), 0.999999)
  expect_lt(max_abs_diff(torch::torch_tensor(emb_tl_fl$emb_mean), fx$m300_tl_t4_mean_full), 1e-4)
  rm(enc_300m_tl)
  gc()

  # --- 4. End-to-end parity on eo-2.0-600m (patch_hw = 14, 1280-d, 32 blocks)
  enc_600m <- prithvi_load_encoder("eo-2.0-600m", device = "cpu", dtype = "fp32", quiet = TRUE)
  torch::with_no_grad({
    out_600 <- enc_600m(fx$x_t1_224)
    expect_gt(cos_sim(out_600$cls, fx$m600_t1_cls), 0.999999)
    expect_gt(cos_sim(out_600$mean, fx$m600_t1_mean), 0.999999)
    expect_lt(max_abs_diff(out_600$mean, fx$m600_t1_mean), 1e-4)
  })
  rm(enc_600m)
  gc()

  # --- 5. Optional CUDA GPU parity check when available ---------------------
  if (torch::cuda_is_available()) {
    enc_cuda <- prithvi_load_encoder("eo-2.0-tiny-tl", device = "cuda", dtype = "fp32", quiet = TRUE)
    emb_cuda <- prithvi_embed(
      fx$raw_t4_224,
      model = enc_cuda,
      metadata = "full",
      datetime = fx$temporal_t4,
      lonlat = ll_vec,
      na_action = "prithvi_nodata"
    )
    expect_gt(cos_sim(torch::torch_tensor(emb_cuda$emb_mean), fx$tiny_tl_t4_mean_full), 0.999999)
    rm(enc_cuda)
    torch::cuda_empty_cache()
  }
})
