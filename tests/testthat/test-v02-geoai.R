test_that("v0.2.0 probes, multi-temporal LoRA fine-tuning, RNG safety, and spatial evaluation work", {
  skip_if_not(torch::torch_is_installed())

  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
  on.exit({
    if (has_seed) {
      assign(".Random.seed", old_seed, envir = globalenv())
    } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      rm(".Random.seed", envir = globalenv())
    }
  }, add = TRUE)

  set.seed(42)
  N <- 32L
  lon <- runif(N, -104, -100)
  lat <- runif(N, 18, 22)
  X <- matrix(rnorm(N * 16L), nrow = N, ncol = 16L)
  y_reg <- 2.5 * X[, 1L] - 1.5 * X[, 2L] + rnorm(N, sd = 0.2)

  # LibTorch CPU RNG state is preserved across prithvi_probe(seed = ...) ([CR-01])
  torch::torch_manual_seed(2026L)
  s_before <- torch::torch_get_rng_state()
  fit_p <- prithvi_probe(X, y_reg, arch = "linear", epochs = 35L, coords = cbind(lon, lat), spatial_lambda = 0.05, seed = 1L)
  s_after <- torch::torch_get_rng_state()
  expect_equal(as.integer(s_before$cpu()), as.integer(s_after$cpu()))
  expect_s3_class(fit_p, "prithvi_probe")
  expect_output(print(fit_p), "prithvi_probe")
  preds <- predict(fit_p, X)
  expect_gt(cor(preds, y_reg), 0.85)

  # Factor coords rejected ([GS-07]); unused factor levels dropped ([CR-03]); cls-only pooling auto-selected ([GS-08])
  expect_error(
    prithvi_probe(X, y_reg, coords = data.frame(a = factor(1:N), b = factor(1:N)), spatial_lambda = 0.1),
    "not factors"
  )
  y_f3 <- factor(ifelse(X[, 1L] > 0, "high", "low"), levels = c("low", "mid_unused", "high"))
  fit_bin <- prithvi_probe(X, y_f3, task = "auto", epochs = 15L, seed = 2L)
  expect_equal(fit_bin$task, "binary")
  expect_equal(fit_bin$levels, c("low", "high"))

  cls_only <- new_prithvi_embeddings(emb_cls = X, model_id = "synthetic")
  fit_cls <- prithvi_probe(cls_only, y_f3, epochs = 12L, seed = 2L)
  expect_equal(fit_cls$pooling, "cls")

  # Categorical SpatRaster target nearest-neighbor resampling + RAT levels + multiclass AOA ([TM-04]/[GS-06]/[GS-08])
  pr_grid <- terra::rast(nrows = 4, ncols = 4, nlyr = 16, vals = rnorm(16 * 16))
  terra::ext(pr_grid) <- c(0, 4, 0, 4)
  y_cat_hi <- terra::rast(nrows = 8, ncols = 8, vals = rep(c(1L, 3L), each = 32L))
  terra::ext(y_cat_hi) <- c(0, 4, 0, 4)
  levels(y_cat_hi) <- data.frame(id = c(1L, 3L), cover = c("forest", "water"))
  fit_cat <- prithvi_probe(pr_grid, y_cat_hi, epochs = 12L, seed = 3L)
  expect_equal(fit_cat$levels, c("forest", "water")) # never creates phantom class 2 via bilinear!
  r_cls_from_clsprobe <- prithvi_predict_raster(fit_cls, pr_grid, type = "class", train_emb = cls_only)
  expect_true("aoa" %in% names(r_cls_from_clsprobe))
  expect_error(
    prithvi_predict_raster(fit_cat, pr_grid, type = "class", train_emb = cls_only),
    "lacks required"
  )
  r_cls_out <- prithvi_predict_raster(fit_cat, pr_grid, type = "class", train_emb = X)
  expect_true("aoa" %in% names(r_cls_out))
  expect_true(terra::is.factor(r_cls_out[["pred_class"]]))

  # Multiclass raster prediction supports train_emb AOA and rejects conformal ([GS-08])
  y_mc <- factor(rep(c("a", "b", "c"), length.out = N))
  fit_mc <- prithvi_probe(X, y_mc, epochs = 12L, seed = 3L)
  r_mc <- prithvi_predict_raster(fit_mc, pr_grid, type = "response", train_emb = X)
  expect_equal(names(r_mc), c("prob_a", "prob_b", "prob_c", "di", "aoa"))
  cf_dummy <- prithvi_conformal(preds, y_reg, level = 0.9)
  expect_error(prithvi_predict_raster(fit_mc, pr_grid, conformal = cf_dummy), "regression probe")

  # Inf target fails closed ([TM-04]/[GS-06])
  y_inf <- pr_grid[[1L]]
  v_inf <- terra::values(y_inf)
  v_inf[1L, 1L] <- Inf
  terra::values(y_inf) <- v_inf
  expect_error(prithvi_probe(pr_grid, y_inf), "non-finite")

  # LoRA guards: double-wrap rejection, incremental clone=FALSE, pre-adapted clone=TRUE, seed reproducibility ([TM-03], [TM-03b])
  mini <- prithvi_synthetic_encoder()
  lora_enc <- prithvi_inject_lora(mini, rank = 2L, alpha = 4, targets = c("qkv", "proj"), blocks = 2L)
  expect_error(prithvi_lora_linear(lora_enc$blocks[[2L]]$attn$qkv, rank = 2L), "already wrapped")

  # Incremental clone = FALSE preserves requires_grad on prior adapters
  lora_inc <- prithvi_inject_lora(lora_enc, rank = 2L, targets = "fc1", blocks = 1L, clone = FALSE)
  expect_true(isTRUE(lora_inc$blocks[[2L]]$attn$qkv$lora_A$requires_grad))
  expect_true(isTRUE(lora_inc$blocks[[1L]]$mlp$fc1$lora_A$requires_grad))

  x_in <- torch::torch_randn(c(2L, 6L, 2L, 32L, 32L))
  torch::with_no_grad({
    d_zero <- as.numeric((mini(x_in)$mean - lora_inc(x_in)$mean)$abs()$max()$item())
  })
  expect_lt(d_zero, 1e-6)

  # Reproducible lora_A init & non-mutation of pre-adapted encoder under clone = TRUE
  chips_mt <- array(runif(4 * 6 * 2 * 32 * 32, 300, 2500), dim = c(4L, 6L, 2L, 32L, 32L))
  ft1 <- prithvi_finetune(chips_mt, c(10, 20, 30, 40), model = mini, mode = "pooled", rank = 2L, epochs = 3L, seed = 99L)
  ft2 <- prithvi_finetune(chips_mt, c(10, 20, 30, 40), model = mini, mode = "pooled", rank = 2L, epochs = 3L, seed = 99L)
  expect_equal(predict(ft1, chips_mt[1:2, , , , , drop = FALSE]), predict(ft2, chips_mt[1:2, , , , , drop = FALSE]), tolerance = 1e-6)
  expect_output(print(ft1), "prithvi_finetuned")

  lora_fresh <- prithvi_inject_lora(mini, rank = 2L, blocks = 2L)
  b_before <- as.numeric(lora_fresh$blocks[[2L]]$attn$qkv$lora_B$cpu())
  ft_cloned <- prithvi_finetune(chips_mt, c(10, 20, 30, 40), model = lora_fresh, clone = TRUE, epochs = 3L, seed = 5L)
  b_after <- as.numeric(lora_fresh$blocks[[2L]]$attn$qkv$lora_B$cpu())
  expect_equal(b_before, b_after) # lora_fresh untouched!

  # 3D patch_size = c(2, 16, 16), type = "class", and cross-mode concat guard ([TM-05], [TM-10], [CR-08])
  mini_pt2 <- prithvi_synthetic_encoder(patch_size = c(2L, 16L, 16L), coords_encoding = character(0))
  y_cls_vec <- factor(c("no", "yes", "no", "yes"))
  ft_pt2 <- prithvi_finetune(chips_mt, y_cls_vec, model = mini_pt2, mode = "pooled", rank = 2L, epochs = 3L, seed = 1L)
  p_cls_vec <- predict(ft_pt2, chips_mt[1:2, , , , , drop = FALSE], type = "class")
  expect_s3_class(p_cls_vec, "factor")
  expect_equal(levels(p_cls_vec), c("no", "yes"))

  y_patch_chr <- matrix(c("crop", "tree", "tree", "crop"), nrow = 4L, ncol = 4L, byrow = TRUE)
  ft_patch <- prithvi_finetune(
    chips_mt, y_patch_chr, model = mini, mode = "patches",
    temporal_pooling = "concat", rank = 2L, epochs = 3L, seed = 1L
  )
  p_rasters_cls <- predict(ft_patch, chips_mt[1:2, , , , , drop = FALSE], type = "class")
  expect_equal(length(p_rasters_cls), 2L)
  expect_true(terra::is.factor(p_rasters_cls[[1L]]))
  expect_error(predict(ft_patch, chips_mt[1:2, , , , , drop = FALSE], mode = "pooled"), "Cannot predict")

  # Honest spatial evaluation + single-class binary fold graceful fallback ([GS-05], [TM-02])
  ev <- prithvi_evaluate(X, y_reg, lon = lon, lat = lat, spatial_method = "sloo", buffer_km = 5, v = 3L, epochs = 10L, seed = 7L)
  expect_s3_class(ev, "prithvi_evaluation")
  expect_output(print(ev), "Evaluation Card")

  # Single-class binary training fold emits warning and predicts constant probability without aborting
  lon_cl <- c(rep(-104, 16), rep(-90, 8), rep(-80, 8))
  lat_cl <- c(seq(18, 19.5, length.out = 16), seq(25, 25.7, length.out = 8), seq(30, 30.7, length.out = 8))
  y_deg <- c(rep(0, 16), rep(1, 8), rep(1, 8))
  # Group 1 has all 0s; Groups 2 and 3 have all 1s -> holding out Group 1 leaves only 1s in training!
  grp_deg <- c(rep("G1", 16), rep("G2", 8), rep("G3", 8))
  suppressWarnings(expect_warning(
    ev_deg <- prithvi_evaluate(
      X, y_deg, lon = lon_cl, lat = lat_cl,
      spatial_method = "block_attr", group = grp_deg, v = 3L, epochs = 6L, seed = 1L
    ),
    "single training class"
  ))
  expect_equal(ev_deg$oof_predictions$prithvi_nometa[1:16], rep(1, 16))

  # emb_fullmeta with metadata_mode = "none" fails closed ([TM-02])
  e_nm <- new_prithvi_embeddings(emb_mean = X, metadata_mode = "none")
  expect_error(prithvi_evaluate(e_nm, y_reg, lon = lon, lat = lat, emb_fullmeta = e_nm, v = 3L, epochs = 5L), "metadata_mode")
})
