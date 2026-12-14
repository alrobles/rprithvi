test_that("terra single/multi-temporal embedding APIs, 6*T alignment, and nodata rules work", {
  skip_if_not(torch::torch_is_installed())

  mini <- prithvi_synthetic_encoder()

  # 1. Single 6-band SpatRaster + automatic 10-band Sentinel-2 subsetting
  r10 <- terra::rast(nrows = 32, ncols = 32, nlyr = 10, vals = runif(32 * 32 * 10, 200, 3000))
  names(r10) <- c("blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22")
  terra::crs(r10) <- "EPSG:32613"
  terra::ext(r10) <- c(500000, 500960, 2100000, 2100960)

  emb_s2 <- prithvi_embed(r10, model = mini, sensor = "sentinel-2-l2a")
  expect_equal(dim(emb_s2), c(1L, 32L))
  expect_equal(emb_s2$num_frames, 1L)

  # 2. Stacked 6*T named SpatRasters ([GS-01]) + multi-frame terra::time() ([GS-04]/[TM-08])
  canon <- c("blue", "green", "red", "nir08", "swir16", "swir22")
  r6_t1 <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = runif(32 * 32 * 6, 300, 2500))
  names(r6_t1) <- canon
  r6_t2_rev <- r6_t1[[rev(seq_len(6L))]] # reversed band order in frame 2!
  terra::crs(r6_t1) <- "EPSG:4326"; terra::ext(r6_t1) <- c(-103.7, -103.6, 19.2, 19.3)
  terra::crs(r6_t2_rev) <- "EPSG:4326"; terra::ext(r6_t2_rev) <- c(-103.7, -103.6, 19.2, 19.3)

  r12_dup <- c(r6_t1, r6_t2_rev)
  terra::time(r12_dup) <- as.Date(c(rep("2024-03-01", 6L), rep("2024-08-15", 6L)))
  prep_12 <- prithvi_prepare_tensor(r12_dup)
  expect_equal(prep_12$num_frames, 2L)
  expect_equal(length(prep_12$inferred_datetime[[1L]]), 2L)
  # Frame 1 and reordered frame 2 have identical channel values!
  expect_equal(
    as.numeric((prep_12$pixels[1L, , 1L, , ] - prep_12$pixels[1L, , 2L, , ])$abs()$max()$item()),
    0,
    tolerance = 1e-6
  )

  # make.unique() .1 names on 12-layer HLS stack also preserve T = 2 (never drop frame 2!)
  r12_uniq <- r12_dup
  names(r12_uniq) <- make.unique(names(r12_uniq))
  expect_equal(prithvi_prepare_tensor(r12_uniq)$num_frames, 2L)

  # 2 x 10-band = 20 and 3 x 10-band = 30 S2 stacks with make.unique names fail closed when num_frames = NULL,
  # and align cleanly when num_frames is explicit ([GS-01])
  s2_20 <- c(r10, r10)
  names(s2_20) <- make.unique(names(s2_20))
  expect_error(prithvi_prepare_tensor(s2_20), "duplicate")
  expect_equal(prithvi_prepare_tensor(s2_20, num_frames = 2L)$num_frames, 2L)
  s2_30 <- c(r10, r10, r10)
  names(s2_30) <- make.unique(names(s2_30))
  expect_error(prithvi_prepare_tensor(s2_30), "duplicate")

  # 3. Auto-detection of attr(x, "multi_temporal") <- TRUE ([GS-03]/[TM-09]) + gsd propagation ([GS-10])
  r6_a <- r6_t1
  r6_b <- r6_t1 * 1.05
  r6_c <- r6_t1 * 0.95
  attr(r6_a, "datetime") <- "2024-02-10"
  attr(r6_b, "datetime") <- "2024-06-15"
  attr(r6_c, "datetime") <- "2024-10-20"
  attr(r6_a, "gsd") <- 20
  stac_seq <- list(r6_a, r6_b, r6_c)
  attr(stac_seq, "multi_temporal") <- TRUE

  emb_auto_mt <- prithvi_embed(stac_seq, model = mini, metadata = "full")
  expect_equal(dim(emb_auto_mt), c(1L, 32L))
  expect_equal(emb_auto_mt$num_frames, 3L)
  expect_equal(emb_auto_mt$gsd, 20)

  # Inter-frame geometry mismatch fails closed ([GS-10])
  r6_bad_ext <- r6_b
  terra::ext(r6_bad_ext) <- c(-100.1, -100.0, 19.2, 19.3)
  expect_error(prithvi_prepare_tensor(list(r6_a, r6_bad_ext), multi_temporal = TRUE), "identical raster geometry")

  # 4. Dense patch rasters: mean vs concat + nested list extent/CRS preservation ([CR-09])
  pr_mean <- prithvi_embed_patches(stac_seq, model = mini, temporal_pooling = "mean")
  expect_equal(c(terra::nrow(pr_mean), terra::ncol(pr_mean), terra::nlyr(pr_mean)), c(2L, 2L, 32L))
  pr_nested <- prithvi_embed_patches(list(list(r6_a, r6_b)), model = mini, temporal_pooling = "concat")
  expect_equal(terra::nlyr(pr_nested), 64L)
  expect_equal(as.vector(terra::ext(pr_nested)), as.vector(terra::ext(r6_a)))

  # Temporary eval() guard restores training state ([TM-11])
  mini$train(TRUE)
  on.exit(mini$eval(), add = TRUE)
  emb_tr_guard <- prithvi_embed(r6_a, model = mini)
  expect_true(isTRUE(mini$training))
  mini$eval()

  # 5. Fail-closed on NA & exact nodata_mask semantics ([GS-02]/[CR-12])
  r_na <- r6_a
  v <- terra::values(r_na)
  v[1L, 1L] <- NA_real_
  v[2L, 1L] <- 0.0 # valid 0 dark-water pixel on harmonized HLS scale
  terra::values(r_na) <- v
  expect_error(prithvi_prepare_tensor(r_na, na_action = "error"), "missing")

  # On harmonized sentinel-2-l2a (input_scale = "hls", zero_is_nodata = FALSE), NA -> 1e-4 but 0 is NOT masked!
  prep_s2_hls <- prithvi_prepare_tensor(r_na, sensor = "sentinel-2-l2a", input_scale = "hls", na_action = "prithvi_nodata")
  expect_equal(as.numeric(prep_s2_hls$pixels[1L, 1L, 1L, 1L, 1L]$item()), 1e-4, tolerance = 1e-7)
  expect_equal(as.numeric(prep_s2_hls$pixels[1L, 1L, 1L, 1L, 2L]$item()), (0 - 1087) / 2248, tolerance = 1e-6)

  # On raw_dn landsat-c2l2-sr, raw 0 IS sensor nodata and is masked to 1e-4 before 0.275 * DN - 2000!
  r_ls_raw <- r6_a
  v_ls <- matrix(10000, nrow = 32 * 32, ncol = 6)
  v_ls[1L, 1L] <- 0
  terra::values(r_ls_raw) <- v_ls
  prep_ls_raw <- prithvi_prepare_tensor(r_ls_raw, sensor = "landsat-c2l2-sr", input_scale = "raw_dn", na_action = "prithvi_nodata")
  expect_equal(as.numeric(prep_ls_raw$pixels[1L, 1L, 1L, 1L, 1L]$item()), 1e-4, tolerance = 1e-7)
})
