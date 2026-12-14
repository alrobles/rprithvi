test_that("Fleet-16 pure-R regression invariants hold offline", {
  # [GAMMA-03-04] Norway (32V) and Svalbard (31X-37X) UTM zone exceptions
  expect_equal(prithvi_utm_epsg(5.32, 60.39), 32632L) # Bergen, Norway -> 32V
  expect_equal(prithvi_utm_epsg(15.63, 78.22), 32633L) # Longyearbyen, Svalbard -> 33X

  # [ALPHA-02-03] Sentinel-2 harmonization when s2:processing_baseline is missing
  r_s2 <- terra::rast(nrows = 2, ncols = 2, nlyr = 6, vals = rep(2500, 24))
  r_post22 <- rprithvi:::.prithvi_harmonize_stac_stack(
    r_s2, "sentinel-2-l2a", feat_properties = list(datetime = "2024-06-15T17:00:00Z")
  )
  expect_equal(as.numeric(terra::values(r_post22)[1L, 1L]), 1500)
  r_pre22 <- rprithvi:::.prithvi_harmonize_stac_stack(
    r_s2, "sentinel-2-l2a", feat_properties = list(datetime = "2021-06-15T17:00:00Z")
  )
  expect_equal(as.numeric(terra::values(r_pre22)[1L, 1L]), 2500)

  # [ALPHA-02-09] Duplicate or NA ids in prithvi_fetch_chips fail closed before network I/O
  pts_dup <- data.frame(id = c("a", "a"), lon = c(-103.6, -100.1), lat = c(19.2, 20.1))
  expect_error(prithvi_fetch_chips(pts_dup, id_col = "id"), "unique")

  # [GAMMA-04-03] NA ids rejected in new_prithvi_embeddings
  expect_error(
    new_prithvi_embeddings(emb_mean = matrix(1:4, nrow = 2), ids = c("s1", NA_character_)),
    "NA"
  )

  # [GAMMA-02-04] / [GAMMA-03-01] Hill diversity ^q D stays finite at large q = 500
  gd_hi <- prithvi_geo_diversity(rep(paste0("s", 1:10), each = 5L), q = c(0, 1, 2, 200, 500))
  expect_true(all(is.finite(gd_hi$hill$hill_d)))
  expect_equal(gd_hi$hill$hill_d[5L], 10, tolerance = 1e-8)

  # [GAMMA-02-01] Finite-sample conformal quantile fails closed when n or local_k is too small
  expect_error(prithvi_conformal(1:5, 1:5 + 0.1, level = 0.90), "too small")
  lon <- seq(-104, -101, length.out = 20)
  lat <- seq(18, 21, length.out = 20)
  expect_error(
    prithvi_conformal(
      1:20, 1:20 + 0.2, level = 0.90, new_pred = c(5, 10),
      coords_cal = cbind(lon, lat), coords_new = cbind(lon[1:2], lat[1:2]),
      local_k = 6L
    ),
    "local_k"
  )
  cf_ok <- prithvi_conformal(
    1:20, 1:20 + 0.2, level = 0.90, new_pred = c(5, 10),
    coords_cal = cbind(lon, lat), coords_new = cbind(lon[1:2], lat[1:2]),
    local_k = 10L
  )
  expect_equal(nrow(cf_ok$predictions), 2L)

  # [GAMMA-02-02] / [GAMMA-03-03] Moran's I constant residuals with n_perm = 0 and k >= n - 1
  mi_np0 <- prithvi_moran_i(rep(5, 10), lon[1:10], lat[1:10], k = 3L, n_perm = 0L)
  expect_true(is.na(mi_np0$p_value))
  expect_warning(
    mi_deg <- prithvi_moran_i(1:6, lon[1:6], lat[1:6], k = 5L, n_perm = 19L),
    "undefined"
  )
  expect_true(is.na(mi_deg$p_value))
})

test_that("Fleet-16 LibTorch regression invariants hold offline", {
  skip_if_not(torch::torch_is_installed())

  # [MAIN-01-01] Sub-second Dec 31 timestamp never rounds up to Jan 1
  meta_nye <- prithvi_encode_metadata(
    batch_size = 1L, num_frames = 1L,
    datetime = "2024-12-31T23:59:59.9999999Z",
    lonlat = c(-103.65, 19.24),
    metadata = "full"
  )
  tc_nye <- as.numeric(meta_nye$temporal_coords$cpu())
  expect_equal(tc_nye, c(2024, 366))

  # [MAIN-01-02] Coordinate encoders require embed_dim divisible by 4
  expect_error(prithvi_temporal_encoder(embed_dim = 6L), "multiple of")
  expect_error(prithvi_location_encoder(embed_dim = 6L), "multiple of")

  # [MAIN-01-03] Ambiguous lonlat matrix column names fail closed
  m_amb <- matrix(c(-103.6, 19.2), nrow = 1L)
  colnames(m_amb) <- c("lat", "unknown")
  expect_error(
    prithvi_encode_metadata(1L, 1L, lonlat = m_amb, metadata = "location"),
    "ambiguous"
  )

  # [ALPHA-01-04] NaN in numeric array fails closed even under na_action = "prithvi_nodata"
  arr_nan <- array(500, dim = c(6L, 16L, 16L))
  arr_nan[1L, 1L, 1L] <- NaN
  expect_error(prithvi_prepare_tensor(arr_nan, na_action = "prithvi_nodata"), "NaN")

  # [ALPHA-02-10] Harmonized STAC raster rejects input_scale = "raw_dn"
  r_h <- terra::rast(nrows = 16, ncols = 16, nlyr = 6, vals = 1200)
  attr(r_h, "radiometry") <- "hls_0_10000"
  expect_error(prithvi_prepare_tensor(r_h, sensor = "landsat-c2l2-sr", input_scale = "raw_dn"), "already harmonized")

  # [ALPHA-04-03] verify_sha256 = FALSE (NA weights_sha256) + [GAMMA-04-02] named list id propagation
  mini <- prithvi_synthetic_encoder()
  attr(mini, "weights_sha256") <- NA_character_
  r1 <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = 800)
  r2 <- terra::rast(nrows = 32, ncols = 32, nlyr = 6, vals = 900)
  emb_named <- prithvi_embed(list(site_alpha = r1, site_beta = r2), model = mini)
  expect_equal(emb_named$ids, c("site_alpha", "site_beta"))
  expect_true(is.na(emb_named$weights_sha256))

  # [MAIN-02-01] Truncated .safetensors file fails closed
  tmp_st <- tempfile(fileext = ".safetensors")
  on.exit(unlink(tmp_st, force = TRUE), add = TRUE)
  sd_mini <- mini$state_dict()
  safetensors::safe_save_file(sd_mini, tmp_st)
  raw_bytes <- readBin(tmp_st, "raw", file.info(tmp_st)$size)
  writeBin(raw_bytes[seq_len(length(raw_bytes) - 16L)], tmp_st)
  expect_error(
    prithvi_load_encoder(tmp_st, num_heads = 4L, img_size = 32L, device = "cpu"),
    "byte-length mismatch"
  )

  # [GAMMA-01-03] Single-class logical binary target fails closed; [GAMMA-01-06] 1D vector predict works
  X_p <- matrix(seq(-1, 1, length.out = 20 * 8), nrow = 20, ncol = 8)
  expect_error(prithvi_probe(X_p, rep(TRUE, 20), task = "binary"), "both")
  fit1 <- prithvi_probe(X_p, X_p[, 1L] * 2, epochs = 10L, seed = 1L)
  expect_length(predict(fit1, X_p[1L, ]), 1L)

  # [GAMMA-04-01] Multi-layer target SpatRaster in prithvi_finetune(mode = "patches") fails closed
  chips2 <- array(700, dim = c(2L, 6L, 1L, 32L, 32L))
  y_multi <- terra::rast(nrows = 2, ncols = 2, nlyr = 2, vals = 1)
  expect_error(
    prithvi_finetune(chips2, list(y_multi, y_multi), model = mini, mode = "patches", epochs = 1L),
    "exactly 1 layer"
  )
})
