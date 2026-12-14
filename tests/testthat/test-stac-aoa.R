test_that("STAC utilities and Meyer-Pebesma AOA diagnostics validate inputs cleanly", {
  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
  on.exit({
    if (has_seed) {
      assign(".Random.seed", old_seed, envir = globalenv())
    } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      rm(".Random.seed", envir = globalenv())
    }
  }, add = TRUE)

  expect_equal(prithvi_utm_epsg(c(-103.6583, 151.2093), c(19.2431, -33.8688)), c(32613L, 32756L))
  expect_error(prithvi_utm_epsg(0, 86), "[-80, 84]")
  expect_error(prithvi_utm_epsg(190, 10), "abs")

  am <- prithvi_stac_asset_map("hls2-s30")
  expect_equal(am$collection, "hls2-s30")
  expect_equal(length(am$assets), 6L)
  expect_error(prithvi_stac_asset_map("bad"), "Unsupported")

  # Seed preservation in prithvi_spatial_folds
  set.seed(123)
  before <- .Random.seed
  lon <- runif(30, -105, -95)
  lat <- runif(30, 15, 25)
  set.seed(123)
  ref_draw <- runif(1)
  set.seed(123)
  folds <- prithvi_spatial_folds(lon, lat, k = 4L, seed = 99L)
  after_draw <- runif(1)
  expect_equal(ref_draw, after_draw)
  expect_equal(length(folds), 30L)
  expect_equal(sort(unique(folds)), 1:4)

  # Antimeridian chord equivalence (-180 == +180)
  cc <- prithvi_chord_coords(c(-180, 180, 0), c(10, 10, 90))
  expect_equal(cc[1L, ], cc[2L, ], tolerance = 1e-12)
  expect_equal(unname(cc[3L, ]), c(0, 0, 1), tolerance = 1e-12)

  # Cosine similarity & AOA
  set.seed(7)
  X_tr <- matrix(rnorm(60 * 8), nrow = 60, ncol = 8)
  X_new <- rbind(X_tr[1:5, ], matrix(rnorm(3 * 8, mean = 12), nrow = 3, ncol = 8))
  sim <- prithvi_cosine_similarity(X_tr, query_idx = 1L)
  expect_equal(sim[1L], 1, tolerance = 1e-12)

  aoa <- prithvi_aoa(X_tr, X_new, k_folds = 5L)
  expect_s3_class(aoa, "prithvi_aoa")
  expect_true(all(aoa$aoa[1:5]))
  expect_true(all(!aoa$aoa[6:8]))
  expect_output(print(aoa), "Area of Applicability")

  # Reject >= 3D arrays in AOA / cosine similarity ([CR-01]/[GS-11])
  expect_error(prithvi_aoa(array(1, dim = c(10L, 4L, 2L))), "2D matrix")
  expect_error(prithvi_spatial_folds(lon, lat, k = 4L, seed = factor("1")), "32-bit whole integer")
})

test_that("pure-R STAC harmonization and spatial evaluation utilities obey invariants offline", {
  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
  on.exit({
    if (has_seed) {
      assign(".Random.seed", old_seed, envir = globalenv())
    } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      rm(".Random.seed", envir = globalenv())
    }
  }, add = TRUE)

  # STAC radiometric harmonization ([GS-02]):
  # 1. Sentinel-2 PB >= 04.00 on Planetary Computer subtracts 1000
  r_s2 <- terra::rast(nrows = 2, ncols = 2, nlyr = 6, vals = rep(2500, 24))
  r_pb4 <- rprithvi:::.prithvi_harmonize_stac_stack(
    r_s2, "sentinel-2-l2a", feat_properties = list("s2:processing_baseline" = "04.00")
  )
  expect_equal(as.numeric(terra::values(r_pb4)[1L, 1L]), 1500)

  # 2. Earth Search v1 (pre-applied offset) and pre-2022 PB 03.01 are NOT shifted
  r_es <- rprithvi:::.prithvi_harmonize_stac_stack(
    r_s2, "sentinel-2-l2a",
    feat_properties = list("s2:processing_baseline" = "04.00", "earthsearch:boa_offset_applied" = TRUE)
  )
  expect_equal(as.numeric(terra::values(r_es)[1L, 1L]), 2500)
  r_pb3 <- rprithvi:::.prithvi_harmonize_stac_stack(
    r_s2, "sentinel-2-l2a", feat_properties = list("s2:processing_baseline" = "03.01")
  )
  expect_equal(as.numeric(terra::values(r_pb3)[1L, 1L]), 2500)

  # 3. Landsat Collection-2 Level-2 SR: 0.275 * DN - 2000 (DN 10000 -> 750)
  r_ls <- terra::rast(nrows = 2, ncols = 2, nlyr = 6, vals = rep(10000, 24))
  r_ls_h <- rprithvi:::.prithvi_harmonize_stac_stack(r_ls, "landsat-c2l2-sr")
  expect_equal(as.numeric(terra::values(r_ls_h)[1L, 1L]), 750, tolerance = 1e-6)

  # Missing id_col fails closed in prithvi_fetch_chips ([GS-09])
  pts_df <- data.frame(lon = c(-103.6, -100.1), lat = c(19.2, 20.1))
  expect_error(prithvi_fetch_chips(pts_df, id_col = "missing_id"), "not a column")

  # Pure-R spatial CV splits, Moran's I, conformal UQ, and Hill diversity ([GS-07], [CR-05], [CR-08])
  set.seed(11)
  lon <- runif(30, -104, -100)
  lat <- runif(30, 18, 22)
  for (mth in c("cluster", "grid", "sloo", "random")) {
    sp <- prithvi_spatial_cv_splits(lon, lat, method = mth, v = 3L, buffer_km = 1)
    expect_s3_class(sp, "prithvi_cv_splits")
    expect_output(print(sp), "prithvi_cv_splits")
  }
  sp_blk <- prithvi_spatial_cv_splits(lon, lat, method = "block_attr", v = 3L, group = rep(1:3, each = 10L))
  expect_equal(length(sp_blk), 3L)
  expect_error(prithvi_spatial_cv_splits(c(200, lon[-1]), lat), "[-180, 180]")
  expect_error(prithvi_spatial_cv_splits(lon, lat, method = "grid", grid_nx = -1L), "whole integer")

  mi <- prithvi_moran_i(rnorm(30), lon, lat, k = 4L, n_perm = 19L)
  expect_true(is.finite(mi$moran_i))
  expect_error(prithvi_moran_i(rnorm(30), c(200, lon[-1]), lat), "[-180, 180]")
  expect_error(prithvi_moran_i(rnorm(30), lon, lat, k = 0L), "whole integer")

  y_cal <- seq(10, 39)
  oof_cal <- y_cal + rep(c(-1, 1), 15)
  cf <- prithvi_conformal(oof_cal, y_cal, level = 0.90, new_pred = c(15, 25))
  expect_output(print(cf), "prithvi_conformal")
  # Partial local args fail closed ([GS-07]/[CR-11])
  expect_error(
    prithvi_conformal(oof_cal, y_cal, new_pred = c(15, 25), local_k = 10L),
    "all three"
  )
  expect_error(
    prithvi_conformal(
      oof_cal, y_cal, new_pred = c(15, 25), local_k = 10L,
      coords_cal = cbind(rep(250, 30), lat), coords_new = cbind(lon[1:2], lat[1:2])
    ),
    "within \\[-180, 180\\]"
  )

  gd <- prithvi_geo_diversity(rep(c("dry", "wet"), c(10L, 10L)))
  expect_output(print(gd), "prithvi_geo_diversity")
  expect_equal(gd$evenness_ratio, 1, tolerance = 1e-12)
})
