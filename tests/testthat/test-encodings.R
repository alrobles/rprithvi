test_that("1D and 3D Prithvi sinusoidal positional encodings obey exact invariants", {
  skip_if_not(torch::torch_is_installed())

  pe1 <- posemb_sincos_1d_prithvi(c(0, 1, 2), embed_dim = 16L)
  expect_equal(as.integer(pe1$shape), c(3L, 16L))
  # At pos = 0, sin = 0 (cols 1..8) and cos = 1 (cols 9..16)
  row0 <- as.numeric(pe1[1L, ]$cpu())
  expect_equal(row0[1:8], rep(0, 8), tolerance = 1e-7)
  expect_equal(row0[9:16], rep(1, 8), tolerance = 1e-7)

  # Verify denominator is (embed_dim / 2) = 8, NOT 7
  expected_sin1_k1 <- sin(1.0 / (10000 ^ (1.0 / 8.0)))
  expect_equal(as.numeric(pe1[2L, 2L]$item()), expected_sin1_k1, tolerance = 1e-6)

  pe3 <- posemb_sincos_3d(c(2L, 3L, 4L), embed_dim = 32L, add_cls_token = TRUE)
  expect_equal(as.integer(pe3$shape), c(1L, 1L + 24L, 32L))
  expect_equal(max(abs(as.numeric(pe3[1L, 1L, ]$cpu()))), 0)

  pe_interp <- prithvi_interpolate_pos_encoding(c(2L, 4L, 4L), base_hw = 2L, embed_dim = 32L)
  expect_equal(as.integer(pe_interp$shape), c(1L, 1L + 32L, 32L))
  expect_equal(max(abs(as.numeric(pe_interp[1L, 1L, ]$cpu()))), 0)

  expect_error(posemb_sincos_1d_prithvi(c(1, NA), embed_dim = 16L), "must not contain")
  expect_error(posemb_sincos_3d(c(1L, 2L, 2L), embed_dim = 24L), "multiple of 16")

  # float16 input does not overflow 10000^omega ([TM-07])
  pos_f16 <- torch::torch_tensor(c(0, 15, 2024), dtype = torch::torch_half())
  pe_f16 <- posemb_sincos_1d_prithvi(pos_f16, embed_dim = 32L)
  expect_true(pe_f16$dtype == torch::torch_half())
  expect_true(as.logical(torch::torch_isfinite(pe_f16)$all()$item()))
})

test_that("Temporal, Location, and metadata encoders swap [lon, lat] -> [lat, lon] and handle modes", {
  skip_if_not(torch::torch_is_installed())

  m_none <- prithvi_encode_metadata(2L, num_frames = 3L, metadata = "none")
  expect_null(m_none$temporal_coords)
  expect_null(m_none$location_coords)

  m_full <- prithvi_encode_metadata(
    batch_size = 2L,
    num_frames = 2L,
    datetime = c("2024-01-15T17:30:00Z", "2024-07-04T17:30:00-05:00"),
    lonlat = c(-103.65, 19.24),
    metadata = "full"
  )
  expect_equal(as.integer(m_full$temporal_coords$shape), c(2L, 2L, 2L))
  expect_equal(as.integer(m_full$location_coords$shape), c(2L, 2L))
  # Column 1 MUST be lat (19.24), Column 2 MUST be lon (-103.65)
  lc_mat <- as.matrix(m_full$location_coords$cpu())
  expect_equal(lc_mat[1L, 1L], 19.24, tolerance = 1e-5)
  expect_equal(lc_mat[1L, 2L], -103.65, tolerance = 1e-5)

  te <- prithvi_temporal_encoder(embed_dim = 32L, trainable_scale = TRUE)
  le <- prithvi_location_encoder(embed_dim = 32L, trainable_scale = TRUE)
  expect_equal(as.integer(te(m_full$temporal_coords, tokens_per_frame = 4L)$shape), c(2L, 8L, 32L))
  expect_equal(as.integer(le(m_full$location_coords)$shape), c(2L, 1L, 32L))

  expect_error(prithvi_encode_metadata(1L, metadata = "full", lonlat = c(0, 0)), "datetime")
  expect_error(prithvi_encode_metadata(1L, metadata = "location", lonlat = c(200, 10)), "within")
})
