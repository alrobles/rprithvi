test_that("prithvi_sensors and prithvi_sensor_spec return valid 6-band HLS specs", {
  tbl <- prithvi_sensors()
  expect_s3_class(tbl, "data.frame")
  expect_true(all(c("hls2-s30", "hls2-l30", "sentinel-2-l2a", "landsat-c2l2-sr") %in% tbl$sensor))
  expect_true(all(tbl$n_bands == 6L))
  expect_true(all(tbl$gsd == 30))

  s30 <- prithvi_sensor_spec("hls2-s30")
  expect_equal(s30$band_names, c("blue", "green", "red", "nir08", "swir16", "swir22"))
  expect_equal(s30$stac_assets, c("B02", "B03", "B04", "B8A", "B11", "B12"))
  expect_equal(unname(s30$mean), c(1087, 1342, 1433, 2734, 1958, 1363))
  expect_equal(unname(s30$std), c(2248, 2179, 2178, 1850, 1242, 1049))
  expect_equal(s30$rgb_indices, c(3L, 2L, 1L))

  l30 <- prithvi_sensor_spec("hls2-l30")
  expect_equal(l30$stac_assets, c("B02", "B03", "B04", "B05", "B06", "B07"))

  expect_error(prithvi_sensor_spec("unknown-sensor"), "Unknown sensor")
  expect_error(prithvi_sensor_spec(""), "non-empty")
  expect_error(prithvi_sensor_spec(NA_character_), "non-empty")
})
