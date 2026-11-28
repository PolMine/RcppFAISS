test_that("library information", {
  expect_match(faiss_version(), "^\\d+\\.\\d+\\.\\d+$")
  expect_type(faiss_compile_options(), "character")
})

test_that("index factory and info", {
  idx <- faiss_index_factory(8L, "Flat")
  expect_s3_class(idx, "faiss_index")
  info <- faiss_index_info(idx)
  expect_identical(info[["type"]], "IndexFlat")
  expect_identical(info[["d"]], 8L)
  expect_identical(info[["ntotal"]], 0)
  expect_identical(info[["metric"]], "inner_product")
  expect_true(info[["is_trained"]])
  expect_output(print(idx), "IndexFlat")

  expect_identical(faiss_index_info(faiss_index_factory(8L, "Flat", "l2"))[["metric"]], "l2")
  expect_identical(faiss_index_info(faiss_index_factory(8L, "IDMap2,Flat"))[["type"]], "IndexIDMap2")
  ivf <- faiss_index_info(faiss_index_factory(8L, "IVF4,Flat"))
  expect_identical(ivf[["nlist"]], 4)
  expect_identical(ivf[["direct_map"]], "none")
  expect_false(ivf[["is_trained"]])

  expect_error(faiss_index_factory(0L, "Flat"), "positive")
  expect_error(faiss_index_factory(8L, "Flat", "cityblock"), "metric")
  expect_error(faiss_index_factory(8L, "NoSuchIndex"))
  expect_error(faiss_index_info("foo"), "faiss_index")
})

test_that("add vectors, with and without IDs", {
  m <- random_vectors(100, 8)
  idx <- faiss_index_factory(8L, "Flat")
  expect_invisible(faiss_add(idx, m))
  expect_identical(faiss_index_info(idx)[["ntotal"]], 100)

  expect_error(faiss_add(idx, m[, 1:4]), "dimensions")
  m_na <- m; m_na[1, 1] <- NA
  expect_error(faiss_add(idx, m_na), "NA")

  idmap <- faiss_index_factory(8L, "IDMap2,Flat")
  faiss_add(idmap, m, ids = 1001:1100)
  expect_identical(faiss_index_info(idmap)[["ntotal"]], 100)
  expect_error(faiss_add(idmap, m, ids = 1:5), "length")
  expect_error(faiss_add(idmap, m, ids = c(1:99, NA)), "NA")

  ivf <- faiss_index_factory(8L, "IVF4,Flat")
  expect_error(faiss_add(ivf, m), "not trained")

  faiss_reset(idx)
  expect_identical(faiss_index_info(idx)[["ntotal"]], 0)
})

test_that("reconstruct", {
  m <- random_vectors(50, 8)
  idx <- faiss_index_factory(8L, "IDMap2,Flat")
  faiss_add(idx, m, ids = 0:49 * 2L)
  r <- faiss_reconstruct(idx, c(10L, 0L, 3L))
  expect_equal(r[1:2, ], m[c(6, 1), ], tolerance = 1e-6)
  expect_true(all(is.na(r[3, ])))

  idmap <- faiss_index_factory(8L, "IDMap,Flat")
  faiss_add(idmap, m, ids = 0:49)
  expect_error(faiss_reconstruct(idmap, 1L), "IDMap2")

  m2 <- random_vectors(500, 8)
  ivf <- faiss_index_factory(8L, "IVF4,Flat")
  faiss_train(ivf, m2)
  faiss_add(ivf, m2, ids = 1000L + 0:499)
  expect_error(faiss_reconstruct(ivf, 1000L), "direct map")
  faiss_make_direct_map(ivf)
  expect_identical(faiss_index_info(ivf)[["direct_map"]], "hashtable")
  expect_equal(faiss_reconstruct(ivf, 1010L)[1, ], m2[11, ], tolerance = 1e-6)
  expect_error(faiss_make_direct_map(idx), "not an IVF")
})

test_that("write, read, mmap and serialize", {
  m <- random_vectors(500, 8)
  idx <- faiss_index_factory(8L, "IVF4,Flat")
  faiss_train(idx, m)
  faiss_add(idx, m, ids = 0:499)
  ref <- faiss_search(idx, m[1:3, ], k = 5L, nprobe = 4L)

  f <- tempfile(fileext = ".faiss")
  on.exit(unlink(f))
  expect_invisible(faiss_write_index(idx, f))
  expect_identical(faiss_search(faiss_read_index(f), m[1:3, ], k = 5L, nprobe = 4L), ref)
  expect_identical(faiss_search(faiss_read_index(f, mmap = TRUE), m[1:3, ], k = 5L, nprobe = 4L), ref)
  expect_error(faiss_read_index(tempfile()))

  raw <- faiss_serialize_index(idx)
  expect_type(raw, "raw")
  expect_identical(faiss_search(faiss_deserialize_index(raw), m[1:3, ], k = 5L, nprobe = 4L), ref)

  # external pointers do not survive serialization of R objects
  restored <- unserialize(serialize(idx, NULL))
  expect_error(faiss_index_info(restored), "null pointer")
  expect_output(print(restored), "null pointer")
})

test_that("threads", {
  n <- faiss_get_num_threads()
  skip_if(is.na(n))
  expect_identical(faiss_set_num_threads(1L), n)
  expect_identical(faiss_get_num_threads(), 1L)
  faiss_set_num_threads(n)
  expect_error(faiss_set_num_threads(0L), "positive")
})
