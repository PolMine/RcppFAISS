test_that("exhaustive search equals brute force", {
  m <- random_vectors(1000, 16)
  ids <- 0:999
  idx <- faiss_index_factory(16L, "IDMap2,Flat")
  faiss_add(idx, m, ids = ids)

  res <- faiss_search(idx, m[1:3, ], k = 10L)
  expect_identical(dim(res$labels), c(3L, 10L))
  expect_type(res$labels, "integer")
  for (i in 1:3){
    bf <- brute_force(m, ids, m[i, ], 10L)
    expect_identical(res$labels[i, ], bf$labels)
    expect_equal(res$distances[i, ], bf$distances, tolerance = 1e-5)
  }
  # a vector is its own nearest neighbour
  expect_identical(res$labels[, 1], 0:2)

  # vector as single query
  expect_identical(faiss_search(idx, m[1, ], k = 10L)$labels[1, ], res$labels[1, ])

  expect_error(faiss_search(idx, m[1, 1:4], k = 10L), "dimensions")
  expect_error(faiss_search(idx, m[1, ], k = 0L), "positive")
})

test_that("search restricted to IDs", {
  m <- random_vectors(1000, 16)
  ids <- 0:999
  subset <- seq(1L, 999L, by = 3L)
  q <- m[1, ]
  bf <- brute_force(m[subset + 1L, ], subset, q, 10L)

  # Flat via IDMap
  idx <- faiss_index_factory(16L, "IDMap,Flat")
  faiss_add(idx, m, ids = ids)
  res <- faiss_search(idx, q, k = 10L, ids = subset)
  expect_identical(res$labels[1, ], bf$labels)
  expect_true(all(res$labels %in% subset))

  # IDMap wrapping a transform: selector needs translation at nested levels
  pt <- faiss_index_factory(16L, "IDMap,RR16,Flat")
  faiss_train(pt, m)
  faiss_add(pt, m, ids = ids + 5000L)
  res_pt <- faiss_search(pt, q, k = 10L, ids = subset + 5000L)
  expect_identical(res_pt$labels[1, ], bf$labels + 5000L)

  # IVF: exhaustive with nprobe = nlist
  ivf <- faiss_index_factory(16L, "IVF8,Flat")
  faiss_train(ivf, m)
  faiss_add(ivf, m, ids = ids)
  res_ivf <- faiss_search(ivf, q, k = 10L, ids = subset, nprobe = 8L)
  expect_identical(res_ivf$labels[1, ], bf$labels)
  expect_equal(res_ivf$distances[1, ], bf$distances, tolerance = 1e-5)

  # nprobe applies to this search only
  expect_identical(faiss_index_info(ivf)[["nprobe"]], 1)

  # fewer hits than k: NA
  res_small <- faiss_search(idx, q, k = 5L, ids = c(3L, 7L))
  expect_identical(sort(res_small$labels[1, 1:2]), c(3L, 7L))
  expect_true(all(is.na(res_small$labels[1, 3:5])))
  expect_true(all(is.na(res_small$distances[1, 3:5])))

  # empty subset
  expect_true(all(is.na(faiss_search(idx, q, k = 3L, ids = integer())$labels)))
})

test_that("search parameters of index types", {
  m <- random_vectors(2000, 16)
  q <- m[1:5, ]

  hnsw <- faiss_index_factory(16L, "HNSW16")
  faiss_add(hnsw, m)
  expect_identical(faiss_search(hnsw, q, k = 1L, efSearch = 64L)$labels[, 1], 0:4)
  expect_warning(faiss_search(hnsw, q, k = 1L, nprobe = 4L), "not an IVF")

  pq <- faiss_index_factory(16L, "IVF8,PQ4x4,RFlat")
  faiss_train(pq, m)
  faiss_add(pq, m)
  res <- faiss_search(pq, q, k = 3L, nprobe = 8L, k_factor = 20)
  expect_identical(res$labels[, 1], 0:4)
  # exact rescoring: self-similarity is 1
  expect_equal(res$distances[, 1], rep(1, 5), tolerance = 1e-5)

  flat <- faiss_index_factory(16L, "Flat")
  faiss_add(flat, m)
  expect_warning(faiss_search(flat, q, k = 1L, efSearch = 10L), "not an HNSW")
  expect_warning(faiss_search(flat, q, k = 1L, k_factor = 2), "refinement")
  expect_error(faiss_search(flat, q, k = 1L, nprobe = 0L), "positive")
})

test_that("L2 metric and large IDs", {
  m <- random_vectors(100, 4)
  idx <- faiss_index_factory(4L, "IDMap,Flat", metric = "l2")
  big <- 2^40 + 0:99
  faiss_add(idx, m, ids = big)
  res <- faiss_search(idx, m[1, ], k = 2L)
  expect_type(res$labels, "double")
  expect_identical(res$labels[1, 1], 2^40)
  expect_equal(res$distances[1, 1], 0, tolerance = 1e-6)
})
