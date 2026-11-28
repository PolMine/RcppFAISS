test_that("FAISS and data.table share the OpenMP runtime", {
  # With two OpenMP runtimes in one process (e.g. FAISS from Homebrew with
  # libomp from Homebrew, data.table with libomp of R on macOS), the process
  # aborts as soon as both are initialized.
  skip_if_not_installed("data.table")
  dt <- data.table::data.table(x = runif(1e5))
  data.table::setDTthreads(2L)
  # OpenMP-parallel functions of data.table initialize its OpenMP runtime
  expect_length(data.table::frollmean(dt[["x"]], 10L), 1e5)
  data.table::setorderv(dt, "x")

  m <- random_vectors(5000, 16)
  idx <- faiss_index_factory(16L, "IVF16,Flat")
  faiss_train(idx, m) # k-means with OpenMP
  faiss_add(idx, m)
  expect_identical(faiss_search(idx, m[1:3, ], k = 1L, nprobe = 16L)$labels[, 1], 0:2)
})
