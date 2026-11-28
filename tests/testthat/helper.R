normalize <- function(m) m / sqrt(rowSums(m^2))

random_vectors <- function(n, d, seed = 1L){
  set.seed(seed)
  normalize(matrix(rnorm(n * d), ncol = d))
}

# exact top-k by inner product, for comparison
brute_force <- function(m, ids, q, k){
  sim <- as.vector(m %*% q)
  o <- order(-sim)[seq_len(k)]
  list(labels = ids[o], distances = sim[o])
}
