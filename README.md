# RcppFAISS

'Rcpp' bindings for [FAISS](https://github.com/facebookresearch/faiss), a library for efficient
similarity search of dense vectors. The package exposes the functionality needed for semantic
search with embeddings in [polmineR](https://github.com/PolMine/polmineR): creating, training,
reading and writing indexes, adding vectors with IDs (e.g. struc numbers of corpus regions), and
k-nearest-neighbour search restricted to subsets of IDs (e.g. the regions of a subcorpus).

FAISS is not included in the package: RcppFAISS is compiled against an installation of FAISS.

## Installation

Install FAISS first:

- macOS: `brew install faiss`
- conda: `conda install -c conda-forge libfaiss`
- Linux: build from source, see <https://github.com/facebookresearch/faiss/blob/main/INSTALL.md>

The `configure` script looks for FAISS in this order: environment variables `FAISS_CPPFLAGS` and
`FAISS_LIBS`, `FAISS_HOME` (installation prefix with `include/` and `lib/`), `pkg-config`,
Homebrew, `CONDA_PREFIX`, `/usr/local`, `/usr`.

```r
remotes::install_github("PolMine/RcppFAISS")
```

Windows is not yet supported.

## Usage

```r
library(RcppFAISS)

m <- matrix(rnorm(10000 * 64), ncol = 64)
m <- m / sqrt(rowSums(m^2)) # L2-normalize: inner product = cosine similarity

idx <- faiss_index_factory(64L, "IVF64,Flat", metric = "inner_product")
faiss_train(idx, m)
faiss_add(idx, m, ids = 0:9999)

faiss_search(idx, m[1, ], k = 5L, nprobe = 8L)              # whole index
faiss_search(idx, m[1, ], k = 5L, ids = 0:999, nprobe = 64L) # subset of IDs

faiss_write_index(idx, "regions.faiss")
idx <- faiss_read_index("regions.faiss", mmap = TRUE)
```

## Design

All wrapper code and its documentation live in the C++ files in `src/` (roxygen comments are
transferred by `Rcpp::compileAttributes()`). Indexes are external pointers of class `faiss_index`
that are freed by the garbage collector; they do not survive saving an R session, use
`faiss_write_index()` or `faiss_serialize_index()` instead.

On macOS, the package links the OpenMP runtime that libfaiss uses (rather than the libomp shipped
with R), since two OpenMP runtimes in one process abort it.
