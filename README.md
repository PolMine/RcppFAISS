# RcppFAISS

'Rcpp' bindings for [FAISS](https://github.com/facebookresearch/faiss), a library for efficient
similarity search of dense vectors. The package exposes the functionality needed for semantic
search with embeddings in [polmineR](https://github.com/PolMine/polmineR): creating, training,
reading and writing indexes, adding vectors with IDs (e.g. struc numbers of corpus regions), and
k-nearest-neighbour search restricted to subsets of IDs (e.g. the regions of a subcorpus).

FAISS is not included in the package: RcppFAISS is compiled against an installation of FAISS.

## Installation

Install FAISS first.

**macOS.** R for macOS ships its own OpenMP runtime (`libomp`), which packages such as data.table
(and hence polmineR) use. FAISS from Homebrew links Homebrew's `libomp`, and R aborts with
`OMP: Error #15` when two OpenMP runtimes are loaded in one session. Build FAISS against the
OpenMP runtime of R (and Apple's Accelerate framework for BLAS) with the script included in the
package (requires the Xcode command line tools and `brew install cmake`):

```sh
sh tools/build-faiss-macos.sh            # installs to ~/.local/faiss
```

`configure` finds FAISS in `~/.local/faiss` automatically, and warns if the FAISS it uses links an
OpenMP runtime different from R's. Rebuild FAISS after upgrading R to a new minor version.

**Linux.** Build FAISS from source (see
<https://github.com/facebookresearch/faiss/blob/main/INSTALL.md>) or use conda
(`conda install -c conda-forge libfaiss`). R packages and FAISS usually share the system's GNU
OpenMP runtime (`libgomp`).

The `configure` script looks for FAISS in this order: environment variables `FAISS_CPPFLAGS` and
`FAISS_LIBS`, `FAISS_HOME` (installation prefix with `include/` and `lib/`), `pkg-config`,
`~/.local/faiss`, Homebrew, `CONDA_PREFIX`, `/usr/local`, `/usr`.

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

On macOS, the package links the OpenMP runtime that libfaiss links (by full path, since R's library
directory precedes others when linking). The test `tests/testthat/test-openmp.R` uses OpenMP of
data.table and FAISS in one session and aborts if the runtimes differ.
