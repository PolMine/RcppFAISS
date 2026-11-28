#include "rcppfaiss.h"

#include <faiss/utils/utils.h>
#include <cmath>
#include <limits>

#ifdef RCPPFAISS_OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

namespace rcppfaiss {

SEXP wrap_index(faiss::Index* index) {
  XPtr<faiss::Index> ptr(index, true);
  ptr.attr("class") = "faiss_index";
  return ptr;
}

faiss::Index* get_index(SEXP x) {
  if (TYPEOF(x) != EXTPTRSXP || !Rf_inherits(x, "faiss_index"))
    stop("argument 'index' needs to be a 'faiss_index' object");
  faiss::Index* index = static_cast<faiss::Index*>(R_ExternalPtrAddr(x));
  if (index == nullptr)
    stop(
      "invalid 'faiss_index' (null pointer): the index cannot be restored "
      "from a saved R session, use faiss_read_index() or "
      "faiss_deserialize_index()"
    );
  return index;
}

std::vector<float> as_float_rows(SEXP x, int d, faiss::idx_t& n) {
  if (!Rf_isNumeric(x) || Rf_isFactor(x))
    stop("vectors need to be a numeric matrix (or a numeric vector)");
  NumericVector v(x);  // coerces integer to double
  int nrow, ncol;
  if (Rf_isMatrix(x)) {
    nrow = Rf_nrows(x);
    ncol = Rf_ncols(x);
  } else {
    nrow = 1;
    ncol = v.size();
  }
  if (ncol != d)
    stop("vectors have %d dimensions, index has %d dimensions", ncol, d);
  n = nrow;
  std::vector<float> out(static_cast<size_t>(nrow) * ncol);
  const double* src = v.begin();
  for (int j = 0; j < ncol; j++) {
    const double* col = src + static_cast<size_t>(j) * nrow;
    for (int i = 0; i < nrow; i++) {
      double value = col[i];
      if (!std::isfinite(value))
        stop("vectors must not contain NA, NaN or infinite values");
      out[static_cast<size_t>(i) * ncol + j] = static_cast<float>(value);
    }
  }
  return out;
}

std::vector<faiss::idx_t> as_ids(SEXP x) {
  std::vector<faiss::idx_t> ids;
  if (TYPEOF(x) == INTSXP) {
    IntegerVector v(x);
    ids.reserve(v.size());
    for (int value : v) {
      if (value == NA_INTEGER) stop("IDs must not be NA");
      ids.push_back(static_cast<faiss::idx_t>(value));
    }
  } else if (TYPEOF(x) == REALSXP) {
    NumericVector v(x);
    ids.reserve(v.size());
    for (double value : v) {
      if (!std::isfinite(value) || value != std::floor(value))
        stop("IDs need to be whole numbers (and must not be NA)");
      ids.push_back(static_cast<faiss::idx_t>(value));
    }
  } else {
    stop("IDs need to be an integer or numeric vector");
  }
  return ids;
}

std::string metric_name(faiss::MetricType metric) {
  switch (metric) {
  case faiss::METRIC_INNER_PRODUCT: return "inner_product";
  case faiss::METRIC_L2: return "l2";
  case faiss::METRIC_L1: return "l1";
  case faiss::METRIC_Linf: return "linf";
  default: return "other";
  }
}

}  // namespace rcppfaiss


//' Information on the FAISS library
//'
//' `faiss_version()` returns the version of the FAISS library the package has
//' been compiled against. `faiss_compile_options()` returns the options used
//' to compile the FAISS library (e.g. which SIMD instructions it uses).
//'
//' @return A length-one `character` vector.
//' @export
//' @examples
//' faiss_version()
//' faiss_compile_options()
// [[Rcpp::export]]
std::string faiss_version() {
  return std::to_string(FAISS_VERSION_MAJOR) + "." +
    std::to_string(FAISS_VERSION_MINOR) + "." +
    std::to_string(FAISS_VERSION_PATCH);
}


//' @rdname faiss_version
//' @export
// [[Rcpp::export]]
std::string faiss_compile_options() {
  return faiss::get_compile_options();
}


//' Number of threads used by FAISS
//'
//' FAISS parallelizes training, adding and searching with OpenMP.
//' `faiss_set_num_threads()` sets the maximum number of threads,
//' `faiss_get_num_threads()` returns it. If the package has been compiled
//' without OpenMP support, `faiss_get_num_threads()` returns `NA` and
//' `faiss_set_num_threads()` issues a warning.
//'
//' @param n A positive `integer` value, the number of threads.
//' @return `faiss_get_num_threads()` returns an `integer` value,
//'   `faiss_set_num_threads()` returns the previous value invisibly.
//' @export
//' @examples
//' n <- faiss_get_num_threads()
//' faiss_set_num_threads(1L)
//' faiss_set_num_threads(n)
// [[Rcpp::export]]
int faiss_get_num_threads() {
#ifdef RCPPFAISS_OPENMP
  return omp_get_max_threads();
#else
  return NA_INTEGER;
#endif
}


//' @rdname faiss_get_num_threads
//' @export
// [[Rcpp::export(invisible = true)]]
int faiss_set_num_threads(int n) {
  if (n == NA_INTEGER || n < 1) stop("'n' needs to be a positive integer");
#ifdef RCPPFAISS_OPENMP
  int previous = omp_get_max_threads();
  omp_set_num_threads(n);
  return previous;
#else
  Rcpp::warning("RcppFAISS has been compiled without OpenMP support");
  return NA_INTEGER;
#endif
}
