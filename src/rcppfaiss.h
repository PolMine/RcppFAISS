// Shared helpers of RcppFAISS: handling of external pointers to FAISS
// indexes and conversion of R data to FAISS data types.

#ifndef RCPPFAISS_H
#define RCPPFAISS_H

#include <Rcpp.h>
#include <faiss/Index.h>
#include <vector>
#include <string>

namespace rcppfaiss {

// Wrap a FAISS index (taking ownership) as an external pointer of class
// 'faiss_index'. The index is deleted when the pointer is garbage collected.
SEXP wrap_index(faiss::Index* index);

// Get the index from an external pointer of class 'faiss_index'. Throws an
// error if the pointer is invalid, e.g. after serialization.
faiss::Index* get_index(SEXP x);

// Convert a numeric matrix (one vector per row, column-major as in R) or a
// numeric vector (one vector) to a row-major float vector as used by FAISS.
// Sets n (number of vectors) and checks that the dimension is d.
std::vector<float> as_float_rows(SEXP x, int d, faiss::idx_t& n);

// Convert an integer or double vector to FAISS IDs (int64). NA values are
// not allowed.
std::vector<faiss::idx_t> as_ids(SEXP x);

// Name of the metric type.
std::string metric_name(faiss::MetricType metric);

}  // namespace rcppfaiss

#endif
