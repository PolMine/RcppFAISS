// k-nearest-neighbour search, optionally restricted to a subset of IDs.

#include "rcppfaiss.h"

#include <faiss/IndexIVF.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexRefine.h>
#include <faiss/impl/IDSelector.h>

#include <climits>
#include <memory>

using namespace Rcpp;


namespace {

// Search options and the objects created for them. FAISS search parameters
// are not owned by each other, so all objects are kept here until the search
// is done.
struct SearchSetup {
  long nprobe = -1;     // IVF: number of inverted lists visited
  int ef_search = -1;   // HNSW: depth of search
  double k_factor = -1; // IndexRefine: candidates = k * k_factor
  bool used_nprobe = false, used_ef_search = false, used_k_factor = false;
  std::vector<std::unique_ptr<faiss::SearchParameters>> params;
  std::vector<std::unique_ptr<faiss::IDSelector>> selectors;
};


// Build search parameters for an index, descending into wrapper indexes.
// head_sel is the selector for the outermost parameters object, inner_sel the
// selector for nested ones. They differ below an IndexIDMap: IndexIDMap
// translates the selector of the parameters object it gets, but not the
// selectors of nested parameters objects (e.g. of an IndexPreTransform).
faiss::SearchParameters* build_params(faiss::Index* index,
                                      const faiss::IDSelector* head_sel,
                                      const faiss::IDSelector* inner_sel,
                                      SearchSetup& s) {
  if (auto idmap = dynamic_cast<faiss::IndexIDMap*>(index)) {
    const faiss::IDSelector* translated = nullptr;
    if (inner_sel != nullptr) {
      s.selectors.emplace_back(
        new faiss::IDSelectorTranslated(idmap->id_map, inner_sel)
      );
      translated = s.selectors.back().get();
    }
    return build_params(idmap->index, head_sel, translated, s);
  }

  if (auto pt = dynamic_cast<faiss::IndexPreTransform*>(index)) {
    auto p = new faiss::SearchParametersPreTransform();
    s.params.emplace_back(p);
    p->sel = const_cast<faiss::IDSelector*>(head_sel);
    p->index_params = build_params(pt->index, inner_sel, inner_sel, s);
    return p;
  }

  if (auto refine = dynamic_cast<faiss::IndexRefine*>(index)) {
    auto p = new faiss::IndexRefineSearchParameters();
    s.params.emplace_back(p);
    p->sel = const_cast<faiss::IDSelector*>(head_sel);
    p->k_factor = refine->k_factor;
    if (s.k_factor > 0) {
      p->k_factor = static_cast<float>(s.k_factor);
      s.used_k_factor = true;
    }
    p->base_index_params = build_params(refine->base_index, inner_sel, inner_sel, s);
    return p;
  }

  if (auto ivf = dynamic_cast<faiss::IndexIVF*>(index)) {
    auto p = new faiss::SearchParametersIVF();
    s.params.emplace_back(p);
    p->sel = const_cast<faiss::IDSelector*>(head_sel);
    p->nprobe = ivf->nprobe;
    if (s.nprobe > 0) {
      p->nprobe = static_cast<size_t>(s.nprobe);
      s.used_nprobe = true;
    }
    return p;
  }

  if (auto hnsw = dynamic_cast<faiss::IndexHNSW*>(index)) {
    auto p = new faiss::SearchParametersHNSW();
    s.params.emplace_back(p);
    p->sel = const_cast<faiss::IDSelector*>(head_sel);
    p->efSearch = hnsw->hnsw.efSearch;
    if (s.ef_search > 0) {
      p->efSearch = s.ef_search;
      s.used_ef_search = true;
    }
    return p;
  }

  auto p = new faiss::SearchParameters();
  s.params.emplace_back(p);
  p->sel = const_cast<faiss::IDSelector*>(head_sel);
  return p;
}

}  // namespace


//' Search a FAISS index
//'
//' Find the `k` nearest neighbours of query vectors. With the inner product
//' metric, neighbours are the vectors with the highest inner product (the
//' cosine similarity for L2-normalized vectors), with the L2 metric the
//' vectors with the lowest squared Euclidean distance.
//'
//' If `ids` is given, the search is restricted to vectors with these IDs
//' (e.g. the regions of a subcorpus). For IVF indexes, only the `nprobe`
//' inverted lists closest to the query are searched, so fewer than `k` hits
//' may be found for small subsets: Increase `nprobe`, or compute similarities
//' for vectors retrieved with [faiss_reconstruct()].
//'
//' Search parameters given as arguments apply to the search only and do not
//' change the defaults of the index. A warning is issued if a search parameter
//' does not apply to the type of the index.
//'
//' @param index A `faiss_index` object.
//' @param query A numeric `matrix` with one query vector per row, or a numeric
//'   vector (one query).
//' @param k A positive `integer` value, the number of neighbours.
//' @param ids An `integer` or `numeric` vector, the IDs of the vectors to
//'   search, or `NULL` (search all vectors).
//' @param nprobe IVF indexes: The number of inverted lists visited, or `NULL`
//'   (default of the index).
//' @param efSearch HNSW indexes: The depth of the search, or `NULL` (default
//'   of the index).
//' @param k_factor Indexes with refinement (e.g. "IVF1024,PQ32,RFlat"): The
//'   number of candidates rescored with exact vectors, as a multiple of `k`,
//'   or `NULL` (default of the index).
//' @return A `list` with two matrices with one row per query and `k` columns,
//'   ordered from the nearest to the farthest neighbour:
//'   - `distances`: A `numeric` matrix with the inner products or squared L2
//'     distances.
//'   - `labels`: The IDs of the neighbours (`integer` if all IDs are within
//'     the range of R integers, `numeric` otherwise). If fewer than `k`
//'     neighbours are found, labels are `NA`.
//' @export
//' @examples
//' m <- matrix(rnorm(1000 * 16), ncol = 16L)
//' m <- m / sqrt(rowSums(m^2)) # L2-normalize for cosine similarity
//' idx <- faiss_index_factory(16L, "IDMap2,Flat", metric = "inner_product")
//' faiss_add(idx, m, ids = 0:999)
//'
//' faiss_search(idx, m[1:2, ], k = 3L)
//'
//' # restrict search to a subset of IDs
//' faiss_search(idx, m[1, ], k = 3L, ids = 500:999)
// [[Rcpp::export]]
List faiss_search(SEXP index, SEXP query, int k = 10,
                  SEXP ids = R_NilValue,
                  SEXP nprobe = R_NilValue,
                  SEXP efSearch = R_NilValue,
                  SEXP k_factor = R_NilValue) {
  faiss::Index* idx = rcppfaiss::get_index(index);
  if (k == NA_INTEGER || k < 1) stop("'k' needs to be a positive integer");
  faiss::idx_t nq;
  std::vector<float> q = rcppfaiss::as_float_rows(query, idx->d, nq);

  SearchSetup setup;
  if (!Rf_isNull(nprobe)) {
    setup.nprobe = as<int>(nprobe);
    if (setup.nprobe < 1) stop("'nprobe' needs to be a positive integer");
  }
  if (!Rf_isNull(efSearch)) {
    setup.ef_search = as<int>(efSearch);
    if (setup.ef_search < 1) stop("'efSearch' needs to be a positive integer");
  }
  if (!Rf_isNull(k_factor)) {
    setup.k_factor = as<double>(k_factor);
    if (!(setup.k_factor >= 1)) stop("'k_factor' needs to be a number >= 1");
  }

  std::unique_ptr<faiss::IDSelectorBatch> sel;
  if (!Rf_isNull(ids)) {
    std::vector<faiss::idx_t> id = rcppfaiss::as_ids(ids);
    sel.reset(new faiss::IDSelectorBatch(id.size(), id.data()));
  }

  // Pass search parameters only if needed: some index types do not accept
  // search parameters at all.
  faiss::SearchParameters* params = nullptr;
  if (sel || setup.nprobe > 0 || setup.ef_search > 0 || setup.k_factor > 0) {
    params = build_params(idx, sel.get(), sel.get(), setup);
    if (setup.nprobe > 0 && !setup.used_nprobe)
      Rcpp::warning("'nprobe' ignored: not an IVF index");
    if (setup.ef_search > 0 && !setup.used_ef_search)
      Rcpp::warning("'efSearch' ignored: not an HNSW index");
    if (setup.k_factor > 0 && !setup.used_k_factor)
      Rcpp::warning("'k_factor' ignored: not an index with refinement");
  }

  const size_t size = static_cast<size_t>(nq) * k;
  std::vector<float> distances(size);
  std::vector<faiss::idx_t> labels(size);
  idx->search(nq, q.data(), k, distances.data(), labels.data(), params);

  // FAISS results are row-major (one row per query), R matrices column-major
  NumericMatrix dist(nq, k);
  bool fits_int = true;
  for (size_t i = 0; i < size; i++)
    if (labels[i] > INT_MAX || labels[i] < -1) { fits_int = false; break; }

  SEXP lab;
  if (fits_int) {
    IntegerMatrix l(nq, k);
    for (faiss::idx_t i = 0; i < nq; i++) {
      for (int j = 0; j < k; j++) {
        faiss::idx_t value = labels[i * k + j];
        l(i, j) = value < 0 ? NA_INTEGER : static_cast<int>(value);
        dist(i, j) = value < 0 ? NA_REAL : distances[i * k + j];
      }
    }
    lab = l;
  } else {
    NumericMatrix l(nq, k);
    for (faiss::idx_t i = 0; i < nq; i++) {
      for (int j = 0; j < k; j++) {
        faiss::idx_t value = labels[i * k + j];
        l(i, j) = value < 0 ? NA_REAL : static_cast<double>(value);
        dist(i, j) = value < 0 ? NA_REAL : distances[i * k + j];
      }
    }
    lab = l;
  }
  return List::create(_["distances"] = dist, _["labels"] = lab);
}
