// Creating, reading, writing, inspecting and filling FAISS indexes.

#include "rcppfaiss.h"

#include <faiss/index_factory.h>
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexRefine.h>
#include <faiss/IVFlib.h>

#include <cxxabi.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <typeinfo>

using namespace Rcpp;
using rcppfaiss::get_index;
using rcppfaiss::wrap_index;


static faiss::MetricType parse_metric(const std::string& metric) {
  if (metric == "inner_product" || metric == "ip" || metric == "cosine")
    return faiss::METRIC_INNER_PRODUCT;
  if (metric == "l2") return faiss::METRIC_L2;
  stop("metric needs to be 'inner_product' or 'l2'");
}


static std::string type_name(const faiss::Index* index) {
  const char* mangled = typeid(*index).name();
  int status = 0;
  char* demangled = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
  std::string name = (status == 0 && demangled) ? demangled : mangled;
  std::free(demangled);
  const std::string prefix = "faiss::";
  if (name.compare(0, prefix.size(), prefix) == 0) name = name.substr(prefix.size());
  // e.g. IndexIDMapTemplate<faiss::Index>
  if (name == "IndexIDMapTemplate<faiss::Index>") name = "IndexIDMap";
  if (name == "IndexIDMap2Template<faiss::Index>") name = "IndexIDMap2";
  return name;
}


static std::string expand_path(const std::string& path) {
  return std::string(R_ExpandFileName(path.c_str()));
}


//' Create a FAISS index
//'
//' Create an index with the FAISS index factory. The `description` is a
//' string of the index factory of FAISS, see
//' <https://github.com/facebookresearch/faiss/wiki/The-index-factory>.
//' Examples are "Flat" (exhaustive search), "IDMap2,Flat" (exhaustive search
//' with arbitrary IDs that can be reconstructed), "IVF1024,Flat",
//' "IVF4096,PQ64" (inverted file with product quantization, compressed) or
//' "HNSW32".
//'
//' To use arbitrary IDs (such as the struc numbers of corpus regions) with an
//' index type that does not support IDs ("Flat", "HNSW"), prefix the
//' description with "IDMap" or "IDMap2". IVF indexes support IDs natively.
//'
//' For cosine similarity, use the inner product metric with L2-normalized
//' vectors.
//'
//' @param d A positive `integer` value, the number of dimensions of the vectors.
//' @param description A length-one `character` vector, the index factory
//'   string.
//' @param metric A length-one `character` vector, the metric: "inner_product"
//'   (synonyms: "ip", "cosine") or "l2" (squared Euclidean distance).
//' @return An object of class `faiss_index`, an external pointer to a FAISS
//'   index. External pointers are not restored when a saved R session is
//'   loaded: To store an index, use [faiss_write_index()] or
//'   [faiss_serialize_index()].
//' @seealso [faiss_train()] and [faiss_add()] to fill the index,
//'   [faiss_search()] to search it, [faiss_index_info()] to inspect it.
//' @export
//' @examples
//' idx <- faiss_index_factory(8L, "IDMap2,Flat")
//' idx
// [[Rcpp::export]]
SEXP faiss_index_factory(int d, std::string description = "Flat",
                         std::string metric = "inner_product") {
  if (d == NA_INTEGER || d < 1) stop("'d' needs to be a positive integer");
  faiss::Index* index =
    faiss::index_factory(d, description.c_str(), parse_metric(metric));
  return wrap_index(index);
}


//' Read and write FAISS indexes
//'
//' `faiss_write_index()` writes an index to a file, `faiss_read_index()` reads
//' an index from a file (e.g. an index written with the Python bindings of
//' FAISS). With `mmap = TRUE`, the inverted lists of IVF indexes (which hold
//' the bulk of the data) are memory-mapped rather than loaded into memory, so
//' that large indexes can be searched with little memory. Other index types
//' are loaded into memory. Memory-mapped indexes are read-only.
//'
//' @param index A `faiss_index` object.
//' @param path A length-one `character` vector, the path of the index file.
//' @param mmap A length-one `logical` vector, whether to memory-map the index.
//' @return `faiss_read_index()` returns a `faiss_index` object,
//'   `faiss_write_index()` returns `path` invisibly.
//' @export
//' @rdname faiss_read_index
//' @examples
//' idx <- faiss_index_factory(4L, "Flat")
//' faiss_add(idx, matrix(rnorm(40), ncol = 4L))
//' f <- tempfile(fileext = ".faiss")
//' faiss_write_index(idx, f)
//' idx2 <- faiss_read_index(f)
//' faiss_index_info(idx2)[["ntotal"]]
// [[Rcpp::export]]
SEXP faiss_read_index(std::string path, bool mmap = false) {
  std::string f = expand_path(path);
  int flags = 0;
  if (mmap) flags = faiss::IO_FLAG_MMAP | faiss::IO_FLAG_READ_ONLY;
  faiss::Index* index = faiss::read_index(f.c_str(), flags);
  return wrap_index(index);
}


//' @rdname faiss_read_index
//' @export
// [[Rcpp::export(invisible = true)]]
std::string faiss_write_index(SEXP index, std::string path) {
  faiss::write_index(get_index(index), expand_path(path).c_str());
  return path;
}


//' Serialize a FAISS index to a raw vector
//'
//' `faiss_serialize_index()` serializes an index to a `raw` vector (in the
//' format of index files), `faiss_deserialize_index()` restores it. A `raw`
//' vector can be stored in an R object, e.g. to save it with `saveRDS()`.
//'
//' @param index A `faiss_index` object.
//' @param x A `raw` vector, the result of `faiss_serialize_index()`.
//' @return `faiss_serialize_index()` returns a `raw` vector,
//'   `faiss_deserialize_index()` a `faiss_index` object.
//' @export
//' @examples
//' idx <- faiss_index_factory(4L, "Flat")
//' faiss_add(idx, matrix(rnorm(40), ncol = 4L))
//' raw <- faiss_serialize_index(idx)
//' idx2 <- faiss_deserialize_index(raw)
// [[Rcpp::export]]
RawVector faiss_serialize_index(SEXP index) {
  faiss::VectorIOWriter writer;
  faiss::write_index(get_index(index), &writer);
  RawVector out(writer.data.size());
  if (!writer.data.empty())
    std::memcpy(RAW(out), writer.data.data(), writer.data.size());
  return out;
}


//' @rdname faiss_serialize_index
//' @export
// [[Rcpp::export]]
SEXP faiss_deserialize_index(RawVector x) {
  faiss::VectorIOReader reader;
  reader.data.assign(RAW(x), RAW(x) + x.size());
  return wrap_index(faiss::read_index(&reader));
}


//' Inspect a FAISS index
//'
//' @param index A `faiss_index` object.
//' @return `faiss_index_info()` returns a named `list` with the type of the
//'   index ("type", the class of the outermost FAISS index object), the number
//'   of dimensions ("d"), the number of vectors ("ntotal"), the metric
//'   ("metric"), and whether the index is trained ("is_trained"). For IVF
//'   indexes, the number of inverted lists ("nlist"), the default number of
//'   lists visited at search time ("nprobe") and the type of the direct map
//'   ("direct_map": "none", "array" or "hashtable") are added, for HNSW
//'   indexes the default search depth ("efSearch").
//' @export
//' @examples
//' idx <- faiss_index_factory(16L, "IVF4,Flat")
//' faiss_index_info(idx)
// [[Rcpp::export]]
List faiss_index_info(SEXP index) {
  faiss::Index* idx = get_index(index);
  List info = List::create(
    _["type"] = type_name(idx),
    _["d"] = idx->d,
    _["ntotal"] = static_cast<double>(idx->ntotal),
    _["metric"] = rcppfaiss::metric_name(idx->metric_type),
    _["is_trained"] = idx->is_trained
  );
  faiss::IndexIVF* ivf = faiss::ivflib::try_extract_index_ivf(idx);
  if (ivf != nullptr) {
    info["nlist"] = static_cast<double>(ivf->nlist);
    info["nprobe"] = static_cast<double>(ivf->nprobe);
    std::string dm;
    switch (ivf->direct_map.type) {
    case faiss::DirectMap::Array: dm = "array"; break;
    case faiss::DirectMap::Hashtable: dm = "hashtable"; break;
    default: dm = "none";
    }
    info["direct_map"] = dm;
  }
  faiss::IndexHNSW* hnsw = dynamic_cast<faiss::IndexHNSW*>(idx);
  if (hnsw == nullptr) {
    faiss::IndexIDMap* idmap = dynamic_cast<faiss::IndexIDMap*>(idx);
    if (idmap != nullptr) hnsw = dynamic_cast<faiss::IndexHNSW*>(idmap->index);
  }
  if (hnsw != nullptr) info["efSearch"] = hnsw->hnsw.efSearch;
  return info;
}


//' Train a FAISS index and add vectors
//'
//' Index types that cluster or compress vectors (such as IVF or PQ indexes)
//' need to be trained with a representative sample of vectors before vectors
//' can be added. `faiss_train()` trains the index, `faiss_add()` adds vectors.
//' Both modify the index in place.
//'
//' If `ids` is `NULL`, vectors get sequential IDs (starting with the number of
//' vectors in the index). Otherwise, `ids` are used as IDs, e.g. the struc
//' numbers of the corpus regions the vectors represent. This requires an index
//' type that supports IDs (IVF indexes, or indexes created with prefix
//' "IDMap" or "IDMap2", see [faiss_index_factory()]).
//'
//' Vectors are converted to single precision (32-bit floats). For large
//' numbers of vectors, add them in chunks to limit memory consumption.
//'
//' @param index A `faiss_index` object.
//' @param x A numeric `matrix` with one vector per row.
//' @param ids An `integer` or `numeric` vector with IDs for the rows of `x`,
//'   or `NULL`.
//' @return The `faiss_index` object, invisibly.
//' @export
//' @examples
//' m <- matrix(rnorm(2000 * 16), ncol = 16L)
//' idx <- faiss_index_factory(16L, "IVF8,Flat")
//' faiss_train(idx, m)
//' faiss_add(idx, m, ids = 1000L + seq_len(nrow(m)))
//' idx
// [[Rcpp::export(invisible = true)]]
SEXP faiss_train(SEXP index, SEXP x) {
  faiss::Index* idx = get_index(index);
  faiss::idx_t n;
  std::vector<float> v = rcppfaiss::as_float_rows(x, idx->d, n);
  idx->train(n, v.data());
  return index;
}


//' @rdname faiss_train
//' @export
// [[Rcpp::export(invisible = true)]]
SEXP faiss_add(SEXP index, SEXP x, SEXP ids = R_NilValue) {
  faiss::Index* idx = get_index(index);
  if (!idx->is_trained) stop("index is not trained, use faiss_train() first");
  faiss::idx_t n;
  std::vector<float> v = rcppfaiss::as_float_rows(x, idx->d, n);
  if (Rf_isNull(ids)) {
    idx->add(n, v.data());
  } else {
    std::vector<faiss::idx_t> id = rcppfaiss::as_ids(ids);
    if (static_cast<faiss::idx_t>(id.size()) != n)
      stop("length of 'ids' (%d) differs from number of vectors (%d)",
           static_cast<int>(id.size()), static_cast<int>(n));
    idx->add_with_ids(n, v.data(), id.data());
  }
  return index;
}


//' Remove all vectors from a FAISS index
//'
//' The index remains trained.
//'
//' @param index A `faiss_index` object.
//' @return The `faiss_index` object, invisibly.
//' @export
// [[Rcpp::export(invisible = true)]]
SEXP faiss_reset(SEXP index) {
  get_index(index)->reset();
  return index;
}


//' Reconstruct vectors from a FAISS index
//'
//' Get the vectors stored in an index for IDs. For compressed indexes (such as
//' PQ), the vectors are approximations. Which index types support
//' reconstruction:
//'
//' - Flat indexes with sequential IDs.
//' - Indexes created with prefix "IDMap2" (but not "IDMap").
//' - IVF indexes once a direct map has been created with
//'   [faiss_make_direct_map()].
//'
//' @param index A `faiss_index` object.
//' @param ids An `integer` or `numeric` vector of IDs.
//' @return A `numeric` matrix with one row per ID. Rows of IDs not in the
//'   index are `NA`.
//' @export
//' @examples
//' m <- matrix(rnorm(100 * 8), ncol = 8L)
//' idx <- faiss_index_factory(8L, "IDMap2,Flat")
//' faiss_add(idx, m, ids = 101:200)
//' faiss_reconstruct(idx, c(101L, 150L, 999L))
// [[Rcpp::export]]
NumericMatrix faiss_reconstruct(SEXP index, SEXP ids) {
  faiss::Index* idx = get_index(index);
  std::vector<faiss::idx_t> id = rcppfaiss::as_ids(ids);

  // Check preconditions so that failures are not mistaken for missing IDs
  faiss::IndexIDMap* idmap = dynamic_cast<faiss::IndexIDMap*>(idx);
  if (idmap != nullptr && dynamic_cast<faiss::IndexIDMap2*>(idx) == nullptr)
    stop("index of type 'IndexIDMap' does not support reconstruction, use 'IDMap2'");
  faiss::IndexIVF* ivf = faiss::ivflib::try_extract_index_ivf(idx);
  if (ivf != nullptr && ivf->direct_map.type == faiss::DirectMap::NoMap)
    stop("IVF index without direct map, use faiss_make_direct_map() first");

  const int d = idx->d;
  const int n = id.size();
  NumericMatrix out(n, d);
  std::vector<float> buf(d);
  for (int i = 0; i < n; i++) {
    bool found = true;
    try {
      idx->reconstruct(id[i], buf.data());
    } catch (std::exception&) {
      found = false;
    }
    for (int j = 0; j < d; j++)
      out(i, j) = found ? static_cast<double>(buf[j]) : NA_REAL;
  }
  return out;
}


//' Create a direct map for an IVF index
//'
//' IVF indexes do not store where a vector with a given ID is. A direct map
//' allows to reconstruct vectors by ID (see [faiss_reconstruct()]). Type
//' "hashtable" supports arbitrary IDs, type "array" only sequential IDs. Type
//' "none" removes the direct map. The direct map is stored when the index is
//' written to disk. An index read with `mmap = TRUE` cannot be modified.
//'
//' @param index A `faiss_index` object of an IVF index.
//' @param type A length-one `character` vector, "hashtable", "array" or "none".
//' @return The `faiss_index` object, invisibly.
//' @export
// [[Rcpp::export(invisible = true)]]
SEXP faiss_make_direct_map(SEXP index, std::string type = "hashtable") {
  faiss::IndexIVF* ivf = faiss::ivflib::try_extract_index_ivf(get_index(index));
  if (ivf == nullptr) stop("index is not an IVF index");
  faiss::DirectMap::Type t;
  if (type == "hashtable") t = faiss::DirectMap::Hashtable;
  else if (type == "array") t = faiss::DirectMap::Array;
  else if (type == "none") t = faiss::DirectMap::NoMap;
  else stop("type needs to be 'hashtable', 'array' or 'none'");
  ivf->set_direct_map_type(t);
  return index;
}
