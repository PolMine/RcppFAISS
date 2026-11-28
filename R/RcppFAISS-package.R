# Package documentation and namespace directives. The functions of the
# package are implemented (and documented) in the C++ files in src/.

#' @keywords internal
#' @useDynLib RcppFAISS, .registration = TRUE
#' @importFrom Rcpp sourceCpp
"_PACKAGE"


#' @rdname faiss_index_info
#' @param x A `faiss_index` object.
#' @param ... Unused.
#' @export
print.faiss_index <- function(x, ...){
  info <- tryCatch(faiss_index_info(x), error = function(e) NULL)
  if (is.null(info)){
    cat("<faiss_index> (invalid null pointer)\n")
    return(invisible(x))
  }
  cat(sprintf("<faiss_index> %s\n", info[["type"]]))
  cat(sprintf("* dimensions: %d\n", info[["d"]]))
  cat(sprintf("* vectors: %.0f\n", info[["ntotal"]]))
  cat(sprintf("* metric: %s\n", info[["metric"]]))
  cat(sprintf("* trained: %s\n", if (info[["is_trained"]]) "yes" else "no"))
  invisible(x)
}
