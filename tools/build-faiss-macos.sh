#!/bin/sh
#
# Build FAISS on macOS for use with RcppFAISS.
#
# Why: R for macOS ships its own OpenMP runtime (libomp.dylib), which
# packages such as data.table use. FAISS from Homebrew links Homebrew's
# libomp (and OpenBLAS, which links it, too). Two OpenMP runtimes in one
# process abort it ("OMP: Error #15"). This script builds FAISS against the
# OpenMP runtime of R and Apple's Accelerate framework (BLAS/LAPACK), so that
# a single OpenMP runtime is loaded.
#
# Usage:
#
#   sh tools/build-faiss-macos.sh [PREFIX]
#
# PREFIX defaults to ~/.local/faiss. Then install RcppFAISS with
#
#   FAISS_HOME=~/.local/faiss R CMD INSTALL .
#
# Environment variables:
#
#   FAISS_VERSION    FAISS release to build (default: 1.16.0)
#   FAISS_OPT_LEVEL  SIMD level of FAISS (default: generic, i.e. NEON on
#                    arm64; on Intel Macs, "avx2" is not supported by
#                    RcppFAISS's configure script yet)
#   JOBS             number of parallel build jobs (default: number of CPUs)
#
# Requirements: Xcode command line tools, cmake (e.g. 'brew install cmake'),
# curl. Note that the FAISS library is tied to the OpenMP runtime of the
# R version it has been built for: Rebuild FAISS after upgrading R to a new
# minor version (e.g. 4.6 -> 4.7).

set -e

PREFIX="${1:-$HOME/.local/faiss}"
FAISS_VERSION="${FAISS_VERSION:-1.16.0}"
FAISS_OPT_LEVEL="${FAISS_OPT_LEVEL:-generic}"
JOBS="${JOBS:-`sysctl -n hw.ncpu`}"

if test "`uname -s`" != "Darwin"; then
  echo "This script is for macOS." >&2
  exit 1
fi
for tool in cmake curl R; do
  if ! command -v $tool > /dev/null 2>&1; then
    echo "required tool not found: $tool" >&2
    exit 1
  fi
done

R_HOME=`R RHOME`
R_LIBOMP="${R_HOME}/lib/libomp.dylib"
if test ! -f "${R_LIBOMP}"; then
  echo "R does not ship libomp.dylib (${R_LIBOMP} not found)." >&2
  echo "Homebrew's FAISS ('brew install faiss') should work in this case." >&2
  exit 1
fi
# install name of R's libomp, which libfaiss will reference
R_LIBOMP_ID=`otool -D "${R_LIBOMP}" | tail -n 1`

# R's libomp is a build of LLVM's OpenMP from https://mac.r-project.org/openmp/
# Get the version from the paths of source files embedded in the library to
# download the matching headers.
OMP_VERSION=`strings "${R_LIBOMP}" | sed -n 's|.*/openmp-\([0-9][0-9.]*\)\.src/.*|\1|p' | head -n 1`
if test -z "${OMP_VERSION}"; then
  echo "could not determine version of ${R_LIBOMP}" >&2
  exit 1
fi

echo "FAISS version:  ${FAISS_VERSION}"
echo "prefix:         ${PREFIX}"
echo "OpenMP runtime: ${R_LIBOMP_ID} (LLVM OpenMP ${OMP_VERSION})"

WORK=`mktemp -d -t rcppfaiss`
trap 'rm -rf "${WORK}"' EXIT

echo "downloading OpenMP headers ..."
mkdir -p "${WORK}/omp"
curl -fsSL "https://mac.r-project.org/openmp/openmp-${OMP_VERSION}-darwin20-Release.tar.gz" \
  | tar xz -C "${WORK}/omp"
mkdir -p "${PREFIX}/include/libomp"
cp "${WORK}"/omp/usr/local/include/*.h "${PREFIX}/include/libomp/"
OMP_INC="${PREFIX}/include/libomp"

echo "downloading FAISS ${FAISS_VERSION} ..."
mkdir -p "${WORK}/src"
curl -fsSL "https://github.com/facebookresearch/faiss/archive/refs/tags/v${FAISS_VERSION}.tar.gz" \
  | tar xz -C "${WORK}/src"
SRC="${WORK}/src/faiss-${FAISS_VERSION}"

echo "configuring FAISS ..."
OMP_FLAGS="-Xclang -fopenmp -I${OMP_INC}"
cmake -S "${SRC}" -B "${WORK}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
  -DCMAKE_INSTALL_NAME_DIR="${PREFIX}/lib" \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTING=OFF \
  -DFAISS_OPT_LEVEL="${FAISS_OPT_LEVEL}" \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_METAL=OFF \
  -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_C_API=OFF \
  -DFAISS_ENABLE_EXTRAS=OFF \
  -DFAISS_ENABLE_MKL=OFF \
  -DBLAS_LIBRARIES="-framework Accelerate" \
  -DLAPACK_LIBRARIES="-framework Accelerate" \
  -DOpenMP_C_FLAGS="${OMP_FLAGS}" \
  -DOpenMP_C_LIB_NAMES=omp \
  -DOpenMP_CXX_FLAGS="${OMP_FLAGS}" \
  -DOpenMP_CXX_LIB_NAMES=omp \
  -DOpenMP_omp_LIBRARY="${R_LIBOMP_ID}"

echo "building FAISS (${JOBS} jobs) ..."
cmake --build "${WORK}/build" --target faiss -j "${JOBS}"
cmake --install "${WORK}/build"

# Check that libfaiss references the OpenMP runtime of R, and no other one
LIBFAISS="${PREFIX}/lib/libfaiss.dylib"
echo "libraries linked by ${LIBFAISS}:"
otool -L "${LIBFAISS}"
if ! otool -L "${LIBFAISS}" | grep -q "${R_LIBOMP_ID}"; then
  echo "error: libfaiss does not link ${R_LIBOMP_ID}" >&2
  exit 1
fi

cat <<EOM

FAISS has been installed to ${PREFIX}. Install RcppFAISS with:

  FAISS_HOME=${PREFIX} R CMD INSTALL <path to RcppFAISS>

or, from within R:

  Sys.setenv(FAISS_HOME = "${PREFIX}")
  remotes::install_github("PolMine/RcppFAISS")

EOM
