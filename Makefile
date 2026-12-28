# Filtered self-join experiments.   make
# Needs: g++ (C++17, OpenMP), a BLAS exporting cblas_sgemm (ground truth only).
# Boost and tcmalloc are used for GitHub NSG when present (as its CMake build
# does); without Boost a minimal dynamic_bitset stand-in is used.
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unused-function -Wno-sign-compare -Wno-unused-result -Wno-unused-variable
INC      := -Ithird_party -Isrc
DEPS     := src/sj_common.h $(wildcard third_party/demos/*.h third_party/hnswlib/*.h)

# first library that links cblas_sgemm: OpenBLAS, MKL, BLIS, reference BLAS
BLAS_LIBS ?= $(shell for l in openblas mkl_rt blis cblas blas; do \
    printf 'extern "C" void cblas_sgemm(); int main(){cblas_sgemm();}' | \
    $(CXX) -x c++ - -o /dev/null -l$$l >/dev/null 2>&1 && { echo -l$$l; break; }; done)
# GitHub NSG (third_party/nsg, unmodified), compiled with its CMake flags
NSG_FLAGS := -std=c++11 -O3 -march=native -Wall -DINFO -fopenmp \
    -fno-builtin-malloc -fno-builtin-calloc -fno-builtin-realloc -fno-builtin-free -w
HASH      := \#
BOOST_INC := $(shell echo '$(HASH)include <boost/dynamic_bitset.hpp>' | $(CXX) -x c++ -fsyntax-only - >/dev/null 2>&1 || echo -Ithird_party/compat)
TCMALLOC  := $(shell echo 'int main(){}' | $(CXX) -x c++ - -o /dev/null -ltcmalloc >/dev/null 2>&1 && echo -ltcmalloc)
NSG_SRC   := third_party/nsg/src/index.cpp third_party/nsg/src/index_nsg.cpp third_party/nsg/tests/test_nsg_index.cpp

# the original ACORN-1: the 15 faiss sources it needs, from github.com/guestrin-lab/ACORN
# (third_party/faiss, unmodified), with ACORN's own Release flags; no BLAS needed
FAISS_FLAGS := -O3 -DNDEBUG -std=gnu++17 -fopenmp -DFINTEGER=int -Ithird_party -w
FAISS_OBJ   := $(patsubst third_party/faiss/%.cpp,build/faiss/%.o,$(wildcard third_party/faiss/*.cpp third_party/faiss/*/*.cpp))

all: build/sj_gt build/sj_build build/sj_run build/sj_acorn build/test_nsg_index

build/sj_gt: src/sj_gt.cpp $(DEPS)
	@mkdir -p build
	@[ -n "$(BLAS_LIBS)" ] || { echo "no BLAS with cblas_sgemm found (install OpenBLAS, or set BLAS_LIBS=...)"; exit 1; }
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $< $(BLAS_LIBS) -lpthread -lm -ldl
build/sj_build: src/sj_build.cpp src/sj_emst.h src/sj_fused.h $(DEPS)
	@mkdir -p build
	@[ -n "$(BLAS_LIBS)" ] || { echo "no BLAS with cblas_sgemm found (install OpenBLAS, or set BLAS_LIBS=...)"; exit 1; }
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $< $(BLAS_LIBS) -lpthread -lm -ldl
build/sj_run: src/sj_run.cpp $(DEPS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $<
build/faiss/%.o: third_party/faiss/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(FAISS_FLAGS) -c -o $@ $<
build/sj_acorn: src/sj_acorn.cpp third_party/compat/faiss_blas_stubs.cpp $(FAISS_OBJ) $(DEPS)
	$(CXX) $(CXXFLAGS) $(INC) -Wno-comment -DFINTEGER=int -o $@ $< third_party/compat/faiss_blas_stubs.cpp $(FAISS_OBJ) -lpthread -lm
build/test_nsg_index: $(NSG_SRC) $(wildcard third_party/nsg/include/efanna2e/*.h)
	@mkdir -p build
	$(CXX) $(NSG_FLAGS) $(BOOST_INC) -Ithird_party/nsg/include -o $@ $(NSG_SRC) $(TCMALLOC)
info:
	@echo "BLAS_LIBS=$(BLAS_LIBS)  BOOST_INC=$(BOOST_INC)  TCMALLOC=$(TCMALLOC)"
clean:
	rm -rf build
.PHONY: all clean info
