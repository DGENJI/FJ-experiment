// faiss refers to these BLAS / LAPACK routines in code that ACORN-1 never runs
// (brute-force batch search, random rotations). Defining them here means
// sj_acorn needs no BLAS or LAPACK library; reaching one is a bug, so abort.
#include <cstdio>
#include <cstdlib>
#define STUB(f) extern "C" int f() { fprintf(stderr, #f ": unexpected call from faiss\n"); abort(); }
STUB(sgemm_)
STUB(sgeqrf_)
STUB(sorgqr_)
