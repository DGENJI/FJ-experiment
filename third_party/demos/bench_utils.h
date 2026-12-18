/*
 * bench_utils.h -- shared, single-threaded helpers for the hnswlib demos in this
 * folder (baseline_hnswbuild.cpp, two-hop.cpp, reuse.cpp).
 *
 * Everything here is reusable from other translation units: just include this
 * header. The fvecs/ivecs readers mirror the canonical implementations in
 * demos/utils.cpp; they are reproduced here (rather than linked from utils.cpp)
 * because utils.cpp pulls in faiss, nlohmann/json and zlib, which these
 * hnswlib-only demos otherwise do not need.
 *
 * No OpenMP / threading: the experiments are run single-threaded on purpose.
 */

#pragma once

#include <sys/stat.h>
#include <sys/time.h>

#include <ctime>
#include <fcntl.h>
#include <string>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace bench {

// CLOCK_MONOTONIC, not gettimeofday: this machine's wall clock steps backwards
// (WSL2 resyncs; dmesg shows repeated "Time jumped backwards" and an 11% tsc
// adjustment). A backwards step mid-run makes a measured interval negative --
// observed as "HNSW Y index loaded in -1.1 s" -- and silently corrupts every
// latency in that run. A monotonic clock cannot step back.
inline double elapsed() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Crash-safe cache writes. Every cache in this pipeline is "if the file
// exists, trust it", so a file cut short by a crash is loaded next run as if it
// were complete -- silently wrong ground truth, or a truncated graph. Write to
// `<path>.tmp`, make it durable, then rename(2) it into place: rename within one
// filesystem is atomic, so the final path is either absent or complete, never a
// prefix. (Motivated by a host crash mid-sweep; nothing was lost that time only
// because no write happened to be in flight.)
inline std::string tmp_path(const std::string& p) { return p + ".tmp"; }
inline bool commit_file(const std::string& p) {
    std::string t = tmp_path(p);
    int fd = open(t.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    fsync(fd);
    close(fd);
    return rename(t.c_str(), p.c_str()) == 0;
}

/*****************************************************
 * File IO (fvecs / ivecs), mirroring demos/utils.cpp
 *****************************************************/

// fvecs: a sequence of vectors, each prefixed by its int dimension.
inline float* fvecs_read(const char* fname, size_t* d_out, size_t* n_out) {
    FILE* f = fopen(fname, "r");
    if (!f) {
        fprintf(stderr, "could not open %s\n", fname);
        perror("");
        abort();
    }
    int d;
    size_t ignored = fread(&d, 1, sizeof(int), f);
    (void)ignored;
    assert((d > 0 && d < 1000000) || !"unreasonable dimension");
    fseek(f, 0, SEEK_SET);
    struct stat st;
    fstat(fileno(f), &st);
    size_t sz = st.st_size;
    assert(sz % ((d + 1) * 4) == 0 || !"weird file size");
    size_t n = sz / ((d + 1) * 4);

    *d_out = d;
    *n_out = n;
    float* x = new float[n * (d + 1)];
    size_t nr = fread(x, sizeof(float), n * (d + 1), f);
    assert(nr == n * (d + 1) || !"could not read whole file");

    for (size_t i = 0; i < n; i++)  // shift to strip per-row headers
        memmove(x + i * d, x + 1 + i * (d + 1), d * sizeof(*x));

    fclose(f);
    return x;
}

// ivecs matrix: one row per vector, each prefixed by its int dimension
// (e.g. the k-NN ground-truth files).
inline std::vector<std::vector<int>> ivecs_read_matrix(const char* fname) {
    FILE* f = fopen(fname, "r");
    if (!f) {
        fprintf(stderr, "could not open %s\n", fname);
        perror("");
        abort();
    }
    std::vector<std::vector<int>> rows;
    int d;
    while (fread(&d, sizeof(int), 1, f) == 1) {
        std::vector<int> row(d);
        size_t nr = fread(row.data(), sizeof(int), d, f);
        assert(nr == (size_t)d || !"could not read whole ivecs row");
        rows.push_back(std::move(row));
    }
    fclose(f);
    return rows;
}

// "single ivec" attribute file: one int header (= count) followed by `count`
// int attribute values (one per base / query vector).
inline std::vector<int> read_attributes(const char* fname) {
    FILE* f = fopen(fname, "r");
    if (!f) {
        fprintf(stderr, "could not open %s\n", fname);
        perror("");
        abort();
    }
    int n;
    size_t hr = fread(&n, sizeof(int), 1, f);
    assert(hr == 1 && n > 0);
    std::vector<int> attrs(n);
    size_t nr = fread(attrs.data(), sizeof(int), n, f);
    assert(nr == (size_t)n || !"could not read whole attribute file");
    fclose(f);
    return attrs;
}

/*****************************************************
 * Index building (single-threaded)
 *****************************************************/

// Owns an L2 space plus its index at a stable address. Do not move after
// construction: the index caches a pointer into `space`.
struct HnswIndex {
    hnswlib::L2Space space;
    hnswlib::HierarchicalNSW<float> index;
    HnswIndex(size_t dim, size_t max_elems, size_t M, size_t efC)
            : space(dim), index(&space, max_elems, M, efC) {}
};

// Build an HNSW index over `nb` d-dimensional vectors (external label i = row i),
// single-threaded. Returns a heap-allocated holder so the address stays stable.
inline std::unique_ptr<HnswIndex> build_index(
        const float* xb, size_t nb, size_t d, size_t M, size_t efC) {
    auto h = std::unique_ptr<HnswIndex>(new HnswIndex(d, nb, M, efC));
    for (size_t i = 0; i < nb; i++)
        h->index.addPoint(xb + i * d, i);
    return h;
}

// Reindex a label-indexed attribute array to internal storage ids, so a filter
// predicate can be checked on internal ids without a label lookup.
inline std::vector<int> to_internal_attr(
        hnswlib::HierarchicalNSW<float>& index,
        const std::vector<int>& label_attr) {
    std::vector<int> internal_attr(label_attr.size());
    for (size_t internal = 0; internal < label_attr.size(); internal++)
        internal_attr[internal] =
                label_attr[index.getExternalLabel((unsigned int)internal)];
    return internal_attr;
}

/*****************************************************
 * Evaluation
 *****************************************************/

// recall@k between a set of returned labels and the ground-truth label list.
inline double recall_at_k(
        const std::unordered_set<hnswlib::labeltype>& got,
        const std::vector<int>& gt,
        size_t k) {
    size_t hit = 0;
    size_t lim = std::min(k, gt.size());
    for (size_t i = 0; i < lim; i++)
        if (got.count((hnswlib::labeltype)gt[i]))
            hit++;
    return lim ? (double)hit / (double)lim : 0.0;
}

// Exact top-k among the filter-passing (EQUAL) base points, per query.
// Single-threaded brute force; used as ground truth.
inline std::vector<std::vector<int>> brute_force_filtered_gt(
        const float* xb,
        size_t nb,
        const float* xq,
        size_t d,
        size_t nq,
        size_t k,
        const std::vector<int>& label_attr,
        const std::vector<int>& q_wanted) {
    std::vector<std::vector<int>> gt(nq);
    for (size_t qi = 0; qi < nq; qi++) {
        const float* q = xq + qi * d;
        int wanted = q_wanted[qi];
        std::priority_queue<std::pair<float, int>> heap;  // max-heap, keep k best
        for (size_t i = 0; i < nb; i++) {
            if (label_attr[i] != wanted)
                continue;
            const float* v = xb + i * d;
            float dist = 0.f;
            for (size_t j = 0; j < d; j++) {
                float diff = q[j] - v[j];
                dist += diff * diff;
            }
            if (heap.size() < k) {
                heap.emplace(dist, (int)i);
            } else if (dist < heap.top().first) {
                heap.pop();
                heap.emplace(dist, (int)i);
            }
        }
        std::vector<int> ids(heap.size());
        for (size_t r = heap.size(); r-- > 0;) {  // closest first
            ids[r] = heap.top().second;
            heap.pop();
        }
        gt[qi] = std::move(ids);
    }
    return gt;
}

// Time a per-query search over `nq` queries and return {mean recall@k, QPS}.
// `search(qi)` must return a max-heap of (distance, external-label) pairs, the
// same shape as hnswlib::HierarchicalNSW::searchKnn.
template <typename SearchFn>
inline std::pair<double, double> evaluate_search(
        size_t nq,
        size_t k,
        const std::vector<std::vector<int>>& gt,
        const SearchFn& search) {
    double recall = 0.0;
    double t = elapsed();
    for (size_t qi = 0; qi < nq; qi++) {
        auto res = search(qi);
        std::unordered_set<hnswlib::labeltype> got;
        while (!res.empty()) {
            got.insert(res.top().second);
            res.pop();
        }
        recall += recall_at_k(got, gt[qi], k);
    }
    double dur = elapsed() - t;
    return {recall / nq, nq / dur};
}

}  // namespace bench
