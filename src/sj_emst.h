// sj_emst.h -- exact Euclidean minimum spanning tree of X from its exact K-NN lists.
//
// Borůvka, certified with the K-NN lists. Every round, each point needs its nearest
// point in ANOTHER component:
//   - if its list (exact, nearest first) holds a point of another component, the first
//     such entry is that nearest point (every closer point is earlier in the list);
//   - otherwise every point outside its component is at least as far as its last list
//     entry r_i, so it can only matter if r_i <= the best edge its component already
//     has; only those points are brute-forced (BLAS sgemm over all of X, the best KC
//     candidates re-scored with the exact kernel).
// Components are then completed smallest first. An edge found from one side is also a
// candidate for the component at its other end. Once a component A is complete (its best
// edge exact), every point outside A is at least best(A) away from all of A, so A's points
// are skipped as brute-force targets of any component whose best edge is <= best(A) (with
// two components left, only the smaller one is brute-forced).
// Edges are ordered by (squared distance, smaller id, larger id), a strict total order,
// so Borůvka is exact. The MST depends only on the order of the distances, so it is the
// same tree for L2 and squared L2; lengths are reported in L2.
#pragma once

#include <omp.h>

#include <cmath>
#include <limits>

#include "sj_common.h"

extern "C" void cblas_sgemm(int layout, int transa, int transb, int m, int n, int k, float alpha,
                            const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc);

namespace sj {

struct EmstResult {
    double len = 0;                 // sum of L2 edge lengths
    size_t rounds = 0, brute = 0;   // Borůvka rounds, points brute-forced (over all rounds)
    std::vector<Edge> edges;        // n - 1 edges, w = squared L2
};

namespace emst_detail {
struct Cand { float w = std::numeric_limits<float>::infinity(); int a = -1, b = -1; };
inline bool less(const Cand& x, const Cand& y) {   // strict total order on edges
    if (x.w != y.w) return x.w < y.w;
    int xa = std::min(x.a, x.b), xb = std::max(x.a, x.b), ya = std::min(y.a, y.b), yb = std::max(y.a, y.b);
    if (xa != ya) return xa < ya;
    return xb < yb;
}
}  // namespace emst_detail

inline EmstResult exact_emst(const float* X, size_t n, size_t d, const int* KI, const float* KD, size_t K,
                             hnswlib::DISTFUNC<float> fn, void* prm) {
    using emst_detail::Cand; using emst_detail::less;
    EmstResult R;
    std::vector<int> dsu(n); std::iota(dsu.begin(), dsu.end(), 0);
    auto find = [&](int x) { while (dsu[x] != x) x = dsu[x] = dsu[dsu[x]]; return x; };
    std::vector<float> nrm(n);
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) { double s = 0; for (size_t j = 0; j < d; j++) s += (double)X[i * d + j] * X[i * d + j]; nrm[i] = (float)s; }
    std::vector<int> comp(n);
    std::vector<Cand> pc(n), best(n);
    std::vector<float> rb(n);
    size_t ncomp = n;
    const size_t QB = 512, YB = 16384, KC = 8;
    std::vector<float> IP(QB * YB), A(QB * d);
    // nearest point (by the edge order) outside component c and outside skipped components, for each
    // point of todo -> pc[i]
    auto brute = [&](const std::vector<int>& todo, int c, const std::vector<char>& skip) {
        for (size_t q0 = 0; q0 < todo.size(); q0 += QB) {
            const size_t nq = std::min(QB, todo.size() - q0);
            for (size_t r = 0; r < nq; r++) memcpy(A.data() + r * d, X + (size_t)todo[q0 + r] * d, d * 4);
            std::vector<std::vector<std::pair<float, int>>> top(nq);
            for (size_t y0 = 0; y0 < n; y0 += YB) {
                const size_t nb = std::min(YB, n - y0);
                cblas_sgemm(101, 111, 112, (int)nq, (int)nb, (int)d, 1.0f, A.data(), (int)d, X + y0 * d, (int)d, 0.0f, IP.data(), (int)nb);
#pragma omp parallel for schedule(static)
                for (size_t r = 0; r < nq; r++) {
                    const int i = todo[q0 + r];
                    auto& t = top[r];
                    for (size_t jj = 0; jj < nb; jj++) {
                        const size_t j = y0 + jj;
                        if (comp[j] == c || skip[comp[j]]) continue;
                        const float dv = nrm[i] + nrm[j] - 2.0f * IP[r * nb + jj];
                        if (t.size() < KC) { t.push_back({dv, (int)j}); std::push_heap(t.begin(), t.end()); }
                        else if (dv < t.front().first) { std::pop_heap(t.begin(), t.end()); t.back() = {dv, (int)j}; std::push_heap(t.begin(), t.end()); }
                    }
                }
            }
#pragma omp parallel for schedule(static)
            for (size_t r = 0; r < nq; r++) {   // re-score with the exact kernel
                const int i = todo[q0 + r];
                Cand bc;
                for (auto& p : top[r]) {
                    Cand e{fn(X + (size_t)i * d, X + (size_t)p.second * d, prm), i, p.second};
                    if (less(e, bc)) bc = e;
                }
                pc[i] = bc;
            }
        }
    };
    while (ncomp > 1) {
        for (size_t i = 0; i < n; i++) comp[i] = find((int)i);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            pc[i] = Cand{}; rb[i] = 0;
            for (size_t r = 0; r < K; r++) {
                const int j = KI[i * K + r];
                if (j < 0) break;
                if (comp[j] != comp[i]) { pc[i] = Cand{KD[i * K + r], (int)i, j}; break; }
                rb[i] = KD[i * K + r];
            }
        }
        for (size_t i = 0; i < n; i++) best[i] = Cand{};
        auto offer = [&](const Cand& e) {          // an edge is a candidate for the components at both ends
            if (e.a < 0) return;
            if (less(e, best[comp[e.a]])) best[comp[e.a]] = e;
            if (less(e, best[comp[e.b]])) best[comp[e.b]] = e;
        };
        for (size_t i = 0; i < n; i++) offer(pc[i]);
        // per component: the points whose whole list is inside it
        std::vector<std::vector<int>> unc(n);
        for (size_t i = 0; i < n; i++) if (pc[i].a < 0) unc[comp[i]].push_back((int)i);
        std::vector<int> order;
        for (size_t c = 0; c < n; c++) if (!unc[c].empty()) order.push_back((int)c);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return unc[a].size() < unc[b].size(); });
        std::vector<int> roots;                    // the components
        for (size_t c = 0; c < n; c++) if (comp[c] == (int)c) roots.push_back((int)c);
        const bool few = roots.size() <= 64;       // skipping complete components pays off only then
        std::vector<char> done(n, 0), skip(n, 0);  // done: the component's best edge is exact
        for (int c : roots) if (unc[c].empty()) done[c] = 1;
        for (int c : order) {
            std::vector<int> todo;                 // members that could still beat the best edge
            for (int i : unc[c]) if (rb[i] <= best[c].w) todo.push_back(i);
            // brute-force targets: everything outside c, except complete components that cannot help
            bool any = !few;
            if (few)
                for (int x : roots) {
                    skip[x] = 0;
                    if (x == c) continue;
                    if (done[x] && best[x].w >= best[c].w) skip[x] = 1; else any = true;
                }
            if (!any) todo.clear();
            R.brute += todo.size();
            brute(todo, c, skip);
            for (int i : todo) offer(pc[i]);
            done[c] = 1;
        }
        for (size_t c = 0; c < n; c++) {
            const Cand& e = best[c];
            if (e.a < 0) continue;
            int ra = find(e.a), rb2 = find(e.b);
            if (ra == rb2) continue;
            dsu[ra] = rb2; ncomp--;
            R.edges.push_back({e.w, e.a, e.b}); R.len += std::sqrt((double)e.w);
        }
        R.rounds++;
    }
    return R;
}

// length of the MST of X plus one extra point q: the MST of (MST(X) edges + all edges q-x)
inline double emst_plus_point(const EmstResult& R, const float* X, size_t n, size_t d, const float* q,
                              hnswlib::DISTFUNC<float> fn, void* prm) {
    std::vector<Edge> E = R.edges;
    E.reserve(R.edges.size() + n);
    for (size_t i = 0; i < n; i++) E.push_back({fn(X + i * d, q, prm), (int)i, (int)n});
    std::sort(E.begin(), E.end(), [](const Edge& x, const Edge& y) { return x.w != y.w ? x.w < y.w : (x.a != y.a ? x.a < y.a : x.b < y.b); });
    std::vector<int> dsu(n + 1); std::iota(dsu.begin(), dsu.end(), 0);
    auto find = [&](int x) { while (dsu[x] != x) x = dsu[x] = dsu[dsu[x]]; return x; };
    double len = 0; size_t added = 0;
    for (const Edge& e : E) {
        int ra = find(e.a), rb = find(e.b);
        if (ra == rb) continue;
        dsu[ra] = rb; len += std::sqrt((double)e.w);
        if (++added == n) break;
    }
    return len;
}

}  // namespace sj
