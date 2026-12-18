/*
 * simjoin_core.h -- the pieces of the SimJoin filtered k-join that more than one
 * driver needs, moved here VERBATIM out of simjoin.cpp so that a second driver
 * cannot silently drift from the algorithm it is being compared against.
 *
 * Nothing here is new. `filtered_slide` in particular is the exact function the
 * published study measured -- the seeding rule, the two filter modes and the
 * post-filter tie-breaking are unchanged. simjoin.cpp includes this header and
 * kept none of its own copies, so the two drivers provably run the same code.
 *
 * Used by:
 *   simjoin.cpp      -- the original study (fixed predicate, Kruskal window order)
 *   simjoin_mst.cpp  -- per-point predicates + the incremental label-aware MST
 */

#pragma once

#include <algorithm>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"

using hybrid::linklistsizeint;
using hybrid::tableint;


// Pure similarity join has no attribute predicate: every point passes.
static const auto keep_all = [](unsigned int) { return true; };

// Squared-L2 between two internal nodes / a raw vector and an internal node,
// reusing the index's own distance function (no reimplementation).
static inline float dist2_nodes(
        hnswlib::HierarchicalNSW<float>& index,
        tableint a,
        tableint b) {
    return index.fstdistfunc_(
            index.getDataByInternalId(a),
            index.getDataByInternalId(b),
            index.dist_func_param_);
}
static inline float dist2_qnode(
        hnswlib::HierarchicalNSW<float>& index,
        const void* q,
        tableint b) {
    return index.fstdistfunc_(
            q, index.getDataByInternalId(b), index.dist_func_param_);
}

/*****************************************************
 * Join window order (Section 6): the processing order and each point's parent.
 * `order` lists X labels with every parent before its children; `parent[x] = -1`
 * means "no parent window" -- slide from the index entry point, i.e. run an
 * independent query. Produced by simjoin.cpp's Kruskal MST over X's proximity
 * graph, or by mst_construct.h's incremental label-aware MST.
 *****************************************************/
struct WindowOrder {
    std::vector<int> order; // X labels, parents before children (DFS/BFS order)
    std::vector<int> parent; // parent[x] = X label, or -1 to slide from y0
};


// Total (pooled/micro) recall: sum of hits over all sampled points divided by
// the total number of true neighbours (= nq * k for a top-k join).
double total_recall(
        const std::vector<std::vector<int>>& exact,
        const std::vector<std::vector<int>>& approx) {
    size_t hits = 0, total = 0;
    for (size_t s = 0; s < exact.size(); s++) {
        std::unordered_set<int> gt(exact[s].begin(), exact[s].end());
        for (int v : approx[s])
            if (gt.count(v))
                hits++;
        total += exact[s].size();
    }
    return total ? (double)hits / (double)total : 0.0;
}

/*****************************************************
 * Filtered k-similarity join: for each x, top-k of { y in Y : attr[y] == c }.
 * Two ways to apply the EQUAL predicate, both on the SimJoin skeleton (MST order
 * + slide from the parent's window):
 *   POST  -- run an ordinary (predicate-agnostic) beam of width ef, then filter
 *            the ef candidates and keep the top-k passing (post-filtering).
 *   ACORN -- filter during the search: hybrid::searchBaseLayer TWO_HOP keeps only
 *            passing nodes in the queue and bridges through filtered-out nodes
 *            (neighbours-of-neighbours), returning top-k passing directly.
 *****************************************************/
enum class FilterMode { POST, ACORN };
// PLOT method names: POST -> "hnsw_post" / "simjoin_post";
//                    ACORN -> "acorn"     / "simjoin_acorn".


// Any predicate keep(internal_id) -> bool. filtered_slide below is this with
// the label-equality predicate, so every existing caller runs the same code.
template <typename KeepFn>
std::vector<tableint> filtered_slide_if(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef,
        const std::vector<tableint>& seeds,
        const KeepFn& keep,
        FilterMode mode) {
    // Same rule as kjoin_slide / join_slide: the parent window is only a warm
    // start, never a replacement for the descent. Seeding the base layer with
    // the parent window ALONE strands the search in the parent's basin and
    // collapses recall as |Y| grows (0.44 at 100k, worse at 1M). With the
    // descent entry always present, reuse is never worse than a fresh query,
    // and empty `seeds` reproduces the plain baseline exactly (filtered_fresh).
    // The descent is the plain (predicate-agnostic) one for BOTH modes, so the
    // only difference between the baseline and the reuse run is the extra seeds.
    std::vector<tableint> s = seeds;
    s.push_back(hybrid::greedyDescend(index, query));
    if (mode == FilterMode::ACORN) {  // filter in the loop, two-hop bridging
        auto top = hybrid::searchBaseLayer(
                index, query, ef, keep, s, hybrid::SearchMode::TWO_HOP);
        return hybrid::heapInternalIds(std::move(top), k);  // all passing
    }
    // POST: predicate-agnostic beam, then keep the k nearest passing candidates.
    auto top = hybrid::searchBaseLayer(
            index, query, ef, keep_all, s, hybrid::SearchMode::BEAM);
    std::vector<std::pair<float, tableint>> cand;
    cand.reserve(top.size());
    while (!top.empty()) {
        cand.push_back(top.top());
        top.pop();
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<tableint> out;
    for (const auto& p : cand) {
        if (keep(p.second)) {
            out.push_back(p.second);
            if (out.size() == k)
                break;
        }
    }
    return out;
}

std::vector<tableint> filtered_slide(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef,
        const std::vector<tableint>& seeds,
        const std::vector<int>& internal_attr,
        int c,
        FilterMode mode) {
    auto keep = [&internal_attr, c](unsigned int id) {
        return internal_attr[id] == c;
    };
    return filtered_slide_if(index, query, k, ef, seeds, keep, mode);
}

std::vector<tableint> filtered_fresh(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef,
        const std::vector<int>& internal_attr,
        int c,
        FilterMode mode) {
    // Empty seeds => filtered_slide's own greedyDescend is the only entry: an
    // independent filtered query (HNSW+post-filter, or ACORN, per `mode`).
    return filtered_slide(index, query, k, ef, std::vector<tableint>{},
                          internal_attr, c, mode);
}


// Exact filtered top-k of q among { i : attr[i] == c } (labels), brute force.
std::vector<int> exact_topk_filtered(
        const float* q, const float* xY, const std::vector<int>& attrY,
        size_t N, size_t d, size_t k, int c) {
    std::priority_queue<std::pair<float, int>> heap;
    for (size_t i = 0; i < N; i++) {
        if (attrY[i] != c)
            continue;
        const float* v = xY + i * d;
        float dist = 0.f;
        for (size_t j = 0; j < d; j++) {
            float diff = q[j] - v[j];
            dist += diff * diff;
        }
        if (heap.size() < k)
            heap.emplace(dist, (int)i);
        else if (dist < heap.top().first) {
            heap.pop();
            heap.emplace(dist, (int)i);
        }
    }
    std::vector<int> ids(heap.size());
    for (size_t r = heap.size(); r-- > 0;) {
        ids[r] = heap.top().second;
        heap.pop();
    }
    return ids;
}


// Disjoint-set union (Algorithm 4 / Kruskal helper).
struct DSU {
    std::vector<int> p;
    explicit DSU(int n) : p(n) {
        std::iota(p.begin(), p.end(), 0);
    }
    int find(int x) {
        while (p[x] != x)
            x = p[x] = p[p[x]];
        return x;
    }
    bool unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return false;
        p[a] = b;
        return true;
    }
};

//     connectivity (Lemma 6.1 / Table 1), independent of the join eps, so edges
//     are NOT capped at the join eps -- the MST then connects each point to a
//     near processed neighbour (the cheap "slide from J_parent" links).
//   - y0 edges (i, N) with weight delta(x_i, y0)^2 for every i, so the MST
//   always
//     spans X; a cluster root with no cheaper parent attaches to y0 and is
//     found by an individual range query from the entry point.
// The MST (Kruskal) is the minimum-cost order (Lemma 6.1); rooting it at y0 and
// taking BFS order makes parents precede children.
WindowOrder build_window_order(
        hnswlib::HierarchicalNSW<float>& xindex, // proximity graph of X
        const float* xX,
        size_t N,
        size_t d,
        const void* y0vec) {
    struct Edge {
        float w;
        int a, b;
    };
    std::vector<Edge> edges;

    // epsNG edges from X's proximity graph (out-neighbours; a missing direction
    // is recovered when the other endpoint is scanned, i.e. in+out neighbours).
    for (tableint u = 0; u < (tableint)N; u++) {
        int lu = (int)xindex.getExternalLabel(u);
        unsigned int* d0 = (unsigned int*)xindex.get_linklist0(u);
        int size0 = xindex.getListCount((linklistsizeint*)d0);
        tableint* nbr0 = (tableint*)(d0 + 1);
        for (int i = 0; i < size0; i++) {
            tableint v = nbr0[i];
            int lv = (int)xindex.getExternalLabel(v);
            if (lu >= lv)
                continue; // dedup undirected edge
            edges.push_back({dist2_nodes(xindex, u, v), lu, lv});
        }
    }
    // y0 edges (always present => spanning tree guaranteed).
    for (int i = 0; i < (int)N; i++) {
        float w = xindex.fstdistfunc_(
                xX + (size_t)i * d, y0vec, xindex.dist_func_param_);
        edges.push_back({w, i, (int)N});
    }

    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        return a.w < b.w;
    });

    DSU dsu((int)N + 1);
    std::vector<std::vector<int>> adj(N + 1);
    size_t added = 0;
    for (const Edge& e : edges) {
        if (dsu.unite(e.a, e.b)) {
            adj[e.a].push_back(e.b);
            adj[e.b].push_back(e.a);
            if (++added == N) // |X|+1 nodes => N tree edges
                break;
        }
    }

    // Root the MST at y0 (= N), BFS so parents precede children.
    WindowOrder wo;
    wo.parent.assign(N, -1);
    wo.order.reserve(N);
    std::vector<char> seen(N + 1, 0);
    std::queue<int> bfs;
    bfs.push((int)N);
    seen[N] = 1;
    while (!bfs.empty()) {
        int u = bfs.front();
        bfs.pop();
        for (int v : adj[u]) {
            if (seen[v])
                continue;
            seen[v] = 1;
            wo.parent[v] = (u == (int)N) ? -1 : u; // -1 => slide from y0
            wo.order.push_back(v);
            bfs.push(v);
        }
    }
    return wo;
}
