/*
 * mst_construct.h -- build an approximate MST over X *during* HNSW construction,
 * label-aware, to serve as the join-window order for a filtered SimJoin.
 *
 * hnswlib IS NOT MODIFIED. HNSW construction is insertion-based, so the MST is
 * grown by the same insertions: before each addPoint() we run one ordinary
 * public-API search over the prefix already inserted -- the same candidate set
 * HNSW's own construction sees -- and make a locally optimal choice of parent
 * from it. addPoint() then runs untouched.
 *
 * THE RULE (per incoming point x_i, with label a_i):
 *   1. get its efC approximate nearest neighbours among the points already
 *      inserted, ordered by distance;
 *   2. connect x_i to the NEAREST CANDIDATE WITH THE SAME LABEL, searching only
 *      the first `delta` candidates (delta < efC);
 *   3. if none of those first `delta` candidates shares a_i, connect x_i to
 *      candidate 0 -- the nearest candidate regardless of label.
 *
 * Why the label matters. In the filtered join each x queries {y : attr[y] ==
 * a(x)}, so a parent that shares x's label has a cached window that is ENTIRELY
 * filter-passing for x -- k already-passing, already-near seeds. A parent with a
 * different label gives only geometric proximity. `delta` is the trade-off knob:
 * a same-label parent further out than `delta` is too distant to be a good warm
 * start, so nearest-overall wins instead. delta = 1 degenerates to the
 * label-agnostic nearest-predecessor rule, which is the natural control.
 *
 * Cost. One extra ef=efC search per inserted point, i.e. roughly one extra
 * construction-time search on top of the one addPoint() already does -- so
 * expect the X index build to take about twice as long. It replaces the offline
 * Kruskal pass (build_window_order in simjoin_core.h), which needs the finished
 * index plus an O(E log E) sort, so the comparison is like-for-like offline work.
 *
 * The resulting tree spans X and every parent precedes its child in insertion
 * order. attach_entry_point() then does the one online step: it inserts the
 * index entry point y0 by the same rule and re-roots the tree there, yielding a
 * WindowOrder the unmodified SimJoin driver consumes as-is.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <queue>
#include <utility>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"
#include "simjoin_core.h"

namespace mstc {

struct MstStats {
    size_t nx = 0;
    size_t same_label = 0;   // parent found by the label rule, within delta
    size_t fallback = 0;     // no same-label candidate within delta -> nearest
    size_t roots = 0;        // no candidate at all (only the first point)
    double mean_parent_dist = 0.0;   // sqrt of mean squared parent distance
    double build_s = 0.0;    // whole pass: addPoint + candidate search + MST
    double mst_s = 0.0;      // just the extra candidate search + parent choice

    double same_label_frac() const {
        size_t linked = same_label + fallback;
        return linked ? (double)same_label / (double)linked : 0.0;
    }
};

// Build X's HNSW index and, in the SAME insertion pass, the approximate MST for
// EVERY attribute set at once.
//
// The candidate list an incoming point sees does not depend on the labels -- it
// is just its efC approximate nearest already-inserted neighbours. Only the
// choice of parent from that list depends on (labels, delta). So one pass over X
// yields as many trees as you have attribute sets, and the expensive part (the
// index build plus one extra ef=efC search per point) is paid once instead of
// once per selectivity.
//
// `label_sets[j]` / `deltas[j]` describe tree j; `parents_out[j]` receives it.
inline std::unique_ptr<bench::HnswIndex> build_index_with_msts(
        const float* xX,
        size_t nx,
        size_t d,
        const std::vector<std::vector<int>>& label_sets,
        const std::vector<size_t>& deltas,
        size_t M,
        size_t efC,
        std::vector<std::vector<int>>* parents_out,
        std::vector<MstStats>* stats_out) {
    const size_t T = label_sets.size();
    auto h = std::unique_ptr<bench::HnswIndex>(
            new bench::HnswIndex(d, nx, M, efC));
    hnswlib::HierarchicalNSW<float>& index = h->index;

    parents_out->assign(T, std::vector<int>(nx, -1));
    stats_out->assign(T, MstStats());
    std::vector<double> dist_sum(T, 0.0);
    for (size_t j = 0; j < T; j++)
        (*stats_out)[j].nx = nx;

    std::vector<std::pair<float, tableint>> cands;
    std::vector<int> clab; // candidate labels, resolved once per insertion
    double t0 = bench::elapsed();
    for (size_t i = 0; i < nx; i++) {
        const float* q = xX + i * d;

        if (index.cur_element_count > 0) {
            double tm = bench::elapsed();
            tableint ep = hybrid::greedyDescend(index, q);
            auto top = hybrid::searchBaseLayer(
                    index, q, efC, keep_all, std::vector<tableint>{ep},
                    hybrid::SearchMode::BEAM);
            cands.clear();
            cands.reserve(top.size());
            while (!top.empty()) {
                cands.push_back(top.top());
                top.pop();
            }
            std::sort(cands.begin(), cands.end(),
                      [](const std::pair<float, tableint>& a,
                         const std::pair<float, tableint>& b) {
                          return a.first < b.first;
                      });
            clab.clear();
            clab.reserve(cands.size());
            for (const auto& c : cands)
                clab.push_back((int)index.getExternalLabel(c.second));

            // one shared candidate list, T independent parent choices
            for (size_t j = 0; j < T; j++) {
                const std::vector<int>& lab = label_sets[j];
                size_t lim = std::min(deltas[j], cands.size());
                int chosen = -1;
                float chosen_d = 0.f;
                for (size_t c = 0; c < lim; c++)
                    if (lab[clab[c]] == lab[i]) { // nearest same-label in delta
                        chosen = clab[c];
                        chosen_d = cands[c].first;
                        (*stats_out)[j].same_label++;
                        break;
                    }
                if (chosen < 0 && !cands.empty()) { // else nearest overall
                    chosen = clab[0];
                    chosen_d = cands[0].first;
                    (*stats_out)[j].fallback++;
                }
                (*parents_out)[j][i] = chosen;
                if (chosen >= 0)
                    dist_sum[j] += chosen_d;
            }
            double el = bench::elapsed() - tm;
            for (size_t j = 0; j < T; j++)
                (*stats_out)[j].mst_s += el;
        } else {
            for (size_t j = 0; j < T; j++)
                (*stats_out)[j].roots++;
        }

        index.addPoint(q, i); // hnswlib's construction, untouched
    }
    double total = bench::elapsed() - t0;
    for (size_t j = 0; j < T; j++) {
        MstStats& st = (*stats_out)[j];
        st.build_s = total; // the shared pass; see the note above
        size_t linked = st.same_label + st.fallback;
        st.mean_parent_dist = linked ? std::sqrt(dist_sum[j] / (double)linked) : 0.0;
    }
    return h;
}

// Single-tree convenience wrapper (unchanged behaviour).
inline std::unique_ptr<bench::HnswIndex> build_index_with_mst(
        const float* xX,
        size_t nx,
        size_t d,
        const std::vector<int>& labels,
        size_t M,
        size_t efC,
        size_t delta,
        std::vector<int>* parent_out,
        MstStats* stats_out) {
    std::vector<std::vector<int>> ps;
    std::vector<MstStats> ss;
    auto h = build_index_with_msts(xX, nx, d, {labels}, {delta}, M, efC, &ps,
                                   &ss);
    *parent_out = std::move(ps[0]);
    *stats_out = ss[0];
    return h;
}

// THE ONE ONLINE STEP. Insert the index entry point y0 into the MST by exactly
// the rule above, then re-root the tree at it: the candidate y0 picks becomes
// the single point with no parent window (parent = -1, i.e. an independent
// query), and BFS from there gives an order in which every parent precedes its
// children. Everything downstream -- run_kjoin_filtered, filtered_slide -- is
// the unmodified SimJoin.
inline WindowOrder attach_entry_point(
        hnswlib::HierarchicalNSW<float>& xindex,
        const std::vector<int>& parent,
        const std::vector<int>& labels,
        const void* y0vec,
        int y0label,
        size_t nx,
        size_t efC,
        size_t delta,
        int* root_out = nullptr) {
    if (delta < 1)
        delta = 1;
    if (delta > efC)
        delta = efC;

    // Same rule, now for y0 against the finished X index.
    int root = 0;
    if (nx > 1 && xindex.cur_element_count > 0) {
        tableint ep = hybrid::greedyDescend(xindex, y0vec);
        auto top = hybrid::searchBaseLayer(
                xindex, y0vec, efC, keep_all, std::vector<tableint>{ep},
                hybrid::SearchMode::BEAM);
        std::vector<std::pair<float, tableint>> cands;
        cands.reserve(top.size());
        while (!top.empty()) {
            cands.push_back(top.top());
            top.pop();
        }
        std::sort(cands.begin(), cands.end(),
                  [](const std::pair<float, tableint>& a,
                     const std::pair<float, tableint>& b) {
                      return a.first < b.first;
                  });
        int chosen = -1;
        size_t lim = std::min(delta, cands.size());
        for (size_t j = 0; j < lim; j++) {
            int cl = (int)xindex.getExternalLabel(cands[j].second);
            if (labels[cl] == y0label) {
                chosen = cl;
                break;
            }
        }
        if (chosen < 0 && !cands.empty())
            chosen = (int)xindex.getExternalLabel(cands[0].second);
        if (chosen >= 0)
            root = chosen;
    }
    if (root_out)
        *root_out = root;

    // Re-root: the MST edges are undirected, so BFS from `root` just reverses
    // the parent pointers along the path to the old insertion-order root. Every
    // edge -- and therefore every parent distance and label match -- is
    // preserved; only the direction of reuse changes for that one path.
    std::vector<std::vector<int>> adj(nx);
    for (size_t i = 0; i < nx; i++)
        if (parent[i] >= 0) {
            adj[i].push_back(parent[i]);
            adj[parent[i]].push_back((int)i);
        }

    WindowOrder wo;
    wo.parent.assign(nx, -1);
    wo.order.reserve(nx);
    std::vector<char> seen(nx, 0);
    std::queue<int> bfs;
    bfs.push(root);
    seen[root] = 1;
    wo.parent[root] = -1; // the one independent query
    wo.order.push_back(root);
    while (!bfs.empty()) {
        int u = bfs.front();
        bfs.pop();
        for (int v : adj[u])
            if (!seen[v]) {
                seen[v] = 1;
                wo.parent[v] = u;
                wo.order.push_back(v);
                bfs.push(v);
            }
    }
    // A disconnected point (cannot happen for the incremental tree, but be
    // safe) simply becomes another independent query.
    for (size_t i = 0; i < nx; i++)
        if (!seen[i]) {
            wo.parent[i] = -1;
            wo.order.push_back((int)i);
        }
    return wo;
}

// ---- persisting a window order -------------------------------------------
// An order depends on (X, M, efC) and, for the label-aware tree, on the
// attribute set -- but never on k or on efSearch. Caching it lets one
// construction pass serve every k and every ef grid.
inline bool save_order(const std::string& path, const WindowOrder& wo) {
    FILE* f = fopen(bench::tmp_path(path).c_str(), "wb");   // atomic: see commit_file
    if (!f)
        return false;
    uint64_t n = wo.parent.size();
    fwrite(&n, sizeof(n), 1, f);
    fwrite(wo.parent.data(), sizeof(int), n, f);
    uint64_t m = wo.order.size();
    fwrite(&m, sizeof(m), 1, f);
    fwrite(wo.order.data(), sizeof(int), m, f);
    fclose(f);
    return bench::commit_file(path);
}

inline bool load_order(const std::string& path, WindowOrder* wo) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        return false;
    uint64_t n = 0, m = 0;
    bool ok = fread(&n, sizeof(n), 1, f) == 1;
    if (ok) {
        wo->parent.resize(n);
        ok = fread(wo->parent.data(), sizeof(int), n, f) == n;
    }
    if (ok)
        ok = fread(&m, sizeof(m), 1, f) == 1;
    if (ok) {
        wo->order.resize(m);
        ok = fread(wo->order.data(), sizeof(int), m, f) == m;
    }
    fclose(f);
    return ok;
}

} // namespace mstc
