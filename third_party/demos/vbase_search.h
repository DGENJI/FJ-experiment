/*
 * vbase_search.h -- VBASE's filtered top-k, as a baseline in this harness.
 *
 * Ported from MSVBASE (microsoft/MSVBASE @ 1a548db, local copy in theta/MSVBASE):
 *   the stream       thirdparty/hnsw/hnswlib/hnswalg.h
 *                      :: searchKnnIterative / searchBaseLayerSTIterative
 *   the termination  src/topk.cpp :: execFagins
 *   the defaults     src/topk.cpp:594-601  (ef = 0 -> 64, then max(ef,k);
 *                                           term_cond = 0 -> 50)
 *
 * WHY A PORT AND NOT THE REAL SYSTEM
 * MSVBASE builds only through Docker (scripts/dockerbuild.sh), which this box
 * does not have, and it answers queries over the PostgreSQL wire protocol. Even
 * with Docker, a latency drawn through the planner, the executor and libpq is
 * not comparable with the in-process, single-threaded microseconds every other
 * method here reports. So the ALGORITHM is reproduced on the same HNSW graph,
 * with the same distance counter, and the systems overhead is left out. What
 * this measures is VBASE's search strategy, not VBASE the database.
 *
 * THE ALGORITHM
 * The vector index is an UNBOUNDED best-first stream. `cand` holds every node
 * discovered but not yet expanded, ordered by distance, with no ef cap and no
 * result heap inside the traversal. Each step pops the globally nearest
 * unexpanded node, computes a distance to each of its unvisited neighbours
 * (pushing them all), and then emits the popped node as the next tuple. Left
 * alone it would stream the whole graph in approximate distance order.
 *
 * The predicate is a PostgreSQL qual on the index scan *below* the top-k
 * operator, so only passing tuples ever reach the termination logic. The
 * operator keeps a bounded max-heap of the best `ef` passing tuples and counts
 * `consecutive_drops`: passing tuples that failed to improve that heap, reset
 * to zero whenever one does. It stops at `term_cond` of them. That counter is
 * the paper's relaxed monotonicity -- a test for "the distance curve has turned
 * upward and stayed there", in place of a fixed candidate budget.
 *
 * Two consequences worth keeping in mind when reading the numbers:
 *   - Non-passing nodes are still traversed and still cost a distance each, so
 *     they are bridges here just as they are in ACORN's two-hop walk. The
 *     difference is that VBASE expands strictly in best-first order and decides
 *     when to stop, while ACORN expands two hops under a fixed ef.
 *   - `term_cond` counts PASSING tuples. At selectivity s, collecting
 *     term_cond consecutive passers means streaming on the order of
 *     term_cond/s nodes, so the cost floor rises as the filter gets rarer.
 *
 * DISTANCE ACCOUNTING
 * One tick per distance actually computed on a node: the descent, the entry
 * point, and each neighbour at discovery. searchBaseLayerSTIterative also
 * recomputes the distance of every popped node (hnswalg.h:388) purely to fill
 * its result struct -- a value it already had. That recomputation is an
 * artifact of their iterator API, trivially cacheable, and would add one tick
 * per streamed node for no algorithmic reason, so it is NOT counted here. The
 * choice is in VBASE's favour.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "dist_counter.h"
#include "hnswlib/hnswlib.h"
#include "hybrid_hnsw.h"   // greedyDescend: the same upper-level descent

namespace vbase {

using hnswlib::linklistsizeint;
using hnswlib::tableint;

// Reused across probes so a join does not reallocate a visited array per probe.
struct Workspace {
    std::vector<std::uint32_t> stamp;
    std::uint32_t cur = 0;
    void ensure(size_t n) {
        if (stamp.size() < n) stamp.assign(n, 0);
    }
    void bump() {
        if (++cur == 0) {               // wrapped: clear once, restart at 1
            std::fill(stamp.begin(), stamp.end(), 0);
            cur = 1;
        }
    }
};

struct Cand {
    float d;
    tableint id;
};
struct Farther {   // -> min-heap on distance (the stream)
    bool operator()(const Cand& a, const Cand& b) const { return a.d > b.d; }
};
struct Nearer {    // -> max-heap on distance (the bounded result heap)
    bool operator()(const Cand& a, const Cand& b) const { return a.d < b.d; }
};

// Returns the k nearest filter-passing nodes found before termination, nearest
// first. Fewer than k means the stream terminated first -- a real recall miss,
// not an error. `seeds` is empty for the plain baseline; passing a parent's
// window makes it the SimJoin-reuse variant.
template <class Filter>
std::vector<tableint> search(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef,
        size_t term_cond,
        const Filter& keep,
        Workspace& ws,
        const std::vector<tableint>& seeds = std::vector<tableint>()) {
    if (ef < k) ef = k;                 // src/topk.cpp:597, ef = max(ef, k)
    if (term_cond < 1) term_cond = 1;

    const size_t n = index.cur_element_count;
    ws.ensure(n);
    ws.bump();
    const std::uint32_t tag = ws.cur;

    auto dist_to = [&](tableint id) -> float {
        distc::tick();
        return index.fstdistfunc_(
                query, index.getDataByInternalId(id), index.dist_func_param_);
    };

    std::priority_queue<Cand, std::vector<Cand>, Farther> cand;
    std::priority_queue<Cand, std::vector<Cand>, Nearer> top;

    // searchKnnIterative's isFirst branch: descend the upper levels, then seed
    // the base-layer stream with that entry point.
    tableint entry = hybrid::greedyDescend(index, query);
    ws.stamp[entry] = tag;
    cand.push({dist_to(entry), entry});
    for (tableint s : seeds) {
        if (s >= n || ws.stamp[s] == tag) continue;
        ws.stamp[s] = tag;
        cand.push({dist_to(s), s});
    }

    size_t drops = 0;
    while (!cand.empty()) {
        const Cand cur = cand.top();
        cand.pop();

        // expand the popped node: one distance per unvisited neighbour
        unsigned int* ll = (unsigned int*)index.get_linklist0(cur.id);
        const int sz = index.getListCount((linklistsizeint*)ll);
        tableint* nbr = (tableint*)(ll + 1);
        for (int j = 0; j < sz; j++) {
            const tableint v = nbr[j];
            if (ws.stamp[v] == tag) continue;
            ws.stamp[v] = tag;
            cand.push({dist_to(v), v});
        }

        // emit it as the next tuple; the qual below drops the non-passers, so
        // they never touch the heap or the counter
        if (!keep(cur.id)) continue;

        drops++;
        if (top.size() < ef || top.top().d > cur.d) {
            if (top.size() == ef) top.pop();
            top.push(cur);
            drops = 0;                  // the heap moved: streak restarts
        }
        if (drops >= term_cond) break;  // relaxed monotonicity fired
    }

    std::vector<Cand> out;
    out.reserve(top.size());
    while (!top.empty()) {
        out.push_back(top.top());
        top.pop();
    }
    std::sort(out.begin(), out.end(),
              [](const Cand& a, const Cand& b) { return a.d < b.d; });
    std::vector<tableint> ids;
    ids.reserve(std::min(k, out.size()));
    for (size_t i = 0; i < out.size() && i < k; i++) ids.push_back(out[i].id);
    return ids;
}

} // namespace vbase
