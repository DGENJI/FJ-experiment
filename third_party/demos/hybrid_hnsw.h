/*
 * hybrid_hnsw.h -- shared, atomic search primitives for the header-only hnswlib
 * HNSW index, used by the demos in this folder (two-hop.cpp, reuse.cpp).
 *
 * The HNSW search is decomposed into reusable pieces so that callers can mix and
 * match them:
 *
 *   greedyDescend(...)   -- descend the upper layers, return a base-layer entry.
 *   searchBaseLayer(...) -- the atomic level-0 traversal. It starts from an
 *                           explicit seed set (a single descent entry point, or
 *                           the result set of a previous query) and supports two
 *                           expansion strategies selected by `SearchMode`:
 *                             BEAM    -- standard HNSW best-first beam search,
 *                             TWO_HOP -- ACORN-style neighbor-of-neighbor search.
 *   searchKnnHybrid(...) -- full top-to-bottom search: descend then base layer.
 *   searchKnnReuse(...)  -- skip the upper layers; seed the base layer directly
 *                           with another query's results.
 *
 * All searches take a filter predicate `keep(internal_id)`; pass a predicate that
 * always returns true for an unfiltered search. Only filter-passing nodes ever
 * enter the result set; in TWO_HOP mode filtered-out nodes are still traversed
 * through as bridges. Predicates and seeds use hnswlib *internal* storage ids
 * (not external labels) so the hot loop avoids a label lookup.
 */

#pragma once

#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "dist_counter.h"

namespace hybrid {

typedef unsigned int tableint;         // matches hnswlib::tableint
typedef unsigned int linklistsizeint;  // matches hnswlib::linklistsizeint

// Base-layer expansion strategy.
enum class SearchMode {
    BEAM,     // standard HNSW best-first beam search (unbounded / exhaustive stop)
    ONE_HOP,  // bounded one-hop (faiss-HNSW style): same MinimaxHeap + count_below
              // stop as TWO_HOP, expands only direct neighbors, keeps non-passers
              // in the frontier to navigate. The fair single-hop peer of TWO_HOP.
    TWO_HOP,  // ACORN-style: expand neighbors-of-neighbors, bridging through
              // filtered-out nodes; only filter-passing nodes are kept
};

inline SearchMode parse_mode(const char* s) {
    return (s && (s[0] == 'b' || s[0] == 'B')) ? SearchMode::BEAM
                                               : SearchMode::TWO_HOP;
}

inline const char* mode_name(SearchMode m) {
    return m == SearchMode::BEAM ? "beam" : "two-hop";
}

template <typename dist_t>
struct CompareByFirst {
    bool operator()(
            std::pair<dist_t, tableint> const& a,
            std::pair<dist_t, tableint> const& b) const noexcept {
        return a.first < b.first;
    }
};

template <typename dist_t>
using ResultHeap = std::priority_queue<
        std::pair<dist_t, tableint>,
        std::vector<std::pair<dist_t, tableint>>,
        CompareByFirst<dist_t>>;

// Faithful port of faiss HNSW::MinimaxHeap (used by ACORN's hybrid search). A
// bounded set of capacity `n`: push keeps the n smallest distances (rejecting
// farther ones once full); pop_min tombstones the closest valid entry but leaves
// its distance in the array; count_below(thresh) counts ALL slots (including
// tombstones, i.e. already-popped nodes) with distance < thresh. The search uses
// count_below(d0) >= ef as its stop -- i.e. stop once ef already-processed nodes
// are closer than the current one. Operations are O(n); n is the small efSearch.
static const tableint kTomb = (tableint)-1;

template <typename dist_t>
struct MinimaxHeap {
    std::vector<dist_t> dis;
    std::vector<tableint> ids;  // kTomb marks a popped slot
    int n;                      // capacity
    int nvalid = 0;             // non-tombstone entries
    explicit MinimaxHeap(int cap) : n(cap) {}
    int size() const { return nvalid; }
    void push(tableint id, dist_t v) {
        if ((int)dis.size() < n) {  // room: append
            dis.push_back(v);
            ids.push_back(id);
            nvalid++;
            return;
        }
        int mx = 0;  // full: evict the farthest slot if this one is closer
        for (int i = 1; i < (int)dis.size(); i++)
            if (dis[i] > dis[mx])
                mx = i;
        if (v >= dis[mx])
            return;
        if (ids[mx] != kTomb)
            nvalid--;
        dis[mx] = v;
        ids[mx] = id;
        nvalid++;
    }
    tableint pop_min(dist_t* vmin) {
        int mn = -1;
        for (int i = 0; i < (int)dis.size(); i++)
            if (ids[i] != kTomb && (mn < 0 || dis[i] < dis[mn]))
                mn = i;
        if (mn < 0)
            return kTomb;
        *vmin = dis[mn];
        tableint r = ids[mn];
        ids[mn] = kTomb;  // tombstone (distance kept for count_below)
        nvalid--;
        return r;
    }
    int count_below(dist_t thresh) const {
        int c = 0;
        for (int i = 0; i < (int)dis.size(); i++)
            if (dis[i] < thresh)
                c++;
        return c;
    }
};

// Greedy descent through the upper layers (levels > 0); returns the internal id
// of the best entry point on the base layer. Identical to plain HNSW.
template <typename dist_t>
tableint greedyDescend(
        hnswlib::HierarchicalNSW<dist_t>& index, const void* query) {
    auto dist_to = [&](tableint id) -> dist_t {
        distc::tick();
        return index.fstdistfunc_(
                query, index.getDataByInternalId(id), index.dist_func_param_);
    };
    tableint currObj = index.enterpoint_node_;
    dist_t curdist = dist_to(currObj);
    for (int level = index.maxlevel_; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int* data =
                    (unsigned int*)index.get_linklist(currObj, level);
            int size = index.getListCount((linklistsizeint*)data);
            tableint* datal = (tableint*)(data + 1);
            for (int i = 0; i < size; i++) {
                tableint cand = datal[i];
                dist_t d = dist_to(cand);
                if (d < curdist) {
                    curdist = d;
                    currObj = cand;
                    changed = true;
                }
            }
        }
    }
    return currObj;
}

// Filter-aware two-hop descent (ACORN's hybrid_greedy_update_nearest). Like the
// plain descent but, at each upper level, it also looks at neighbors-of-neighbors
// and steers toward filter-passing nodes, so the base layer starts from an entry
// near the filter-passing region rather than the global nearest point.
template <typename dist_t, typename FilterFn>
tableint greedyDescendHybrid(
        hnswlib::HierarchicalNSW<dist_t>& index,
        const void* query,
        const FilterFn& keep) {
    auto dist_to = [&](tableint id) -> dist_t {
        distc::tick();
        return index.fstdistfunc_(
                query, index.getDataByInternalId(id), index.dist_func_param_);
    };
    tableint nearest = index.enterpoint_node_;
    dist_t d_nearest = dist_to(nearest);
    const int found_cap = (int)index.maxM_;  // ACORN caps descent at M per step
    for (int level = index.maxlevel_; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            int num_found = 0;
            unsigned int* data = (unsigned int*)index.get_linklist(nearest, level);
            int size = index.getListCount((linklistsizeint*)data);
            tableint* datal = (tableint*)(data + 1);
            for (int i = 0; i < size; i++) {
                tableint v = datal[i];
                if (keep(v)) {
                    num_found++;
                    dist_t dis = dist_to(v);
                    if (dis < d_nearest || !keep(nearest)) {
                        nearest = v;
                        d_nearest = dis;
                        changed = true;
                    }
                    if (num_found >= found_cap)
                        break;
                }
                // second hop: neighbors of v at this level
                unsigned int* data2 = (unsigned int*)index.get_linklist(v, level);
                int size2 = index.getListCount((linklistsizeint*)data2);
                tableint* datal2 = (tableint*)(data2 + 1);
                for (int j = 0; j < size2; j++) {
                    tableint v2 = datal2[j];
                    if (!keep(v2))
                        continue;
                    num_found++;
                    dist_t dis2 = dist_to(v2);
                    if (dis2 < d_nearest || !keep(nearest)) {
                        nearest = v2;
                        d_nearest = dis2;
                        changed = true;
                    }
                    if (num_found >= found_cap)
                        break;
                }
            }
        }
    }
    return nearest;
}

/*
 * Atomic base-layer (level 0) search -- the shared core of every search here.
 *
 *   index : a built hnswlib HierarchicalNSW
 *   query : pointer to the query vector
 *   ef    : beam width; the result heap holds up to `ef` filter-passing nodes
 *   keep  : predicate keep(internal_id) -> passes the filter?
 *   seeds : initial candidate set (internal ids). It does NOT descend the upper
 *           layers -- exploration starts from exactly these nodes, whether that
 *           is one descent entry point or a whole previous-query result set.
 *   mode  : BEAM or TWO_HOP expansion.
 *
 * Returns a max-heap of up to `ef` (distance, internal_id) results.
 */
template <typename dist_t, typename FilterFn>
ResultHeap<dist_t> searchBaseLayer(
        hnswlib::HierarchicalNSW<dist_t>& index,
        const void* query,
        size_t ef,
        const FilterFn& keep,
        const std::vector<tableint>& seeds,
        SearchMode mode) {
    ResultHeap<dist_t> top_candidates;  // best <= ef filter-passing results
    if (index.cur_element_count == 0 || seeds.empty())
        return top_candidates;

    auto dist_to = [&](tableint id) -> dist_t {
        distc::tick();
        return index.fstdistfunc_(
                query, index.getDataByInternalId(id), index.dist_func_param_);
    };

    hnswlib::VisitedList* vl = index.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type* visited = vl->mass;
    hnswlib::vl_type tag = vl->curV;

    dist_t lowerBound = std::numeric_limits<dist_t>::max();
    auto pushResult = [&](tableint id, dist_t d) {
        top_candidates.emplace(d, id);
        if (top_candidates.size() > ef)
            top_candidates.pop();
        lowerBound = top_candidates.empty()
                ? std::numeric_limits<dist_t>::max()
                : top_candidates.top().first;
    };

    if (mode == SearchMode::BEAM) {
        // ---- Standard HNSW best-first beam search (filtered) ----
        ResultHeap<dist_t> candidate_set;  // frontier, min-heap via negated dist
        for (tableint s : seeds) {
            if (visited[s] == tag)
                continue;
            visited[s] = tag;
            dist_t ds = dist_to(s);
            candidate_set.emplace(-ds, s);
            if (keep(s))
                pushResult(s, ds);
        }
        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> cur = candidate_set.top();
            dist_t cand_dist = -cur.first;
            if (cand_dist > lowerBound && top_candidates.size() >= ef)
                break;  // frontier can no longer improve the results
            candidate_set.pop();
            unsigned int* d0 = (unsigned int*)index.get_linklist0(cur.second);
            int size0 = index.getListCount((linklistsizeint*)d0);
            tableint* nbr0 = (tableint*)(d0 + 1);
            // visit every neighbor, traverse through all, keep only passers
            for (int i = 0; i < size0; i++) {
                tableint v1 = nbr0[i];
                if (visited[v1] == tag)
                    continue;
                visited[v1] = tag;
                dist_t d1 = dist_to(v1);
                if (top_candidates.size() < ef || d1 < lowerBound) {
                    candidate_set.emplace(-d1, v1);
                    if (keep(v1))
                        pushResult(v1, d1);
                }
            }
        }
    } else if (mode == SearchMode::ONE_HOP) {
        // ---- Bounded one-hop filtered search (faiss-HNSW style) ----
        // Same MinimaxHeap frontier + count_below stop as TWO_HOP, but it expands
        // only direct neighbors and keeps *non-passing* nodes in the frontier so
        // it can navigate through them (a distance is computed for every visited
        // node). This is the fair single-hop peer of TWO_HOP: both are bounded by
        // the same `ef` budget; only the hop count differs.
        MinimaxHeap<dist_t> frontier((int)ef);
        for (tableint s : seeds) {
            if (visited[s] == tag)
                continue;
            visited[s] = tag;
            dist_t ds = dist_to(s);
            frontier.push(s, ds);
            if (keep(s))
                pushResult(s, ds);
        }
        while (frontier.size() > 0) {
            dist_t d0;
            tableint v0 = frontier.pop_min(&d0);
            if (v0 == kTomb)
                break;
            if (frontier.count_below(d0) >= (int)ef)
                break;
            unsigned int* d0p = (unsigned int*)index.get_linklist0(v0);
            int size0 = index.getListCount((linklistsizeint*)d0p);
            tableint* nbr0 = (tableint*)(d0p + 1);
            for (int i = 0; i < size0; i++) {
                tableint v1 = nbr0[i];
                if (visited[v1] == tag)
                    continue;
                visited[v1] = tag;
                dist_t d1 = dist_to(v1);  // distance for every visited node
                frontier.push(v1, d1);    // keep all nodes (passers + bridges)
                if (keep(v1))
                    pushResult(v1, d1);  // only passers become results
            }
        }
    } else {
        // ---- ACORN-style two-hop search ----
        // Frontier is a bounded (ef) MinimaxHeap of filter-passing nodes that is
        // drained to empty (ACORN's count_below stop never fires); farther nodes
        // are rejected by the bound, which keeps the cost finite. Each step scans
        // neighbors AND neighbors-of-neighbors, bridging through filtered-out
        // nodes, and only filter-passing nodes are ever enqueued.
        MinimaxHeap<dist_t> frontier((int)ef);
        for (tableint s : seeds) {
            if (visited[s] == tag)
                continue;
            visited[s] = tag;
            dist_t ds = dist_to(s);
            frontier.push(s, ds);
            if (keep(s))
                pushResult(s, ds);
        }
        auto offer = [&](tableint id, dist_t d) {
            frontier.push(id, d);
            pushResult(id, d);
        };
        // ACORN caps the filter-passing nodes explored per expansion at 2*M,
        // which bounds the neighbor-of-neighbor blow-up at high selectivity.
        // Faithful to ACORN's `keep_expanding`: hitting the cap inside a 2nd-hop
        // scan ends only THAT scan (the 1st-hop loop keeps going, so each later
        // neighbour still contributes its first passer); hitting it on a 1st-hop
        // passer ends the whole expansion. Collapsing both into one "stop the
        // node" break -- as an earlier version did -- costs ~0.01 recall at 20%
        // selectivity for ~3% less time. Only matters at high selectivity: at 5%
        // a full two-hop scan rarely reaches the cap at all.
        const int found_cap = 2 * (int)index.maxM_;
        while (frontier.size() > 0) {
            dist_t d0;
            tableint v0 = frontier.pop_min(&d0);
            if (v0 == kTomb)
                break;
            // ACORN's stop: ef already-processed nodes are closer than this one.
            if (frontier.count_below(d0) >= (int)ef)
                break;
            unsigned int* d0p = (unsigned int*)index.get_linklist0(v0);
            int size0 = index.getListCount((linklistsizeint*)d0p);
            tableint* nbr0 = (tableint*)(d0p + 1);
            int num_found = 0;
            for (int i = 0; i < size0; i++) {
                tableint v1 = nbr0[i];
                bool p1 = keep(v1);
                if (p1)
                    num_found++;  // count before visited check (as in ACORN)
                if (visited[v1] == tag)
                    continue;  // settled passer: skip (incl. its expansion)
                if (p1) {
                    visited[v1] = tag;  // settle filter-passing nodes exactly once
                    offer(v1, dist_to(v1));
                    if (num_found >= found_cap)
                        break;
                }
                // Expand v1's neighbors whether or not v1 passed: a filtered-out
                // v1 is left unvisited so it keeps serving as a bridge.
                unsigned int* d1 = (unsigned int*)index.get_linklist0(v1);
                int size1 = index.getListCount((linklistsizeint*)d1);
                tableint* nbr1 = (tableint*)(d1 + 1);
                for (int j = 0; j < size1; j++) {
                    tableint v2 = nbr1[j];
                    if (!keep(v2))
                        continue;  // bridges in the 2nd hop are not enqueued
                    num_found++;
                    if (visited[v2] != tag) {
                        visited[v2] = tag;
                        offer(v2, dist_to(v2));
                    }
                    if (num_found >= found_cap)
                        break;  // ends this 2nd-hop scan only (see found_cap)
                }
            }
        }
    }

    index.visited_list_pool_->releaseVisitedList(vl);
    return top_candidates;
}

// Trim an internal-id result heap to k and convert to (distance, external label).
template <typename dist_t>
std::priority_queue<std::pair<dist_t, hnswlib::labeltype>> toLabelHeap(
        hnswlib::HierarchicalNSW<dist_t>& index,
        ResultHeap<dist_t> top,
        size_t k) {
    while (top.size() > k)
        top.pop();
    std::priority_queue<std::pair<dist_t, hnswlib::labeltype>> out;
    while (!top.empty()) {
        out.emplace(top.top().first, index.getExternalLabel(top.top().second));
        top.pop();
    }
    return out;
}

// Trim an internal-id result heap to k and return the internal ids (e.g. to feed
// as seeds into searchKnnReuse).
template <typename dist_t>
std::vector<tableint> heapInternalIds(ResultHeap<dist_t> top, size_t k) {
    while (top.size() > k)
        top.pop();
    std::vector<tableint> ids;
    ids.reserve(top.size());
    while (!top.empty()) {
        ids.push_back(top.top().second);
        top.pop();
    }
    return ids;
}

// Full top-to-bottom k-NN search: greedy descent + base-layer search.
template <typename dist_t, typename FilterFn>
std::priority_queue<std::pair<dist_t, hnswlib::labeltype>> searchKnnHybrid(
        hnswlib::HierarchicalNSW<dist_t>& index,
        const void* query,
        size_t k,
        size_t ef,
        const FilterFn& keep,
        SearchMode mode) {
    if (index.cur_element_count == 0)
        return std::priority_queue<std::pair<dist_t, hnswlib::labeltype>>();
    // Both modes use the plain greedy descent to pick the base-layer entry.
    // (greedyDescendHybrid above is ACORN's filter-aware descent, kept for
    // reference; empirically it gave worse entries here, so plain descent wins.)
    tableint entry = greedyDescend(index, query);
    ResultHeap<dist_t> top = searchBaseLayer(
            index, query, ef, keep, std::vector<tableint>{entry}, mode);
    return toLabelHeap(index, std::move(top), k);
}

// Reuse search: skip the upper layers and seed the base layer directly with
// `seeds` (typically a previous, related query's result set).
template <typename dist_t, typename FilterFn>
std::priority_queue<std::pair<dist_t, hnswlib::labeltype>> searchKnnReuse(
        hnswlib::HierarchicalNSW<dist_t>& index,
        const void* query,
        size_t k,
        size_t ef,
        const FilterFn& keep,
        const std::vector<tableint>& seeds,
        SearchMode mode) {
    ResultHeap<dist_t> top =
            searchBaseLayer(index, query, ef, keep, seeds, mode);
    return toLabelHeap(index, std::move(top), k);
}

}  // namespace hybrid
