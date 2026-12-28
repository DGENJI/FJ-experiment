// sj_fused.h -- the phi-MST from HNSW's own insertion search (no extra search).
//
// add_point_collect() is hnswlib's HierarchicalNSW::addPoint (third_party/hnswlib,
// not modified) copied line for line for the case it is used in here: a new label,
// no deleted elements. The only addition: at level 0, the efC candidates that
// addPoint's own searchBaseLayer returns -- the list the neighbour heuristic then
// prunes to M links -- are copied out (sorted by distance) before
// mutuallyConnectNewElement consumes them. The graph is therefore byte-identical
// to the one addPoint builds (checked by `sj_build fusedcheck`).
//
// build_index_fused() inserts rows 0..n-1 in order (external label = row, as in
// bench::build_index) and calls pick(i, cands) for every point after the first,
// where cands are the candidates of point i among the points inserted before it.
#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "demos/bench_utils.h"

namespace sj {

using Cand = std::pair<float, hnswlib::tableint>;

template <class OnLevel0>
hnswlib::tableint add_point_collect(hnswlib::HierarchicalNSW<float>& I, const void* data_point,
                                    hnswlib::labeltype label, OnLevel0&& on_level0) {
    using hnswlib::tableint;
    using Queue = std::priority_queue<std::pair<float, tableint>, std::vector<std::pair<float, tableint>>,
                                      hnswlib::HierarchicalNSW<float>::CompareByFirst>;
    tableint cur_c = 0;
    {
        std::unique_lock<std::mutex> lock_table(I.label_lookup_lock);
        if (I.label_lookup_.find(label) != I.label_lookup_.end())
            throw std::runtime_error("add_point_collect: label already present");
        if (I.cur_element_count >= I.max_elements_)
            throw std::runtime_error("The number of elements exceeds the specified limit");
        cur_c = I.cur_element_count;
        I.cur_element_count++;
        I.label_lookup_[label] = cur_c;
    }

    std::unique_lock<std::mutex> lock_el(I.link_list_locks_[cur_c]);
    int curlevel = I.getRandomLevel(I.mult_);
    I.element_levels_[cur_c] = curlevel;

    std::unique_lock<std::mutex> templock(I.global);
    int maxlevelcopy = I.maxlevel_;
    if (curlevel <= maxlevelcopy)
        templock.unlock();
    tableint currObj = I.enterpoint_node_;
    tableint enterpoint_copy = I.enterpoint_node_;

    memset(I.data_level0_memory_ + cur_c * I.size_data_per_element_ + I.offsetLevel0_, 0, I.size_data_per_element_);
    memcpy(I.getExternalLabeLp(cur_c), &label, sizeof(hnswlib::labeltype));
    memcpy(I.getDataByInternalId(cur_c), data_point, I.data_size_);

    if (curlevel) {
        I.linkLists_[cur_c] = (char*)malloc(I.size_links_per_element_ * curlevel + 1);
        if (I.linkLists_[cur_c] == nullptr)
            throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
        memset(I.linkLists_[cur_c], 0, I.size_links_per_element_ * curlevel + 1);
    }

    if ((signed)currObj != -1) {
        if (curlevel < maxlevelcopy) {
            float curdist = I.fstdistfunc_(data_point, I.getDataByInternalId(currObj), I.dist_func_param_);
            for (int level = maxlevelcopy; level > curlevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    std::unique_lock<std::mutex> lock(I.link_list_locks_[currObj]);
                    unsigned int* data = I.get_linklist(currObj, level);
                    int size = I.getListCount(data);
                    tableint* datal = (tableint*)(data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > I.max_elements_)
                            throw std::runtime_error("cand error");
                        float d = I.fstdistfunc_(data_point, I.getDataByInternalId(cand), I.dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        bool epDeleted = I.isMarkedDeleted(enterpoint_copy);
        for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
            Queue top_candidates = I.searchBaseLayer(currObj, data_point, level);
            if (epDeleted) {
                top_candidates.emplace(I.fstdistfunc_(data_point, I.getDataByInternalId(enterpoint_copy), I.dist_func_param_),
                                       enterpoint_copy);
                if (top_candidates.size() > I.ef_construction_)
                    top_candidates.pop();
            }
            if (level == 0) {                       // the one addition: hand out the candidates
                Queue copy = top_candidates;
                std::vector<Cand> cands;
                cands.reserve(copy.size());
                while (!copy.empty()) { cands.push_back(copy.top()); copy.pop(); }
                std::reverse(cands.begin(), cands.end());   // max-heap order -> nearest first
                on_level0(cands);
            }
            currObj = I.mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
        }
    } else {
        I.enterpoint_node_ = 0;
        I.maxlevel_ = curlevel;
    }

    if (curlevel > maxlevelcopy) {
        I.enterpoint_node_ = cur_c;
        I.maxlevel_ = curlevel;
    }
    return cur_c;
}

// pick(i, cands): cands = point i's candidates (nearest first), internal id == row.
template <class Pick>
std::unique_ptr<bench::HnswIndex> build_index_fused(const float* xb, size_t nb, size_t d, size_t M, size_t efC,
                                                    Pick&& pick) {
    auto h = std::unique_ptr<bench::HnswIndex>(new bench::HnswIndex(d, nb, M, efC));
    for (size_t i = 0; i < nb; i++)
        add_point_collect(h->index, xb + i * d, (hnswlib::labeltype)i,
                          [&](const std::vector<Cand>& c) { pick(i, c); });
    return h;
}

}  // namespace sj
