/*
 * sj_build.cpp -- graphs and join trees for the filtered self-join.
 *
 * Stage "hnsw"  (single-threaded, insertion order = row order)
 *   Builds the HNSW index (M, efC) and, IN THE SAME INSERTION PASS, the
 *   phi-MST parent of every node (mst_construct.h, unchanged): before each
 *   addPoint, one efC search over the prefix already inserted; among the FIRST
 *   phi candidates pick the nearest one with the same label, else the nearest
 *   candidate. hnswlib is not modified. Then y0 = the HNSW entry point is
 *   inserted (below), once per filter.
 *     -> index/hnsw_M<M>_efc<efC>.bin, trees/phimst_hnsw_{eq,neq}.tree
 *
 * Stage "nsg"   (needs gt/knn100.* and the GitHub NSG index built from it)
 *   phi-AMST: for each node v look at its first phi neighbours in the kNN graph
 *   (the graph NSG is built from). If at least one of them has v's label, drop
 *   ALL of v's kNN edges to neighbours with a different label; otherwise keep
 *   v's edges unchanged. Kruskal on the remaining edges (undirected, weight =
 *   squared L2), with y0 = the NSG navigating node inserted as below.
 *     -> trees/phiamst_nsg_{eq,neq}.tree
 *
 * phi = the number of distinct labels (env PHI overrides). With 500 labels this
 * exceeds both candidate lists, so the rule looks at all efC = 200 HNSW
 * candidates and all 100 kNN neighbours.
 *
 * Inserting y0 (both stages; per-probe selectivity varies on these datasets).
 *   1. One ANNS for y0 over X on that graph (HNSW: descent + beam ef = Y0_EF;
 *      NSG: GitHub search L = Y0_EF); its first Y0_K = 100 results are y0's
 *      kNN, and y0's "results" that its children start from.
 *   2. Among those 100, the Y0_FORCE = 10 with the HIGHEST selectivity under
 *      the filter (ties: nearer first) are forced to be y0's children:
 *        eq   selectivity(r) = |{y : attr[y] == attr[r]}| / n
 *        neq  selectivity(r) = |{y : attr[y] != attr[r]}| / n
 *   3. Kruskal runs for the other nodes on the tree edges (no other y0 edges),
 *      starting from the forced edges. y0's children are exactly these 10.
 *   Because selectivity is filter-specific, eq and neq get separate trees; they
 *   differ only in y0's children.
 *
 * Stage "kruskal"   (needs gt/knn100.* and the NSG index)
 *   SimJoin's own window order (simjoin_core.h build_window_order), on NSG's
 *   side: Kruskal over the exact 100-NN graph plus an edge (i, y0) of weight
 *   d(x_i, y0) for EVERY i, rooted at y0 = the NSG navigating node. Labels are
 *   not used. A child of y0 runs an independent query.
 *     -> trees/kruskal_nsg.tree
 *
 *   sj_build hnsw BASE WORK ATTR.ivecs
 *   sj_build nsg  BASE WORK ATTR.ivecs
 *   sj_build kruskal BASE WORK ATTR.ivecs
 *   env: M (32) EFC (200) Y0_EF (200) Y0_K (100) Y0_FORCE (10) PHI (#labels)
 */
#include <sys/stat.h>

#include <cmath>
#include <map>

#include "demos/mst_construct.h"
#include "sj_common.h"

namespace {

struct TreeReport {
    double same = 0, meanlen = 0; size_t edges = 0, maxkids = 0, maxdepth = 0; double meandepth = 0;
};

TreeReport describe(const sj::Tree& t, const std::vector<int>& lab, const float* X, size_t d,
                    hnswlib::DISTFUNC<float> fn, void* prm) {
    TreeReport r; const size_t n = t.parent.size();
    std::vector<int> depth(n, 0);
    double len = 0; size_t same = 0, e = 0, dsum = 0;
    for (int x : t.order) {
        int p = t.parent[x];
        if (p >= 0) {
            depth[x] = depth[p] + 1; e++;
            same += lab[x] == lab[p];
            len += std::sqrt(fn(X + (size_t)x * d, X + (size_t)p * d, prm));
        } else depth[x] = 1;
        dsum += depth[x]; r.maxdepth = std::max(r.maxdepth, (size_t)depth[x]);
    }
    for (size_t i = 0; i < n; i++) r.maxkids = std::max(r.maxkids, (size_t)(t.coff[i + 1] - t.coff[i]));
    r.maxkids = std::max(r.maxkids, t.y0kids.size());
    r.edges = e; r.same = e ? (double)same / e : 0; r.meanlen = e ? len / e : 0; r.meandepth = (double)dsum / n;
    return r;
}

void print_tree(const char* name, const std::string& filt, const sj::Tree& t, const sj::KruskalStats& ks,
                const TreeReport& r) {
    printf("TREE,%s,%s,y0=%d,edges_in=%zu,forced=%zu,tree_edges=%zu,y0_kids=%zu,other_roots=%zu,"
           "same_label_edges=%.4f,mean_edge_len=%.2f,max_children=%zu,depth_mean=%.1f,depth_max=%zu\n",
           name, filt.c_str(), t.y0, ks.edges_in, ks.forced, ks.tree_edges, ks.y0_kids, ks.other_roots, r.same,
           r.meanlen, r.maxkids, r.meandepth, r.maxdepth);
}

// The Y0_FORCE nodes among y0's ANNS results with the highest selectivity
// under `filt` (ties: nearer first; y0win is nearest first).
std::vector<int> forced_children(const std::vector<uint32_t>& y0win, const std::vector<int>& lab,
                                 const std::map<int, size_t>& cnt, size_t n, const std::string& filt,
                                 size_t nforce, const char* tag) {
    const bool eq = filt == "eq";
    auto sel = [&](uint32_t r) {
        double s = (double)cnt.at(lab[r]) / n;
        return eq ? s : 1.0 - s;
    };
    std::vector<size_t> idx(y0win.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return sel(y0win[a]) > sel(y0win[b]); });
    std::vector<int> f;
    printf("Y0FORCE,%s,%s:", tag, filt.c_str());
    for (size_t i = 0; i < idx.size() && f.size() < nforce; i++) {
        uint32_t r = y0win[idx[i]];
        f.push_back((int)r);
        printf(" %u(rank %zu, label %d, sel %.4f)", r, idx[i], lab[r], sel(r));
    }
    printf("\n");
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) { fprintf(stderr, "usage: %s hnsw|nsg|kruskal BASE WORK ATTR.ivecs\n", argv[0]); return 2; }
    const std::string stage = argv[1], work = argv[3];
    const size_t M = (size_t)sj::envlist("M", {32})[0];
    const size_t EFC = (size_t)sj::envlist("EFC", {200})[0];
    const size_t Y0_EF = (size_t)sj::envlist("Y0_EF", {200})[0];
    const size_t Y0_K = (size_t)sj::envlist("Y0_K", {100})[0];
    const size_t Y0_FORCE = (size_t)sj::envlist("Y0_FORCE", {10})[0];
    double t0 = bench::elapsed();
    size_t d, n;
    float* X = bench::fvecs_read(argv[2], &d, &n);
    std::vector<int> lab = bench::read_attributes(argv[4]);
    if (lab.size() != n) { fprintf(stderr, "attribute count mismatch\n"); return 1; }
    std::map<int, size_t> cnt;
    for (int a : lab) cnt[a]++;
    const size_t PHI = (size_t)sj::envlist("PHI", {(double)cnt.size()})[0];
    printf("[%.1f s] base %zu x %zu, %zu distinct labels -> phi = %zu\n", bench::elapsed() - t0, n, d, cnt.size(), PHI);
    const std::vector<std::string> filters = {"eq", "neq"};
    mkdir((work + "/trees").c_str(), 0755);
    mkdir((work + "/index").c_str(), 0755);
    hnswlib::L2Space sp(d);
    auto fn = sp.get_dist_func(); void* prm = sp.get_dist_func_param();
    char hpath[512]; snprintf(hpath, sizeof(hpath), "%s/index/hnsw_M%zu_efc%zu.bin", work.c_str(), M, EFC);

    if (stage == "hnsw") {
        std::vector<std::vector<int>> parents; std::vector<mstc::MstStats> st;
        printf("[%.1f s] building HNSW M=%zu efC=%zu over %zu points + phi-MST (phi = %zu), single thread\n",
               bench::elapsed() - t0, M, EFC, n, PHI);
        auto h = mstc::build_index_with_msts(X, n, d, {lab}, {PHI}, M, EFC, &parents, &st);
        auto& index = h->index;
        for (size_t i = 0; i < n; i++)
            if (index.getExternalLabel((tableint)i) != i) { fprintf(stderr, "internal id != row\n"); return 1; }
        index.saveIndex(hpath);
        printf("[%.1f s] HNSW built in %.1f s (incl. phi-MST candidate searches %.1f s) -> %s  maxlevel=%d ep=%u\n",
               bench::elapsed() - t0, st[0].build_s, st[0].mst_s, hpath, index.maxlevel_, index.enterpoint_node_);
        const mstc::MstStats& s = st[0];
        printf("PHIMST,phi=%zu,same_label_parent=%zu,fallback_nearest=%zu,no_candidate=%zu,same_frac=%.4f\n",
               PHI, s.same_label, s.fallback, s.roots, s.same_label_frac());
        // y0 ANNS on X
        const int y0 = (int)index.enterpoint_node_;
        const float* qy = X + (size_t)y0 * d;
        tableint ep = hybrid::greedyDescend(index, qy);
        auto top = hybrid::searchBaseLayer(index, qy, Y0_EF, keep_all, std::vector<tableint>{ep}, hybrid::SearchMode::BEAM);
        std::vector<std::pair<float, tableint>> cand;
        while (!top.empty()) { cand.push_back(top.top()); top.pop(); }
        std::sort(cand.begin(), cand.end());
        std::vector<uint32_t> y0win;
        for (size_t i = 0; i < cand.size() && i < Y0_K; i++) y0win.push_back(cand[i].second);
        for (const std::string& filt : filters) {
            std::vector<int> forced = forced_children(y0win, lab, cnt, n, filt, Y0_FORCE, "phimst_hnsw");
            std::vector<sj::Edge> E; E.reserve(n);
            for (size_t i = 0; i < n; i++) {
                int p = parents[0][i];
                if (p >= 0) E.push_back({fn(X + i * d, X + (size_t)p * d, prm), (int)i, p});
            }
            sj::KruskalStats ks;
            sj::Tree t = sj::kruskal_tree(E, n, y0, y0win, &ks, &forced);
            t.save(work + "/trees/phimst_hnsw_" + filt + ".tree");
            print_tree("phimst_hnsw", filt, t, ks, describe(t, lab, X, d, fn, prm));
        }
    } else if (stage == "nsg") {
        size_t kn, kk, kn2, kk2;
        std::vector<int> KI = sj::read_vecs<int>(work + "/gt/knn100.ivecs", &kn, &kk);
        std::vector<float> KD = sj::read_vecs<float>(work + "/gt/knn100.fvecs", &kn2, &kk2);
        if (kn != n || kn2 != n || kk != kk2) { fprintf(stderr, "knn graph shape mismatch\n"); return 1; }
        sj::NSG g = sj::load_nsg(work + "/index/nsg.nsg", n);
        printf("[%.1f s] kNN graph %zu x %zu, NSG width=%u ep=%u edges=%zu\n", bench::elapsed() - t0, n, kk, g.width, g.ep, g.nbr.size());
        sj::Visited vis(n); std::mt19937 rng(20261217);
        sj::NsgCtx c{X, d, fn, prm, &g, &vis, &rng};
        const int y0 = (int)g.ep;
        vis.next(); std::vector<uint32_t> init; sj::nsg_fresh_init(c, Y0_EF, init);
        auto pool = sj::nsg_pool(c, X + (size_t)y0 * d, Y0_EF, init);
        std::vector<uint32_t> y0win;
        for (size_t i = 0; i < pool.size() && i < Y0_K; i++) y0win.push_back(pool[i].id);
        // phi-AMST edge set (filter-independent)
        std::vector<sj::Edge> E0; E0.reserve(n * kk / 2);
        size_t filtered_nodes = 0;
        for (size_t v = 0; v < n; v++) {
            const int* nb = KI.data() + v * kk; const float* nd = KD.data() + v * kk;
            bool similar = false;
            for (size_t r = 0; r < PHI && r < kk; r++) if (nb[r] >= 0 && lab[nb[r]] == lab[v]) { similar = true; break; }
            filtered_nodes += similar;
            for (size_t r = 0; r < kk; r++) {
                if (nb[r] < 0) continue;
                if (similar && lab[nb[r]] != lab[v]) continue;
                E0.push_back({nd[r], (int)v, nb[r]});
            }
        }
        printf("PHIAMST,phi=%zu,nodes_filtered=%zu (%.4f),edges_kept=%zu of %zu\n", PHI, filtered_nodes,
               (double)filtered_nodes / n, E0.size(), n * kk);
        for (const std::string& filt : filters) {
            std::vector<int> forced = forced_children(y0win, lab, cnt, n, filt, Y0_FORCE, "phiamst_nsg");
            std::vector<sj::Edge> E = E0;
            sj::KruskalStats ks;
            sj::Tree t = sj::kruskal_tree(E, n, y0, y0win, &ks, &forced);
            t.save(work + "/trees/phiamst_nsg_" + filt + ".tree");
            print_tree("phiamst_nsg", filt, t, ks, describe(t, lab, X, d, fn, prm));
        }
    } else if (stage == "kruskal") {
        sj::NSG g = sj::load_nsg(work + "/index/nsg.nsg", n);
        const int y0 = (int)g.ep;
        std::vector<sj::Edge> E;
        {
            size_t kn, kk, kn2, kk2;
            std::vector<int> KI = sj::read_vecs<int>(work + "/gt/knn100.ivecs", &kn, &kk);
            std::vector<float> KD = sj::read_vecs<float>(work + "/gt/knn100.fvecs", &kn2, &kk2);
            if (kn != n || kn2 != n || kk != kk2) { fprintf(stderr, "knn graph shape mismatch\n"); return 1; }
            E.reserve(n * kk + n);
            for (size_t v = 0; v < n; v++)
                for (size_t r = 0; r < kk; r++) {
                    int u = KI[v * kk + r];
                    if (u >= 0) E.push_back({KD[v * kk + r], (int)v, u});
                }
        }
        const float* yv = X + (size_t)y0 * d;
        for (size_t i = 0; i < n; i++) E.push_back({fn(X + i * d, yv, prm), (int)i, (int)n});
        sj::KruskalStats ks;
        sj::Tree t = sj::kruskal_tree(E, n, y0, {}, &ks);
        t.save(work + "/trees/kruskal_nsg.tree");
        print_tree("kruskal_nsg", "any", t, ks, describe(t, lab, X, d, fn, prm));
    } else {
        fprintf(stderr, "unknown stage %s\n", stage.c_str()); return 2;
    }
    printf("[%.1f s] done\n", bench::elapsed() - t0);
    return 0;
}
