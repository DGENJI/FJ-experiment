/*
 * sj_build.cpp -- graphs and join trees for the filtered self-join.
 *
 * Stage "hnsw"  (single-threaded, insertion order = row order)
 *   Builds the HNSW index (M, efC) and the phi-MST parent of every node: among the
 *   FIRST phi of efC candidates pick the nearest one with the same label, else the
 *   nearest candidate. The candidates come from one extra efC search before each
 *   addPoint (mst_construct.h; PHIMST_SEARCH=1, the default here, so the trees stay
 *   those of the earlier runs). PHIMST_SEARCH=0 takes them from the insertion's own
 *   level-0 search instead, in the same pass (sj_fused.h: addPoint copied, graph
 *   byte-identical; hnswlib is not modified): the same parents for label attributes,
 *   all but ~0.03% for numeric ones (stage fusedcheck). Then y0 = the HNSW entry point
 *   is inserted (below), once per filter.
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
 * Stage "kruskal"   (needs X's NSG index)
 *   SimJoin's own window order (simjoin_core.h build_window_order), on NSG's
 *   side: Kruskal over the edges of X's NSG (the proximity graph SimJoin's MST is
 *   built from; the original takes HNSW level 0) plus an edge (i, y0) of weight
 *   d(x_i, y0) for EVERY i, rooted at y0 = the navigating node of the search NSG.
 *   Labels are not used. A child of y0 runs an independent query.
 *     -> trees/kruskal_nsg.tree
 *   For the HNSW ablation cells: SimJoin's original tree, Kruskal over the level-0 edges of
 *   X's own HNSW plus an edge (i, y0) for every i, y0 = the search HNSW's entry point
 *   (self-join: X's HNSW is the search index; two-set join: index/hnsw_x_*.bin from stage
 *   hnsw, skipped when that file is missing, i.e. prepared by an older version).
 *     -> trees/kruskal_hnsw.tree
 *
 * Two-set join (YBASE YATTR given; X = BASE are the probes, Y = YBASE the data).
 * The trees are over X, the search graphs over Y, y0 is a Y point:
 *   hnsw     HNSW over Y (hnswlib, single thread, row order) is the search index;
 *            a second HNSW pass over X yields X's phi-MST; that graph (X's own
 *            HNSW) is kept as index/hnsw_x_M<M>_efc<efC>.bin for SimJoin's HNSW tree.
 *            y0 = the Y index's entry point; its "results" (y0win)
 *            = its ANNS on the Y index (descent + beam Y0_EF).
 *   nsg      phi-AMST on X's exact 100-NN graph (WORK/gtx); y0 = the navigating
 *            node of the NSG over Y; y0win = its GitHub NSG search on Y (L = Y0_EF).
 *   kruskal  Kruskal over the edges of X's own NSG (index/nsg_x.nsg, built from
 *            WORK/gtx) + an edge (x_i, y0) of weight d(x_i, y0) for every i,
 *            y0 = the Y NSG's navigating node.
 *   Forced children: the Y0_FORCE nodes with the highest selectivity among
 *   y0's exact Y0_K nearest X points; selectivity counts Y's labels.
 *
 * Numeric attributes (ATTR / YATTR ending in .f32; filters lt: a(x) < a(y), gt: a(x) > a(y)).
 * Two values are SIMILAR if |a - b| < c; similarity takes the place of "same label"
 * everywhere, and everything else is unchanged:
 *   phi-MST   among the first phi candidates the nearest one with a similar value,
 *             else the nearest candidate (the rule of mst_construct.h, re-implemented
 *             here with the similarity test; the same single insertion pass gives the
 *             tree of every c)
 *   phi-AMST  if one of v's first phi kNN neighbours has a similar value, drop v's
 *             edges to neighbours whose value is not similar
 *   y0        forced children by selectivity:  lt  |{y : a(y) > a(r)}| / ny
 *                                              gt  |{y : a(y) < a(r)}| / ny
 *                                              near<c>  |{y : |a(y) - a(r)| < c}| / ny
 * phi = all candidates (the analogue of "number of distinct labels": the values are
 * continuous); env PHI overrides. c: env SIM_C (list, default 0.1,0.2).
 *   -> trees/phimst_hnsw_{lt,gt}_c<c>.tree, trees/phiamst_nsg_{lt,gt}_c<c>.tree
 * Filter near<c> (env FILTERS=near<c>): the trees are built for that filter only, and
 * SIM_C defaults to the same c (the filter defines "similar").
 *   -> trees/phimst_hnsw_near<c>_c<c>.tree, trees/phiamst_nsg_near<c>_c<c>.tree
 *
 *   sj_build hnsw BASE WORK ATTR.ivecs [YBASE YATTR]
 *   sj_build nsg  BASE WORK ATTR.ivecs [YBASE YATTR]
 *   sj_build kruskal BASE WORK ATTR.ivecs [YBASE YATTR]
 *   sj_build offline BASE WORK ATTR.ivecs [YBASE YATTR]
 *
 * Stage "offline" (after the other stages; reads WORK, writes nothing there): build cost,
 * index sizes and tree quality, printed as OFFLINE_* lines.
 *   OFFLINE_BUILD   pure HNSW build over X and the HNSW build over X with the phi-MST (one
 *                   attribute setting), single thread. Every dataset is assumed to have its
 *                   own graph, so in a two-set join too the phi-MST costs only the difference;
 *                   skipped with OFFLINE_BUILD=0; OFFLINE_BUILD_ONLY=1 stops after it.
 *                   The phi-MST takes its candidates from HNSW's own insertion search
 *                   (sj_fused.h); OFFLINE_PHIMST_SEARCH=1 times the extra-search variant
 *   OFFLINE_TREES   phi-AMST from X's kNN graph, SimJoin's Kruskal tree from X's NSG (loading excluded)
 *   OFFLINE_EMST    the exact Euclidean MST of X (sj_emst.h)
 *   OFFLINE_TREE    every tree file in WORK/trees: total L2 length against the exact MST of
 *                   X + {y0} (the node set of the tree); both skipped with OFFLINE_EMST=0
 *   OFFLINE_SIZE    the files of WORK/index and WORK/trees
 *   env: M (32) EFC (200) Y0_EF (200) Y0_K (100) Y0_FORCE (10) PHI (#labels; numeric: all)
 *        SIM_C (numeric only; 0.1,0.2; near<c>: c)  FILTERS (numeric: near<c> selects that filter)
 */
#include <dirent.h>
#include <sys/stat.h>

#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

#include "demos/mst_construct.h"
#include "sj_common.h"
#include "sj_emst.h"
#include "sj_fused.h"

namespace {

struct TreeReport {
    double same = 0, meanlen = 0; size_t edges = 0, maxkids = 0, maxdepth = 0; double meandepth = 0;
};

// same(x, p): x and its parent p have the same label (numeric: similar values)
template <typename Same>
TreeReport describe(const sj::Tree& t, const Same& same_attr, const float* X, size_t d,
                    hnswlib::DISTFUNC<float> fn, void* prm) {
    TreeReport r; const size_t n = t.parent.size();
    std::vector<int> depth(n, 0);
    double len = 0; size_t same = 0, e = 0, dsum = 0;
    for (int x : t.order) {
        int p = t.parent[x];
        if (p >= 0) {
            depth[x] = depth[p] + 1; e++;
            same += same_attr(x, p);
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
// sel(r): selectivity of r under the filter; what(r): its attribute for the log
template <typename Sel, typename What>
std::vector<int> forced_children(const std::vector<uint32_t>& y0win, const Sel& sel, const What& what,
                                 const std::string& filt, size_t nforce, const char* tag) {
    std::vector<size_t> idx(y0win.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return sel(y0win[a]) > sel(y0win[b]); });
    std::vector<int> f;
    printf("Y0FORCE,%s,%s:", tag, filt.c_str());   // tag includes c for numeric trees
    for (size_t i = 0; i < idx.size() && f.size() < nforce; i++) {
        uint32_t r = y0win[idx[i]];
        f.push_back((int)r);
        printf(" %u(rank %zu, %s, sel %.4f)", r, idx[i], what(r).c_str(), sel(r));
    }
    printf("\n");
    return f;
}

// The phi-MST rule of mst_construct.h (build_index_with_msts, used unchanged for
// labels) with "same label" replaced by "similar value" |a(cand) - a(i)| < c.
// Same single insertion pass: before each addPoint, one efC beam search over the
// prefix already inserted; among the first phi candidates the nearest similar one,
// else the nearest candidate. One pass gives the tree of every c in `cs`.
std::unique_ptr<bench::HnswIndex> build_index_with_msts_num(
        const float* xX, size_t nx, size_t d, const std::vector<float>& a, const std::vector<float>& cs,
        size_t phi, size_t M, size_t efC, std::vector<std::vector<int>>* parents_out,
        std::vector<mstc::MstStats>* stats_out) {
    const size_t T = cs.size();
    auto h = std::unique_ptr<bench::HnswIndex>(new bench::HnswIndex(d, nx, M, efC));
    hnswlib::HierarchicalNSW<float>& index = h->index;
    parents_out->assign(T, std::vector<int>(nx, -1));
    stats_out->assign(T, mstc::MstStats());
    std::vector<double> dist_sum(T, 0.0);
    for (size_t j = 0; j < T; j++) (*stats_out)[j].nx = nx;
    std::vector<std::pair<float, tableint>> cands;
    std::vector<int> clab;   // candidate rows, resolved once per insertion
    double t0 = bench::elapsed();
    for (size_t i = 0; i < nx; i++) {
        const float* q = xX + i * d;
        if (index.cur_element_count > 0) {
            double tm = bench::elapsed();
            tableint ep = hybrid::greedyDescend(index, q);
            auto top = hybrid::searchBaseLayer(index, q, efC, keep_all, std::vector<tableint>{ep},
                                               hybrid::SearchMode::BEAM);
            cands.clear(); cands.reserve(top.size());
            while (!top.empty()) { cands.push_back(top.top()); top.pop(); }
            std::sort(cands.begin(), cands.end(),
                      [](const std::pair<float, tableint>& x, const std::pair<float, tableint>& y) { return x.first < y.first; });
            clab.clear(); clab.reserve(cands.size());
            for (const auto& c : cands) clab.push_back((int)index.getExternalLabel(c.second));
            for (size_t j = 0; j < T; j++) {
                size_t lim = std::min(phi, cands.size());
                int chosen = -1; float chosen_d = 0.f;
                for (size_t c = 0; c < lim; c++)
                    if (std::fabs(a[clab[c]] - a[i]) < cs[j]) {   // nearest similar value
                        chosen = clab[c]; chosen_d = cands[c].first; (*stats_out)[j].same_label++; break;
                    }
                if (chosen < 0 && !cands.empty()) {                // else nearest overall
                    chosen = clab[0]; chosen_d = cands[0].first; (*stats_out)[j].fallback++;
                }
                (*parents_out)[j][i] = chosen;
                if (chosen >= 0) dist_sum[j] += chosen_d;
            }
            double el = bench::elapsed() - tm;
            for (size_t j = 0; j < T; j++) (*stats_out)[j].mst_s += el;
        } else {
            for (size_t j = 0; j < T; j++) (*stats_out)[j].roots++;
        }
        index.addPoint(q, i);   // hnswlib's construction, untouched
    }
    double total = bench::elapsed() - t0;
    for (size_t j = 0; j < T; j++) {
        mstc::MstStats& st = (*stats_out)[j];
        st.build_s = total;
        size_t linked = st.same_label + st.fallback;
        st.mean_parent_dist = linked ? std::sqrt(dist_sum[j] / (double)linked) : 0.0;
    }
    return h;
}

// The phi-MST without an extra search (default): the parent rule above, applied to the
// efC candidates that HNSW's own insertion search already returns (sj_fused.h; the HNSW
// graph is byte-identical to hnswlib's addPoint build). same(j, cand, i): is candidate
// row cand acceptable for row i in tree variant j (same label / similar value at c_j).
template <class Same>
std::unique_ptr<bench::HnswIndex> build_index_with_msts_fused(
        const float* xX, size_t nx, size_t d, size_t T, Same same, size_t phi, size_t M, size_t efC,
        std::vector<std::vector<int>>* parents_out, std::vector<mstc::MstStats>* stats_out) {
    parents_out->assign(T, std::vector<int>(nx, -1));
    stats_out->assign(T, mstc::MstStats());
    std::vector<double> dist_sum(T, 0.0);
    double pick_s = 0;
    const double t0 = bench::elapsed();
    auto h = sj::build_index_fused(xX, nx, d, M, efC, [&](size_t i, const std::vector<sj::Cand>& c) {
        const double tm = bench::elapsed();
        for (size_t j = 0; j < T; j++) {
            const size_t lim = std::min(phi, c.size());
            size_t k = 0;
            while (k < lim && !same(j, (int)c[k].second, (int)i)) k++;
            mstc::MstStats& st = (*stats_out)[j];
            if (k < lim) st.same_label++;
            else { k = 0; st.fallback++; }          // else the nearest candidate
            (*parents_out)[j][i] = (int)c[k].second; // internal id == row (rows inserted in order)
            dist_sum[j] += c[k].first;
        }
        pick_s += bench::elapsed() - tm;
    });
    const double total = bench::elapsed() - t0;
    for (size_t j = 0; j < T; j++) {
        mstc::MstStats& st = (*stats_out)[j];
        st.nx = nx;
        const size_t linked = st.same_label + st.fallback;
        st.roots = nx - linked;
        st.build_s = total;
        st.mst_s = pick_s;                          // parent choice only (no search)
        st.mean_parent_dist = linked ? std::sqrt(dist_sum[j] / (double)linked) : 0.0;
    }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 5 && argc != 7) { fprintf(stderr, "usage: %s hnsw|nsg|kruskal|offline|fusedcheck BASE WORK ATTR.{ivecs,f32} [YBASE YATTR]\n", argv[0]); return 2; }
    const bool self = argc == 5;
    const std::string stage = argv[1], work = argv[3];
    const size_t M = (size_t)sj::envlist("M", {32})[0];
    const size_t EFC = (size_t)sj::envlist("EFC", {200})[0];
    const size_t Y0_EF = (size_t)sj::envlist("Y0_EF", {200})[0];
    const size_t Y0_K = (size_t)sj::envlist("Y0_K", {100})[0];
    const size_t Y0_FORCE = (size_t)sj::envlist("Y0_FORCE", {10})[0];
    double t0 = bench::elapsed();
    size_t d, n;
    float* X = bench::fvecs_read(argv[2], &d, &n);
    const sj::Attr ax = sj::read_attr(argv[4]);
    if (ax.size() != n) { fprintf(stderr, "attribute count mismatch\n"); return 1; }
    const bool num = ax.num;
    size_t ny = n, dy = d; float* Y = X; sj::Attr ay;   // data side; = X for a self-join
    if (!self) {
        Y = bench::fvecs_read(argv[5], &dy, &ny);
        ay = sj::read_attr(argv[6]);
        if (dy != d || ay.size() != ny || ay.num != num) { fprintf(stderr, "%s / %s: dimension or attribute count/kind mismatch\n", argv[5], argv[6]); return 1; }
    }
    const std::vector<int>& lab = ax.lab;             // labels of X (label datasets)
    const sj::Attr& adata = self ? ax : ay;           // data-side attributes (selectivity)
    std::map<int, size_t> cntx, cnt;                  // cnt: data-side label counts (selectivity)
    std::vector<float> vsorted;                       // numeric: data-side values, sorted
    std::vector<std::string> cnames; std::vector<float> cs;   // numeric: the c values (as given, and parsed)
    const std::string nearname = num ? sj::near_name_from_env() : "";   // numeric filter near<c>, if selected
    size_t PHI;
    if (!num) {
        for (int a : lab) cntx[a]++;
        if (self) cnt = cntx; else for (int a : adata.lab) cnt[a]++;
        for (const auto& kv : cntx) if (!cnt.count(kv.first)) cnt[kv.first] = 0;
        PHI = (size_t)sj::envlist("PHI", {(double)cntx.size()})[0];
        printf("[%.1f s] %s: X %zu x %zu, %zu distinct labels -> phi = %zu%s\n", bench::elapsed() - t0,
               self ? "self-join" : "two-set join", n, d, cntx.size(), PHI,
               self ? "" : ("; Y " + std::to_string(ny) + " rows").c_str());
    } else {
        vsorted = adata.val; std::sort(vsorted.begin(), vsorted.end());
        {   std::string e = sj::envstr("SIM_C", nearname.empty() ? "0.1,0.2" : nearname.substr(4).c_str()), t; std::stringstream ss(e);
            while (std::getline(ss, t, ',')) if (!t.empty()) { cnames.push_back(t); cs.push_back(std::stof(t)); } }
        PHI = (size_t)sj::envlist("PHI", {1e9})[0];
        std::string cl; for (auto& c : cnames) cl += (cl.empty() ? "" : ",") + c;
        printf("[%.1f s] %s: X %zu x %zu, numeric attribute (X in [%g, %g]), similar = |a-b| < c, c = %s, phi = %s%s\n",
               bench::elapsed() - t0, self ? "self-join" : "two-set join", n, d,
               *std::min_element(ax.val.begin(), ax.val.end()), *std::max_element(ax.val.begin(), ax.val.end()), cl.c_str(),
               PHI >= 1000000000 ? "all candidates" : std::to_string(PHI).c_str(),
               self ? "" : ("; Y " + std::to_string(ny) + " rows").c_str());
    }
    const std::string phis = PHI >= 1000000000 ? "all" : std::to_string(PHI);
    const std::vector<std::string> filters = !num ? std::vector<std::string>{"eq", "neq"}
                                           : !nearname.empty() ? std::vector<std::string>{nearname}
                                           : std::vector<std::string>{"lt", "gt"};
    // tree variants: one per c (numeric) or a single one (labels); suffix of the tree file
    const size_t NV = num ? cs.size() : 1;
    auto vsuf = [&](size_t v) { return num ? "_c" + cnames[v] : std::string(); };
    auto same_of = [&](size_t v) {                    // same label / similar value, on X
        const float c = num ? cs[v] : 0.f;
        return [&ax, num, c](int x, int p) { return num ? std::fabs(ax.val[x] - ax.val[p]) < c : ax.lab[x] == ax.lab[p]; };
    };
    // forced children of y0 under filter filt (selectivity on the data side)
    auto forced_of = [&](const std::vector<uint32_t>& cand, const std::string& filt, const std::string& tag) {
        if (!num) {
            const bool eq = filt == "eq";
            auto sel = [&](uint32_t r) { double s = (double)cnt.at(lab[r]) / ny; return eq ? s : 1.0 - s; };
            auto what = [&](uint32_t r) { return "label " + std::to_string(lab[r]); };
            return forced_children(cand, sel, what, filt, Y0_FORCE, tag.c_str());
        }
        const sj::NumFilter nf = sj::parse_num_filter(filt);
        auto sel = [&](uint32_t r) {
            const float a = ax.val[r];
            size_t m;
            if (nf.kind == 1) m = (size_t)(vsorted.end() - std::upper_bound(vsorted.begin(), vsorted.end(), a));
            else if (nf.kind == 2) m = (size_t)(std::lower_bound(vsorted.begin(), vsorted.end(), a) - vsorted.begin());
            else {   // near<c>: the passing values are one contiguous run of vsorted
                auto lo = std::partition_point(vsorted.begin(), vsorted.end(), [&](float v) { return v < a && !sj::num_pass(nf, v, a); });
                auto hi = std::partition_point(lo, vsorted.end(), [&](float v) { return !(v > a && !sj::num_pass(nf, v, a)); });
                m = (size_t)(hi - lo);
            }
            return (double)m / ny;
        };
        auto what = [&](uint32_t r) { char b[48]; snprintf(b, sizeof(b), "a %.4f", ax.val[r]); return std::string(b); };
        return forced_children(cand, sel, what, filt, Y0_FORCE, tag.c_str());
    };
    mkdir((work + "/trees").c_str(), 0755);
    mkdir((work + "/index").c_str(), 0755);
    hnswlib::L2Space sp(d);
    auto fn = sp.get_dist_func(); void* prm = sp.get_dist_func_param();
    char hpath[512]; snprintf(hpath, sizeof(hpath), "%s/index/hnsw_M%zu_efc%zu.bin", work.c_str(), M, EFC);
    char hxpath[512]; snprintf(hxpath, sizeof(hxpath), "%s/index/hnsw_x_M%zu_efc%zu.bin", work.c_str(), M, EFC);   // two-set: X's own HNSW
    // two-set join: y0's exact Y0_K nearest X points (by distance, then id)
    auto nearest_x = [&](const float* q) {
        std::vector<std::pair<float, uint32_t>> v(n);
        for (size_t i = 0; i < n; i++) v[i] = {fn(q, X + i * d, prm), (uint32_t)i};
        const size_t m = std::min(Y0_K, n);
        std::partial_sort(v.begin(), v.begin() + m, v.end());
        std::vector<uint32_t> r; for (size_t i = 0; i < m; i++) r.push_back(v[i].second);
        return r;
    };
    const std::string kdir = self ? "/gt/" : "/gtx/";   // X's own exact 100-NN graph
    const std::string xnsg = work + (self ? "/index/nsg.nsg" : "/index/nsg_x.nsg");   // X's own NSG
    // SimJoin's MST input: the (undirected) edges of X's NSG, weight = distance
    auto nsg_edges = [&](const sj::NSG& gx, std::vector<sj::Edge>& E) {
        E.reserve(E.size() + gx.nbr.size() + n);
        for (uint32_t u = 0; u < gx.n; u++)
            for (const uint32_t* p = gx.begin(u), *e = p + gx.deg(u); p < e; p++)
                if (*p != u) E.push_back({fn(X + (size_t)u * d, X + (size_t)*p * d, prm), (int)u, (int)*p});
    };
    // phi-MST builder. Default: from HNSW's own insertion candidates (no extra search).
    // PHIMST_SEARCH=1: the earlier variant with one extra efC search before each insertion.
    auto build_phimst = [&](const std::vector<float>& cv, bool extra_search,
                            std::vector<std::vector<int>>* parents, std::vector<mstc::MstStats>* st) {
        if (extra_search)
            return num ? build_index_with_msts_num(X, n, d, ax.val, cv, PHI, M, EFC, parents, st)
                       : mstc::build_index_with_msts(X, n, d, {lab}, {PHI}, M, EFC, parents, st);
        if (num)
            return build_index_with_msts_fused(X, n, d, cv.size(),
                    [&](size_t j, int x, int i) { return std::fabs(ax.val[x] - ax.val[i]) < cv[j]; }, PHI, M, EFC, parents, st);
        return build_index_with_msts_fused(X, n, d, 1, [&](size_t, int x, int i) { return lab[x] == lab[i]; }, PHI, M, EFC, parents, st);
    };
    const bool PHIMST_SEARCH = sj::envlist("PHIMST_SEARCH", {1})[0] != 0;              // stage hnsw
    const bool OFF_PHIMST_SEARCH = sj::envlist("OFFLINE_PHIMST_SEARCH", {0})[0] != 0;  // stage offline

    if (stage == "hnsw") {
        std::vector<std::vector<int>> parents; std::vector<mstc::MstStats> st;
        std::unique_ptr<bench::HnswIndex> hy;          // two-set join: the search index over Y
        if (!self) {
            printf("[%.1f s] building HNSW M=%zu efC=%zu over Y (%zu points), single thread\n", bench::elapsed() - t0, M, EFC, ny);
            double tb = bench::elapsed();
            hy = bench::build_index(Y, ny, d, M, EFC);
            for (size_t i = 0; i < ny; i++)
                if (hy->index.getExternalLabel((tableint)i) != i) { fprintf(stderr, "internal id != row\n"); return 1; }
            hy->index.saveIndex(hpath);
            printf("[%.1f s] HNSW over Y built in %.1f s -> %s  maxlevel=%d ep=%u\n", bench::elapsed() - t0,
                   bench::elapsed() - tb, hpath, hy->index.maxlevel_, hy->index.enterpoint_node_);
        }
        printf("[%.1f s] building HNSW M=%zu efC=%zu over %s%zu points + phi-MST (phi = %s), single thread\n",
               bench::elapsed() - t0, M, EFC, self ? "" : "X (for its phi-MST only) ", n, phis.c_str());
        auto h = build_phimst(cs, PHIMST_SEARCH, &parents, &st);
        for (size_t i = 0; i < n; i++)
            if (h->index.getExternalLabel((tableint)i) != i) { fprintf(stderr, "internal id != row\n"); return 1; }
        h->index.saveIndex(self ? hpath : hxpath);
        printf("[%.1f s] HNSW built in %.1f s (incl. phi-MST %s %.1f s)%s  maxlevel=%d ep=%u\n",
               bench::elapsed() - t0, st[0].build_s, PHIMST_SEARCH ? "extra candidate searches" : "parent choice from the insertion candidates", st[0].mst_s, (" -> " + std::string(self ? hpath : hxpath)).c_str(),
               h->index.maxlevel_, h->index.enterpoint_node_);
        auto& index = self ? h->index : hy->index;     // the search index
        for (size_t v = 0; v < NV; v++) {
            const mstc::MstStats& s = st[v];
            printf("PHIMST,%sphi=%s,same_label_parent=%zu,fallback_nearest=%zu,no_candidate=%zu,same_frac=%.4f\n",
                   num ? ("c=" + cnames[v] + ",").c_str() : "", phis.c_str(), s.same_label, s.fallback, s.roots, s.same_label_frac());
        }
        // y0 = the search index's entry point; its ANNS on that index
        const int y0 = (int)index.enterpoint_node_;
        const float* qy = Y + (size_t)y0 * d;
        tableint ep = hybrid::greedyDescend(index, qy);
        auto top = hybrid::searchBaseLayer(index, qy, Y0_EF, keep_all, std::vector<tableint>{ep}, hybrid::SearchMode::BEAM);
        std::vector<std::pair<float, tableint>> cand;
        while (!top.empty()) { cand.push_back(top.top()); top.pop(); }
        std::sort(cand.begin(), cand.end());
        std::vector<uint32_t> y0win;
        for (size_t i = 0; i < cand.size() && i < Y0_K; i++) y0win.push_back(cand[i].second);
        const std::vector<uint32_t> y0nx = self ? y0win : nearest_x(qy);   // tree candidates (X ids)
        for (size_t v = 0; v < NV; v++)
        for (const std::string& filt : filters) {
            const std::string name = "phimst_hnsw" + vsuf(v);
            std::vector<int> forced = forced_of(y0nx, filt, name);
            std::vector<sj::Edge> E; E.reserve(n);
            for (size_t i = 0; i < n; i++) {
                int p = parents[v][i];
                if (p >= 0) E.push_back({fn(X + i * d, X + (size_t)p * d, prm), (int)i, p});
            }
            sj::KruskalStats ks;
            sj::Tree t = sj::kruskal_tree(E, n, y0, y0win, &ks, &forced);
            t.save(work + "/trees/phimst_hnsw_" + filt + vsuf(v) + ".tree");
            print_tree(name.c_str(), filt, t, ks, describe(t, same_of(v), X, d, fn, prm));
        }
    } else if (stage == "nsg") {
        size_t kn, kk, kn2, kk2;
        std::vector<int> KI = sj::read_vecs<int>(work + kdir + "knn100.ivecs", &kn, &kk);
        std::vector<float> KD = sj::read_vecs<float>(work + kdir + "knn100.fvecs", &kn2, &kk2);
        if (kn != n || kn2 != n || kk != kk2) { fprintf(stderr, "knn graph shape mismatch\n"); return 1; }
        sj::NSG g = sj::load_nsg(work + "/index/nsg.nsg", ny);
        printf("[%.1f s] kNN graph %zu x %zu, NSG width=%u ep=%u edges=%zu\n", bench::elapsed() - t0, n, kk, g.width, g.ep, g.nbr.size());
        sj::Visited vis(ny); std::mt19937 rng(20261217);
        sj::NsgCtx c{Y, d, fn, prm, &g, &vis, &rng};
        const int y0 = (int)g.ep;
        vis.next(); std::vector<uint32_t> init; sj::nsg_fresh_init(c, Y0_EF, init);
        auto pool = sj::nsg_pool(c, Y + (size_t)y0 * d, Y0_EF, init);
        std::vector<uint32_t> y0win;
        for (size_t i = 0; i < pool.size() && i < Y0_K; i++) y0win.push_back(pool[i].id);
        const std::vector<uint32_t> y0nx = self ? y0win : nearest_x(Y + (size_t)y0 * d);
        for (size_t v = 0; v < NV; v++) {
            auto same = same_of(v);
            // phi-AMST edge set (filter-independent)
            std::vector<sj::Edge> E0; E0.reserve(n * kk / 2);
            size_t filtered_nodes = 0;
            for (size_t u = 0; u < n; u++) {
                const int* nb = KI.data() + u * kk; const float* nd = KD.data() + u * kk;
                bool similar = false;
                for (size_t r = 0; r < PHI && r < kk; r++) if (nb[r] >= 0 && same(nb[r], (int)u)) { similar = true; break; }
                filtered_nodes += similar;
                for (size_t r = 0; r < kk; r++) {
                    if (nb[r] < 0) continue;
                    if (similar && !same(nb[r], (int)u)) continue;
                    E0.push_back({nd[r], (int)u, nb[r]});
                }
            }
            printf("PHIAMST,%sphi=%s,nodes_filtered=%zu (%.4f),edges_kept=%zu of %zu\n",
                   num ? ("c=" + cnames[v] + ",").c_str() : "", phis.c_str(), filtered_nodes, (double)filtered_nodes / n, E0.size(), n * kk);
            for (const std::string& filt : filters) {
                const std::string name = "phiamst_nsg" + vsuf(v);
                std::vector<int> forced = forced_of(y0nx, filt, name);
                std::vector<sj::Edge> E = E0;
                sj::KruskalStats ks;
                sj::Tree t = sj::kruskal_tree(E, n, y0, y0win, &ks, &forced);
                t.save(work + "/trees/phiamst_nsg_" + filt + vsuf(v) + ".tree");
                print_tree(name.c_str(), filt, t, ks, describe(t, same, X, d, fn, prm));
            }
        }
    } else if (stage == "kruskal") {
        sj::NSG g = sj::load_nsg(work + "/index/nsg.nsg", ny);
        const int y0 = (int)g.ep;
        std::vector<sj::Edge> E;
        if (self) nsg_edges(g, E);
        else nsg_edges(sj::load_nsg(xnsg, n), E);
        printf("SimJoin MST input: %zu directed edges of X's NSG (%s)\n", E.size(), xnsg.c_str());
        const std::string hxfile = self ? hpath : hxpath;   // X's own HNSW
        struct stat hsb;
        if (stat(hxfile.c_str(), &hsb) == 0) {   // SimJoin's original tree on HNSW: Kruskal over X's HNSW level-0 edges
            bench::HnswIndex hx(d, n, M, EFC);
            hx.index.loadIndex(hxfile, &hx.space, n);
            std::vector<sj::Edge> EH;
            for (tableint u = 0; u < (tableint)n; u++) {   // internal id == row (checked when built)
                unsigned int* l0 = (unsigned int*)hx.index.get_linklist0(u);
                const int sz = hx.index.getListCount((hnswlib::linklistsizeint*)l0);
                const tableint* nb = (const tableint*)(l0 + 1);
                for (int i = 0; i < sz; i++)
                    if (nb[i] != u) EH.push_back({fn(X + (size_t)u * d, X + (size_t)nb[i] * d, prm), (int)u, (int)nb[i]});
            }
            int y0h = (int)hx.index.enterpoint_node_;   // self-join: X's HNSW is the search index
            if (!self) {                                 // two-set join: y0 = the entry point of the HNSW over Y
                bench::HnswIndex hyy(d, ny, M, EFC);
                hyy.index.loadIndex(hpath, &hyy.space, ny);
                y0h = (int)hyy.index.enterpoint_node_;
            }
            printf("SimJoin MST input (HNSW): %zu directed level-0 edges of X's HNSW (%s), y0 = entry point %d of the search HNSW\n",
                   EH.size(), hxfile.c_str(), y0h);
            const float* yh = Y + (size_t)y0h * d;
            for (size_t i = 0; i < n; i++) EH.push_back({fn(X + i * d, yh, prm), (int)i, (int)n});
            sj::KruskalStats ksh;
            sj::Tree th = sj::kruskal_tree(EH, n, y0h, {}, &ksh);
            th.save(work + "/trees/kruskal_hnsw.tree");
            print_tree("kruskal_hnsw", "any", th, ksh, describe(th, same_of(0), X, d, fn, prm));
        } else {
            printf("no %s (prepared by an older version), so no kruskal_hnsw tree (only the HNSW ablation cells use it)\n", hxfile.c_str());
        }
        const float* yv = Y + (size_t)y0 * d;
        for (size_t i = 0; i < n; i++) E.push_back({fn(X + i * d, yv, prm), (int)i, (int)n});
        sj::KruskalStats ks;
        sj::Tree t = sj::kruskal_tree(E, n, y0, {}, &ks);
        t.save(work + "/trees/kruskal_nsg.tree");
        print_tree("kruskal_nsg", "any", t, ks, describe(t, same_of(0), X, d, fn, prm));   // numeric: similar at the first c
    } else if (stage == "offline") {
        auto listdir = [](const std::string& dir) {
            std::vector<std::string> v; DIR* dp = opendir(dir.c_str());
            if (dp) { while (dirent* e = readdir(dp)) if (e->d_name[0] != '.') v.push_back(e->d_name); closedir(dp); }
            std::sort(v.begin(), v.end()); return v;
        };
        auto fsize = [](const std::string& p) -> long long { struct stat sb; return stat(p.c_str(), &sb) == 0 ? (long long)sb.st_size : -1; };
        printf("OFFLINE,join=%s,nx=%zu,ny=%zu,d=%zu,M=%zu,efC=%zu,phi=%s%s\n", self ? "self" : "two-set", n, ny, d, M, EFC, phis.c_str(),
               num ? (",c=" + cnames[0]).c_str() : "");
        if (sj::envlist("OFFLINE_BUILD", {1})[0] != 0) {
            double tb = bench::elapsed();
            { auto h = bench::build_index(X, n, d, M, EFC); }   // X's own graph (every dataset has one)
            const double t_pure = bench::elapsed() - tb;
            printf("[%.1f s] pure HNSW over X built in %.1f s\n", bench::elapsed() - t0, t_pure);
            std::vector<std::vector<int>> parents; std::vector<mstc::MstStats> st;
            tb = bench::elapsed();
            { auto h = build_phimst({cs.empty() ? 0.f : cs[0]}, OFF_PHIMST_SEARCH, &parents, &st); }
            const double t_mst = bench::elapsed() - tb;
            tb = bench::elapsed();
            std::vector<sj::Edge> E; E.reserve(n);
            for (size_t i = 0; i < n; i++) { int p = parents[0][i]; if (p >= 0) E.push_back({fn(X + i * d, X + (size_t)p * d, prm), (int)i, p}); }
            sj::KruskalStats ks; sj::Tree t = sj::kruskal_tree(E, n, 0, {}, &ks);
            const double t_asm = bench::elapsed() - tb;
            printf("OFFLINE_BUILD,hnsw_pure_s=%.1f,hnsw_with_phimst_s=%.1f,phimst_parent_choice_s=%.2f,phimst_assembly_s=%.2f,phimst_method=%s,phimst_graph=%s\n",
                   t_pure, t_mst, st[0].mst_s, t_asm, OFF_PHIMST_SEARCH ? "extra_search" : "insertion_candidates",
                   "X's own HNSW (both builds over X)");
            if (sj::envlist("OFFLINE_BUILD_ONLY", {0})[0] != 0) { printf("[%.1f s] done\n", bench::elapsed() - t0); return 0; }
        }
        size_t kn, kk, kn2, kk2;
        std::vector<int> KI = sj::read_vecs<int>(work + kdir + "knn100.ivecs", &kn, &kk);
        std::vector<float> KD = sj::read_vecs<float>(work + kdir + "knn100.fvecs", &kn2, &kk2);
        if (kn != n || kn2 != n || kk != kk2) { fprintf(stderr, "knn graph shape mismatch\n"); return 1; }
        const sj::NSG g = sj::load_nsg(work + "/index/nsg.nsg", ny);
        {   // phi-AMST (first attribute setting) and SimJoin's Kruskal tree, from the loaded kNN graph
            double tb = bench::elapsed();
            auto same = same_of(0);
            std::vector<sj::Edge> E0; E0.reserve(n * kk / 2);
            for (size_t u = 0; u < n; u++) {
                const int* nb = KI.data() + u * kk; const float* nd = KD.data() + u * kk;
                bool similar = false;
                for (size_t r = 0; r < PHI && r < kk; r++) if (nb[r] >= 0 && same(nb[r], (int)u)) { similar = true; break; }
                for (size_t r = 0; r < kk; r++) {
                    if (nb[r] < 0 || (similar && !same(nb[r], (int)u))) continue;
                    E0.push_back({nd[r], (int)u, nb[r]});
                }
            }
            sj::KruskalStats ks; sj::Tree t = sj::kruskal_tree(E0, n, (int)g.ep, {}, &ks);
            const double t_amst = bench::elapsed() - tb;
            const sj::NSG gxl = self ? sj::NSG() : sj::load_nsg(xnsg, n);   // loading excluded
            tb = bench::elapsed();
            std::vector<sj::Edge> E;
            nsg_edges(self ? g : gxl, E);
            const float* yv = Y + (size_t)g.ep * d;
            for (size_t i = 0; i < n; i++) E.push_back({fn(X + i * d, yv, prm), (int)i, (int)n});
            sj::KruskalStats ks2; sj::Tree t2 = sj::kruskal_tree(E, n, (int)g.ep, {}, &ks2);
            printf("OFFLINE_TREES,phiamst_s=%.2f,simjoin_kruskal_s=%.2f\n", t_amst, bench::elapsed() - tb);
        }
        if (sj::envlist("OFFLINE_EMST", {1})[0] == 0) {   // tree lengths do not depend on the machine
            for (const std::string& dir : {std::string("index"), std::string("trees")})
                for (const std::string& f : listdir(work + "/" + dir))
                    printf("OFFLINE_SIZE,file=%s/%s,bytes=%lld\n", dir.c_str(), f.c_str(), fsize(work + "/" + dir + "/" + f));
            printf("[%.1f s] done (OFFLINE_EMST=0)\n", bench::elapsed() - t0);
            return 0;
        }
        double tb = bench::elapsed();
        sj::EmstResult R = sj::exact_emst(X, n, d, KI.data(), KD.data(), kk, fn, prm);
        printf("OFFLINE_EMST,len=%.6f,edges=%zu,rounds=%zu,brute_forced_points=%zu,s=%.1f\n", R.len, R.edges.size(), R.rounds, R.brute, bench::elapsed() - tb);
        std::map<int, double> emst_y0;   // y0 -> length of the exact MST of X + {y0}
        for (const std::string& f : listdir(work + "/trees")) {
            if (f.size() < 5 || f.compare(f.size() - 5, 5, ".tree") != 0) continue;
            sj::Tree t; if (!t.load(work + "/trees/" + f)) { fprintf(stderr, "cannot read %s\n", f.c_str()); continue; }
            const float* yv = Y + (size_t)t.y0 * d;
            double len = 0; size_t e = 0, roots = 0;
            for (size_t x = 0; x < t.parent.size(); x++) {
                const int p = t.parent[x];
                if (p >= 0) { len += std::sqrt((double)fn(X + x * d, X + (size_t)p * d, prm)); e++; }
                else if (p == sj::PAR_Y0) { len += std::sqrt((double)fn(X + x * d, yv, prm)); e++; }
                else roots++;
            }
            if (!emst_y0.count(t.y0)) emst_y0[t.y0] = sj::emst_plus_point(R, X, n, d, yv, fn, prm);
            const double ref = emst_y0[t.y0];
            printf("OFFLINE_TREE,file=%s,y0=%d,edges=%zu,other_roots=%zu,len=%.6f,exact_mst_len=%.6f,ratio=%.4f\n",
                   f.c_str(), t.y0, e, roots, len, ref, len / ref);
        }
        for (const std::string& dir : {std::string("index"), std::string("trees")})
            for (const std::string& f : listdir(work + "/" + dir))
                printf("OFFLINE_SIZE,file=%s/%s,bytes=%lld\n", dir.c_str(), f.c_str(), fsize(work + "/" + dir + "/" + f));
    } else if (stage == "fusedcheck") {
        // (1) the fused build gives hnswlib's graph byte for byte; (2) how its phi-MST compares
        // with the extra-search phi-MST (parents, length). Uses the first FC_N rows (default all).
        const size_t N0 = n; n = std::min(n, (size_t)sj::envlist("FC_N", {(double)n})[0]);
        printf("FUSEDCHECK rows=%zu of %zu\n", n, N0);
        const std::string pa = work + "/fc_pure.bin", pb = work + "/fc_fused.bin";
        double tb = bench::elapsed();
        { auto h = bench::build_index(X, n, d, M, EFC); h->index.saveIndex(pa); }
        const double t_pure = bench::elapsed() - tb;
        std::vector<std::vector<int>> pf, ps; std::vector<mstc::MstStats> sf, ss;
        const std::vector<float> c0{cs.empty() ? 0.f : cs[0]};
        tb = bench::elapsed();
        { auto h = build_phimst(c0, false, &pf, &sf); h->index.saveIndex(pb); }
        const double t_fused = bench::elapsed() - tb;
        tb = bench::elapsed();
        { auto h = build_phimst(c0, true, &ps, &ss); }
        const double t_search = bench::elapsed() - tb;
        auto slurp = [](const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); };
        const bool same_bytes = slurp(pa) == slurp(pb);
        remove(pa.c_str()); remove(pb.c_str());
        size_t agree = 0; double lf = 0, ls = 0;
        for (size_t i = 0; i < n; i++) {
            agree += pf[0][i] == ps[0][i];
            if (pf[0][i] >= 0) lf += std::sqrt((double)fn(X + i * d, X + (size_t)pf[0][i] * d, prm));
            if (ps[0][i] >= 0) ls += std::sqrt((double)fn(X + i * d, X + (size_t)ps[0][i] * d, prm));
        }
        printf("FUSEDCHECK,graph_identical_to_addPoint=%s,pure_s=%.1f,fused_s=%.1f,extra_search_s=%.1f,"
               "parents_equal=%zu/%zu,same_label_fused=%zu,same_label_search=%zu,parent_len_fused=%.4f,parent_len_search=%.4f\n",
               same_bytes ? "yes" : "NO", t_pure, t_fused, t_search, agree, n, sf[0].same_label, ss[0].same_label, lf, ls);
    } else {
        fprintf(stderr, "unknown stage %s\n", stage.c_str()); return 2;
    }
    printf("[%.1f s] done\n", bench::elapsed() - t0);
    return 0;
}
