/*
 * sj_run.cpp -- the filtered join on one dataset.
 *
 * Self-join: X = Y = BASE. For every x: the k nearest y != x that pass the filter
 *   eq   label[y] == label[x]          neq  label[y] != label[x]
 * (self-pairs are excluded by the predicate itself, for every method).
 * Two-set join (YBASE YATTR given): X = BASE are the probes, Y = YBASE the data;
 * the graphs (HNSW, NSG) are over Y, the trees over X, results are Y ids, and
 * nothing is excluded.
 *
 * Methods (all single-threaded, one probe at a time, every distance counted):
 *   hnsw_post    HNSW descent + beam(ef), keep the first k passers
 *   nsg_post     GitHub NSG search (pool L=ef), keep the first k passers
 *   hnsw_acorn   ACORN-1: HNSW descent + two-hop filtered search (ef)
 *   nsg_acorn    ACORN-1 two-hop over NSG lists, seeded with NSG's own init
 *   hnsw_reuse   phi-MST order (tree of that filter); seeds = combo; two-hop on HNSW level 0
 *   nsg_reuse    phi-AMST order (tree of that filter); seeds = combo; two-hop on NSG
 *   vbase        VBASE (relaxed monotonicity) on HNSW, term_cond = 50
 *   vbase_tc<N>  the same with term_cond = N (run at ef = k)
 *   nsg_simjoin_post   SimJoin on NSG: Kruskal tree on the edges of X's NSG
 *                (+ y0 edges), seeds = the parent's results only, unfiltered
 *                NSG search (pool L=ef), keep the first k passers. A child of y0,
 *                or of a parent without results, runs nsg_post (fresh_fallback).
 *   hnsw_reuse_top / nsg_reuse_top   FJoin with top-result seeds: as hnsw_reuse / nsg_reuse,
 *                but every ancestor contributes only its first SEED_TOP (10) results, nearest
 *                first (y0 as parent: its first SEED_TOP). At k = 10 this equals hnsw_reuse.
 *   Ablation (tree x seeds; all two-hop, same code path as the reuse methods):
 *     <g>_kruskal_parent   SimJoin's tree (Kruskal over the graph's own edges: kruskal_hnsw.tree =
 *                          HNSW level 0, kruskal_nsg.tree = NSG), the parent's results only
 *     <g>_phi_parent       phi-tree (phi-MST / phi-AMST), the parent's results only
 *     <g>_kruskal_multi    SimJoin's tree, multi-ancestor seeds (all results, as hnsw_reuse / nsg_reuse)
 *     (<g>_reuse is the fourth cell: phi-tree + multi-ancestor seeds = FJoin)
 *     <g>_kruskal_top      SimJoin's tree, multi-ancestor top-result seeds (dropped variant;
 *                          its fourth cell was <g>_reuse_top)
 *     <g> = hnsw (HNSW level 0, phi-MST) or nsg (NSG, phi-AMST). "Parent only": the parent's
 *     results, y0's first k when the parent is y0. kruskal_hnsw.tree is over X's own HNSW
 *     (self-join: the search HNSW; two-set join: index/hnsw_x_*.bin, kept by sj_build hnsw).
 * (The original ACORN-1, faiss_acorn1, is a separate program: sj_acorn.cpp.)
 *
 * Numeric attributes (ATTR / YATTR ending in .f32): filters lt (a(x) < a(y)) and gt
 * (a(x) > a(y)) instead of eq / neq. The reuse methods take a c suffix --
 * hnsw_reuse_c0.1, nsg_reuse_c0.2 -- and use the trees built with that c
 * (trees/phimst_hnsw_<filter>_c<c>.tree, phiamst_nsg_<filter>_c<c>.tree; see sj_build).
 *
 * Reuse ("my version"): no descent and no fresh init -- the search starts on the
 * bottom layer directly from the ancestors' results. Combo (2-step) seeds are
 * the results of
 *     the parent              (y0 as parent: y0's ANNS results, first k)
 *     the grandparent         (skipped when it is y0)
 *     the parent's children that have already run (earlier BFS siblings)
 * A node with none of these (root of a component y0 does not reach) runs the
 * fresh ACORN-1 query of the same graph.
 *
 * Recall is tie-aware: a returned y counts if it passes the filter, y != x and
 * d(x,y) <= the k-th exact distance (ground truth and evaluation use the same
 * L2Sqr kernel, so ties are compared exactly); at most k per probe. recall_id
 * (plain id overlap) is also given.
 *
 * Any subset of the grid can run in one process (FILTERS, KS, METHODS); each
 * method is independent of the others, so the grid can be split across
 * processes. Rows already in OUT.csv are skipped (resume).
 *
 *   sj_run WORK BASE ATTR.{ivecs,f32} NAME OUT.csv [YBASE YATTR]
 *   env: FILTERS (eq) KS (10,100) EFS_K10 EFS_K100 METHODS (all)
 *        NPROBE (all; pilot: first n probes of each order) VBASE_TC (50)
 *        M (32) EFC (200) EVAL_THREADS (2)
 */
#include <omp.h>

#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "demos/simjoin_core.h"
#include "demos/vbase_search.h"
#include "sj_common.h"

namespace {

struct Keep {                    // lab: data-side labels; x = UINT32_MAX in a two-set join (nothing excluded)
    const int* lab; int xl; uint32_t x; bool eq;
    inline bool operator()(unsigned int y) const { return ((lab[y] == xl) == eq) && y != x; }
};

// the tree-ordered two-hop methods: reuse (FJoin) and the ablation cells
struct Seeding { bool tree = false, nsg = false, kruskal = false, parent_only = false, top = false; };
Seeding seeding_of(const std::string& b) {
    static const char* names[] = {"hnsw_reuse", "nsg_reuse", "hnsw_reuse_top", "nsg_reuse_top",
                                  "hnsw_phi_parent", "nsg_phi_parent", "hnsw_kruskal_parent", "nsg_kruskal_parent",
                                  "hnsw_kruskal_top", "nsg_kruskal_top", "hnsw_kruskal_multi", "nsg_kruskal_multi"};
    Seeding s;
    for (const char* nm : names) if (b == nm) s.tree = true;
    if (!s.tree) return s;
    auto ends = [&](const char* e) { const size_t l = strlen(e); return b.size() >= l && b.compare(b.size() - l, l, e) == 0; };
    s.nsg = b.rfind("nsg_", 0) == 0;
    s.kruskal = b.find("_kruskal_") != std::string::npos;
    s.parent_only = ends("_parent");
    s.top = ends("_top");
    return s;
}

// "hnsw_reuse_c0.1" -> base "hnsw_reuse", tree suffix "_c0.1" (any tree method); other names unchanged
void split_method(const std::string& m, std::string* base, std::string* suf) {
    const size_t p = m.rfind("_c");
    if (p != std::string::npos && p + 2 < m.size() && m.find_first_not_of("0123456789.", p + 2) == std::string::npos &&
        seeding_of(m.substr(0, p)).tree) { *base = m.substr(0, p); *suf = m.substr(p); return; }
    *base = m; suf->clear();
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 6 && argc != 8) { fprintf(stderr, "usage: %s WORK BASE ATTR.ivecs NAME OUT.csv [YBASE YATTR]\n", argv[0]); return 2; }
    const bool self = argc == 6;
    const std::string data = argv[1], name = argv[4], outcsv = argv[5];
    const size_t M = (size_t)sj::envlist("M", {32})[0], EFC = (size_t)sj::envlist("EFC", {200})[0];
    const auto filters = split(sj::envstr("FILTERS", "eq"));
    const auto ks = sj::envlist("KS", {10, 100});
    const auto efs10 = sj::envlist("EFS_K10", {10, 20, 40, 80, 160});
    const auto efs100 = sj::envlist("EFS_K100", {100, 150, 200, 300, 500});
    const auto methods = split(sj::envstr("METHODS", "hnsw_post,nsg_post,nsg_simjoin_post,hnsw_reuse,nsg_reuse,vbase"));
    const size_t TC = (size_t)sj::envlist("VBASE_TC", {50})[0];
    const int EVT = (int)sj::envlist("EVAL_THREADS", {2})[0];
    const size_t SEED_TOP = (size_t)sj::envlist("SEED_TOP", {10})[0];   // *_top: results taken per ancestor
    double t0 = bench::elapsed();

    size_t d, n;
    float* X = bench::fvecs_read(argv[2], &d, &n);
    const size_t NP = std::min(n, (size_t)sj::envlist("NPROBE", {(double)n})[0]);
    const sj::Attr ax = sj::read_attr(argv[3]);
    if (ax.size() != n) { fprintf(stderr, "attribute count mismatch\n"); return 1; }
    const bool num = ax.num;
    size_t ny = n, dy = d; float* Yv = X; sj::Attr ay;   // data side; = X for a self-join
    if (!self) {
        Yv = bench::fvecs_read(argv[6], &dy, &ny);
        ay = sj::read_attr(argv[7]);
        if (dy != d || ay.size() != ny || ay.num != num) { fprintf(stderr, "%s / %s: dimension or attribute count/kind mismatch\n", argv[6], argv[7]); return 1; }
    }
    const std::vector<int>& labx = ax.lab;                  // labels of the probes
    const std::vector<int>& lab = self ? ax.lab : ay.lab;   // labels of the data side
    const std::vector<float>& valx = ax.val;                // numeric: values of the probes
    const std::vector<float>& val = self ? ax.val : ay.val; // numeric: values of the data side
    for (const std::string& f : filters)
        if (!sj::filter_ok(ax, f)) { fprintf(stderr, "filter %s does not apply to %s attributes\n", f.c_str(), num ? "numeric" : "label"); return 2; }
    char hpath[512]; snprintf(hpath, sizeof(hpath), "%s/index/hnsw_M%zu_efc%zu.bin", data.c_str(), M, EFC);
    bench::HnswIndex hy(d, ny, M, EFC);
    hy.index.loadIndex(hpath, &hy.space, ny);
    for (size_t i = 0; i < ny; i += 9973)
        if (hy.index.getExternalLabel((tableint)i) != i) { fprintf(stderr, "internal id != row\n"); return 1; }
    sj::NSG g = sj::load_nsg(data + "/index/nsg.nsg", ny);
    std::map<std::string, sj::Tree> trees;   // the reuse trees of the current filter, by file name
    sj::Tree tk, tkh;                   // SimJoin's trees (label-independent): over NSG / HNSW level-0 edges
    for (const std::string& m : methods) {
        std::string b, suf; split_method(m, &b, &suf);
        const Seeding s = seeding_of(b);
        if ((m == "nsg_simjoin_post" || (s.kruskal && s.nsg)) && tk.parent.empty() && !tk.load(data + "/trees/kruskal_nsg.tree")) {
            fprintf(stderr, "missing tree kruskal_nsg\n"); return 1;
        }
        if (s.kruskal && !s.nsg && tkh.parent.empty() && !tkh.load(data + "/trees/kruskal_hnsw.tree")) {
            fprintf(stderr, "missing tree kruskal_hnsw (two-set join: needs X's HNSW, built since the g1/g2 version)\n"); return 1;
        }
    }
    auto fn = hy.space.get_dist_func(); void* prm = hy.space.get_dist_func_param();
    sj::Visited vis(ny), dd(ny);
    std::mt19937 rng(20261217);
    sj::NsgCtx c{Yv, d, fn, prm, &g, &vis, &rng};
    vbase::Workspace vws;
    std::vector<int> nat(n); std::iota(nat.begin(), nat.end(), 0);
    printf("[%.1f s] %s  %s n=%zu%s d=%zu probes=%zu  HNSW ep=%u maxlevel=%d  NSG ep=%u width=%u\n",
           bench::elapsed() - t0, name.c_str(), self ? "self-join" : "two-set join", n,
           self ? "" : (" ny=" + std::to_string(ny)).c_str(), d, NP, hy.index.enterpoint_node_, hy.index.maxlevel_, g.ep, g.width);

    // resume: rows already in the CSV are skipped
    std::set<std::string> done;
    {
        std::ifstream in(outcsv); std::string line;
        while (std::getline(in, line)) {
            auto f = split(line);
            if (f.size() > 5 && f[0] != "dataset") done.insert(f[1] + "," + f[2] + "," + f[3] + "," + f[4]);
        }
    }
    FILE* fo = fopen(outcsv.c_str(), "a");
    if (ftell(fo) == 0)
        fprintf(fo, "dataset,filter,k,method,ef,recall,recall_id,dist_per_query,qps,ms_per_query,seconds,"
                    "seed_nodes,seeds,fresh_fallback,violations,probes\n");
    fflush(fo);

    for (double kd : ks) {                       // k outer: all k=10 panels finish first
        const size_t k = (size_t)kd;
        std::vector<uint32_t> W(n * k); std::vector<uint32_t> WN(n, 0);
        for (const std::string& filt : filters) {
        const bool eq = filt == "eq";
        const sj::NumFilter nf = sj::parse_num_filter(filt);
        size_t gn, gk, gn2, gk2;
        std::vector<int> GI = sj::read_vecs<int>(data + "/gt/" + filt + ".ivecs", &gn, &gk);
        std::vector<float> GD = sj::read_vecs<float>(data + "/gt/" + filt + ".fvecs", &gn2, &gk2);
        if (gn != n || gn2 != n || gk < k) { fprintf(stderr, "GT shape mismatch\n"); return 1; }
        trees.clear();
        auto tree_file = [&](const std::string& m) {   // "" for methods without a reuse tree
            std::string b, suf; split_method(m, &b, &suf);
            const Seeding sd = seeding_of(b);
            if (!sd.tree || sd.kruskal) return std::string();
            return (sd.nsg ? "phiamst_nsg_" : "phimst_hnsw_") + filt + suf;
        };
        for (const std::string& m : methods) {
            const std::string tf = tree_file(m);
            if (tf.empty() || trees.count(tf)) continue;
            if (!trees[tf].load(data + "/trees/" + tf + ".tree")) { fprintf(stderr, "missing tree %s\n", tf.c_str()); return 1; }
            if (trees[tf].parent.size() != n) { fprintf(stderr, "tree size != number of probes\n"); return 1; }
        }
        if ((!tk.parent.empty() && tk.parent.size() != n) || (!tkh.parent.empty() && tkh.parent.size() != n)) { fprintf(stderr, "tree size != number of probes\n"); return 1; }
        printf("[%.1f s] k=%zu filter %s: GT %zu x %zu loaded; trees:", bench::elapsed() - t0, k, filt.c_str(), gn, gk);
        for (const auto& kv : trees) printf(" %s y0=%d kids=%zu", kv.first.c_str(), kv.second.y0, kv.second.y0kids.size());
        printf("\n");
            const auto& efs = k <= 10 ? efs10 : efs100;
            for (double efd : efs) {
                const size_t ef = std::max((size_t)efd, k);
                for (const std::string& meth : methods) {
                    std::string key = filt + "," + std::to_string(k) + "," + meth + "," + std::to_string(ef);
                    if (done.count(key)) { printf("  [skip] %s\n", key.c_str()); continue; }
                    std::string bm, msuf; split_method(meth, &bm, &msuf);   // base method name
                    const Seeding sm = seeding_of(bm);
                    const bool reuse = sm.tree || bm == "nsg_simjoin_post";
                    const std::string tf = tree_file(meth);
                    const sj::Tree* T = !tf.empty() ? &trees.at(tf) : (bm == "nsg_simjoin_post" || (sm.kruskal && sm.nsg)) ? &tk : sm.kruskal ? &tkh : nullptr;
                    const size_t lim = sm.top ? std::min(SEED_TOP, k) : k;   // results taken per ancestor
                    const std::vector<int>& order = T ? T->order : nat;
                    std::fill(WN.begin(), WN.end(), 0);
                    double seed_nodes = 0, seeds_tot = 0; size_t fresh = 0;
                    std::vector<uint32_t> raw; std::vector<tableint> sh;
                    auto store = [&](uint32_t x, const auto& ids) {
                        size_t m = std::min(k, ids.size());
                        for (size_t i = 0; i < m; i++) W[(size_t)x * k + i] = (uint32_t)ids[i];
                        WN[x] = (uint32_t)m;
                    };
                    // combo seeds for x into `raw` (deduplicated; the first `lim` results of each
                    // ancestor); returns #source nodes
                    auto combo = [&](const sj::Tree& t, uint32_t x) -> size_t {
                        raw.clear(); dd.next(); size_t nodes = 0;
                        auto add_win = [&](int u) {
                            nodes++;
                            const uint32_t* w = W.data() + (size_t)u * k;
                            for (uint32_t i = 0; i < WN[u] && i < lim; i++) if (!dd.test_set(w[i])) raw.push_back(w[i]);
                        };
                        const int p = t.parent[x];
                        if (p == sj::PAR_NONE) return 0;
                        if (p == sj::PAR_Y0) {
                            nodes++;
                            for (size_t i = 0; i < t.y0win.size() && i < lim; i++)
                                if (!dd.test_set(t.y0win[i])) raw.push_back(t.y0win[i]);
                            for (int s = 0; s < t.sibpos[x]; s++) add_win(t.y0kids[s]);
                        } else {
                            add_win(p);
                            const int gp = t.parent[p];
                            if (gp >= 0) add_win(gp);
                            for (int s = 0; s < t.sibpos[x]; s++) add_win(t.cidx[t.coff[p] + s]);
                        }
                        return nodes;
                    };
                    // the parent's results only (ablation "parent" seeds); returns #source nodes
                    auto parent_only = [&](const sj::Tree& t, uint32_t x) -> size_t {
                        raw.clear();
                        const int p = t.parent[x];
                        if (p == sj::PAR_NONE) return 0;
                        if (p == sj::PAR_Y0) {
                            for (size_t i = 0; i < t.y0win.size() && i < k; i++) raw.push_back(t.y0win[i]);
                        } else {
                            for (uint32_t i = 0; i < WN[p]; i++) raw.push_back(W[(size_t)p * k + i]);
                        }
                        return 1;
                    };

                    // one probe; instantiated for the label and the numeric filter
                    auto probe = [&](const uint32_t x, const float* q, const auto& keep) -> int {
                        if (bm == "hnsw_post") {
                            store(x, filtered_slide_if(hy.index, q, k, ef, {}, keep, FilterMode::POST));
                        } else if (bm == "hnsw_acorn") {
                            store(x, filtered_slide_if(hy.index, q, k, ef, {}, keep, FilterMode::ACORN));
                        } else if (bm == "nsg_post") {
                            vis.next(); std::vector<uint32_t> init; sj::nsg_fresh_init(c, ef, init);
                            auto pool = sj::nsg_pool(c, q, ef, init);
                            std::vector<uint32_t> out;
                            for (const sj::Nb& b : pool) if (keep(b.id)) { out.push_back(b.id); if (out.size() == k) break; }
                            store(x, out);
                        } else if (bm == "nsg_acorn") {
                            vis.next(); std::vector<uint32_t> init; sj::nsg_fresh_init(c, ef, init);
                            store(x, sj::nsg_twohop(c, q, k, ef, keep, init));
                        } else if (bm == "vbase") {
                            store(x, vbase::search(hy.index, q, k, ef, TC, keep, vws));
                        } else if (bm.rfind("vbase_tc", 0) == 0) {
                            store(x, vbase::search(hy.index, q, k, ef, std::stoul(bm.substr(8)), keep, vws));
                        } else if (bm == "nsg_simjoin_post") {
                            const int p = T->parent[x];
                            vis.next(); std::vector<uint32_t> init;
                            if (p >= 0 && WN[p] > 0) {
                                const uint32_t* w = W.data() + (size_t)p * k;
                                for (uint32_t i = 0; i < WN[p]; i++) if (!vis.test_set(w[i])) init.push_back(w[i]);
                                seed_nodes += 1; seeds_tot += init.size();
                            } else { fresh++; sj::nsg_fresh_init(c, ef, init); }
                            auto pool = sj::nsg_pool(c, q, ef, init);
                            std::vector<uint32_t> out;
                            for (const sj::Nb& b : pool) if (keep(b.id)) { out.push_back(b.id); if (out.size() == k) break; }
                            store(x, out);
                        } else if (sm.tree && !sm.nsg) {
                            size_t nodes = sm.parent_only ? parent_only(*T, x) : combo(*T, x);
                            if (raw.empty()) {
                                fresh++;
                                store(x, filtered_slide_if(hy.index, q, k, ef, {}, keep, FilterMode::ACORN));
                            } else {
                                seed_nodes += nodes; seeds_tot += raw.size();
                                sh.assign(raw.begin(), raw.end());
                                auto top = hybrid::searchBaseLayer(hy.index, q, ef, keep, sh, hybrid::SearchMode::TWO_HOP);
                                store(x, hybrid::heapInternalIds(std::move(top), k));
                            }
                        } else if (sm.tree && sm.nsg) {
                            size_t nodes = sm.parent_only ? parent_only(*T, x) : combo(*T, x);
                            vis.next();
                            if (raw.empty()) {
                                fresh++;
                                std::vector<uint32_t> init; sj::nsg_fresh_init(c, ef, init);
                                store(x, sj::nsg_twohop(c, q, k, ef, keep, init));
                            } else {
                                seed_nodes += nodes; seeds_tot += raw.size();
                                for (uint32_t s : raw) vis.test_set(s);     // raw is already unique
                                store(x, sj::nsg_twohop(c, q, k, ef, keep, raw));
                            }
                        } else { fprintf(stderr, "unknown method %s\n", meth.c_str()); return 2; }
                        return 0;
                    };
                    distc::reset();
                    double ts = bench::elapsed();
                    for (size_t oi = 0; oi < NP; oi++) {
                        const uint32_t x = (uint32_t)order[oi];
                        const float* q = X + (size_t)x * d;
                        const int rc = num ? probe(x, q, sj::KeepNum{val.data(), valx[x], self ? x : UINT32_MAX, nf})
                                           : probe(x, q, Keep{lab.data(), labx[x], self ? x : UINT32_MAX, eq});
                        if (rc) return rc;
                    }
                    const double secs = bench::elapsed() - ts;
                    const double dpq = (double)distc::count() / NP;

                    // ---- evaluation (outside the timed loop and the counter) ----
                    size_t hits = 0, hits_id = 0, viol = 0, denom = 0;
#pragma omp parallel for num_threads(EVT) reduction(+ : hits, hits_id, viol, denom) schedule(static)
                    for (size_t oi = 0; oi < NP; oi++) {
                        const uint32_t x = (uint32_t)order[oi];
                        const int* gi = GI.data() + (size_t)x * gk;
                        size_t kx = k; while (kx > 0 && gi[kx - 1] < 0) kx--;   // < k passers exist
                        const float thr = kx ? GD[(size_t)x * gk + (kx - 1)] : -1.0f;
                        size_t h = 0, hid = 0;
                        for (uint32_t i = 0; i < WN[x]; i++) {
                            const uint32_t y = W[(size_t)x * k + i];
                            const bool ok = y < ny && (num ? sj::num_pass(nf, val[y], valx[x])
                                                           : ((lab[y] == labx[x]) == eq));
                            const bool pass = ok && !(self && y == x);
                            if (!pass) { viol++; continue; }
                            if (fn(X + (size_t)x * d, Yv + (size_t)y * d, prm) <= thr) h++;
                            for (size_t j = 0; j < k; j++) if ((uint32_t)gi[j] == y) { hid++; break; }
                        }
                        hits += std::min(h, kx); hits_id += hid; denom += kx;
                    }
                    const double rec = denom ? (double)hits / denom : 1.0, rid = denom ? (double)hits_id / denom : 1.0;
                    const double sn = reuse && NP > fresh ? seed_nodes / (NP - fresh) : 0;
                    const double sd = reuse && NP > fresh ? seeds_tot / (NP - fresh) : 0;
                    fprintf(fo, "%s,%s,%zu,%s,%zu,%.5f,%.5f,%.1f,%.1f,%.5f,%.1f,%.2f,%.1f,%zu,%zu,%zu\n",
                            name.c_str(), filt.c_str(), k, meth.c_str(), ef, rec, rid, dpq, NP / secs, secs / NP * 1e3, secs,
                            sn, sd, fresh, viol, NP);
                    fflush(fo);
                    printf("[%.0f s] %s %-3s k=%-3zu %-10s ef=%-4zu recall %.4f (id %.4f)  %8.1f dist  %8.0f QPS  "
                           "seeds %.1f/%.0f fresh %zu viol %zu\n",
                           bench::elapsed() - t0, name.c_str(), filt.c_str(), k, meth.c_str(), ef, rec, rid, dpq, NP / secs,
                           sn, sd, fresh, viol);
                }
            }
        }
    }
    fclose(fo);
    printf("[%.1f s] done\n", bench::elapsed() - t0);
    return 0;
}
