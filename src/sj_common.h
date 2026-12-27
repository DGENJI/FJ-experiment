/*
 * sj_common.h -- shared pieces of the filtered self-join study.
 *
 *   - small I/O helpers (ivecs/fvecs writing, env lists)
 *   - Tree: the join order (phi-MST on HNSW, phi-AMST on NSG) rooted at y0
 *   - NSG: the GitHub ZJULearning/nsg graph file, and a port of its search
 *     (IndexNSG::Search) plus the ACORN-1 two-hop expansion over NSG lists
 *
 * Distances everywhere are hnswlib's L2Sqr kernel; every distance a search
 * computes goes through distc::tick() so all methods are counted the same way.
 * hnswlib and the ACORN demo headers are used read-only.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "demos/bench_utils.h"
#include "demos/dist_counter.h"
#include "demos/hybrid_hnsw.h"

using hnswlib::tableint;

namespace sj {

inline std::vector<double> envlist(const char* k, std::vector<double> def) {
    const char* e = getenv(k);
    if (!e || !*e) return def;
    std::vector<double> v; const char* q = e;
    while (*q) {
        char* end = nullptr; double x = strtod(q, &end);
        if (end == q) break;
        v.push_back(x); q = (*end == ',') ? end + 1 : end;
    }
    return v.empty() ? def : v;
}
inline std::string envstr(const char* k, const char* def) {
    const char* e = getenv(k); return (e && *e) ? std::string(e) : std::string(def);
}

// ---------------------------------------------------------------- attributes
// Labels: int32 count, then one int32 label per row (data/attr/*.ivecs).
// Numeric values: a file ending in ".f32" -- int32 count, then one float32 per row.
// Filters: labels  eq  label(y) == label(x)    neq  label(y) != label(x)
//          numeric lt  a(x) < a(y)             gt   a(x) > a(y)
//                  near<c>  |a(y) - a(x)| < c   (e.g. near0.3; the comparison is done in float)
// (x = the probe, y = the data point.)
struct Attr {
    bool num = false;
    std::vector<int> lab;      // labels (num == false)
    std::vector<float> val;    // values (num == true)
    size_t size() const { return num ? val.size() : lab.size(); }
};
inline bool numeric_attr_file(const std::string& p) {
    return p.size() > 4 && p.compare(p.size() - 4, 4, ".f32") == 0;
}
inline Attr read_attr(const char* path) {
    Attr a; a.num = numeric_attr_file(path);
    if (!a.num) { a.lab = bench::read_attributes(path); return a; }
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    int32_t n = 0;
    if (fread(&n, 4, 1, f) != 1 || n <= 0) { fprintf(stderr, "bad attribute file %s\n", path); exit(1); }
    a.val.resize((size_t)n);
    if (fread(a.val.data(), 4, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short attribute file %s\n", path); exit(1); }
    fclose(f);
    return a;
}
// numeric filter: kind 1 = lt, 2 = gt, 3 = near<c>; kind 0 = not a numeric filter
struct NumFilter { int kind = 0; float c = 0.f; };
inline NumFilter parse_num_filter(const std::string& f) {
    NumFilter r;
    if (f == "lt") r.kind = 1;
    else if (f == "gt") r.kind = 2;
    else if (f.size() > 4 && f.compare(0, 4, "near") == 0) {
        char* e = nullptr; const double c = strtod(f.c_str() + 4, &e);
        if (e && *e == 0 && c > 0) { r.kind = 3; r.c = (float)c; }
    }
    return r;
}
// does data value ay pass for probe value ax
inline bool num_pass(const NumFilter& nf, float ay, float ax) {
    return nf.kind == 1 ? ay > ax : nf.kind == 2 ? ay < ax : std::fabs(ay - ax) < nf.c;
}
inline bool filter_ok(const Attr& a, const std::string& f) {
    return a.num ? parse_num_filter(f).kind > 0 : (f == "eq" || f == "neq");
}
// the near<c> filter named in env FILTERS, if any (kind 0 = none)
inline NumFilter near_filter_from_env() {
    std::string e = envstr("FILTERS", ""), t; std::stringstream ss(e);
    while (std::getline(ss, t, ',')) { NumFilter nf = parse_num_filter(t); if (nf.kind == 3) return nf; }
    return NumFilter{};
}
inline std::string near_name_from_env() {
    std::string e = envstr("FILTERS", ""), t; std::stringstream ss(e);
    while (std::getline(ss, t, ',')) if (parse_num_filter(t).kind == 3) return t;
    return "";
}
// numeric filter predicate (x = UINT32_MAX in a two-set join: nothing excluded)
struct KeepNum {
    const float* a; float ax; uint32_t x; NumFilter nf;
    inline bool operator()(unsigned int y) const { return num_pass(nf, a[y], ax) && y != x; }
};

// row-major n x k matrix as .ivecs / .fvecs (each row: int32 k, then k values)
template <typename T>
inline void write_vecs(const std::string& path, const T* a, size_t n, size_t k) {
    FILE* f = fopen((path + ".tmp").c_str(), "wb");
    if (!f) { perror(path.c_str()); exit(1); }
    int32_t kk = (int32_t)k;
    for (size_t i = 0; i < n; i++) { fwrite(&kk, 4, 1, f); fwrite(a + i * k, sizeof(T), k, f); }
    fclose(f);
    if (rename((path + ".tmp").c_str(), path.c_str()) != 0) { perror("rename"); exit(1); }
}
// reads .ivecs/.fvecs with constant row length; returns n, k
template <typename T>
inline std::vector<T> read_vecs(const std::string& path, size_t* n, size_t* k) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { perror(path.c_str()); exit(1); }
    int32_t kk; if (fread(&kk, 4, 1, f) != 1) { fprintf(stderr, "empty %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t rows = sz / (4 * (size_t)(kk + 1));
    std::vector<T> a(rows * kk);
    for (size_t i = 0; i < rows; i++) {
        int32_t r; if (fread(&r, 4, 1, f) != 1 || r != kk) { fprintf(stderr, "bad row %zu in %s\n", i, path.c_str()); exit(1); }
        if (fread(a.data() + i * kk, sizeof(T), kk, f) != (size_t)kk) { fprintf(stderr, "short %s\n", path.c_str()); exit(1); }
    }
    fclose(f);
    *n = rows; *k = (size_t)kk;
    return a;
}

// ------------------------------------------------------------------ join tree
// parent[x] = another node, or
//   PAR_Y0   : x is a child of y0 (its "parent results" are y0's ANNS results)
//   PAR_NONE : root of a component that y0 does not reach (fresh query)
// order: BFS from y0 (then any other component, BFS from its root), so a
// parent, a grandparent and every earlier sibling run before a node.
constexpr int PAR_Y0 = -2;
constexpr int PAR_NONE = -1;

struct Tree {
    int y0 = -1;                        // graph id of the y0 vector
    std::vector<uint32_t> y0win;        // y0's ANNS results, nearest first (100)
    std::vector<int> parent;
    std::vector<int> order;
    // derived (finalize): children of every node / of y0 in BFS order and each
    // node's position among its siblings
    std::vector<uint64_t> coff; std::vector<int> cidx;   // CSR children (nodes)
    std::vector<int> y0kids;
    std::vector<int> sibpos;

    void finalize() {
        const size_t n = parent.size();
        std::vector<uint32_t> cnt(n + 1, 0);
        for (int x : order) if (parent[x] >= 0) cnt[parent[x]]++;
        coff.assign(n + 1, 0);
        for (size_t i = 0; i < n; i++) coff[i + 1] = coff[i] + cnt[i];
        cidx.assign(coff[n], -1);
        std::vector<uint64_t> fill(coff.begin(), coff.end() - 1);
        sibpos.assign(n, 0); y0kids.clear();
        for (int x : order) {
            int p = parent[x];
            if (p >= 0) { sibpos[x] = (int)(fill[p] - coff[p]); cidx[fill[p]++] = x; }
            else if (p == PAR_Y0) { sibpos[x] = (int)y0kids.size(); y0kids.push_back(x); }
        }
    }
    void save(const std::string& path) const {
        FILE* f = fopen((path + ".tmp").c_str(), "wb");
        uint64_t n = parent.size(), m = order.size(), w = y0win.size();
        int32_t y = y0;
        fwrite(&n, 8, 1, f); fwrite(&y, 4, 1, f);
        fwrite(&w, 8, 1, f); fwrite(y0win.data(), 4, w, f);
        fwrite(parent.data(), 4, n, f);
        fwrite(&m, 8, 1, f); fwrite(order.data(), 4, m, f);
        fclose(f);
        rename((path + ".tmp").c_str(), path.c_str());
    }
    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint64_t n, m, w; int32_t y;
        bool ok = fread(&n, 8, 1, f) == 1 && fread(&y, 4, 1, f) == 1 && fread(&w, 8, 1, f) == 1;
        if (ok) { y0 = y; y0win.resize(w); ok = fread(y0win.data(), 4, w, f) == w; }
        if (ok) { parent.resize(n); ok = fread(parent.data(), 4, n, f) == n; }
        if (ok) ok = fread(&m, 8, 1, f) == 1;
        if (ok) { order.resize(m); ok = fread(order.data(), 4, m, f) == m; }
        fclose(f);
        if (ok) finalize();
        return ok;
    }
};

// Kruskal over `edges` (a, b, w) on n graph nodes plus y0 as node n; y0 edges
// are the given ones with b == n. Roots the spanning forest at y0 by BFS.
//
// `forced` (optional): graph nodes that are made children of y0 BEFORE Kruskal
// starts -- the edges (y0, f) are unioned first, then Kruskal runs over
// `edges` for everything else. Used for datasets whose per-probe selectivity
// varies (VecBench): y0's children are the highest-selectivity nodes among
// y0's ANNS results, and `edges` then carries no y0 edges at all.
struct Edge { float w; int a, b; };

struct KruskalStats { size_t edges_in = 0, tree_edges = 0, y0_kids = 0, other_roots = 0, forced = 0; };

inline Tree kruskal_tree(std::vector<Edge>& edges, size_t n, int y0node,
                         const std::vector<uint32_t>& y0win, KruskalStats* st,
                         const std::vector<int>* forced = nullptr) {
    std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) {
        if (x.w != y.w) return x.w < y.w;
        if (x.a != y.a) return x.a < y.a;
        return x.b < y.b;
    });
    std::vector<int> dsu(n + 1); std::iota(dsu.begin(), dsu.end(), 0);
    auto find = [&](int x) { while (dsu[x] != x) x = dsu[x] = dsu[dsu[x]]; return x; };
    std::vector<std::vector<int>> adj(n + 1);
    size_t added = 0, nforced = 0;
    if (forced)
        for (int f : *forced) {
            int ra = find(f), rb = find((int)n);
            if (ra == rb) continue;                 // duplicate id
            dsu[ra] = rb;
            adj[f].push_back((int)n); adj[n].push_back(f);
            added++; nforced++;
        }
    for (const Edge& e : edges) {
        int ra = find(e.a), rb = find(e.b);
        if (ra == rb) continue;
        dsu[ra] = rb;
        adj[e.a].push_back(e.b); adj[e.b].push_back(e.a);
        if (++added == n) break;
    }
    Tree t; t.y0 = y0node; t.y0win = y0win;
    t.parent.assign(n, PAR_NONE); t.order.reserve(n);
    std::vector<char> seen(n + 1, 0);
    std::queue<int> q;
    auto bfs = [&](int root, bool is_y0) {
        seen[root] = 1; q.push(root);
        if (!is_y0) { t.parent[root] = PAR_NONE; t.order.push_back(root); }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (seen[v]) continue;
                seen[v] = 1;
                t.parent[v] = (u == (int)n) ? PAR_Y0 : u;
                t.order.push_back(v); q.push(v);
            }
        }
    };
    bfs((int)n, true);
    size_t roots = 0;
    for (size_t i = 0; i < n; i++) if (!seen[i]) { bfs((int)i, false); roots++; }
    t.finalize();
    if (st) { st->edges_in = edges.size(); st->tree_edges = added; st->y0_kids = t.y0kids.size(); st->other_roots = roots; st->forced = nforced; }
    return t;
}

// ------------------------------------------------------------------ NSG graph
struct NSG {
    uint32_t n = 0, width = 0, ep = 0;
    std::vector<uint64_t> off;   // CSR
    std::vector<uint32_t> nbr;
    const uint32_t* begin(uint32_t v) const { return nbr.data() + off[v]; }
    uint32_t deg(uint32_t v) const { return (uint32_t)(off[v + 1] - off[v]); }
};

// GitHub NSG file: uint32 width, uint32 entry, then per node uint32 k + k ids
inline NSG load_nsg(const std::string& path, size_t n) {
    NSG g; g.n = (uint32_t)n;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { perror(path.c_str()); exit(1); }
    if (fread(&g.width, 4, 1, f) != 1 || fread(&g.ep, 4, 1, f) != 1) { fprintf(stderr, "bad NSG\n"); exit(1); }
    g.off.assign(n + 1, 0);
    std::vector<uint32_t> tmp;
    for (size_t i = 0; i < n; i++) {
        uint32_t k;
        if (fread(&k, 4, 1, f) != 1) { fprintf(stderr, "short NSG file\n"); exit(1); }
        tmp.resize(k);
        if (fread(tmp.data(), 4, k, f) != k) { fprintf(stderr, "short NSG file\n"); exit(1); }
        g.nbr.insert(g.nbr.end(), tmp.begin(), tmp.end());
        g.off[i + 1] = g.nbr.size();
    }
    fclose(f);
    return g;
}

struct Visited {                 // epoch-tagged visited set
    std::vector<uint32_t> tag; uint32_t cur = 0;
    explicit Visited(size_t n) : tag(n, 0) {}
    void next() { if (++cur == 0) { std::fill(tag.begin(), tag.end(), 0); cur = 1; } }
    bool test_set(uint32_t v) { if (tag[v] == cur) return true; tag[v] = cur; return false; }
    bool test(uint32_t v) const { return tag[v] == cur; }
};

struct Nb { uint32_t id; float d; bool flag; };

struct NsgCtx {
    const float* xb; size_t d;
    hnswlib::DISTFUNC<float> fn; void* prm;
    const NSG* g;
    Visited* vis;
    std::mt19937* rng;
    float dist(const float* q, uint32_t id) const {
        distc::tick();
        return fn(q, xb + (size_t)id * d, prm);
    }
};

// GitHub IndexNSG::Search init: entry's neighbours, then random distinct nodes
// up to L. Call vis->next() first; the ids are marked visited.
inline void nsg_fresh_init(NsgCtx& c, size_t L, std::vector<uint32_t>& ids) {
    const NSG& g = *c.g;
    for (uint32_t m = 0; m < g.deg(g.ep) && ids.size() < L; m++) {
        uint32_t v = g.begin(g.ep)[m];
        if (!c.vis->test_set(v)) ids.push_back(v);
    }
    while (ids.size() < L) {
        uint32_t v = (*c.rng)() % g.n;
        if (!c.vis->test_set(v)) ids.push_back(v);
    }
}

// Port of IndexNSG::Search's loop (sorted pool of at most L, InsertIntoPool
// position rule). `init` = already-visited seed ids. Returns the pool, nearest
// first.
inline std::vector<Nb> nsg_pool(NsgCtx& c, const float* q, size_t L,
                                const std::vector<uint32_t>& init) {
    const NSG& g = *c.g;
    std::vector<Nb> ret(std::max(L, init.size()) + 1);
    int cur = 0;
    for (uint32_t id : init) ret[cur++] = {id, c.dist(q, id), true};
    std::sort(ret.begin(), ret.begin() + cur, [](const Nb& a, const Nb& b) { return a.d < b.d; });
    if (cur > (int)L) cur = (int)L;
    const int Li = (int)L;
    int k = 0;
    while (k < cur) {
        int nk = Li;
        if (ret[k].flag) {
            ret[k].flag = false;
            const uint32_t n = ret[k].id;
            const uint32_t* nb = g.begin(n);
            for (uint32_t m = 0, dg = g.deg(n); m < dg; ++m) {
                uint32_t id = nb[m];
                if (c.vis->test_set(id)) continue;
                float dd = c.dist(q, id);
                if (cur == Li && dd >= ret[Li - 1].d) continue;
                int lo = 0, hi = cur;
                while (lo < hi) { int mid = (lo + hi) / 2; if (ret[mid].d > dd) hi = mid; else lo = mid + 1; }
                int nmove = (cur < Li ? cur : Li - 1) - lo;
                if (nmove > 0) memmove(&ret[lo + 1], &ret[lo], nmove * sizeof(Nb));
                ret[lo] = {id, dd, true};
                if (cur < Li) cur++;
                if (lo < nk) nk = lo;
            }
        }
        if (nk <= k) k = nk; else ++k;
    }
    ret.resize(cur);
    return ret;
}

// ACORN-1 two-hop over NSG lists: the TWO_HOP branch of
// hybrid::searchBaseLayer (ACORN-faithful: bounded MinimaxHeap frontier of
// passers, count_below stop, passers counted toward the cap before the
// visited check) with the HNSW level-0 list replaced by the NSG list. The cap
// is the NSG max degree (the HNSW version's 2*M is its max level-0 degree).
// `seeds` must already be marked visited (and de-duplicated). Returns up to k
// ids, nearest first.
template <typename Keep>
inline std::vector<uint32_t> nsg_twohop(NsgCtx& c, const float* q, size_t k, size_t ef,
                                        const Keep& keep, const std::vector<uint32_t>& seeds) {
    const NSG& g = *c.g;
    hybrid::ResultHeap<float> top;
    auto push = [&](uint32_t id, float d) { top.emplace(d, id); if (top.size() > ef) top.pop(); };
    hybrid::MinimaxHeap<float> frontier((int)ef);
    for (uint32_t s : seeds) {
        float ds = c.dist(q, s);
        frontier.push(s, ds);
        if (keep(s)) push(s, ds);
    }
    const int cap = (int)g.width;
    while (frontier.size() > 0) {
        float d0;
        tableint v0 = frontier.pop_min(&d0);
        if (v0 == hybrid::kTomb) break;
        if (frontier.count_below(d0) >= (int)ef) break;
        int found = 0;
        const uint32_t* n0 = g.begin(v0);
        for (uint32_t i = 0, s0 = g.deg(v0); i < s0; i++) {
            uint32_t v1 = n0[i];
            bool p1 = keep(v1);
            if (p1) found++;
            if (c.vis->test(v1)) continue;
            if (p1) {
                c.vis->test_set(v1);
                float d1 = c.dist(q, v1);
                frontier.push(v1, d1); push(v1, d1);
                if (found >= cap) break;
            }
            const uint32_t* n1 = g.begin(v1);
            for (uint32_t j = 0, s1 = g.deg(v1); j < s1; j++) {
                uint32_t v2 = n1[j];
                if (!keep(v2)) continue;
                found++;
                if (!c.vis->test_set(v2)) {
                    float d2 = c.dist(q, v2);
                    frontier.push(v2, d2); push(v2, d2);
                }
                if (found >= cap) break;
            }
        }
    }
    while (top.size() > k) top.pop();
    std::vector<uint32_t> out(top.size());
    for (size_t i = out.size(); i-- > 0;) { out[i] = top.top().second; top.pop(); }
    return out;
}

}  // namespace sj
