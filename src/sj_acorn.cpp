/*
 * sj_acorn.cpp -- the ORIGINAL ACORN-1 (faiss::IndexACORNFlat of
 * github.com/guestrin-lab/ACORN, unmodified) on the filtered self-join.
 * Same CSV as sj_run; method name faiss_acorn1.
 *
 *   sj_acorn build WORK BASE.fvecs
 *       ACORN-1 as ACORN's README defines it: IndexACORNFlat(d, M = 32,
 *       gamma = 1, metadata, M_beta = 2M = 64), add(n, X) with faiss's own
 *       construction (OMP_NUM_THREADS threads). Labels are not used (gamma = 1).
 *       Only the graph is written (WORK/index/acorn1_M32_Mb64.graph); the
 *       vectors are re-read from BASE.
 *   sj_acorn run WORK BASE.fvecs ATTR.ivecs NAME OUT.csv [YBASE YATTR]
 *       Two-set join: the index (built with `build WORK YBASE`) is over Y = YBASE,
 *       the probes are X = BASE, results are Y ids, nothing is excluded.
 *       env: FILTERS (eq) KS (10,100) EFS_K10 EFS_K100 EVAL_THREADS (2)
 *            NPROBE (all; pilot: first n probes)
 *
 * Search. Per probe x, faiss's own ACORN::hybrid_search (filter-aware descent on
 * the upper levels, then the two-hop search on level 0, ef = max(efSearch, k)):
 * the exact call IndexACORN::search makes for each query of a batch, with one
 * VisitedTable and one DistanceComputer reused across queries. It gets the
 * precomputed filter row of x's label, with entry x cleared (y != x), instead of
 * a materialised n x N filter map. Single-threaded, timed over all probes.
 *
 * Numeric attributes (ATTR / YATTR ending in .f32; filters lt: a(x) < a(y), gt:
 * a(x) > a(y)): the probes run in increasing a(x), and ONE filter row is updated
 * incrementally inside the timed loop (lt: clear the y with a(y) <= a(x); gt: set
 * the y with a(y) < a(x); near<c>: a window over the y sorted by a(y) -- the y with
 * |a(y) - a(x)| < c are one contiguous run, which only moves right as a(x) grows: clear
 * its left end, set its right end), at most 2n updates over the whole join. ACORN has no state
 * across queries, so the probe order does not change its results.
 *
 * Distances = ACORN's own counter (stats.n3) + 1 for the entry point. ACORN puts
 * the level-0 start node into the results unconditionally; a returned id that
 * fails the filter is dropped before evaluation and counted in `violations`.
 * Recall: tie-aware, hnswlib's L2Sqr, exactly as in sj_run.
 */
#include <omp.h>

#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>

#include <faiss/IndexACORN.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/utils/Heap.h>

#include "sj_common.h"

namespace {
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> o; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) o.push_back(t);
    return o;
}
// BASE.fvecs into the index's flat storage without a second copy
size_t load_storage(const char* path, faiss::IndexFlat& st, size_t d, size_t n) {
    FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    st.codes.reserve(n * d * sizeof(float));
    const size_t B = 4096; std::vector<float> buf(B * (d + 1)), x(B * d); size_t got, tot = 0;
    while ((got = fread(buf.data(), sizeof(float) * (d + 1), B, f)) > 0) {
        for (size_t i = 0; i < got; i++) memcpy(x.data() + i * d, buf.data() + i * (d + 1) + 1, d * sizeof(float));
        st.add((faiss::idx_t)got, x.data()); tot += got;
    }
    fclose(f); return tot;
}
template <typename T> void wv(FILE* f, const std::vector<T>& v) {
    uint64_t m = v.size(); fwrite(&m, 8, 1, f); if (fwrite(v.data(), sizeof(T), m, f) != m) { perror("write"); exit(1); }
}
template <typename T> void rv(FILE* f, std::vector<T>& v) {
    uint64_t m = 0; if (fread(&m, 8, 1, f) != 1) { fprintf(stderr, "truncated ACORN graph\n"); exit(1); }
    v.resize(m); if (fread(v.data(), sizeof(T), m, f) != m) { fprintf(stderr, "truncated ACORN graph\n"); exit(1); }
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 4) { fprintf(stderr, "usage: %s build WORK BASE | run WORK BASE ATTR.ivecs NAME OUT.csv [YBASE YATTR]\n", argv[0]); return 2; }
    const std::string stage = argv[1], work = argv[2];
    const int M = 32, GAMMA = 1, MBETA = 2 * M;
    const std::string gpath = work + "/index/acorn1_M32_Mb64.graph";
    double t0 = bench::elapsed();
    const bool self = !(stage == "run" && argc == 9);
    const char* dfile = self ? argv[3] : argv[7];      // the indexed (data) side
    size_t d, n;
    {
        FILE* f = fopen(dfile, "rb"); int32_t dd = 0;
        if (!f || fread(&dd, 4, 1, f) != 1) { fprintf(stderr, "cannot read %s\n", dfile); return 1; }
        fseeko(f, 0, SEEK_END); d = (size_t)dd; n = (size_t)ftello(f) / (4 * (d + 1)); fclose(f);
    }
    std::vector<int> dummy(n, 1);
    faiss::IndexACORNFlat index((int)d, M, GAMMA, dummy, MBETA);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(index.storage);

    if (stage == "build") {
        size_t bd, bn; float* X = bench::fvecs_read(argv[3], &bd, &bn);
        double tb = bench::elapsed();
        index.add((faiss::idx_t)n, X);
        double el = bench::elapsed() - tb;
        const faiss::ACORN& a = index.acorn;
        FILE* f = fopen((gpath + ".tmp").c_str(), "wb"); if (!f) { perror(gpath.c_str()); return 1; }
        int32_t h[6] = {(int32_t)n, M, GAMMA, MBETA, (int32_t)a.entry_point, a.max_level};
        fwrite(h, 4, 6, f); wv(f, a.levels); wv(f, a.offsets); wv(f, a.neighbors); wv(f, a.nb_per_level);
        if (fclose(f) != 0) { perror("close"); return 1; }
        rename((gpath + ".tmp").c_str(), gpath.c_str());
        size_t e0 = 0; std::vector<int> deg(n);
        for (size_t i = 0; i < n; i++) {
            size_t b, e; a.neighbor_range((faiss::idx_t)i, 0, &b, &e);
            for (size_t j = b; j < e && a.neighbors[j] >= 0; j++) deg[i]++;
            e0 += deg[i];
        }
        printf("ACORN1_BUILD n=%zu d=%zu M=%d gamma=%d M_beta=%d threads=%d build_s=%.1f max_level=%d entry=%d level0_degree=%.1f -> %s\n",
               n, d, M, GAMMA, MBETA, omp_get_max_threads(), el, a.max_level, (int)a.entry_point, (double)e0 / n, gpath.c_str());
        return 0;
    }
    if (stage != "run" || (argc != 7 && argc != 9)) { fprintf(stderr, "bad arguments\n"); return 2; }
    const std::string name = argv[5], outcsv = argv[6], meth = "faiss_acorn1";
    const auto filters = split(sj::envstr("FILTERS", "eq"));
    const auto ks = sj::envlist("KS", {10, 100});
    const auto efs10 = sj::envlist("EFS_K10", {10, 20, 40, 80, 160});
    const auto efs100 = sj::envlist("EFS_K100", {100, 150, 200, 300, 500});
    const int EVT = (int)sj::envlist("EVAL_THREADS", {2})[0];
    omp_set_num_threads(1);
    if (load_storage(dfile, *flat, d, n) != n) { fprintf(stderr, "short read of %s\n", dfile); return 1; }
    index.ntotal = (faiss::idx_t)n;
    {
        FILE* f = fopen(gpath.c_str(), "rb"); int32_t h[6];
        if (!f || fread(h, 4, 6, f) != 6 || h[0] != (int32_t)n || h[1] != M || h[2] != GAMMA || h[3] != MBETA) {
            fprintf(stderr, "missing or wrong ACORN graph %s\n", gpath.c_str()); return 1; }
        faiss::ACORN& a = index.acorn; a.entry_point = h[4]; a.max_level = h[5];
        rv(f, a.levels); rv(f, a.offsets); rv(f, a.neighbors); rv(f, a.nb_per_level); fclose(f);
    }
    const float* Yd = flat->get_xb();                   // data vectors
    const float* X = Yd; size_t nx = n;                 // probes; = the data for a self-join
    if (!self) { size_t dx; X = bench::fvecs_read(argv[3], &dx, &nx); if (dx != d) { fprintf(stderr, "dimension mismatch\n"); return 1; } }
    const size_t NP = std::min(nx, (size_t)sj::envlist("NPROBE", {(double)nx})[0]);
    const sj::Attr ax = sj::read_attr(argv[4]);
    const sj::Attr ad = self ? ax : sj::read_attr(argv[8]);               // data side
    if (ax.size() != nx || ad.size() != n || ax.num != ad.num) { fprintf(stderr, "attribute count/kind mismatch\n"); return 1; }
    const bool num = ax.num;
    const std::vector<int>& labx = ax.lab;
    const std::vector<int>& lab = ad.lab;                                    // data-side labels
    const std::vector<float>& valx = ax.val;
    const std::vector<float>& val = ad.val;                                  // data-side values
    std::map<int, int> code; for (int v : lab) code.emplace(v, 0); for (int v : labx) code.emplace(v, 0);
    { int c = 0; for (auto& p : code) p.second = c++; }
    std::vector<int> lc(lab.size()); for (size_t i = 0; i < lab.size(); i++) lc[i] = code[lab[i]];        // empty if numeric
    std::vector<int> lcx(labx.size()); for (size_t i = 0; i < labx.size(); i++) lcx[i] = code[labx[i]];
    hnswlib::L2Space sp(d);
    auto fn = sp.get_dist_func(); void* prm = sp.get_dist_func_param();
    printf("[%.1f s] %s n=%zu probes=%zu d=%zu labels=%zu%s  ACORN-1 M=%d gamma=%d M_beta=%d max_level=%d entry=%d\n", bench::elapsed() - t0,
           name.c_str(), n, nx, d, code.size(), num ? " (numeric attribute)" : "", M, GAMMA, MBETA, index.acorn.max_level, (int)index.acorn.entry_point);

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

    faiss::VisitedTable vt((int)n);
    std::unique_ptr<faiss::DistanceComputer> dis(flat->get_distance_computer());
    for (const std::string& filt : filters) {
        if (!sj::filter_ok(ax, filt)) { fprintf(stderr, "filter %s does not apply to these attributes\n", filt.c_str()); return 2; }
        const bool eq = filt == "eq";
        const sj::NumFilter nf = sj::parse_num_filter(filt);
        const bool lt = nf.kind == 1, near = nf.kind == 3;
        std::vector<std::vector<char>> rows(code.size(), std::vector<char>(n, eq ? 0 : 1));   // one filter row per label
        for (size_t y = 0; y < lc.size(); y++) rows[lc[y]][y] = eq ? 1 : 0;
        // numeric: probes in increasing a(x) (ties by id), data ids in increasing a(y)
        std::vector<uint32_t> pord, ysort; std::vector<char> nrow;
        if (num) {
            pord.resize(std::min(nx, (size_t)sj::envlist("NPROBE", {(double)nx})[0]));
            std::iota(pord.begin(), pord.end(), 0);
            std::stable_sort(pord.begin(), pord.end(), [&](uint32_t a, uint32_t b) { return valx[a] < valx[b]; });
            ysort.resize(n); std::iota(ysort.begin(), ysort.end(), 0);
            std::stable_sort(ysort.begin(), ysort.end(), [&](uint32_t a, uint32_t b) { return val[a] < val[b]; });
            nrow.resize(n);
        }
        size_t gn, gk, gn2, gk2;
        std::vector<int> GI = sj::read_vecs<int>(work + "/gt/" + filt + ".ivecs", &gn, &gk);
        std::vector<float> GD = sj::read_vecs<float>(work + "/gt/" + filt + ".fvecs", &gn2, &gk2);
        for (double kd : ks) {
            const size_t k = (size_t)kd;
            if (gn != nx || gn2 != nx || gk < k) { fprintf(stderr, "GT shape mismatch\n"); return 1; }
            std::vector<uint32_t> W(nx * k); std::vector<uint32_t> WN(nx, 0);
            std::vector<faiss::idx_t> I(k); std::vector<float> D(k);
            for (double efd : (k <= 10 ? efs10 : efs100)) {
                const size_t ef = std::max((size_t)efd, k);
                if (done.count(filt + "," + std::to_string(k) + "," + meth + "," + std::to_string(ef))) continue;
                index.acorn.efSearch = (int)ef;
                size_t ndis = 0, dropped = 0, yp = 0, lo = 0, hi = 0;   // lo, hi: near's window [lo, hi) of ysort
                if (num) std::fill(nrow.begin(), nrow.end(), lt ? 1 : 0);
                double ts = bench::elapsed();
                for (size_t oi = 0; oi < NP; oi++) {
                    const size_t x = num ? pord[oi] : oi;
                    char* row;
                    if (num) {
                        const float a = valx[x];
                        if (near) {   // keep |a(y) - a(x)| < c
                            auto pass = [&](size_t j) { return sj::num_pass(nf, val[ysort[j]], a); };
                            while (lo < hi && !pass(lo)) nrow[ysort[lo++]] = 0;           // left end drops out
                            if (lo == hi) while (hi < n && val[ysort[hi]] < a && !pass(hi)) lo = ++hi;   // skip below the window
                            while (hi < n && pass(hi)) nrow[ysort[hi++]] = 1;             // right end comes in
                        }
                        else if (lt) while (yp < n && val[ysort[yp]] <= a) nrow[ysort[yp++]] = 0;   // keep a(y) > a(x)
                        else    while (yp < n && val[ysort[yp]] < a) nrow[ysort[yp++]] = 1;    // keep a(y) < a(x)
                        row = nrow.data();
                    } else row = rows[lcx[x]].data();
                    const char saved = self ? row[x] : 0;
                    if (self) row[x] = 0;                              // y != x
                    dis->set_query(X + x * d);
                    faiss::maxheap_heapify(k, D.data(), I.data());
                    faiss::ACORNStats st = index.acorn.hybrid_search(*dis, (int)k, I.data(), D.data(), vt, row, nullptr);
                    faiss::maxheap_reorder(k, D.data(), I.data());
                    ndis += st.n3 + 1;
                    uint32_t m = 0;
                    for (size_t i = 0; i < k; i++) {
                        if (I[i] < 0) continue;
                        if (!row[I[i]]) { dropped++; continue; }
                        W[x * k + m++] = (uint32_t)I[i];
                    }
                    WN[x] = m; if (self) row[x] = saved;
                }
                const double secs = bench::elapsed() - ts;
                size_t hits = 0, hits_id = 0, denom = 0;
#pragma omp parallel for num_threads(EVT) reduction(+ : hits, hits_id, denom) schedule(static)
                for (size_t x = 0; x < NP; x++) {
                    const int* gi = GI.data() + x * gk;
                    size_t kx = k; while (kx > 0 && gi[kx - 1] < 0) kx--;     // < k passers exist
                    const float thr = kx ? GD[x * gk + (kx - 1)] : -1.0f;
                    size_t h = 0, hid = 0;
                    for (uint32_t i = 0; i < WN[x]; i++) {
                        const uint32_t y = W[x * k + i];
                        if (fn(X + x * d, Yd + (size_t)y * d, prm) <= thr) h++;
                        for (size_t j = 0; j < k; j++) if ((uint32_t)gi[j] == y) { hid++; break; }
                    }
                    hits += std::min(h, kx); hits_id += hid; denom += kx;
                }
                const double rec = denom ? (double)hits / denom : 1.0, rid = denom ? (double)hits_id / denom : 1.0;
                const double dpq = (double)ndis / NP;
                fprintf(fo, "%s,%s,%zu,%s,%zu,%.5f,%.5f,%.1f,%.1f,%.5f,%.1f,0.00,0.0,0,%zu,%zu\n", name.c_str(), filt.c_str(), k,
                        meth.c_str(), ef, rec, rid, dpq, NP / secs, secs / NP * 1e3, secs, dropped, NP);
                fflush(fo);
                printf("[%.0f s] %s %-3s k=%-3zu %s ef=%-4zu recall %.4f (id %.4f)  %8.1f dist  %8.0f QPS  dropped %zu  join %.1f s\n",
                       bench::elapsed() - t0, name.c_str(), filt.c_str(), k, meth.c_str(), ef, rec, rid, dpq, NP / secs, dropped, secs);
            }
        }
    }
    fclose(fo);
    printf("[%.1f s] done\n", bench::elapsed() - t0);
    return 0;
}
