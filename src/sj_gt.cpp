/*
 * sj_gt.cpp -- exact ground truth for a filtered join, in one pass.
 *
 * Self-join (X = Y = BASE): for every x in X, over y != x (self-pairs excluded):
 *   knn100   the 100 nearest y, unfiltered (also the NSG input graph)
 *   eq       the 100 nearest y with attr[y] == attr[x]
 *   neq      the 100 nearest y with attr[y] != attr[x]
 * Numeric attributes (ATTR / YATTR ending in .f32): the lists are knn100, lt
 * (100 nearest y with a(x) < a(y)) and gt (100 nearest y with a(x) > a(y)); with env
 * FILTERS=near<c> instead knn100 and near<c> (100 nearest y with |a(y) - a(x)| < c).
 * Each list is written as .ivecs (ids, nearest first; ties by id) and .fvecs
 * (squared L2), plus knn100.graph in the efanna format GitHub NSG reads
 * (per node: uint32 K, then K uint32 ids).
 * Two-set join (YBASE given): X = BASE are the probes, Y = YBASE the data; the
 * same three lists over all y in Y (labels: YATTR), ids are Y rows, nothing is
 * excluded and no .graph is written.
 *
 * Exactness on float data. Candidates come from BLAS sgemm
 * (||x||^2 + ||y||^2 - 2 x.y), keeping the best KC = K + MARGIN per list. Every
 * candidate is then RE-SCORED with hnswlib's L2Sqr -- the kernel all searches
 * and the recall evaluation use -- and the best K by (distance, id) are kept.
 * The sgemm rounding error is many orders of magnitude below the distance gap
 * MARGIN ranks deep, and VERIFY=<n> re-checks n random probes against a scalar
 * brute force with L2Sqr (distance lists must match exactly; exit 3 if not).
 *
 * BLAS: any library exporting cblas_sgemm (OpenBLAS, MKL, BLIS, ...). For MKL
 * set MKL_THREADING_LAYER=GNU (run.sh does).
 *
 *   sj_gt BASE.fvecs ATTR.{ivecs,f32} OUT_DIR [YBASE.fvecs YATTR.{ivecs,f32}]
 *   env: K (100) MARGIN (28) QB (2048) YB (32768) VERIFY (200)
 */
#include <omp.h>

#include <cmath>
#include <limits>

#include "sj_common.h"

extern "C" void cblas_sgemm(int layout, int transa, int transb, int m, int n, int k, float alpha,
                            const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc);
static constexpr int kRowMajor = 101, kNoTrans = 111, kTrans = 112;

namespace {

// which filtered list a data point y falls into for probe i: 1 or 2 (0 = neither)
struct ClsLab {                  // 1 = eq, 2 = neq
    const int* labx; const int* lab;
    inline int operator()(size_t i, size_t y) const { return lab[y] == labx[i] ? 1 : 2; }
};
struct ClsNum {                  // 1 = lt (a(x) < a(y)), 2 = gt (a(x) > a(y)), 0 = equal values
    const float* vx; const float* v;
    inline int operator()(size_t i, size_t y) const { return v[y] > vx[i] ? 1 : v[y] < vx[i] ? 2 : 0; }
};

struct ClsNear {                 // 1 = |a(y) - a(x)| < c, 0 = not
    const float* vx; const float* v; sj::NumFilter nf;
    inline int operator()(size_t i, size_t y) const { return sj::num_pass(nf, v[y], vx[i]) ? 1 : 0; }
};

struct Heaps {                   // fixed-size max-heaps, one per (row, list)
    size_t K, L;
    std::vector<float> d; std::vector<int> id; std::vector<int> sz;
    Heaps(size_t rows, size_t L_, size_t K_) : K(K_), L(L_), d(rows * L_ * K_), id(rows * L_ * K_), sz(rows * L_, 0) {}
    void reset() { std::fill(sz.begin(), sz.end(), 0); }
    inline float* D(size_t r, size_t l) { return d.data() + (r * L + l) * K; }
    inline int* I(size_t r, size_t l) { return id.data() + (r * L + l) * K; }
    inline float thr(size_t r, size_t l) { int s = sz[r * L + l]; return s < (int)K ? std::numeric_limits<float>::infinity() : D(r, l)[0]; }
    inline void push(size_t r, size_t l, float dv, int iv) {
        int& s = sz[r * L + l]; float* hd = D(r, l); int* hi = I(r, l);
        if (s < (int)K) {                       // sift up
            int c = s++;
            while (c > 0) { int p = (c - 1) / 2; if (hd[p] >= dv) break; hd[c] = hd[p]; hi[c] = hi[p]; c = p; }
            hd[c] = dv; hi[c] = iv;
        } else {                                // replace root, sift down
            int c = 0, n = (int)K;
            while (true) {
                int a = 2 * c + 1; if (a >= n) break;
                int b = a + 1; int m = (b < n && hd[b] > hd[a]) ? b : a;
                if (hd[m] <= dv) break;
                hd[c] = hd[m]; hi[c] = hi[m]; c = m;
            }
            hd[c] = dv; hi[c] = iv;
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 4 && argc != 6) { fprintf(stderr, "usage: %s BASE.fvecs ATTR.ivecs OUT_DIR [YBASE.fvecs YATTR.ivecs]\n", argv[0]); return 2; }
    const bool self = argc == 4;
    const std::string out = argv[3];
    const size_t K = (size_t)sj::envlist("K", {100})[0];
    const size_t KC = K + (size_t)sj::envlist("MARGIN", {28})[0];
    const size_t QB = (size_t)sj::envlist("QB", {2048})[0];
    const size_t YB = (size_t)sj::envlist("YB", {32768})[0];
    const size_t NVER = (size_t)sj::envlist("VERIFY", {200})[0];
    double t0 = bench::elapsed();

    size_t d, n;
    float* X = bench::fvecs_read(argv[1], &d, &n);
    sj::Attr ax = sj::read_attr(argv[2]);
    if (ax.size() != n) { fprintf(stderr, "%s has %zu attributes, base has %zu rows\n", argv[2], ax.size(), n); return 1; }
    size_t dy = d, ny = n; float* Y = X;          // the data side; = X for a self-join
    sj::Attr ay;
    if (!self) {
        Y = bench::fvecs_read(argv[4], &dy, &ny);
        ay = sj::read_attr(argv[5]);
        if (dy != d || ay.size() != ny || ay.num != ax.num) { fprintf(stderr, "%s / %s: dimension or attribute count/kind mismatch\n", argv[4], argv[5]); return 1; }
    }
    const sj::Attr& a = self ? ax : ay;           // attributes of the data side
    const bool num = ax.num;
    const ClsLab clab{ax.lab.data(), a.lab.data()};
    const ClsNum cnum{ax.val.data(), a.val.data()};
    const sj::NumFilter nearf = num ? sj::near_filter_from_env() : sj::NumFilter{};
    const bool near = nearf.kind == 3;
    const std::string nearname = near ? sj::near_name_from_env() : "";
    const ClsNear cnear{ax.val.data(), a.val.data(), nearf};
    auto cls = [&](size_t i, size_t y) { return near ? cnear(i, y) : num ? cnum(i, y) : clab(i, y); };
    const size_t L = near ? 2 : 3;              // knn100, eq, neq  (numeric: knn100, lt, gt; near: knn100, near<c>)
    const std::string names[3] = {"knn100", near ? nearname : num ? "lt" : "eq", num ? "gt" : "neq"};
    hnswlib::L2Space sp(d);
    auto fn = sp.get_dist_func(); void* prm = sp.get_dist_func_param();
    printf("[%.1f s] %s: %zu probes x %zu data, d=%zu, K=%zu (candidates %zu), lists %s/%s%s%s, %d threads\n",
           bench::elapsed() - t0, self ? "self-join" : "two-set join", n, ny, d, K, KC, names[0].c_str(), names[1].c_str(),
           L > 2 ? "/" : "", L > 2 ? names[2].c_str() : "",
           omp_get_max_threads());

    auto norms = [&](const float* A, size_t m) {
        std::vector<float> r(m);
#pragma omp parallel for
        for (size_t i = 0; i < m; i++) { double s = 0; for (size_t j = 0; j < d; j++) s += (double)A[i * d + j] * A[i * d + j]; r[i] = (float)s; }
        return r;
    };
    std::vector<float> nrm = norms(X, n), nrmy = self ? std::vector<float>() : norms(Y, ny);
    const std::vector<float>& nrmd = self ? nrm : nrmy;

    std::vector<float> OD(L * n * K); std::vector<int> OI(L * n * K);   // [list][row][K]
    std::vector<float> IP(QB * YB);
    Heaps H(QB, L, KC);
    size_t short_lists = 0;
    for (size_t q0 = 0; q0 < n; q0 += QB) {
        const size_t nq = std::min(QB, n - q0);
        H.reset();
        for (size_t y0 = 0; y0 < ny; y0 += YB) {
            const size_t nb = std::min(YB, ny - y0);
            cblas_sgemm(kRowMajor, kNoTrans, kTrans, (int)nq, (int)nb, (int)d, 1.0f,
                        X + q0 * d, (int)d, Y + y0 * d, (int)d, 0.0f, IP.data(), (int)nb);
            auto scan = [&](const auto& cl) {     // instantiated per attribute kind
#pragma omp parallel for schedule(static)
            for (size_t r = 0; r < nq; r++) {
                const size_t i = q0 + r;
                const float ni = nrm[i];
                const float* ip = IP.data() + r * nb;
                float thr[3];
                for (size_t l = 0; l < L; l++) thr[l] = H.thr(r, l);
                for (size_t j = 0; j < nb; j++) {
                    const size_t y = y0 + j;
                    if (self && y == i) continue;
                    float dv = ni + nrmd[y] - 2.0f * ip[j];
                    if (dv < 0) dv = 0;
                    if (dv < thr[0]) { H.push(r, 0, dv, (int)y); thr[0] = H.thr(r, 0); }
                    const int l = cl(i, y);
                    if (l > 0 && dv < thr[l]) { H.push(r, l, dv, (int)y); thr[l] = H.thr(r, l); }
                }
            }
            };
            if (near) scan(cnear); else if (num) scan(cnum); else scan(clab);
        }
        // re-score the candidates with L2Sqr, keep the best K by (distance, id)
#pragma omp parallel for schedule(static) reduction(+ : short_lists)
        for (size_t r = 0; r < nq; r++) {
            const size_t i = q0 + r;
            std::vector<std::pair<float, int>> v;
            for (size_t l = 0; l < L; l++) {
                const int s = H.sz[r * L + l];
                v.resize(s);
                for (int c = 0; c < s; c++) { int y = H.I(r, l)[c]; v[c] = {fn(X + i * d, Y + (size_t)y * d, prm), y}; }
                std::sort(v.begin(), v.end());
                float* od = OD.data() + (l * n + i) * K; int* oi = OI.data() + (l * n + i) * K;
                const size_t m = std::min((size_t)s, K);
                for (size_t c = 0; c < m; c++) { od[c] = v[c].first; oi[c] = v[c].second; }
                for (size_t c = m; c < K; c++) { od[c] = std::numeric_limits<float>::infinity(); oi[c] = -1; }
                if (m < K) short_lists++;
            }
        }
        if ((q0 / QB) % 25 == 0 || q0 + nq == n) {
            double el = bench::elapsed() - t0;
            printf("[%.1f s] %zu / %zu rows  (ETA %.0f s)\n", el, q0 + nq, n, el / (q0 + nq) * (n - q0 - nq));
        }
    }
    printf("lists shorter than K (fewer than K passers): %zu\n", short_lists);

    for (size_t l = 0; l < L; l++) {
        sj::write_vecs(out + "/" + names[l] + ".ivecs", OI.data() + l * n * K, n, K);
        sj::write_vecs(out + "/" + names[l] + ".fvecs", OD.data() + l * n * K, n, K);
        printf("wrote %s/%s.{ivecs,fvecs}\n", out.c_str(), names[l].c_str());
    }
    if (self) {   // efanna kNN graph for GitHub NSG
        std::string p = out + "/knn100.graph";
        FILE* f = fopen((p + ".tmp").c_str(), "wb");
        uint32_t kk = (uint32_t)K;
        for (size_t i = 0; i < n; i++) { fwrite(&kk, 4, 1, f); fwrite(OI.data() + i * K, 4, K, f); }
        fclose(f); rename((p + ".tmp").c_str(), p.c_str());
        printf("wrote %s\n", p.c_str());
    }

    // ---- verification against a scalar brute force (hnswlib's L2Sqr) ----
    if (NVER > 0) {
        std::mt19937 rng(7);
        size_t bad = 0, viol = 0;
        std::vector<size_t> qs(NVER);
        for (auto& q : qs) q = rng() % n;
#pragma omp parallel for reduction(+ : bad, viol) schedule(dynamic)
        for (size_t s = 0; s < NVER; s++) {
            const size_t i = qs[s];
            std::vector<std::vector<float>> all(L);
            for (size_t y = 0; y < ny; y++) {
                if (self && y == i) continue;
                float dv = fn(X + i * d, Y + y * d, prm);
                all[0].push_back(dv);
                const int l = cls(i, y);
                if (l > 0) all[l].push_back(dv);
            }
            for (size_t l = 0; l < L; l++) {
                const size_t m = std::min(K, all[l].size());
                std::partial_sort(all[l].begin(), all[l].begin() + m, all[l].end());
                const float* gd = OD.data() + (l * n + i) * K;
                const int* gi = OI.data() + (l * n + i) * K;
                for (size_t r = 0; r < m; r++) {
                    if (gd[r] != all[l][r]) bad++;
                    int y = gi[r];
                    bool ok = y >= 0 && (size_t)y < ny && !(self && (size_t)y == i);
                    if (ok && l > 0) ok = cls(i, (size_t)y) == (int)l;
                    if (ok) ok = fn(X + i * d, Y + (size_t)y * d, prm) == gd[r];
                    if (!ok) viol++;
                }
            }
        }
        printf("VERIFY %zu queries x %zu lists: distance mismatches %zu, id/filter/distance violations %zu  -> %s\n",
               NVER, L, bad, viol, (bad == 0 && viol == 0) ? "OK" : "FAILED");
        if (bad || viol) return 3;
    }
    printf("[%.1f s] done\n", bench::elapsed() - t0);
    return 0;
}
