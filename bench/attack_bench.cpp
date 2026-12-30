// SPDX-License-Identifier: MIT
// attack_bench.cpp — benchmark autonome des attaques sur le tatouage radial.
//
// Outil standalone (ne lie pas submark) : Eigen + cgltf suffisent.
// Usage : attack_bench [fichier.glb] [--procedural]
// Exporte survival.csv et calibration.csv dans le repertoire courant.

#define CGLTF_IMPLEMENTATION
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "cgltf.h"

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Tri = std::array<size_t, 3>;

struct Mesh {
    std::vector<Vec3> verts;
    std::vector<Tri> tris;
};

struct Config {
    int num_bins = 48;
    double gamma = 0.12;
    double low_q = 0.05;
    double high_q = 0.95;
    int min_bin_verts = 5;
};

// --- PRNG deterministe ---
static uint64_t hash_key(const std::string& key) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static std::vector<double> generate_key_bits(const std::string& secret_key, int K) {
    std::vector<double> bits(K);
    for (int i = 0; i < K; ++i) bits[i] = (i < K / 2) ? 1.0 : -1.0;
    uint64_t state = hash_key(secret_key);
    for (int i = K - 1; i > 0; --i) {
        int j = static_cast<int>(splitmix64(state) % static_cast<uint64_t>(i + 1));
        std::swap(bits[i], bits[j]);
    }
    return bits;
}

// --- Utilitaires geometriques ---
static std::pair<Vec3, Vec3> mesh_aabb(const std::vector<Vec3>& pts) {
    Vec3 lo = pts[0], hi = pts[0];
    for (const auto& p : pts) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    return {lo, hi};
}

static double mesh_diag(const std::vector<Vec3>& pts) {
    auto [lo, hi] = mesh_aabb(pts);
    return (hi - lo).norm();
}

// --- Blanchiment de Mahalanobis (volumique + fallback sommets) ---
struct WhiteningFrame {
    Vec3 mean;
    Mat3 sqrt_cov;
    Mat3 inv_sqrt_cov;
    bool used_volumetric = false;
};

static bool build_frame(const Vec3& mean, const Mat3& cov, bool vol, WhiteningFrame& out) {
    Mat3 sym = 0.5 * (cov + cov.transpose());
    Eigen::SelfAdjointEigenSolver<Mat3> es(sym);
    if (es.info() != Eigen::Success) return false;
    Vec3 evals = es.eigenvalues();
    if (evals(2) <= 0.0 || evals(0) <= 1e-10 * evals(2)) return false;
    Mat3 Q = es.eigenvectors();
    Vec3 s = evals.cwiseSqrt();
    Vec3 inv_s = s.cwiseInverse();
    out = {mean, Q * s.asDiagonal() * Q.transpose(), Q * inv_s.asDiagonal() * Q.transpose(), vol};
    return true;
}

static WhiteningFrame compute_vertex_whitening(const std::vector<Vec3>& pts) {
    Vec3 mean = Vec3::Zero();
    for (const auto& p : pts) mean += p;
    mean /= static_cast<double>(pts.size());
    Mat3 cov = Mat3::Zero();
    for (const auto& p : pts) {
        Vec3 d = p - mean;
        cov.noalias() += d * d.transpose();
    }
    cov /= static_cast<double>(pts.size());
    WhiteningFrame wf;
    if (!build_frame(mean, cov, false, wf)) throw std::runtime_error("Covariance sommets degeneree.");
    return wf;
}

static WhiteningFrame compute_volumetric_whitening(const Mesh& m, bool force_vertex = false) {
    if (force_vertex || m.tris.size() < 4) return compute_vertex_whitening(m.verts);
    const Vec3 p_ref = m.verts[0];
    double diag = mesh_diag(m.verts);
    double total_vol = 0.0;
    Vec3 m1 = Vec3::Zero();
    Mat3 M2 = Mat3::Zero();
    for (const auto& t : m.tris) {
        Vec3 a = m.verts[t[0]] - p_ref;
        Vec3 b = m.verts[t[1]] - p_ref;
        Vec3 c = m.verts[t[2]] - p_ref;
        double v_tet = a.dot(b.cross(c)) / 6.0;
        total_vol += v_tet;
        Vec3 s = a + b + c;
        m1 += (v_tet * 0.25) * s;
        M2.noalias() +=
            (v_tet / 20.0) * (a * a.transpose() + b * b.transpose() + c * c.transpose() + s * s.transpose());
    }
    if (std::abs(total_vol) > 1e-9 * diag * diag * diag) {
        Vec3 mu_rel = m1 / total_vol;
        Mat3 cov = (M2 / total_vol) - (mu_rel * mu_rel.transpose());
        WhiteningFrame wf;
        if (build_frame(p_ref + mu_rel, cov, true, wf)) return wf;
    }
    return compute_vertex_whitening(m.verts);
}

static std::vector<double> compute_weights(const std::vector<Vec3>& u, const std::vector<Tri>& tris,
                                           bool area_weighted) {
    if (!area_weighted) return std::vector<double>(u.size(), 1.0);
    std::vector<double> w(u.size(), 0.0);
    for (const auto& t : tris) {
        double share = 0.5 * (u[t[1]] - u[t[0]]).cross(u[t[2]] - u[t[0]]).norm() / 3.0;
        w[t[0]] += share;
        w[t[1]] += share;
        w[t[2]] += share;
    }
    double sum_w = std::accumulate(w.begin(), w.end(), 0.0);
    if (sum_w <= 1e-12) std::fill(w.begin(), w.end(), 1.0);
    return w;
}

static std::pair<double, double> weighted_bounds(const std::vector<double>& radii, const std::vector<double>& weights,
                                                 const Config& cfg) {
    std::vector<size_t> order(radii.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return radii[a] < radii[b]; });
    double total_w = std::accumulate(weights.begin(), weights.end(), 0.0);
    double r_lo = radii[order.front()], r_hi = radii[order.back()];
    double acc = 0.0;
    bool got_lo = false;
    for (size_t idx : order) {
        acc += weights[idx];
        double cdf = acc / total_w;
        if (!got_lo && cdf >= cfg.low_q) {
            r_lo = radii[idx];
            got_lo = true;
        }
        if (cdf >= cfg.high_q) {
            r_hi = radii[idx];
            break;
        }
    }
    return {r_lo, std::max(r_hi, r_lo + 1e-6)};
}

// --- Tatouage et detection ---
static Mesh embed_watermark(const Mesh& in, const std::string& key, const Config& cfg, bool volumetric = true) {
    WhiteningFrame wf = compute_volumetric_whitening(in, !volumetric);
    std::vector<Vec3> u(in.verts.size());
    std::vector<double> r(in.verts.size());
    for (size_t i = 0; i < in.verts.size(); ++i) {
        u[i] = wf.inv_sqrt_cov * (in.verts[i] - wf.mean);
        r[i] = u[i].norm();
    }
    auto weights = compute_weights(u, in.tris, wf.used_volumetric);
    auto [r_lo, r_hi] = weighted_bounds(r, weights, cfg);
    double bin_w = (r_hi - r_lo) / static_cast<double>(cfg.num_bins);
    auto bits = generate_key_bits(key, cfg.num_bins);
    Mesh warped = in;
    for (size_t i = 0; i < in.verts.size(); ++i) {
        warped.verts[i] = u[i];
        if (r[i] < r_lo || r[i] >= r_hi || r[i] < 1e-12) continue;
        int k = std::clamp(static_cast<int>((r[i] - r_lo) / bin_w), 0, cfg.num_bins - 1);
        double start = r_lo + k * bin_w;
        double t = std::clamp((r[i] - start) / bin_w, 0.0, 1.0);
        double alpha = (bits[k] > 0.0) ? (1.0 - cfg.gamma) : (1.0 / (1.0 - cfg.gamma));
        double r_new = start + std::pow(t, alpha) * bin_w;
        warped.verts[i] = u[i] * (r_new / r[i]);
    }
    WhiteningFrame lock = compute_volumetric_whitening(warped, !wf.used_volumetric);
    Mesh out = in;
    for (size_t i = 0; i < in.verts.size(); ++i) {
        Vec3 u_locked = lock.inv_sqrt_cov * (warped.verts[i] - lock.mean);
        out.verts[i] = wf.mean + wf.sqrt_cov * u_locked;
    }
    return out;
}

static double detect_t_score(const Mesh& m, const std::string& key, const Config& cfg, bool volumetric = true) {
    if (m.verts.size() < 50) return 0.0;
    WhiteningFrame wf = compute_volumetric_whitening(m, !volumetric);
    std::vector<Vec3> u(m.verts.size());
    std::vector<double> r(m.verts.size());
    for (size_t i = 0; i < m.verts.size(); ++i) {
        u[i] = wf.inv_sqrt_cov * (m.verts[i] - wf.mean);
        r[i] = u[i].norm();
    }
    auto weights = compute_weights(u, m.tris, wf.used_volumetric);
    auto [r_lo, r_hi] = weighted_bounds(r, weights, cfg);
    double bin_w = (r_hi - r_lo) / static_cast<double>(cfg.num_bins);
    std::vector<double> sum_wt(cfg.num_bins, 0.0), sum_w(cfg.num_bins, 0.0);
    std::vector<int> count(cfg.num_bins, 0);
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i] < r_lo || r[i] >= r_hi) continue;
        int k = std::clamp(static_cast<int>((r[i] - r_lo) / bin_w), 0, cfg.num_bins - 1);
        double t = (r[i] - (r_lo + k * bin_w)) / bin_w;
        sum_wt[k] += weights[i] * t;
        sum_w[k] += weights[i];
        count[k] += 1;
    }
    auto bits = generate_key_bits(key, cfg.num_bins);
    std::vector<double> means;
    std::vector<int> valid_k;
    for (int k = 0; k < cfg.num_bins; ++k) {
        if (count[k] >= cfg.min_bin_verts && sum_w[k] > 1e-12) {
            means.push_back(sum_wt[k] / sum_w[k]);
            valid_k.push_back(k);
        }
    }
    if (valid_k.size() < 6) return 0.0;
    double gmean = std::accumulate(means.begin(), means.end(), 0.0) / static_cast<double>(means.size());
    std::vector<double> x;
    x.reserve(valid_k.size());
    for (size_t i = 0; i < valid_k.size(); ++i) x.push_back(bits[valid_k[i]] * (means[i] - gmean));
    double xbar = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    double var = 0.0;
    for (double v : x) var += (v - xbar) * (v - xbar);
    var /= static_cast<double>(x.size() - 1);
    double se = std::sqrt(var / static_cast<double>(x.size()));
    return (se > 1e-12) ? (xbar / se) : 0.0;
}

// --- Metriques de distorsion visuelle ---
static std::pair<double, double> distortion_metrics(const Mesh& orig, const Mesh& wm) {
    double diag = mesh_diag(orig.verts);
    double sum_sq = 0.0, max_d = 0.0;
    for (size_t i = 0; i < orig.verts.size(); ++i) {
        double d = (wm.verts[i] - orig.verts[i]).norm() / diag;
        sum_sq += d * d;
        max_d = std::max(max_d, d);
    }
    return {std::sqrt(sum_sq / static_cast<double>(orig.verts.size())), max_d};
}

// ============================================================================
// ATTAQUES
// ============================================================================

// 1. Quantification uniforme (simulation exacte d'arrondi / Draco / float16)
static Mesh attack_quantize(const Mesh& in, int bits) {
    Mesh out = in;
    auto [lo, hi] = mesh_aabb(in.verts);
    double span = (hi - lo).maxCoeff();
    double levels = static_cast<double>((1ULL << bits) - 1ULL);
    for (auto& v : out.verts) {
        for (int c = 0; c < 3; ++c) {
            double norm = (v[c] - lo[c]) / span;
            v[c] = lo[c] + (std::round(norm * levels) / levels) * span;
        }
    }
    return out;
}

// 2. Bruit gaussien isotrope (sigma relatif a la diagonale D)
static Mesh attack_gaussian_noise(const Mesh& in, double rel_sigma, uint64_t seed = 1337) {
    Mesh out = in;
    double sigma = rel_sigma * mesh_diag(in.verts);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, sigma);
    for (auto& v : out.verts) {
        v.x() += dist(rng);
        v.y() += dist(rng);
        v.z() += dist(rng);
    }
    return out;
}

// 3. Subdivision asymetrique (1-vers-4 sur une seule moitie du mesh)
static Mesh attack_asymmetric_subdivide(const Mesh& in, int passes) {
    Mesh cur = in;
    Vec3 mean = Vec3::Zero();
    for (const auto& v : in.verts) mean += v;
    mean /= static_cast<double>(in.verts.size());
    for (int p = 0; p < passes; ++p) {
        std::map<std::pair<size_t, size_t>, size_t> mid_cache;
        auto midpoint = [&](size_t a, size_t b) -> size_t {
            if (a > b) std::swap(a, b);
            auto it = mid_cache.find({a, b});
            if (it != mid_cache.end()) return it->second;
            size_t idx = cur.verts.size();
            cur.verts.push_back(0.5 * (cur.verts[a] + cur.verts[b]));
            mid_cache[{a, b}] = idx;
            return idx;
        };
        std::vector<Tri> next_tris;
        next_tris.reserve(cur.tris.size() * 2);
        for (const auto& t : cur.tris) {
            Vec3 c = (cur.verts[t[0]] + cur.verts[t[1]] + cur.verts[t[2]]) / 3.0;
            if (c.x() > mean.x()) {
                size_t m01 = midpoint(t[0], t[1]);
                size_t m12 = midpoint(t[1], t[2]);
                size_t m20 = midpoint(t[2], t[0]);
                next_tris.push_back({t[0], m01, m20});
                next_tris.push_back({m01, t[1], m12});
                next_tris.push_back({m20, m12, t[2]});
                next_tris.push_back({m01, m12, m20});
            } else {
                next_tris.push_back(t);
            }
        }
        cur.tris = std::move(next_tris);
    }
    return cur;
}

// 4. Decimation par contraction des aretes les plus courtes (stress test LOD)
static Mesh attack_decimate(const Mesh& in, double keep_ratio) {
    size_t N = in.verts.size();
    size_t target = std::max<size_t>(60, static_cast<size_t>(std::round(N * keep_ratio)));
    if (target >= N) return in;
    std::vector<size_t> parent(N);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<Vec3> pos = in.verts;
    std::vector<uint32_t> ver(N, 0);
    auto find_rep = [&](size_t x) {
        size_t r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            size_t nx = parent[x];
            parent[x] = r;
            x = nx;
        }
        return r;
    };
    struct EdgeItem {
        double len2;
        size_t u, v;
        uint32_t vu, vv;
        bool operator>(const EdgeItem& o) const { return len2 > o.len2; }
    };
    std::priority_queue<EdgeItem, std::vector<EdgeItem>, std::greater<EdgeItem>> pq;
    std::map<std::pair<size_t, size_t>, bool> seen;
    for (const auto& t : in.tris) {
        size_t e[3][2] = {{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}};
        for (auto& pair : e) {
            size_t a = std::min(pair[0], pair[1]), b = std::max(pair[0], pair[1]);
            if (seen.emplace(std::make_pair(a, b), true).second) pq.push({(pos[a] - pos[b]).squaredNorm(), a, b, 0, 0});
        }
    }
    size_t alive = N;
    while (alive > target && !pq.empty()) {
        EdgeItem top = pq.top();
        pq.pop();
        size_t u = find_rep(top.u), v = find_rep(top.v);
        if (u == v) continue;
        if (ver[u] != top.vu || ver[v] != top.vv) {
            pq.push({(pos[u] - pos[v]).squaredNorm(), u, v, ver[u], ver[v]});
            continue;
        }
        pos[u] = 0.5 * (pos[u] + pos[v]);
        parent[v] = u;
        ver[u]++;
        alive--;
    }
    std::vector<size_t> remap(N, SIZE_MAX);
    Mesh out;
    for (const auto& t : in.tris) {
        size_t a = find_rep(t[0]), b = find_rep(t[1]), c = find_rep(t[2]);
        if (a == b || b == c || c == a) continue;
        size_t r[3] = {a, b, c};
        Tri nt;
        for (int i = 0; i < 3; ++i) {
            if (remap[r[i]] == SIZE_MAX) {
                remap[r[i]] = out.verts.size();
                out.verts.push_back(pos[r[i]]);
            }
            nt[i] = remap[r[i]];
        }
        out.tris.push_back(nt);
    }
    return out;
}

// 5. Lissage de Taubin (preserve le volume mais attaque les hautes frequences)
static Mesh attack_taubin_smooth(const Mesh& in, int iters, double lambda = 0.33, double mu = -0.34) {
    size_t N = in.verts.size();
    std::vector<std::vector<size_t>> adj(N);
    for (const auto& t : in.tris) {
        adj[t[0]].push_back(t[1]);
        adj[t[0]].push_back(t[2]);
        adj[t[1]].push_back(t[0]);
        adj[t[1]].push_back(t[2]);
        adj[t[2]].push_back(t[0]);
        adj[t[2]].push_back(t[1]);
    }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }
    auto laplacian_step = [&](const std::vector<Vec3>& src, double factor) {
        std::vector<Vec3> dst(N);
        for (size_t i = 0; i < N; ++i) {
            if (adj[i].empty()) {
                dst[i] = src[i];
                continue;
            }
            Vec3 avg = Vec3::Zero();
            for (size_t nb : adj[i]) avg += src[nb];
            avg /= static_cast<double>(adj[i].size());
            dst[i] = src[i] + factor * (avg - src[i]);
        }
        return dst;
    };
    Mesh out = in;
    for (int it = 0; it < iters; ++it) {
        out.verts = laplacian_step(out.verts, lambda);
        out.verts = laplacian_step(out.verts, mu);
    }
    return out;
}

// 6. Transformation affine generale (Rotation + Scale anisotrope + Shear + Translation + Shuffle)
static Mesh attack_affine_shuffle(const Mesh& in) {
    Mat3 shear;
    shear << 1.0, 0.45, -0.30, 0.20, 1.0, 0.35, -0.15, 0.25, 1.0;
    Mat3 scale = Eigen::DiagonalMatrix<double, 3>(3.2, 0.45, 1.7);
    Mat3 rot = Eigen::AngleAxisd(1.23, Vec3(1.0, 2.0, -0.5).normalized()).toRotationMatrix();
    Mat3 A = rot * shear * scale;
    Vec3 tr(42.0, -17.5, 99.1);
    size_t N = in.verts.size();
    std::vector<size_t> perm(N), inv_perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(2026);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < N; ++i) inv_perm[perm[i]] = i;
    Mesh out;
    out.verts.resize(N);
    for (size_t i = 0; i < N; ++i) out.verts[i] = A * in.verts[perm[i]] + tr;
    out.tris.reserve(in.tris.size());
    for (const auto& t : in.tris) out.tris.push_back({inv_perm[t[0]], inv_perm[t[1]], inv_perm[t[2]]});
    return out;
}

// ============================================================================
// GENERATEUR PROCEDURAL FERME (10 242 sommets) + CHARGEUR GLB
// ============================================================================
static Mesh make_procedural_mesh(int subdivisions = 5) {
    const double phi = (1.0 + std::sqrt(5.0)) * 0.5;
    std::vector<Vec3> v = {
        {-1, phi, 0},  {1, phi, 0},  {-1, -phi, 0}, {1, -phi, 0}, {0, -1, phi},  {0, 1, phi},
        {0, -1, -phi}, {0, 1, -phi}, {phi, 0, -1},  {phi, 0, 1},  {-phi, 0, -1}, {-phi, 0, 1},
    };
    for (auto& p : v) p.normalize();
    std::vector<Tri> f = {
        {0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1},
    };
    // Garantie d'orientation sortante
    for (auto& t : f) {
        if ((v[t[1]] - v[t[0]]).cross(v[t[2]] - v[t[0]]).dot(v[t[0]]) < 0.0) std::swap(t[1], t[2]);
    }
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<size_t, size_t>, size_t> cache;
        auto mid = [&](size_t a, size_t b) {
            if (a > b) std::swap(a, b);
            auto it = cache.find({a, b});
            if (it != cache.end()) return it->second;
            size_t idx = v.size();
            v.push_back((v[a] + v[b]).normalized());
            cache[{a, b}] = idx;
            return idx;
        };
        std::vector<Tri> nf;
        nf.reserve(f.size() * 4);
        for (const auto& t : f) {
            size_t a = mid(t[0], t[1]), b = mid(t[1], t[2]), c = mid(t[2], t[0]);
            nf.push_back({t[0], a, c});
            nf.push_back({a, t[1], b});
            nf.push_back({c, b, t[2]});
            nf.push_back({a, b, c});
        }
        f = std::move(nf);
    }
    // Deformation organique riche en etendue radiale (non-spherique)
    for (auto& p : v) {
        double r = 1.0 + 0.35 * std::sin(2.0 * p.x() + 0.5) * std::cos(2.0 * p.y()) +
                   0.25 * std::cos(3.0 * p.z() - p.x()) + 0.18 * (p.x() * p.y() + 0.6 * p.z() * p.z()) +
                   0.12 * std::sin(5.0 * p.y() + 3.0 * p.x());
        p = Vec3(p.x() * r * 1.4, p.y() * r * 0.9, p.z() * r * 1.15);
    }
    return {std::move(v), std::move(f)};
}

struct QKey {
    int64_t x, y, z;
    bool operator==(const QKey& o) const = default;
};

struct QKeyHash {
    size_t operator()(const QKey& k) const noexcept {
        return static_cast<size_t>(static_cast<uint64_t>(k.x) * 73856093ULL ^ static_cast<uint64_t>(k.y) * 19349663ULL ^
                                   static_cast<uint64_t>(k.z) * 83492791ULL);
    }
};

static Mesh load_first_glb_mesh(const std::string& path) {
    cgltf_options opt = {};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&opt, path.c_str(), &data) != cgltf_result_success ||
        cgltf_load_buffers(&opt, data, path.c_str()) != cgltf_result_success) {
        if (data) cgltf_free(data);
        throw std::runtime_error("Impossible de charger le GLB : " + path);
    }
    if (data->meshes_count == 0) {
        cgltf_free(data);
        throw std::runtime_error("Aucun mesh dans le GLB.");
    }
    // Prend le mesh ayant le plus de sommets
    size_t best_m = 0, best_v = 0;
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        size_t total = 0;
        for (cgltf_size p = 0; p < data->meshes[m].primitives_count; ++p)
            for (cgltf_size a = 0; a < data->meshes[m].primitives[p].attributes_count; ++a)
                if (data->meshes[m].primitives[p].attributes[a].type == cgltf_attribute_type_position)
                    total += data->meshes[m].primitives[p].attributes[a].data->count;
        if (total > best_v) {
            best_v = total;
            best_m = m;
        }
    }
    const cgltf_mesh& gm = data->meshes[best_m];
    Vec3 bmin(1e30, 1e30, 1e30), bmax(-1e30, -1e30, -1e30);
    for (cgltf_size p = 0; p < gm.primitives_count; ++p) {
        const auto& prim = gm.primitives[p];
        if (prim.type != cgltf_primitive_type_triangles) continue;
        for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
            if (prim.attributes[a].type != cgltf_attribute_type_position) continue;
            const auto* acc = prim.attributes[a].data;
            for (cgltf_size i = 0; i < acc->count; ++i) {
                float f[3];
                cgltf_accessor_read_float(acc, i, f, 3);
                Vec3 v(f[0], f[1], f[2]);
                bmin = bmin.cwiseMin(v);
                bmax = bmax.cwiseMax(v);
            }
        }
    }
    double eps = std::max((bmax - bmin).norm() * 1e-5, 1e-9);
    Mesh out;
    std::unordered_map<QKey, size_t, QKeyHash> weld;
    auto weld_pt = [&](const cgltf_accessor* acc, size_t idx) {
        float f[3];
        cgltf_accessor_read_float(acc, idx, f, 3);
        Vec3 v(f[0], f[1], f[2]);
        QKey k{static_cast<int64_t>(std::llround(v.x() / eps)), static_cast<int64_t>(std::llround(v.y() / eps)),
               static_cast<int64_t>(std::llround(v.z() / eps))};
        auto [it, ins] = weld.emplace(k, out.verts.size());
        if (ins) out.verts.push_back(v);
        return it->second;
    };
    for (cgltf_size p = 0; p < gm.primitives_count; ++p) {
        const auto& prim = gm.primitives[p];
        if (prim.type != cgltf_primitive_type_triangles) continue;
        const cgltf_accessor* pos = nullptr;
        for (cgltf_size a = 0; a < prim.attributes_count; ++a)
            if (prim.attributes[a].type == cgltf_attribute_type_position) pos = prim.attributes[a].data;
        if (!pos) continue;
        size_t n = prim.indices ? prim.indices->count : pos->count;
        for (size_t i = 0; i + 2 < n; i += 3) {
            size_t i0 = prim.indices ? cgltf_accessor_read_index(prim.indices, i) : i;
            size_t i1 = prim.indices ? cgltf_accessor_read_index(prim.indices, i + 1) : i + 1;
            size_t i2 = prim.indices ? cgltf_accessor_read_index(prim.indices, i + 2) : i + 2;
            size_t u0 = weld_pt(pos, i0), u1 = weld_pt(pos, i1), u2 = weld_pt(pos, i2);
            if (u0 != u1 && u1 != u2 && u2 != u0) out.tris.push_back({u0, u1, u2});
        }
    }
    cgltf_free(data);
    return out;
}

int main(int argc, char** argv) {
    try {
        Mesh orig;
        if (argc >= 2 && std::string(argv[1]) != "--procedural") {
            orig = load_first_glb_mesh(argv[1]);
            std::cout << "Charge GLB : " << argv[1];
        } else {
            orig = make_procedural_mesh(5);
            std::cout << "Genere mesh procedural ferme";
        }
        std::cout << " (" << orig.verts.size() << " sommets, " << orig.tris.size() << " triangles)\n\n";

        const std::string key = "cle_secrete_studio_2026";
        const std::string wrong_key = "mauvaise_cle_temoin";
        Config cfg{48, 0.12, 0.05, 0.95, 5};

        Mesh wm = embed_watermark(orig, key, cfg, true);
        auto [rms, maxd] = distortion_metrics(orig, wm);
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Config de base : K=" << cfg.num_bins << ", gamma=" << cfg.gamma
                  << " | Distorsion RMS=" << (rms * 1e4) << "e-4 D, Max=" << (maxd * 1e4) << "e-4 D\n"
                  << "Baseline propre : t_key=" << detect_t_score(wm, key, cfg, true)
                  << " | t_wrong=" << detect_t_score(wm, wrong_key, cfg, true) << "\n\n";

        std::ofstream f_surv("survival.csv");
        f_surv << "attack,param,t_vol,t_vtx,t_wrong\n";
        auto log_row = [&](const std::string& atk, double param, const Mesh& m, const std::string& label) {
            double tv = detect_t_score(m, key, cfg, true);
            double tx = detect_t_score(m, key, cfg, false);
            double tw = detect_t_score(m, wrong_key, cfg, true);
            f_surv << atk << "," << param << "," << tv << "," << tx << "," << tw << "\n";
            std::cout << std::setw(28) << std::left << label << " | t_vol=" << std::setw(7) << std::right << tv
                      << " | t_vtx=" << std::setw(7) << tx << " | t_wrong=" << std::setw(6) << tw << "\n";
        };

        std::cout << "=== 1. QUANTIFICATION / ARRONDI (bits) ===\n";
        for (int b : {16, 14, 12, 11, 10, 9, 8, 7})
            log_row("quantize_bits", b, attack_quantize(wm, b), "Quantize " + std::to_string(b) + " bits");

        std::cout << "\n=== 2. BRUIT GAUSSIEN (sigma / D) ===\n";
        for (double s : {1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 1e-2}) {
            std::ostringstream oss;
            oss << "Noise sigma=" << std::scientific << std::setprecision(1) << s;
            log_row("gaussian_noise", s, attack_gaussian_noise(wm, s), oss.str());
        }

        std::cout << "\n=== 3. SUBDIVISION ASYMETRIQUE (x > mean) ===\n";
        for (int p : {1, 2})
            log_row("asym_subdiv", p, attack_asymmetric_subdivide(wm, p), "Asym Subdiv x" + std::to_string(p));

        std::cout << "\n=== 4. DECIMATION LOD (ratio sommets conserves) ===\n";
        for (double r : {0.80, 0.60, 0.40, 0.25, 0.10}) {
            std::ostringstream oss;
            oss << "Decimate keep=" << static_cast<int>(r * 100) << "%";
            log_row("decimate_ratio", r, attack_decimate(wm, r), oss.str());
        }

        std::cout << "\n=== 5. LISSAGE DE TAUBIN (iterations) ===\n";
        for (int it : {1, 2, 4, 8, 15})
            log_row("taubin_iters", it, attack_taubin_smooth(wm, it), "Taubin " + std::to_string(it) + " iters");

        std::cout << "\n=== 6. AFFINE (Rot+Scale+Shear+Shuffle) + QUANTIZE 11 bits ===\n";
        log_row("affine_q11", 11, attack_quantize(attack_affine_shuffle(wm), 11), "Affine + Shuffle + 11b");

        // --- Balayage de calibration (K, gamma) ---
        std::ofstream f_cal("calibration.csv");
        f_cal << "K,gamma,rms_1e4,max_1e4,t_clean,t_q10,t_noise1e3,t_dec50,t_taubin2\n";
        std::cout << "\n=== CALIBRATION (K, gamma) -> calibration.csv ===\n";
        std::cout << " K | gamma | RMS(1e-4) | Max(1e-4) | clean | q10b | n1e-3 | dec50 | taub2\n";
        for (int K : {24, 32, 48, 64, 96}) {
            for (double g : {0.06, 0.10, 0.14, 0.18}) {
                Config c{K, g, 0.05, 0.95, 5};
                Mesh m = embed_watermark(orig, key, c, true);
                auto [r_d, m_d] = distortion_metrics(orig, m);
                double tc = detect_t_score(m, key, c, true);
                double tq = detect_t_score(attack_quantize(m, 10), key, c, true);
                double tn = detect_t_score(attack_gaussian_noise(m, 1e-3), key, c, true);
                double td = detect_t_score(attack_decimate(m, 0.50), key, c, true);
                double tt = detect_t_score(attack_taubin_smooth(m, 2), key, c, true);
                f_cal << K << "," << g << "," << (r_d * 1e4) << "," << (m_d * 1e4) << "," << tc << "," << tq << ","
                      << tn << "," << td << "," << tt << "\n";
                std::cout << std::setw(3) << K << " | " << std::setw(5) << std::setprecision(2) << g << " | "
                          << std::setw(9) << std::setprecision(3) << (r_d * 1e4) << " | " << std::setw(9) << (m_d * 1e4)
                          << " | " << std::setw(5) << std::setprecision(1) << tc << " | " << std::setw(5) << tq << " | "
                          << std::setw(5) << tn << " | " << std::setw(5) << td << " | " << std::setw(5) << tt << "\n";
            }
        }
        std::cout << "\nResultats exportes : survival.csv et calibration.csv\n";
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}