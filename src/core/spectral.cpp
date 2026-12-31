// SPDX-License-Identifier: MIT
// submark — spectral QIM watermarking on the Laplace-Beltrami eigenbasis.
//
// Channel overview:
//   1. Whitened coordinates U = inv_sqrt_cov * (V - mean)  (affine invariant).
//   2. Cotangent LBO S = M^{-1/2} L M^{-1/2} on U, lumped mass M.
//   3. Shift-Invert subspace iteration extracts the lowest Weyl-normalized
//      eigenpairs (weyl_evals, Phi) with Phi' M Phi = I.
//   4. Spectral projection C = Phi' M U; bands of eigenvalues carry energies
//      E[b] under a Tukey-windowed histogram.
//   5. Embedding: dithered pairwise QIM on log(E_2j / E_2j+1) gains applied
//      through Phi as a low-frequency position perturbation.
//   6. Detection: blind z-score on cos-modulated phases, one-sided Gaussian.
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <numbers>
#include <random>
#include <vector>

namespace submark::detail {
namespace {

inline EigenVec3 to_eigen(const Vec3d& v) noexcept { return {v.x, v.y, v.z}; }

double cot_angle(const EigenVec3& a, const EigenVec3& b) {
    double cn = a.cross(b).norm();
    return (cn > 1e-12) ? (a.dot(b) / cn) : 0.0;
}

struct EdgeWeight {
    uint64_t key;  ///< (min_v << 32) | max_v
    double w;
};

/// Cotangent Laplace-Beltrami operator in whitened coordinates.
/// Fast variant: edges accumulated in a sorted flat vector instead of a
/// std::map (O(E log E) vs O(E log E) with heavy allocations).
LBO build_cotangent_lbo_fast(const Eigen::MatrixXd& U, std::span<const Tri32> tris) {
    const size_t n = static_cast<size_t>(U.rows());
    Eigen::VectorXd M_diag = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    std::vector<EdgeWeight> edges;
    edges.reserve(tris.size() * 3);
    auto push_edge = [&](uint32_t i, uint32_t j, double w) {
        if (i > j) std::swap(i, j);
        edges.push_back({(static_cast<uint64_t>(i) << 32) | static_cast<uint64_t>(j), w});
    };
    for (const auto& t : tris) {
        EigenVec3 p0 = U.row(t[0]).transpose();
        EigenVec3 p1 = U.row(t[1]).transpose();
        EigenVec3 p2 = U.row(t[2]).transpose();
        double area = 0.5 * (p1 - p0).cross(p2 - p0).norm();
        if (area < 1e-14) continue;  // skip degenerate triangles
        double share = area / 3.0;
        M_diag[static_cast<Eigen::Index>(t[0])] += share;
        M_diag[static_cast<Eigen::Index>(t[1])] += share;
        M_diag[static_cast<Eigen::Index>(t[2])] += share;
        push_edge(t[0], t[1], 0.5 * cot_angle(p0 - p2, p1 - p2));
        push_edge(t[1], t[2], 0.5 * cot_angle(p1 - p0, p2 - p0));
        push_edge(t[2], t[0], 0.5 * cot_angle(p2 - p1, p0 - p1));
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeWeight& a, const EdgeWeight& b) { return a.key < b.key; });

    double total_area = M_diag.sum();
    const double eps_m = std::max(total_area / static_cast<double>(n) * 1e-6, 1e-12);
    for (size_t i = 0; i < n; ++i)
        M_diag[static_cast<Eigen::Index>(i)] = std::max(M_diag[static_cast<Eigen::Index>(i)], eps_m);
    Eigen::VectorXd inv_sqrt_m = M_diag.cwiseSqrt().cwiseInverse();
    Eigen::VectorXd diag_L = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(edges.size() + n);
    // Clamp w_ij >= 0 after summing the two adjacent triangles: exact on
    // Delaunay meshes, keeps L positive semi-definite on dirty assets.
    for (size_t idx = 0; idx < edges.size();) {
        const uint64_t k = edges[idx].key;
        double sum_w = 0.0;
        while (idx < edges.size() && edges[idx].key == k) sum_w += edges[idx++].w;
        const double w = std::max(sum_w, 0.0);
        if (w <= 0.0) continue;
        const int i = static_cast<int>(k >> 32);
        const int j = static_cast<int>(k & 0xFFFFFFFFULL);
        const double s_ij = -w * inv_sqrt_m[i] * inv_sqrt_m[j];
        triplets.emplace_back(i, j, s_ij);
        triplets.emplace_back(j, i, s_ij);
        diag_L[i] += w;
        diag_L[j] += w;
    }
    for (size_t i = 0; i < n; ++i) {
        const int ii = static_cast<int>(i);
        triplets.emplace_back(ii, ii, diag_L[ii] * inv_sqrt_m[ii] * inv_sqrt_m[ii]);
    }
    EigenSpMat S(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    S.setFromTriplets(triplets.begin(), triplets.end());
    S.makeCompressed();
    return {std::move(S), std::move(M_diag), total_area};
}

/// Shift-Invert subspace iteration (pure Eigen, deterministic seed).
Result<EigenSystem> compute_low_eigenpairs(const LBO& lbo, int m, int max_iters = 22) {
    const int N = static_cast<int>(lbo.M_diag.size());
    m = std::min(m, N - 2);
    if (m < 1) return Result<EigenSystem>::failure(Status::SolverFailed);
    const int p = std::min(N - 1, m + 16);  // oversampling for fast convergence

    // Trivial constant mode: psi_0 = M^{1/2} 1 / sqrt(A) (eigenvalue 0).
    const Eigen::VectorXd psi0 = lbo.M_diag.cwiseSqrt() / std::sqrt(lbo.total_area);

    // Single factorization of (S + sigma * I).
    const double sigma = 1e-3 * (4.0 * std::numbers::pi / lbo.total_area);
    EigenSpMat A_shift = lbo.S;
    for (int i = 0; i < N; ++i) A_shift.coeffRef(i, i) += sigma;
    Eigen::SimplicialLDLT<EigenSpMat> ldlt;
    ldlt.compute(A_shift);
    if (ldlt.info() != Eigen::Success) return Result<EigenSystem>::failure(Status::SolverFailed);

    // Deterministic initialization of the block.
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(static_cast<Eigen::Index>(N), p);
    for (int j = 0; j < p; ++j)
        for (int i = 0; i < N; ++i) Z(i, j) = nd(rng);

    auto orthonormalize = [&](Eigen::MatrixXd& X) {
        X.noalias() -= psi0 * (psi0.transpose() * X);
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(X);
        X = qr.householderQ() * Eigen::MatrixXd::Identity(N, p);
        X.noalias() -= psi0 * (psi0.transpose() * X);  // numeric re-deflation
    };
    orthonormalize(Z);

    Eigen::VectorXd evals(p);
    for (int it = 0; it < max_iters; ++it) {
        Eigen::MatrixXd Y = ldlt.solve(Z);
        orthonormalize(Y);
        // Rayleigh-Ritz projection (dense p x p).
        Eigen::MatrixXd SY = lbo.S * Y;
        Eigen::MatrixXd H = Y.transpose() * SY;
        H = 0.5 * (H + H.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
        if (es.info() != Eigen::Success) return Result<EigenSystem>::failure(Status::SolverFailed);
        evals = es.eigenvalues();
        Z = Y * es.eigenvectors();
        if (it >= 6 && it % 3 == 0) {
            Eigen::MatrixXd R = lbo.S * Z.leftCols(m) - Z.leftCols(m) * evals.head(m).asDiagonal();
            double max_res = 0.0;
            for (int k = 0; k < m; ++k) max_res = std::max(max_res, R.col(k).norm() / std::max(evals[k], 1.0));
            if (max_res < 1e-4) break;
        }
    }
    const Eigen::VectorXd inv_sqrt_m = lbo.M_diag.cwiseSqrt().cwiseInverse();
    Eigen::MatrixXd Phi = inv_sqrt_m.asDiagonal() * Z.leftCols(m);
    Eigen::VectorXd weyl = evals.head(m) * (lbo.total_area / (4.0 * std::numbers::pi));
    return Result<EigenSystem>::success(EigenSystem{std::move(weyl), std::move(Phi)});
}

/// Contiguous-band layout by mode index (no eigenvalue binning, no Tukey).
/// Band j covers modes [k_start + 2j, k_start + 2j + 1] of the ordered
/// eigenbasis; a band whose modes all fall past the available count is left
/// at zero energy (so it never becomes an "active" pair at detection).
constexpr int kStartMode = 4;   // skip the lowest few modes (near-rigid)
constexpr int kModesPerBand = 2;

/// Band energies from a scalar per-mode coefficient vector c_k = Phi_k' M r.
/// Each band b (global index in [0, 2*num_pairs)) aggregates the c_k^2 of the
/// two contiguous modes k = kStartMode + 2b and kStartMode + 2b + 1. A pair j
/// compares band 2j (even) against band 2j+1 (odd), so E has 2*num_pairs
/// entries; bands past the available modes stay at zero (never active).
std::vector<double> compute_band_energies_scalar(const Eigen::VectorXd& c, int num_pairs) {
    const int B = 2 * num_pairs;
    std::vector<double> E(static_cast<size_t>(B), 0.0);
    const int m = static_cast<int>(c.size());
    for (int k = kStartMode; k < m; ++k) {
        const int b = (k - kStartMode) / kModesPerBand;
        if (b >= B) break;
        E[static_cast<size_t>(b)] += c[k] * c[k];
    }
    return E;
}

/// Shared prepass: whiten -> scalar radial r = ||U_i||_2 -> LBO -> eigenpairs
/// -> scalar projection c_k = Phi_k' M r -> contiguous band energies E_b = sum
/// of c_k^2. Returns the whitened coordinates U so the embed loop can iterate.
Result<std::pair<SpectralCache, Eigen::MatrixXd>> spectral_prepass(MeshView mesh, const SpectralConfig& cfg) {
    const size_t N = mesh.vertices.size();
    auto wf = compute_whitening(mesh.vertices, mesh.triangles, /*allow_vertex_fallback=*/true);
    if (!wf.ok()) return Result<std::pair<SpectralCache, Eigen::MatrixXd>>::failure(wf.status);

    Eigen::MatrixXd U(static_cast<Eigen::Index>(N), 3);
    for (size_t i = 0; i < N; ++i)
        U.row(static_cast<Eigen::Index>(i)) =
            (wf.value.inv_sqrt_cov * (to_eigen(mesh.vertices[i]) - wf.value.mean)).transpose();

    LBO lbo = build_cotangent_lbo_fast(U, mesh.triangles);
    auto sys = compute_low_eigenpairs(lbo, cfg.num_modes);
    if (!sys.ok()) return Result<std::pair<SpectralCache, Eigen::MatrixXd>>::failure(sys.status);

    // Scalar radius per vertex (affine-invariant magnitude of the whitened pos).
    Eigen::VectorXd r = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(N));
    if (N > 0) r = U.rowwise().norm();
    const Eigen::VectorXd c = sys.value.Phi.transpose() * (lbo.M_diag.asDiagonal() * r);
    std::vector<double> E = compute_band_energies_scalar(c, cfg.num_pairs);
    return Result<std::pair<SpectralCache, Eigen::MatrixXd>>::success(
        {SpectralCache{wf.value, std::move(E)}, std::move(U)});
}

}  // namespace

Status validate_spectral_config(const SpectralConfig& cfg) {
    if (cfg.num_pairs < 4) return Status::InvalidConfig;  // detection needs >= 4 active pairs
    if (cfg.lambda_min <= 0.0) return Status::InvalidConfig;
    if (cfg.band_width <= 0.0) return Status::InvalidConfig;
    if (cfg.num_modes < 1) return Status::InvalidConfig;
    if (cfg.qim_delta <= 0.05 || cfg.qim_delta > 1.5) return Status::InvalidConfig;
    if (cfg.embed_passes < 1) return Status::InvalidConfig;
    if (cfg.tukey_alpha < 0.0 || cfg.tukey_alpha > 0.5) return Status::InvalidConfig;
    return Status::Ok;
}

Result<SpectralCache> build_spectral_cache(MeshView mesh, const SpectralConfig& cfg) {
    if (Status s = validate_mesh(mesh); s != Status::Ok) return Result<SpectralCache>::failure(s);
    if (Status s = validate_spectral_config(cfg); s != Status::Ok) return Result<SpectralCache>::failure(s);
    auto pre = spectral_prepass(mesh, cfg);
    if (!pre.ok()) return Result<SpectralCache>::failure(pre.status);
    return Result<SpectralCache>::success(std::move(pre.value.first));
}

DetectionScore score_spectral_cached(const SpectralCache& cache, std::span<const std::byte> key,
                                     const SpectralConfig& cfg) {
    const auto secrets = derive_pair_secrets(key, cfg.num_pairs, cfg.qim_delta);
    const std::vector<double>& E = cache.band_energies;
    double sum_s = 0.0;
    int active = 0;
    for (int j = 0; j < cfg.num_pairs; ++j) {
        if (E[static_cast<size_t>(2 * j)] < 1e-14 || E[static_cast<size_t>(2 * j + 1)] < 1e-14) continue;
        const double y = std::log(E[static_cast<size_t>(2 * j)] / E[static_cast<size_t>(2 * j + 1)]);
        const double phase = (std::numbers::pi / cfg.qim_delta) * (y - secrets[static_cast<size_t>(j)].dither);
        sum_s += -secrets[static_cast<size_t>(j)].bit * std::cos(phase);
        ++active;
    }
    DetectionScore score;
    score.whitening_mode = cache.frame.mode;
    if (active < 4) {
        score.active_spectral_pairs = active;
        return score;  // {z = 0, p = 1}
    }
    const double z = sum_s / std::sqrt(0.5 * static_cast<double>(active));
    score.spectral_z = z;
    score.active_spectral_pairs = active;
    score.p_value = 0.5 * std::erfc(z / std::sqrt(2.0));
    return score;
}

Result<EmbedStats> embed_spectral(MeshView mesh, std::span<const std::byte> key, const SpectralConfig& cfg,
                                  std::span<Vec3d> out) {
    if (Status s = validate_mesh(mesh); s != Status::Ok) return Result<EmbedStats>::failure(s);
    if (Status s = validate_spectral_config(cfg); s != Status::Ok) return Result<EmbedStats>::failure(s);
    if (out.size() != mesh.vertices.size()) return Result<EmbedStats>::failure(Status::BufferSizeMismatch);

    const size_t N = mesh.vertices.size();
    const auto secrets = derive_pair_secrets(key, cfg.num_pairs, cfg.qim_delta);
    auto wf0 = compute_whitening(mesh.vertices, mesh.triangles, /*allow_vertex_fallback=*/true);
    if (!wf0.ok()) return Result<EmbedStats>::failure(wf0.status);

    Eigen::MatrixXd U(static_cast<Eigen::Index>(N), 3);
    for (size_t i = 0; i < N; ++i)
        U.row(static_cast<Eigen::Index>(i)) =
            (wf0.value.inv_sqrt_cov * (to_eigen(mesh.vertices[i]) - wf0.value.mean)).transpose();

    std::vector<Vec3d> cur(mesh.vertices.begin(), mesh.vertices.end());  // working copy for re-whitening lock
    int active_pairs = 0;

    // Amortization factor so 3 passes converge instead of overshooting.
    constexpr double kAmp = 0.75;

    for (int pass = 0; pass < cfg.embed_passes; ++pass) {
        LBO lbo = build_cotangent_lbo_fast(U, mesh.triangles);
        auto sys = compute_low_eigenpairs(lbo, cfg.num_modes);
        if (!sys.ok()) return Result<EmbedStats>::failure(sys.status);

        // Scalar radius per whitened vertex: r_i = ||U_i||_2 (affine-invariant).
        Eigen::VectorXd r = U.rowwise().norm();

        // Scalar spectral projection: c_k = Phi_k' M r.
        const Eigen::VectorXd c = sys.value.Phi.transpose() * (lbo.M_diag.asDiagonal() * r);
        const std::vector<double> E = compute_band_energies_scalar(c, cfg.num_pairs);

        // Dithered pairwise QIM on log-energy ratios -> per-band gains.
        std::vector<double> band_gain(static_cast<size_t>(2) * static_cast<size_t>(cfg.num_pairs), 1.0);
        active_pairs = 0;
        for (int j = 0; j < cfg.num_pairs; ++j) {
            const size_t e = static_cast<size_t>(2 * j);
            const double e_even = E[e], e_odd = E[e + 1];
            if (e_even < 1e-14 || e_odd < 1e-14) continue;
            const double y = std::log(e_even / e_odd);
            const PairSecret& sec = secrets[static_cast<size_t>(j)];
            const double t0 = sec.dither + 0.5 * (1.0 + sec.bit) * cfg.qim_delta;
            const double k_star = std::round((y - t0) / (2.0 * cfg.qim_delta));
            const double y_target = t0 + 2.0 * cfg.qim_delta * k_star;
            const double delta = std::clamp(y_target - y, -cfg.qim_delta, cfg.qim_delta);
            band_gain[e] = std::exp(+0.25 * kAmp * delta);
            band_gain[e + 1] = std::exp(-0.25 * kAmp * delta);
            ++active_pairs;
        }

        // Scalar coefficient correction: dc_k = (gain(band k) - 1) * c_k, then
        // dr = Phi * dc. Move each vertex strictly radially: U'_i = U_i * max
        // (r_i + dr_i, 1e-3 * r_i) / r_i.
        Eigen::VectorXd dc = Eigen::VectorXd::Zero(c.size());
        const int m = static_cast<int>(c.size());
        const int B = 2 * cfg.num_pairs;
        for (int k = kStartMode; k < m; ++k) {
            const int b = (k - kStartMode) / kModesPerBand;  // global band index
            if (b >= B) break;
            // band_gain[b] carries the QIM gain for this band's two modes; the
            // even band of a pair is pushed up (+delta) and the odd band down
            // (-delta), so log(E[2j]/E[2j+1]) moves toward the target lattice.
            dc[k] = (band_gain[static_cast<size_t>(b)] - 1.0) * c[k];
        }
        Eigen::VectorXd dr = sys.value.Phi * dc;

        for (size_t i = 0; i < N; ++i) {
            const double ri = r[static_cast<Eigen::Index>(i)];
            const double nr = std::max(ri + dr[static_cast<Eigen::Index>(i)], 1e-3 * ri);
            U.row(static_cast<Eigen::Index>(i)) *= (nr / ri);
        }

        // Re-whitening lock to keep mu and Sigma pinned after the L change.
        for (size_t i = 0; i < N; ++i)
            cur[i] = Vec3d{U.row(static_cast<Eigen::Index>(i))(0), U.row(static_cast<Eigen::Index>(i))(1),
                           U.row(static_cast<Eigen::Index>(i))(2)};
        auto lock = compute_whitening(std::span<const Vec3d>(cur), mesh.triangles, /*allow_vertex_fallback=*/true,
                                      wf0.value.mode == WhiteningMode::VertexFallback);
        if (!lock.ok()) return Result<EmbedStats>::failure(lock.status);
        for (size_t i = 0; i < N; ++i)
            U.row(static_cast<Eigen::Index>(i)) =
                (lock.value.inv_sqrt_cov * (to_eigen(cur[i]) - lock.value.mean)).transpose();
    }

    // Un-whiten with the ORIGINAL frame and write out.
    for (size_t i = 0; i < N; ++i) {
        EigenVec3 p = wf0.value.sqrt_cov * U.row(static_cast<Eigen::Index>(i)).transpose();
        EigenVec3 q = wf0.value.mean + p;
        out[i] = Vec3d{q(0), q(1), q(2)};
    }

    auto [rms, max_d] = compute_displacement_metrics(std::span<const Vec3d>(mesh.vertices), out);
    EmbedStats stats;
    stats.whitening_mode = wf0.value.mode;
    stats.rms_displacement_rel = rms;
    stats.max_displacement_rel = max_d;
    stats.active_spectral_pairs = active_pairs;
    return Result<EmbedStats>::success(stats);
}

Result<DetectionScore> detect_spectral(MeshView mesh, std::span<const std::byte> key, const SpectralConfig& cfg) {
    auto cache = build_spectral_cache(mesh, cfg);
    if (!cache.ok()) return Result<DetectionScore>::failure(cache.status);
    return Result<DetectionScore>::success(score_spectral_cached(cache.value, key, cfg));
}

}  // namespace submark::detail

namespace submark {

// Public API wrappers (declared in <submark/hybrid.hpp>): implementations live
// in submark::detail so the internals stay hidden from the public header.
Result<EmbedStats> embed_spectral(MeshView mesh, std::span<const std::byte> key, const SpectralConfig& cfg,
                                  std::span<Vec3d> out) {
    return detail::embed_spectral(mesh, key, cfg, out);
}

Result<DetectionScore> detect_spectral(MeshView mesh, std::span<const std::byte> key, const SpectralConfig& cfg) {
    return detail::detect_spectral(mesh, key, cfg);
}

}  // namespace submark