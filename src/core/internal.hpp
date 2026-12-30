// SPDX-License-Identifier: MIT
// submark — internal implementation details shared across src/core/*.cpp.
// Not part of the public ABI: no third-party types leak through this header.
#pragma once

#include <submark/types.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace submark::detail {

using EigenVec3 = Eigen::Vector3d;
using EigenMat3 = Eigen::Matrix3d;
using EigenSpMat = Eigen::SparseMatrix<double>;

/// Affine-invariant whitening frame: x -> inv_sqrt_cov * (x - mean).
struct WhiteningFrame {
    EigenVec3 mean = EigenVec3::Zero();
    EigenMat3 sqrt_cov = EigenMat3::Identity();
    EigenMat3 inv_sqrt_cov = EigenMat3::Identity();
    WhiteningMode mode = WhiteningMode::Volumetric;
};

/// One QIM band-pair secret: sign bit in {-1, +1} plus a uniform dither.
struct PairSecret {
    double bit = 1.0;
    double dither = 0.0;
};

/// Precomputed radial detection state (frame + per-vertex radii/weights/bounds).
struct RadialCache {
    WhiteningFrame frame;
    std::vector<double> radii;
    std::vector<double> weights;
    double r_lo = 0.0;
    double r_hi = 1.0;
};

/// Precomputed spectral detection state (frame + band energies).
struct SpectralCache {
    WhiteningFrame frame;
    std::vector<double> band_energies;
};

/// Cotangent Laplace-Beltrami operator in whitened coordinates.
struct LBO {
    EigenSpMat S;
    Eigen::VectorXd M_diag;  ///< Lumped (diagonal) mass vector.
    double total_area = 0.0;
};

/// Weyl-normalized eigenpairs of the whitened LBO, Phi' * M * Phi = I.
struct EigenSystem {
    Eigen::VectorXd weyl_evals;
    Eigen::MatrixXd Phi;
};

// --- hash.cpp (RFC 7693 BLAKE2b) ---
void blake2b_hash(std::span<const std::byte> data, std::span<std::byte> out);
std::vector<double> derive_balanced_signs(std::span<const std::byte> key, int count);
std::vector<PairSecret> derive_pair_secrets(std::span<const std::byte> key, int num_pairs, double delta);

// --- whitening.cpp ---
Status validate_mesh(MeshView mesh);
double compute_mesh_diag(std::span<const Vec3d> verts);
std::pair<double, double> compute_displacement_metrics(std::span<const Vec3d> orig, std::span<const Vec3d> modified);
Result<WhiteningFrame> compute_whitening(std::span<const Vec3d> verts, std::span<const Tri32> tris,
                                         bool allow_vertex_fallback, bool force_vertex_only = false);
std::vector<double> compute_whitened_vertex_areas(const std::vector<EigenVec3>& u, std::span<const Tri32> tris,
                                                  bool area_weighted);

// --- radial.cpp ---
Status validate_radial_config(const RadialConfig& cfg);
double student_t_upper_tail(double t, int df);
Result<RadialCache> build_radial_cache(MeshView mesh, const RadialConfig& cfg);
DetectionScore score_radial_cached(const RadialCache& cache, std::span<const std::byte> key, const RadialConfig& cfg);

// --- spectral.cpp ---
Status validate_spectral_config(const SpectralConfig& cfg);
Result<SpectralCache> build_spectral_cache(MeshView mesh, const SpectralConfig& cfg);
DetectionScore score_spectral_cached(const SpectralCache& cache, std::span<const std::byte> key,
                                     const SpectralConfig& cfg);

}  // namespace submark::detail