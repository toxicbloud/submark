// SPDX-License-Identifier: MIT
// submark — blind watermarking for 3D meshes.
// Public core types: mesh views, status codes, configs, scores.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace submark {

/// 3D point or vector in double precision. Layout is contiguous [x, y, z]
/// with no padding, compatible with reinterpret_cast from packed double[3].
struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};
static_assert(sizeof(Vec3d) == 3 * sizeof(double));

/// Triangle defined by zero-based vertex indices with counter-clockwise winding.
using Tri32 = std::array<uint32_t, 3>;

/// Non-owning view over a triangulated surface mesh.
///
/// Both spans must remain valid for the duration of the call. Vertex
/// buffers with duplicated UV seams should be spatially welded beforehand so that
/// volumetric and vertex moments remain invariant to UV layout changes.
struct MeshView {
    std::span<const Vec3d> vertices;
    std::span<const Tri32> triangles;
};

/// Error and status codes returned by core and I/O routines.
enum class Status : uint8_t {
    Ok = 0,
    TooFewVertices,      ///< Fewer than the minimum required unique vertices (200).
    DegenerateGeometry,  ///< Singular covariance matrix (planar/1D mesh) or zero radial spread.
    InvalidConfig,       ///< Parameter outside its documented domain (e.g. odd num_bins).
    InvalidIndex,        ///< Triangle references a vertex index out of range.
    BufferSizeMismatch,  ///< Output vertex span length differs from input mesh vertex count.
    SolverFailed,        ///< Sparse Cholesky or Shift-Invert eigensolver did not converge.
    UnsupportedFormat,   ///< Draco compression, sparse accessors, or non-float32 positions.
    IoError              ///< File read/write or container parsing failure.
};

/// Converts a Status code to a static null-terminated diagnostic string.
[[nodiscard]] constexpr std::string_view to_string(Status s) noexcept {
    switch (s) {
        case Status::Ok:
            return "ok";
        case Status::TooFewVertices:
            return "too few vertices";
        case Status::DegenerateGeometry:
            return "degenerate geometry";
        case Status::InvalidConfig:
            return "invalid configuration";
        case Status::InvalidIndex:
            return "triangle index out of bounds";
        case Status::BufferSizeMismatch:
            return "output buffer size mismatch";
        case Status::SolverFailed:
            return "eigensolver failed";
        case Status::UnsupportedFormat:
            return "unsupported mesh encoding";
        case Status::IoError:
            return "I/O error";
    }
    return "unknown";
}

/// Minimal C++20 value-or-error return wrapper (avoids exceptions across FFI/bindings).
template <typename T>
struct Result {
    T value{};
    Status status = Status::Ok;

    [[nodiscard]] constexpr bool ok() const noexcept { return status == Status::Ok; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] static constexpr Result success(T v) { return Result{std::move(v), Status::Ok}; }
    [[nodiscard]] static constexpr Result failure(Status s) noexcept { return Result{T{}, s}; }
};

/// Moment estimator selected to construct the affine-invariant whitening frame.
enum class WhiteningMode : uint8_t {
    Volumetric,     ///< Signed tetrahedra moments; invariant to affine maps and remeshing.
    VertexFallback  ///< Unweighted unique-vertex moments; used for open or non-manifold meshes.
};

/// Parameters for the blind radial Mahalanobis channel.
///
/// The radial interval [low_quantile, high_quantile] is partitioned into
/// @ref num_bins concentric shells. Decreasing @ref num_bins widens each shell,
/// improving resilience to quantization and Taubin smoothing at the cost of
/// fewer degrees of freedom in the Student t-test.
struct RadialConfig {
    int num_bins = 32;                  ///< Must be even and >= 8. Balanced {-1, +1} sign sequence.
    double gamma = 0.12;                ///< Power-law warp strength in (0, 0.45]. Typical: [0.08, 0.15].
    double low_quantile = 0.05;         ///< Lower area-weighted radial quantile in [0, 0.3].
    double high_quantile = 0.95;        ///< Upper area-weighted radial quantile in [0.7, 1.0].
    int min_bin_vertices = 5;           ///< Bins with fewer vertices are skipped during detection.
    bool allow_vertex_fallback = true;  ///< Fall back to vertex moments if mesh is open.
};

/// Parameters for the Laplace-Beltrami spectral channel (dithered pairwise QIM).
///
/// Operates on Weyl-normalized eigenvalues lambda_tilde = lambda * A / (4 * pi)
/// computed in whitened coordinates so that all bands remain invariant to
/// arbitrary invertible affine transforms.
struct SpectralConfig {
    int num_pairs = 20;         ///< Number of adjacent band pairs (>= 4). Max z = sqrt(2 * num_pairs).
    double lambda_min = 6.0;    ///< Lower Weyl cutoff; skips global modes that alter silhouette.
    double band_width = 1.6;    ///< Band width in Weyl units.
    int num_modes = 88;         ///< Non-trivial eigenpairs extracted from the cotangent Laplacian.
    double qim_delta = 0.50;    ///< Quantization step on log(E_{2j} / E_{2j+1}) in (0.1, 1.5].
    int embed_passes = 2;       ///< Re-embedding passes to lock the perturbed LBO spectrum.
    double tukey_alpha = 0.25;  ///< Tukey window taper fraction in [0, 0.5] at band edges.
};

/// Combined configuration for hybrid embedding and two-stage detection.
///
/// Hybrid embedding always applies the spectral pass before the radial pass so
/// high-frequency radial warps do not disturb low-frequency eigenmodes.
struct HybridConfig {
    RadialConfig radial{};
    SpectralConfig spectral{};
    /// Spectral LBO channel is experimental for v0.1 (opt-in via true).
    /// It requires a fixed-point LBO solver to be robust across re-whitening
    /// passes; radial + skeletal animation + GLB patching is the default path.
    bool enable_spectral = false;
    /// Detection skips the LBO solve if the fast O(V log V) radial channel
    /// already exceeds this z/t threshold.
    double radial_fast_accept_t = 5.0;
};

/// Diagnostics returned after embedding a watermark into a mesh.
struct EmbedStats {
    WhiteningMode whitening_mode = WhiteningMode::Volumetric;
    double rms_displacement_rel = 0.0;  ///< RMS vertex shift divided by bounding-box diagonal.
    double max_displacement_rel = 0.0;  ///< Max vertex shift divided by bounding-box diagonal.
    int active_spectral_pairs = 0;      ///< Populated band pairs modified (0 if radial-only).
};

/// Statistical score produced by testing a mesh against a single key.
struct DetectionScore {
    double radial_t = 0.0;    ///< Student t-statistic on area-weighted radial bins.
    double spectral_z = 0.0;  ///< Analytical z-score from dithered pairwise QIM (0 if skipped).
    double p_value = 1.0;     ///< Combined upper-tail p-value (Bonferroni-adjusted across active channels).
    int active_radial_bins = 0;
    int active_spectral_pairs = 0;
    WhiteningMode whitening_mode = WhiteningMode::Volumetric;
};

/// Author entry passed to multi-owner identification routines.
struct KeyEntry {
    std::string_view author_id;
    std::span<const std::byte> secret_key;
};

/// Ranked attribution result for one author in a registry lookup.
struct OwnerMatch {
    std::string author_id;
    DetectionScore score;
    bool matched = false;  ///< True iff p_value < alpha / registry_size.
};

}  // namespace submark