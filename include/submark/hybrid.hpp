// SPDX-License-Identifier: MIT
// submark — blind watermarking for 3D meshes.
// Public hybrid API: radial, spectral and combined embed/detect/identify.
#pragma once

#include <submark/types.hpp>

#include <cstddef>
#include <span>
#include <vector>

namespace submark {

/// Embeds a blind radial watermark in whitened Mahalanobis space.
///
/// Estimates first and second moments from signed tetrahedra when @p mesh is
/// closed (|V| > 1e-9 * diag^3), falling back to vertex moments if
/// `cfg.allow_vertex_fallback` is true. A single re-whitening pass
/// restores the input mean and covariance after power-law shell warping.
///
/// @pre `mesh.vertices` must be spatially welded (no duplicated UV seams).
/// @pre `out.size() == mesh.vertices.size()`. @p out may alias `mesh.vertices`.
/// @param mesh Input triangulated mesh view.
/// @param key Raw secret key bytes passed to BLAKE2b to derive balanced {-1, +1} bin signs.
/// @param cfg Radial channel parameters.
/// @param out Destination buffer receiving watermarked vertex positions.
/// @return Embedding diagnostics, or Status::DegenerateGeometry on planar/spherical meshes,
/// Status::TooFewVertices if fewer than 200 vertices are provided,
/// Status::InvalidIndex on out-of-range triangle indices, or Status::InvalidConfig.
/// @complexity O(V log V + F).
[[nodiscard]] Result<EmbedStats> embed_radial(MeshView mesh, std::span<const std::byte> key, const RadialConfig& cfg,
                                              std::span<Vec3d> out);

/// Evaluates the radial Mahalanobis channel against a single key without the original mesh.
///
/// Computes area-weighted radial bin means in whitened space and tests their
/// correlation with the key signs via a one-sample Student t-statistic.
///
/// @pre `mesh.vertices` should be spatially welded.
/// @param mesh Suspect triangulated mesh view.
/// @param key Raw secret key bytes to test.
/// @param cfg Radial channel parameters (must match those used at embedding time).
/// @return Detection score with `radial_t`, `active_radial_bins`, and
/// exact Student upper-tail `p_value` (`spectral_z` is 0.0), or an error Status on invalid/degenerate
/// input.
/// @complexity O(V log V + F).
[[nodiscard]] Result<DetectionScore> detect_radial(MeshView mesh, std::span<const std::byte> key,
                                                   const RadialConfig& cfg);

/// Embeds a blind low-frequency spectral watermark using dithered pairwise QIM.
///
/// Builds the cotangent Laplace-Beltrami operator in whitened Mahalanobis space
/// so eigenvalues and band energies remain invariant to invertible affine maps.
/// Pairs of adjacent Weyl-normalized bands are quantized in log-energy ratio.
///
/// @pre `mesh.vertices` must be spatially welded and form a manifold-like surface.
/// @pre `out.size() == mesh.vertices.size()`. @p out may alias `mesh.vertices`.
/// @param mesh Input triangulated mesh view.
/// @param key Raw secret key bytes used to derive per-pair signs and QIM dithers.
/// @param cfg Spectral channel parameters.
/// @param out Destination buffer receiving watermarked vertex positions.
/// @return Embedding diagnostics including `active_spectral_pairs`,
/// or Status::SolverFailed if the sparse Shift-Invert eigensolver fails to converge.
/// @complexity Dominated by sparse Cholesky factorization and Shift-Invert Lanczos on `num_modes`.
[[nodiscard]] Result<EmbedStats> embed_spectral(MeshView mesh, std::span<const std::byte> key,
                                                const SpectralConfig& cfg, std::span<Vec3d> out);

/// Evaluates the Laplace-Beltrami spectral channel against a single key.
///
/// @param mesh Suspect triangulated mesh view.
/// @param key Raw secret key bytes to test.
/// @param cfg Spectral channel parameters (must match those used at embedding time).
/// @return Detection score with `spectral_z`, `active_spectral_pairs`, and upper-tail
/// `p_value` (`radial_t` is 0.0), or an error Status.
[[nodiscard]] Result<DetectionScore> detect_spectral(MeshView mesh, std::span<const std::byte> key,
                                                     const SpectralConfig& cfg);

/// Embeds the hybrid watermark: low-frequency spectral pass followed by radial pass.
///
/// Applying the spectral pass first prevents high-frequency radial warps from
/// being washed out while preserving low-frequency eigenmodes to within noise floor.
/// When `cfg.enable_spectral` is false, this is equivalent to embed_radial().
///
/// @pre `mesh.vertices` must be spatially welded.
/// @pre `out.size() == mesh.vertices.size()`. @p out may alias `mesh.vertices`.
/// @param mesh Input triangulated mesh view.
/// @param key Raw secret key bytes.
/// @param cfg Hybrid channel configuration.
/// @param out Destination buffer receiving watermarked vertex positions.
/// @return Combined embedding diagnostics, or an error Status.
[[nodiscard]] Result<EmbedStats> embed_hybrid(MeshView mesh, std::span<const std::byte> key, const HybridConfig& cfg,
                                              std::span<Vec3d> out);

/// Runs two-stage blind detection against a single key.
///
/// Evaluates the O(V log V) radial channel first. If `cfg.enable_spectral` is true
/// and `radial_t < cfg.radial_fast_accept_t`, solves the whitened LBO and evaluates
/// the spectral channel, combining both p-values via Bonferroni adjustment (factor 2).
///
/// @param mesh Suspect triangulated mesh view.
/// @param key Raw secret key bytes to test.
/// @param cfg Hybrid detection configuration.
/// @return Combined DetectionScore, or an error Status.
[[nodiscard]] Result<DetectionScore> detect_hybrid(MeshView mesh, std::span<const std::byte> key,
                                                   const HybridConfig& cfg);

/// Identifies the owner of a suspect mesh against a registry of secret keys.
///
/// Computes the whitening frame and, when needed, the whitened LBO eigenbasis
/// once per mesh and scores every entry in @p registry against the cached data.
/// Marks an entry as `matched` iff `score.p_value < family_alpha / registry.size()`.
///
/// @param mesh Suspect triangulated mesh view.
/// @param registry Non-empty list of candidate `(author_id, secret_key)` pairs.
/// @param cfg Hybrid detection configuration.
/// @param family_alpha Target family-wise false-positive rate across the entire
/// registry (default 1e-4).
/// @return Matches sorted by ascending `p_value` (strongest match first), or
/// an error Status.
[[nodiscard]] Result<std::vector<OwnerMatch>> identify_owner(MeshView mesh, std::span<const KeyEntry> registry,
                                                             const HybridConfig& cfg = {}, double family_alpha = 1e-4);

}  // namespace submark