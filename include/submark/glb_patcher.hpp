// SPDX-License-Identifier: MIT
// submark — in-place .glb watermarking (cgltf-backed, no re-tessellation).
#pragma once

#include <submark/animation.hpp>
#include <submark/types.hpp>

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace submark {

/// Options for GLB watermark embedding.
///
/// The patcher rewrites eligible float32 POSITION accessors (and, when
/// @ref GlbPatchOptions::embed_animations is set, skeletal rotation accessors)
/// directly inside the BIN chunk. The GLB JSON chunk, materials, skinning,
/// morph targets and every other byte remain bit-identical. Vertices are
/// spatially welded before embedding so duplicated UV seams stay crack-free.
struct GlbPatchOptions {
    /// Hybrid mesh watermark configuration.
    HybridConfig watermark{};
    /// Animation watermark configuration.
    AnimConfig animation{};
    /// Clamp patched positions to the accessor's declared [min, max].
    bool clamp_to_accessor_bounds = true;
    /// Meshes with fewer unique vertices than this are skipped
    /// (Status::TooFewVertices).
    size_t min_mesh_vertices = 200;
    /// Also patch skeletal rotation tracks inside animations.
    bool embed_animations = true;
    /// Skip rotation tracks targeting IK / skeleton-root-looking bone names.
    bool exclude_ik_bones = true;
};

/// Per-mesh outcome of a GLB embedding pass.
struct GlbMeshEmbedReport {
    size_t mesh_index = 0;        ///< Index into the GLB meshes array.
    std::string mesh_name;        ///< GLB mesh name, empty when unnamed.
    size_t unique_vertices = 0;   ///< Welded unique vertex count.
    size_t clamped_vertices = 0;  ///< Vertices re-clamped to accessor bounds.
    EmbedStats stats{};           ///< Mesh-channel diagnostics.
    Status status = Status::Ok;
};

/// Per-animation outcome of a GLB embedding pass.
struct GlbAnimEmbedReport {
    size_t animation_index = 0;  ///< Index into the GLB animations array.
    std::string animation_name;  ///< GLB animation name, empty when unnamed.
    size_t patched_tracks = 0;   ///< Rotation tracks successfully watermarked.
    size_t skipped_tracks = 0;   ///< Tracks skipped (ineligible or zero pairs).
};

/// Full outcome of a GLB embedding pass.
struct GlbEmbedReport {
    std::vector<GlbMeshEmbedReport> meshes;
    std::vector<GlbAnimEmbedReport> animations;
    size_t patched_mesh_count = 0;
    size_t patched_track_count = 0;
};

/// Per-mesh outcome of a GLB attribution pass.
///
/// The pass runs a Union-Find connected-component decomposition over the
/// welded triangles so Blender Ctrl+J joins (multiple objects fused into one
/// mesh without boolean welding) cannot hide a watermarked prop. The full
/// mesh is always scored first; every connected component with at least 200
/// vertices (strictly smaller than the full mesh) is then scored as its own
/// submesh. Per-author results keep the smallest p_value across submeshes;
/// each subtest uses Bonferroni-corrected alpha `family_alpha / M` where
/// `M = evaluated_components`, so the effective per-(submesh, key) threshold
/// is `family_alpha / (M * registry.size())`.
struct GlbMeshDetectReport {
    size_t mesh_index = 0;            ///< Index into the GLB meshes array.
    std::string mesh_name;            ///< GLB mesh name, empty when unnamed.
    size_t unique_vertices = 0;       ///< Welded unique vertex count.
    size_t evaluated_components = 1;  ///< Submeshes scored: 1 + kept components (1 on the fast path).
    std::vector<OwnerMatch> matches;  ///< Sorted by ascending p_value.
    Status status = Status::Ok;
};

/// Attribution result for one registry entry against one animation clip.
struct GlbAnimMatch {
    std::string author_id;
    double z_score = 0.0;  ///< Aggregated z-score across eligible tracks.
    double p_value = 1.0;  ///< Upper-tail p-value (0 when fewer than 4 pairs).
    int active_pairs = 0;  ///< QIM pairs aggregated across all tracks.
    bool matched = false;  ///< True iff p_value < family_alpha / registry_size.
};

/// Per-animation outcome of a GLB attribution pass.
struct GlbAnimDetectReport {
    size_t animation_index = 0;         ///< Index into the GLB animations array.
    std::string animation_name;         ///< GLB animation name, empty when unnamed.
    size_t evaluated_tracks = 0;        ///< Eligible rotation tracks scored.
    std::vector<GlbAnimMatch> matches;  ///< Sorted by ascending p_value.
    Status status = Status::Ok;
};

/// Full outcome of a GLB attribution pass.
struct GlbDetectReport {
    std::vector<GlbMeshDetectReport> meshes;
    std::vector<GlbAnimDetectReport> animations;
};

/// Patches a complete .glb byte buffer in place.
///
/// Requires a single-buffer GLB (no external URI); Draco-compressed
/// primitives, sparse accessors and non-float32 POSITION attributes are
/// rejected with Status::UnsupportedFormat. On success the input buffer is
/// modified in place and the reports describe every processed mesh/animation.
[[nodiscard]] Result<GlbEmbedReport> embed_glb_buffer(std::span<std::byte> glb_bytes, std::span<const std::byte> key,
                                                      const GlbPatchOptions& opts = {});

/// Reads @p input_path, patches it and writes the result to @p output_path.
[[nodiscard]] Result<GlbEmbedReport> embed_glb_file(const std::filesystem::path& input_path,
                                                    const std::filesystem::path& output_path,
                                                    std::span<const std::byte> key, const GlbPatchOptions& opts = {});

/// Attributes a .glb byte buffer against a registry of candidate keys.
///
/// Both mesh and animation channels are scored; matches are sorted by
/// ascending p_value and marked matched iff p_value < family_alpha /
/// registry.size().
[[nodiscard]] Result<GlbDetectReport> identify_glb_buffer(std::span<const std::byte> glb_bytes,
                                                          std::span<const KeyEntry> registry,
                                                          const HybridConfig& cfg = {}, double family_alpha = 1e-4,
                                                          const AnimConfig& anim_cfg = {});

/// Reads @p input_path and attributes it against a registry of candidate keys.
[[nodiscard]] Result<GlbDetectReport> identify_glb_file(const std::filesystem::path& input_path,
                                                        std::span<const KeyEntry> registry,
                                                        const HybridConfig& cfg = {}, double family_alpha = 1e-4,
                                                        const AnimConfig& anim_cfg = {});

}  // namespace submark