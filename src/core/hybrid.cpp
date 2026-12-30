// SPDX-License-Identifier: MIT
// submark — hybrid pipeline: spectral pass then radial pass, two-stage detection.
#include "internal.hpp"

#include <algorithm>
#include <submark/hybrid.hpp>
#include <vector>

namespace submark {

Result<EmbedStats> embed_hybrid(MeshView mesh, std::span<const std::byte> key, const HybridConfig& cfg,
                                std::span<Vec3d> out) {
    if (!cfg.enable_spectral) return embed_radial(mesh, key, cfg.radial, out);
    if (out.size() != mesh.vertices.size()) return Result<EmbedStats>::failure(Status::BufferSizeMismatch);

    std::vector<Vec3d> orig_copy(mesh.vertices.begin(), mesh.vertices.end());
    std::vector<Vec3d> stage1(mesh.vertices.size());
    // Spectral first: high-frequency radial warps must not disturb low modes.
    auto spec_res = embed_spectral(mesh, key, cfg.spectral, stage1);
    if (!spec_res.ok()) return spec_res;
    MeshView stage1_view{stage1, mesh.triangles};
    auto rad_res = embed_radial(stage1_view, key, cfg.radial, out);
    if (!rad_res.ok()) return rad_res;

    auto [rms, max_d] = detail::compute_displacement_metrics(orig_copy, out);
    return Result<EmbedStats>::success(
        EmbedStats{rad_res.value.whitening_mode, rms, max_d, spec_res.value.active_spectral_pairs});
}

Result<DetectionScore> detect_hybrid(MeshView mesh, std::span<const std::byte> key, const HybridConfig& cfg) {
    auto rad_res = detect_radial(mesh, key, cfg.radial);
    if (!rad_res.ok()) return rad_res;
    DetectionScore score = rad_res.value;
    // Fast accept: skip the sparse LBO solve when the radial channel alone
    // already crosses the acceptance threshold.
    if (!cfg.enable_spectral || score.radial_t >= cfg.radial_fast_accept_t)
        return Result<DetectionScore>::success(score);

    auto spec_res = detect_spectral(mesh, key, cfg.spectral);
    if (!spec_res.ok()) return Result<DetectionScore>::success(score);  // Degrade gracefully to radial

    score.spectral_z = spec_res.value.spectral_z;
    score.active_spectral_pairs = spec_res.value.active_spectral_pairs;
    score.p_value = std::min(1.0, 2.0 * std::min(score.p_value, spec_res.value.p_value));
    return Result<DetectionScore>::success(score);
}

Result<std::vector<OwnerMatch>> identify_owner(MeshView mesh, std::span<const KeyEntry> registry,
                                               const HybridConfig& cfg, double family_alpha) {
    if (registry.empty() || family_alpha <= 0.0 || family_alpha >= 1.0)
        return Result<std::vector<OwnerMatch>>::failure(Status::InvalidConfig);

    auto rad_cache = detail::build_radial_cache(mesh, cfg.radial);
    if (!rad_cache.ok()) return Result<std::vector<OwnerMatch>>::failure(rad_cache.status);

    std::vector<OwnerMatch> matches;
    matches.reserve(registry.size());
    bool any_fast_accept = false;
    for (const auto& entry : registry) {
        if (entry.secret_key.empty()) return Result<std::vector<OwnerMatch>>::failure(Status::InvalidConfig);
        DetectionScore s = detail::score_radial_cached(rad_cache.value, entry.secret_key, cfg.radial);
        if (s.radial_t >= cfg.radial_fast_accept_t) any_fast_accept = true;
        matches.push_back({std::string(entry.author_id), s, false});
    }

    // Only pay the sparse LBO eigensolve once if no key fast-accepted radially.
    if (cfg.enable_spectral && !any_fast_accept) {
        auto spec_cache = detail::build_spectral_cache(mesh, cfg.spectral);
        if (spec_cache.ok()) {
            for (size_t i = 0; i < registry.size(); ++i) {
                DetectionScore ss =
                    detail::score_spectral_cached(spec_cache.value, registry[i].secret_key, cfg.spectral);
                matches[i].score.spectral_z = ss.spectral_z;
                matches[i].score.active_spectral_pairs = ss.active_spectral_pairs;
                matches[i].score.p_value = std::min(1.0, 2.0 * std::min(matches[i].score.p_value, ss.p_value));
            }
        }
    }

    const double threshold = family_alpha / static_cast<double>(registry.size());
    for (auto& m : matches) m.matched = (m.score.p_value < threshold);
    std::sort(matches.begin(), matches.end(),
              [](const OwnerMatch& a, const OwnerMatch& b) { return a.score.p_value < b.score.p_value; });
    return Result<std::vector<OwnerMatch>>::success(std::move(matches));
}

}  // namespace submark