// SPDX-License-Identifier: MIT
// submark — pysubmark Python bindings (nanobind, zero-copy).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <submark/hybrid.hpp>
#include <submark/kdf.hpp>
#ifdef SUBMARK_HAS_GLB
#include <submark/animation.hpp>
#include <submark/glb_patcher.hpp>
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace submark;

namespace {

using VertsIn = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using TrisIn = nb::ndarray<const uint32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using VertsOut = nb::ndarray<nb::numpy, double, nb::shape<-1, 3>>;

MeshView to_mesh_view(const VertsIn& verts, const TrisIn& tris) noexcept {
    return MeshView{std::span<const Vec3d>(reinterpret_cast<const Vec3d*>(verts.data()), verts.shape(0)),
                    std::span<const Tri32>(reinterpret_cast<const Tri32*>(tris.data()), tris.shape(0))};
}

std::span<const std::byte> to_key_span(const nb::bytes& key) noexcept {
    return {reinterpret_cast<const std::byte*>(key.c_str()), key.size()};
}

void throw_on_error(Status s) {
    if (s == Status::Ok) return;
    std::string msg = std::string("submark error: ") + std::string(to_string(s));
    switch (s) {
        case Status::InvalidConfig:
        case Status::InvalidIndex:
        case Status::BufferSizeMismatch:
        case Status::TooFewVertices:
            throw nb::value_error(msg.c_str());
        default:
            throw std::runtime_error(msg);
    }
}

std::vector<KeyEntry> to_registry(const std::vector<std::pair<std::string, nb::bytes>>& registry_py) {
    std::vector<KeyEntry> registry;
    registry.reserve(registry_py.size());
    for (const auto& [author, key] : registry_py) registry.push_back({author, to_key_span(key)});
    return registry;
}

// Transfers ownership of a heap-allocated std::vector<Vec3d> to NumPy
// without copying.
VertsOut vec_to_numpy(std::vector<Vec3d>&& vec) {
    auto* heap_vec = new std::vector<Vec3d>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<Vec3d>*>(p); });
    size_t shape[2] = {heap_vec->size(), 3};
    return VertsOut(reinterpret_cast<double*>(heap_vec->data()), 2, shape, owner);
}

}  // namespace

NB_MODULE(_submark, m) {
    m.doc() = "Blind affine-invariant 3D mesh watermarking (volumetric Mahalanobis + LBO spectral).";

    nb::enum_<Status>(m, "Status")
        .value("Ok", Status::Ok)
        .value("TooFewVertices", Status::TooFewVertices)
        .value("DegenerateGeometry", Status::DegenerateGeometry)
        .value("InvalidConfig", Status::InvalidConfig)
        .value("InvalidIndex", Status::InvalidIndex)
        .value("BufferSizeMismatch", Status::BufferSizeMismatch)
        .value("SolverFailed", Status::SolverFailed)
        .value("UnsupportedFormat", Status::UnsupportedFormat)
        .value("IoError", Status::IoError);

    nb::enum_<WhiteningMode>(m, "WhiteningMode")
        .value("Volumetric", WhiteningMode::Volumetric)
        .value("VertexFallback", WhiteningMode::VertexFallback);

    nb::class_<RadialConfig>(m, "RadialConfig")
        .def(nb::init<>())
        .def_rw("num_bins", &RadialConfig::num_bins)
        .def_rw("gamma", &RadialConfig::gamma)
        .def_rw("low_quantile", &RadialConfig::low_quantile)
        .def_rw("high_quantile", &RadialConfig::high_quantile)
        .def_rw("min_bin_vertices", &RadialConfig::min_bin_vertices)
        .def_rw("allow_vertex_fallback", &RadialConfig::allow_vertex_fallback);

    nb::class_<SpectralConfig>(m, "SpectralConfig")
        .def(nb::init<>())
        .def_rw("num_pairs", &SpectralConfig::num_pairs)
        .def_rw("lambda_min", &SpectralConfig::lambda_min)
        .def_rw("band_width", &SpectralConfig::band_width)
        .def_rw("num_modes", &SpectralConfig::num_modes)
        .def_rw("qim_delta", &SpectralConfig::qim_delta)
        .def_rw("embed_passes", &SpectralConfig::embed_passes)
        .def_rw("tukey_alpha", &SpectralConfig::tukey_alpha);

    nb::class_<HybridConfig>(m, "HybridConfig")
        .def(nb::init<>())
        .def_rw("radial", &HybridConfig::radial)
        .def_rw("spectral", &HybridConfig::spectral)
        .def_rw("enable_spectral", &HybridConfig::enable_spectral)
        .def_rw("radial_fast_accept_t", &HybridConfig::radial_fast_accept_t);

    nb::class_<EmbedStats>(m, "EmbedStats")
        .def_ro("whitening_mode", &EmbedStats::whitening_mode)
        .def_ro("rms_displacement_rel", &EmbedStats::rms_displacement_rel)
        .def_ro("max_displacement_rel", &EmbedStats::max_displacement_rel)
        .def_ro("active_spectral_pairs", &EmbedStats::active_spectral_pairs);

    nb::class_<DetectionScore>(m, "DetectionScore")
        .def_ro("radial_t", &DetectionScore::radial_t)
        .def_ro("spectral_z", &DetectionScore::spectral_z)
        .def_ro("p_value", &DetectionScore::p_value)
        .def_ro("active_radial_bins", &DetectionScore::active_radial_bins)
        .def_ro("active_spectral_pairs", &DetectionScore::active_spectral_pairs)
        .def_ro("whitening_mode", &DetectionScore::whitening_mode);

    nb::class_<OwnerMatch>(m, "OwnerMatch")
        .def_ro("author_id", &OwnerMatch::author_id)
        .def_ro("score", &OwnerMatch::score)
        .def_ro("matched", &OwnerMatch::matched);

    // --- Per-asset key derivation (traitor tracing) ---
    m.def(
        "derive_asset_key",
        [](nb::bytes master_key, const std::string& asset_id) {
            auto master = to_key_span(master_key);
            if (master.empty()) throw nb::value_error("master_key must not be empty");
            auto derived = derive_asset_key(master, asset_id);
            return nb::bytes(reinterpret_cast<const char*>(derived.data()), derived.size());
        },
        nb::arg("master_key"), nb::arg("asset_id"));

    m.attr("k_asset_key_bytes") = static_cast<size_t>(kAssetKeyBytes);

    // --- Core numpy functions ---
    m.def(
        "embed_radial",
        [](VertsIn verts, TrisIn tris, nb::bytes key, const RadialConfig& cfg) {
            MeshView view = to_mesh_view(verts, tris);
            auto kspan = to_key_span(key);
            std::vector<Vec3d> out(view.vertices.size());
            Result<EmbedStats> res;
            {
                nb::gil_scoped_release release;
                res = embed_radial(view, kspan, cfg, out);
            }
            throw_on_error(res.status);
            return std::make_pair(vec_to_numpy(std::move(out)), res.value);
        },
        nb::arg("vertices"), nb::arg("triangles"), nb::arg("key"), nb::arg("config") = RadialConfig{});

    m.def(
        "detect_radial",
        [](VertsIn verts, TrisIn tris, nb::bytes key, const RadialConfig& cfg) {
            MeshView view = to_mesh_view(verts, tris);
            auto kspan = to_key_span(key);
            Result<DetectionScore> res;
            {
                nb::gil_scoped_release release;
                res = detect_radial(view, kspan, cfg);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("vertices"), nb::arg("triangles"), nb::arg("key"), nb::arg("config") = RadialConfig{});

    m.def(
        "embed_hybrid",
        [](VertsIn verts, TrisIn tris, nb::bytes key, const HybridConfig& cfg) {
            MeshView view = to_mesh_view(verts, tris);
            auto kspan = to_key_span(key);
            std::vector<Vec3d> out(view.vertices.size());
            Result<EmbedStats> res;
            {
                nb::gil_scoped_release release;
                res = embed_hybrid(view, kspan, cfg, out);
            }
            throw_on_error(res.status);
            return std::make_pair(vec_to_numpy(std::move(out)), res.value);
        },
        nb::arg("vertices"), nb::arg("triangles"), nb::arg("key"), nb::arg("config") = HybridConfig{});

    m.def(
        "detect_hybrid",
        [](VertsIn verts, TrisIn tris, nb::bytes key, const HybridConfig& cfg) {
            MeshView view = to_mesh_view(verts, tris);
            auto kspan = to_key_span(key);
            Result<DetectionScore> res;
            {
                nb::gil_scoped_release release;
                res = detect_hybrid(view, kspan, cfg);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("vertices"), nb::arg("triangles"), nb::arg("key"), nb::arg("config") = HybridConfig{});

    m.def(
        "identify_owner",
        [](VertsIn verts, TrisIn tris, const std::vector<std::pair<std::string, nb::bytes>>& registry_py,
           const HybridConfig& cfg, double family_alpha) {
            MeshView view = to_mesh_view(verts, tris);
            auto registry = to_registry(registry_py);
            Result<std::vector<OwnerMatch>> res;
            {
                nb::gil_scoped_release release;
                res = identify_owner(view, registry, cfg, family_alpha);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("vertices"), nb::arg("triangles"), nb::arg("registry"), nb::arg("config") = HybridConfig{},
        nb::arg("family_alpha") = 1e-4);

#ifdef SUBMARK_HAS_GLB
    nb::class_<AnimConfig>(m, "AnimConfig")
        .def(nb::init<>())
        .def_rw("resample_frames", &AnimConfig::resample_frames)
        .def_rw("min_keyframes", &AnimConfig::min_keyframes)
        .def_rw("k_min", &AnimConfig::k_min)
        .def_rw("num_pairs", &AnimConfig::num_pairs)
        .def_rw("qim_delta", &AnimConfig::qim_delta)
        .def_rw("max_rad_delta", &AnimConfig::max_rad_delta);

    nb::class_<GlbPatchOptions>(m, "GlbPatchOptions")
        .def(nb::init<>())
        .def_rw("watermark", &GlbPatchOptions::watermark)
        .def_rw("animation", &GlbPatchOptions::animation)
        .def_rw("clamp_to_accessor_bounds", &GlbPatchOptions::clamp_to_accessor_bounds)
        .def_rw("min_mesh_vertices", &GlbPatchOptions::min_mesh_vertices)
        .def_rw("embed_animations", &GlbPatchOptions::embed_animations)
        .def_rw("exclude_ik_bones", &GlbPatchOptions::exclude_ik_bones);

    nb::class_<GlbMeshEmbedReport>(m, "GlbMeshEmbedReport")
        .def_ro("mesh_index", &GlbMeshEmbedReport::mesh_index)
        .def_ro("mesh_name", &GlbMeshEmbedReport::mesh_name)
        .def_ro("unique_vertices", &GlbMeshEmbedReport::unique_vertices)
        .def_ro("clamped_vertices", &GlbMeshEmbedReport::clamped_vertices)
        .def_ro("stats", &GlbMeshEmbedReport::stats)
        .def_ro("status", &GlbMeshEmbedReport::status);

    nb::class_<GlbAnimEmbedReport>(m, "GlbAnimEmbedReport")
        .def_ro("animation_index", &GlbAnimEmbedReport::animation_index)
        .def_ro("animation_name", &GlbAnimEmbedReport::animation_name)
        .def_ro("patched_tracks", &GlbAnimEmbedReport::patched_tracks)
        .def_ro("skipped_tracks", &GlbAnimEmbedReport::skipped_tracks);

    nb::class_<GlbEmbedReport>(m, "GlbEmbedReport")
        .def_ro("meshes", &GlbEmbedReport::meshes)
        .def_ro("animations", &GlbEmbedReport::animations)
        .def_ro("patched_mesh_count", &GlbEmbedReport::patched_mesh_count)
        .def_ro("patched_track_count", &GlbEmbedReport::patched_track_count);

    nb::class_<GlbMeshDetectReport>(m, "GlbMeshDetectReport")
        .def_ro("mesh_index", &GlbMeshDetectReport::mesh_index)
        .def_ro("mesh_name", &GlbMeshDetectReport::mesh_name)
        .def_ro("unique_vertices", &GlbMeshDetectReport::unique_vertices)
        .def_ro("evaluated_components", &GlbMeshDetectReport::evaluated_components)
        .def_ro("matches", &GlbMeshDetectReport::matches)
        .def_ro("status", &GlbMeshDetectReport::status);

    nb::class_<GlbAnimMatch>(m, "GlbAnimMatch")
        .def_ro("author_id", &GlbAnimMatch::author_id)
        .def_ro("z_score", &GlbAnimMatch::z_score)
        .def_ro("p_value", &GlbAnimMatch::p_value)
        .def_ro("active_pairs", &GlbAnimMatch::active_pairs)
        .def_ro("matched", &GlbAnimMatch::matched);

    nb::class_<GlbAnimDetectReport>(m, "GlbAnimDetectReport")
        .def_ro("animation_index", &GlbAnimDetectReport::animation_index)
        .def_ro("animation_name", &GlbAnimDetectReport::animation_name)
        .def_ro("evaluated_tracks", &GlbAnimDetectReport::evaluated_tracks)
        .def_ro("matches", &GlbAnimDetectReport::matches)
        .def_ro("status", &GlbAnimDetectReport::status);

    nb::class_<GlbDetectReport>(m, "GlbDetectReport")
        .def_ro("meshes", &GlbDetectReport::meshes)
        .def_ro("animations", &GlbDetectReport::animations);

    m.def(
        "embed_glb_buffer",
        [](nb::bytearray glb, nb::bytes key, const GlbPatchOptions& opts) {
            auto kspan = to_key_span(key);
            std::span<std::byte> buf(reinterpret_cast<std::byte*>(glb.data()), glb.size());
            Result<GlbEmbedReport> res;
            {
                nb::gil_scoped_release release;
                res = embed_glb_buffer(buf, kspan, opts);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("glb_bytes"), nb::arg("key"), nb::arg("options") = GlbPatchOptions{});

    m.def(
        "identify_glb_buffer",
        [](nb::bytes glb, const std::vector<std::pair<std::string, nb::bytes>>& registry_py,
           const HybridConfig& cfg, double family_alpha, const AnimConfig& anim_cfg) {
            auto registry = to_registry(registry_py);
            std::span<const std::byte> buf(reinterpret_cast<const std::byte*>(glb.c_str()), glb.size());
            Result<GlbDetectReport> res;
            {
                nb::gil_scoped_release release;
                res = identify_glb_buffer(buf, registry, cfg, family_alpha, anim_cfg);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("glb_bytes"), nb::arg("registry"), nb::arg("config") = HybridConfig{}, nb::arg("family_alpha") = 1e-4,
        nb::arg("anim_config") = AnimConfig{});

    m.def(
        "embed_glb_file",
        [](const std::filesystem::path& input_path, const std::filesystem::path& output_path, nb::bytes key,
           const GlbPatchOptions& opts) {
            auto kspan = to_key_span(key);
            Result<GlbEmbedReport> res;
            {
                nb::gil_scoped_release release;
                res = embed_glb_file(input_path, output_path, kspan, opts);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("input_path"), nb::arg("output_path"), nb::arg("key"), nb::arg("options") = GlbPatchOptions{});

    m.def(
        "identify_glb_file",
        [](const std::filesystem::path& input_path, const std::vector<std::pair<std::string, nb::bytes>>& registry_py,
           const HybridConfig& cfg, double family_alpha, const AnimConfig& anim_cfg) {
            auto registry = to_registry(registry_py);
            Result<GlbDetectReport> res;
            {
                nb::gil_scoped_release release;
                res = identify_glb_file(input_path, registry, cfg, family_alpha, anim_cfg);
            }
            throw_on_error(res.status);
            return res.value;
        },
        nb::arg("input_path"), nb::arg("registry"), nb::arg("config") = HybridConfig{}, nb::arg("family_alpha") = 1e-4,
        nb::arg("anim_config") = AnimConfig{});
#endif
}