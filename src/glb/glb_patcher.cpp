// SPDX-License-Identifier: MIT
// submark — in-place GLB watermarking implementation (cgltf, single TU).
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <submark/animation.hpp>
#include <submark/glb_patcher.hpp>
#include <submark/hybrid.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace submark {
namespace {

constexpr size_t kNpos = std::numeric_limits<size_t>::max();

// Components smaller than this are never scored as standalone submeshes.
constexpr size_t kMinComponentVertices = 200;

// Union-Find (disjoint set) with path halving, used to split a welded mesh
// into connected components (Blender Ctrl+J resistance).
struct DisjointSets {
    std::vector<size_t> parent;
    explicit DisjointSets(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), size_t{0}); }
    size_t find(size_t x) noexcept {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
};

struct CgltfGuard {
    cgltf_data* data = nullptr;
    ~CgltfGuard() {
        if (data) {
            if (data->buffers_count > 0 && data->buffers[0].data_free_method == cgltf_data_free_method_none) {
                data->buffers[0].data = nullptr;
            }
            cgltf_free(data);
        }
    }
};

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

Vec3d read_vec3_f32(const uint8_t* bin_base, const cgltf_accessor* acc, size_t idx) noexcept {
    const size_t stride = acc->buffer_view->stride ? acc->buffer_view->stride : acc->stride;
    const size_t off = acc->buffer_view->offset + acc->offset + idx * stride;
    float f[3];
    std::memcpy(f, bin_base + off, sizeof(f));
    return {static_cast<double>(f[0]), static_cast<double>(f[1]), static_cast<double>(f[2])};
}

void write_vec3_f32(uint8_t* bin_base, const cgltf_accessor* acc, size_t idx, const Vec3d& v) noexcept {
    const size_t stride = acc->buffer_view->stride ? acc->buffer_view->stride : acc->stride;
    const size_t off = acc->buffer_view->offset + acc->offset + idx * stride;
    const float f[3] = {
        static_cast<float>(v.x),
        static_cast<float>(v.y),
        static_cast<float>(v.z),
    };
    std::memcpy(bin_base + off, f, sizeof(f));
}

// glTF 2.0 stores rotation quaternions in [x, y, z, w] order.
Quatd read_quat_f32(const uint8_t* bin_base, const cgltf_accessor* acc, size_t idx) noexcept {
    const size_t stride = acc->buffer_view->stride ? acc->buffer_view->stride : acc->stride;
    const size_t off = acc->buffer_view->offset + acc->offset + idx * stride;
    float f[4];
    std::memcpy(f, bin_base + off, sizeof(f));
    return {
        static_cast<double>(f[3]),
        static_cast<double>(f[0]),
        static_cast<double>(f[1]),
        static_cast<double>(f[2]),
    };
}

void write_quat_f32(uint8_t* bin_base, const cgltf_accessor* acc, size_t idx, const Quatd& q) noexcept {
    const size_t stride = acc->buffer_view->stride ? acc->buffer_view->stride : acc->stride;
    const size_t off = acc->buffer_view->offset + acc->offset + idx * stride;
    const float f[4] = {
        static_cast<float>(q.x),
        static_cast<float>(q.y),
        static_cast<float>(q.z),
        static_cast<float>(q.w),
    };
    std::memcpy(bin_base + off, f, sizeof(f));
}

bool check_accessor_bounds(const cgltf_accessor* acc, const cgltf_buffer* bin_buffer, size_t bin_size,
                           size_t elem_bytes) noexcept {
    if (!acc || acc->is_sparse || !acc->buffer_view) return false;
    if (acc->buffer_view->buffer != bin_buffer) return false;
    if (acc->count == 0) return false;
    const size_t stride = acc->buffer_view->stride ? acc->buffer_view->stride : acc->stride;
    const size_t end_off = acc->buffer_view->offset + acc->offset + (acc->count - 1) * stride + elem_bytes;
    return end_off <= bin_size;
}

struct ExtractedGlbMesh {
    std::vector<Vec3d> unique_verts;
    std::vector<Tri32> tris;
    std::unordered_map<const cgltf_accessor*, std::vector<size_t>> acc_to_unique;
};

Result<ExtractedGlbMesh> extract_cgltf_mesh(const cgltf_mesh& mesh, const cgltf_buffer* bin_buffer,
                                            const uint8_t* bin_base, size_t bin_size) {
    Vec3d bmin{1e30, 1e30, 1e30};
    Vec3d bmax{-1e30, -1e30, -1e30};
    std::vector<std::pair<const cgltf_primitive*, const cgltf_accessor*>> valid_prims;
    for (cgltf_size p = 0; p < mesh.primitives_count; ++p) {
        const cgltf_primitive& prim = mesh.primitives[p];
        if (prim.type != cgltf_primitive_type_triangles) continue;
        if (prim.has_draco_mesh_compression) return Result<ExtractedGlbMesh>::failure(Status::UnsupportedFormat);
        const cgltf_accessor* pos_acc = nullptr;
        for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
            if (prim.attributes[a].type == cgltf_attribute_type_position) {
                pos_acc = prim.attributes[a].data;
                break;
            }
        }
        if (!pos_acc) continue;
        if (pos_acc->type != cgltf_type_vec3 || pos_acc->component_type != cgltf_component_type_r_32f) {
            return Result<ExtractedGlbMesh>::failure(Status::UnsupportedFormat);
        }
        if (!check_accessor_bounds(pos_acc, bin_buffer, bin_size, 12))
            return Result<ExtractedGlbMesh>::failure(Status::IoError);
        for (cgltf_size i = 0; i < pos_acc->count; ++i) {
            Vec3d v = read_vec3_f32(bin_base, pos_acc, i);
            bmin.x = std::min(bmin.x, v.x);
            bmin.y = std::min(bmin.y, v.y);
            bmin.z = std::min(bmin.z, v.z);
            bmax.x = std::max(bmax.x, v.x);
            bmax.y = std::max(bmax.y, v.y);
            bmax.z = std::max(bmax.z, v.z);
        }
        valid_prims.emplace_back(&prim, pos_acc);
    }
    if (valid_prims.empty()) return Result<ExtractedGlbMesh>::failure(Status::TooFewVertices);

    const double dx = bmax.x - bmin.x, dy = bmax.y - bmin.y, dz = bmax.z - bmin.z;
    const double eps = std::max(std::sqrt(dx * dx + dy * dy + dz * dz) * 1e-5, 1e-9);

    ExtractedGlbMesh out;
    std::unordered_map<QKey, size_t, QKeyHash> weld_map;
    auto get_or_weld = [&](const cgltf_accessor* acc, size_t v_idx) -> size_t {
        auto& mapping = out.acc_to_unique[acc];
        if (mapping.empty()) mapping.assign(acc->count, kNpos);
        if (mapping[v_idx] != kNpos) return mapping[v_idx];
        Vec3d p = read_vec3_f32(bin_base, acc, v_idx);
        QKey k{
            static_cast<int64_t>(std::llround(p.x / eps)),
            static_cast<int64_t>(std::llround(p.y / eps)),
            static_cast<int64_t>(std::llround(p.z / eps)),
        };
        auto [it, inserted] = weld_map.emplace(k, out.unique_verts.size());
        if (inserted) out.unique_verts.push_back(p);
        mapping[v_idx] = it->second;
        return it->second;
    };

    for (auto [prim, pos_acc] : valid_prims) {
        if (prim->indices) {
            if (!prim->indices->buffer_view || prim->indices->buffer_view->buffer != bin_buffer)
                return Result<ExtractedGlbMesh>::failure(Status::UnsupportedFormat);
            for (cgltf_size i = 0; i + 2 < prim->indices->count; i += 3) {
                size_t i0 = cgltf_accessor_read_index(prim->indices, i);
                size_t i1 = cgltf_accessor_read_index(prim->indices, i + 1);
                size_t i2 = cgltf_accessor_read_index(prim->indices, i + 2);
                if (i0 >= pos_acc->count || i1 >= pos_acc->count || i2 >= pos_acc->count)
                    return Result<ExtractedGlbMesh>::failure(Status::InvalidIndex);
                auto u0 = static_cast<uint32_t>(get_or_weld(pos_acc, i0));
                auto u1 = static_cast<uint32_t>(get_or_weld(pos_acc, i1));
                auto u2 = static_cast<uint32_t>(get_or_weld(pos_acc, i2));
                if (u0 != u1 && u1 != u2 && u2 != u0) out.tris.push_back({u0, u1, u2});
            }
        } else {
            for (cgltf_size i = 0; i + 2 < pos_acc->count; i += 3) {
                auto u0 = static_cast<uint32_t>(get_or_weld(pos_acc, i));
                auto u1 = static_cast<uint32_t>(get_or_weld(pos_acc, i + 1));
                auto u2 = static_cast<uint32_t>(get_or_weld(pos_acc, i + 2));
                if (u0 != u1 && u1 != u2 && u2 != u0) out.tris.push_back({u0, u1, u2});
            }
        }
    }
    return Result<ExtractedGlbMesh>::success(std::move(out));
}

struct ExtractedRotTrack {
    const cgltf_accessor* output_acc = nullptr;
    std::vector<double> timestamps;
    std::vector<Quatd> rotations;
};

// Extracts eligible LINEAR float32 rotation tracks from one glTF animation clip.
std::vector<ExtractedRotTrack> extract_rotation_tracks(const cgltf_animation& anim, const cgltf_buffer* bin_buffer,
                                                       const uint8_t* bin_base, size_t bin_size, const AnimConfig& cfg,
                                                       bool exclude_ik,
                                                       std::unordered_set<const cgltf_accessor*>& seen_accessors,
                                                       size_t& skipped_out) {
    std::vector<ExtractedRotTrack> tracks;
    for (cgltf_size c = 0; c < anim.channels_count; ++c) {
        const cgltf_animation_channel& ch = anim.channels[c];
        if (ch.target_path != cgltf_animation_path_type_rotation) continue;
        if (!ch.sampler || !ch.sampler->input || !ch.sampler->output) {
            ++skipped_out;
            continue;
        }
        if (exclude_ik && ch.target_node && ch.target_node->name && is_excluded_ik_bone(ch.target_node->name)) {
            ++skipped_out;
            continue;
        }
        const cgltf_animation_sampler* s = ch.sampler;
        const cgltf_accessor* in_acc = s->input;
        const cgltf_accessor* out_acc = s->output;
        if (s->interpolation != cgltf_interpolation_type_linear || in_acc->count != out_acc->count ||
            in_acc->count < static_cast<cgltf_size>(cfg.min_keyframes) || in_acc->type != cgltf_type_scalar ||
            in_acc->component_type != cgltf_component_type_r_32f || out_acc->type != cgltf_type_vec4 ||
            out_acc->component_type != cgltf_component_type_r_32f ||
            !check_accessor_bounds(in_acc, bin_buffer, bin_size, 4) ||
            !check_accessor_bounds(out_acc, bin_buffer, bin_size, 16)) {
            ++skipped_out;
            continue;
        }
        // Prevent double-patching if two channels alias the same output accessor.
        if (!seen_accessors.insert(out_acc).second) {
            ++skipped_out;
            continue;
        }
        ExtractedRotTrack tr;
        tr.output_acc = out_acc;
        tr.timestamps.resize(in_acc->count);
        tr.rotations.resize(out_acc->count);
        for (cgltf_size i = 0; i < in_acc->count; ++i) {
            float t_f32 = 0.0f;
            cgltf_accessor_read_float(in_acc, i, &t_f32, 1);
            tr.timestamps[i] = static_cast<double>(t_f32);
            tr.rotations[i] = read_quat_f32(bin_base, out_acc, i);
        }
        tracks.push_back(std::move(tr));
    }
    return tracks;
}

Result<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Result<std::vector<std::byte>>::failure(Status::IoError);
    const auto sz = f.tellg();
    if (sz <= 0) return Result<std::vector<std::byte>>::failure(Status::IoError);
    std::vector<std::byte> buf(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz))
        return Result<std::vector<std::byte>>::failure(Status::IoError);
    return Result<std::vector<std::byte>>::success(std::move(buf));
}

Status write_file_bytes(const std::filesystem::path& path, std::span<const std::byte> buf) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return Status::IoError;
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return f.good() ? Status::Ok : Status::IoError;
}

}  // namespace

Result<GlbEmbedReport> embed_glb_buffer(std::span<std::byte> glb_bytes, std::span<const std::byte> key,
                                        const GlbPatchOptions& opts) {
    if (glb_bytes.empty()) return Result<GlbEmbedReport>::failure(Status::IoError);
    if (key.empty()) return Result<GlbEmbedReport>::failure(Status::InvalidConfig);
    cgltf_options options = {};
    CgltfGuard guard;
    if (cgltf_parse(&options, glb_bytes.data(), glb_bytes.size(), &guard.data) != cgltf_result_success)
        return Result<GlbEmbedReport>::failure(Status::IoError);
    cgltf_data* data = guard.data;
    if (!data->bin || data->buffers_count == 0 || data->buffers[0].uri != nullptr)
        return Result<GlbEmbedReport>::failure(Status::UnsupportedFormat);
    const auto bin_offset = static_cast<size_t>(static_cast<const std::byte*>(data->bin) - glb_bytes.data());
    uint8_t* bin_base = reinterpret_cast<uint8_t*>(glb_bytes.data() + bin_offset);
    data->buffers[0].data = bin_base;
    data->buffers[0].data_free_method = cgltf_data_free_method_none;

    GlbEmbedReport report;
    report.meshes.reserve(data->meshes_count);

    // 1. In-place patching of POSITION buffers.
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        GlbMeshEmbedReport mr;
        mr.mesh_index = m;
        if (data->meshes[m].name) mr.mesh_name = data->meshes[m].name;
        auto ext = extract_cgltf_mesh(data->meshes[m], &data->buffers[0], bin_base, data->bin_size);
        if (!ext.ok()) {
            mr.status = ext.status;
            report.meshes.push_back(std::move(mr));
            continue;
        }
        mr.unique_vertices = ext.value.unique_verts.size();
        if (mr.unique_vertices < opts.min_mesh_vertices) {
            mr.status = Status::TooFewVertices;
            report.meshes.push_back(std::move(mr));
            continue;
        }
        std::vector<Vec3d> watermarked(mr.unique_vertices);
        auto emb = embed_hybrid(MeshView{ext.value.unique_verts, ext.value.tris}, key, opts.watermark, watermarked);
        if (!emb.ok()) {
            mr.status = emb.status;
            report.meshes.push_back(std::move(mr));
            continue;
        }
        for (const auto& [acc, mapping] : ext.value.acc_to_unique) {
            for (size_t i = 0; i < mapping.size(); ++i) {
                if (mapping[i] == kNpos) continue;
                Vec3d v = watermarked[mapping[i]];
                if (opts.clamp_to_accessor_bounds && acc->has_min && acc->has_max) {
                    const double cx =
                        std::clamp(v.x, static_cast<double>(acc->min[0]), static_cast<double>(acc->max[0]));
                    const double cy =
                        std::clamp(v.y, static_cast<double>(acc->min[1]), static_cast<double>(acc->max[1]));
                    const double cz =
                        std::clamp(v.z, static_cast<double>(acc->min[2]), static_cast<double>(acc->max[2]));
                    if (cx != v.x || cy != v.y || cz != v.z) {
                        v = {cx, cy, cz};
                        ++mr.clamped_vertices;
                    }
                }
                write_vec3_f32(bin_base, acc, i, v);
            }
        }
        mr.stats = emb.value;
        mr.status = Status::Ok;
        ++report.patched_mesh_count;
        report.meshes.push_back(std::move(mr));
    }

    // 2. In-place patching of non-IK skeletal rotation tracks.
    if (opts.embed_animations && data->animations_count > 0) {
        report.animations.reserve(data->animations_count);
        std::unordered_set<const cgltf_accessor*> patched_accessors;
        for (cgltf_size a = 0; a < data->animations_count; ++a) {
            GlbAnimEmbedReport ar;
            ar.animation_index = a;
            if (data->animations[a].name) ar.animation_name = data->animations[a].name;
            auto tracks =
                extract_rotation_tracks(data->animations[a], &data->buffers[0], bin_base, data->bin_size,
                                        opts.animation, opts.exclude_ik_bones, patched_accessors, ar.skipped_tracks);
            for (const auto& tr : tracks) {
                std::vector<Quatd> wm_rot(tr.rotations.size());
                auto res = embed_rotation_track(tr.timestamps, tr.rotations, key, opts.animation, wm_rot);
                if (!res.ok() || res.value == 0) {
                    ++ar.skipped_tracks;
                    continue;
                }
                for (size_t i = 0; i < wm_rot.size(); ++i) write_quat_f32(bin_base, tr.output_acc, i, wm_rot[i]);
                ++ar.patched_tracks;
                ++report.patched_track_count;
            }
            report.animations.push_back(std::move(ar));
        }
    }
    return Result<GlbEmbedReport>::success(std::move(report));
}

Result<GlbEmbedReport> embed_glb_file(const std::filesystem::path& input_path, const std::filesystem::path& output_path,
                                      std::span<const std::byte> key, const GlbPatchOptions& opts) {
    auto bytes = read_file_bytes(input_path);
    if (!bytes.ok()) return Result<GlbEmbedReport>::failure(bytes.status);
    auto report = embed_glb_buffer(bytes.value, key, opts);
    if (!report.ok()) return report;
    if (Status ws = write_file_bytes(output_path, bytes.value); ws != Status::Ok)
        return Result<GlbEmbedReport>::failure(ws);
    return report;
}

Result<GlbDetectReport> identify_glb_buffer(std::span<const std::byte> glb_bytes, std::span<const KeyEntry> registry,
                                            const HybridConfig& cfg, double family_alpha, const AnimConfig& anim_cfg) {
    if (glb_bytes.empty()) return Result<GlbDetectReport>::failure(Status::IoError);
    if (registry.empty()) return Result<GlbDetectReport>::failure(Status::InvalidConfig);
    cgltf_options options = {};
    CgltfGuard guard;
    if (cgltf_parse(&options, glb_bytes.data(), glb_bytes.size(), &guard.data) != cgltf_result_success)
        return Result<GlbDetectReport>::failure(Status::IoError);
    cgltf_data* data = guard.data;
    if (!data->bin || data->buffers_count == 0 || data->buffers[0].uri != nullptr)
        return Result<GlbDetectReport>::failure(Status::UnsupportedFormat);
    const auto* bin_base = static_cast<const uint8_t*>(data->bin);
    data->buffers[0].data = const_cast<uint8_t*>(bin_base);
    data->buffers[0].data_free_method = cgltf_data_free_method_none;

    GlbDetectReport report;
    report.meshes.reserve(data->meshes_count);

    // 1. Mesh attribution.
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        GlbMeshDetectReport dr;
        dr.mesh_index = m;
        if (data->meshes[m].name) dr.mesh_name = data->meshes[m].name;
        auto ext = extract_cgltf_mesh(data->meshes[m], &data->buffers[0], bin_base, data->bin_size);
        if (!ext.ok()) {
            dr.status = ext.status;
            report.meshes.push_back(std::move(dr));
            continue;
        }
        dr.unique_vertices = ext.value.unique_verts.size();

        // Union-Find connected-component decomposition over welded triangles:
        // a Blender Ctrl+J join fuses several objects into one mesh without
        // boolean welding, so a watermarked prop must not be scored only as
        // part of the whole (diluted) mesh. Score the FULL mesh first (essential
        // for multi-primitive assets watermarked as a block), then every
        // component that is strictly smaller than the full mesh and has at
        // least kMinComponentVertices vertices. Each subtest uses
        // subtest_alpha = family_alpha / M, giving an effective per-(submesh,
        // key) threshold of family_alpha / (M * registry.size()).
        DisjointSets dsu(ext.value.unique_verts.size());
        for (const auto& t : ext.value.tris) {
            dsu.unite(t[0], t[1]);
            dsu.unite(t[1], t[2]);
        }
        std::vector<size_t> comp_count(ext.value.unique_verts.size(), 0);
        for (size_t i = 0; i < ext.value.unique_verts.size(); ++i) ++comp_count[dsu.find(i)];

        // Deterministic order: vertex count descending, root index ascending.
        std::vector<std::pair<size_t, size_t>> components;  // (n_vertices, root)
        for (size_t r = 0; r < comp_count.size(); ++r)
            if (comp_count[r] > 0) components.emplace_back(comp_count[r], r);
        std::sort(components.begin(), components.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<size_t> kept_roots;
        for (const auto& [n, root] : components)
            if (n >= kMinComponentVertices && n < ext.value.unique_verts.size()) kept_roots.push_back(root);

        const size_t evaluated_components = 1 + kept_roots.size();
        const double subtest_alpha = family_alpha / static_cast<double>(evaluated_components);
        dr.evaluated_components = evaluated_components;

        std::map<std::string, OwnerMatch> best;
        bool any_ok = false;
        Status first_failure = Status::Ok;
        auto absorb = [&](const Result<std::vector<OwnerMatch>>& r) {
            if (!r.ok()) {
                if (first_failure == Status::Ok) first_failure = r.status;
                return;
            }
            any_ok = true;
            for (const auto& m : r.value) {
                auto it = best.find(m.author_id);
                if (it == best.end()) {
                    best.emplace(m.author_id, m);
                } else if (m.score.p_value < it->second.score.p_value) {
                    it->second = m;
                }
            }
        };

        absorb(identify_owner(MeshView{ext.value.unique_verts, ext.value.tris}, registry, cfg, subtest_alpha));
        for (const size_t root : kept_roots) {
            std::unordered_map<size_t, size_t> remap;
            std::vector<Vec3d> verts;
            verts.reserve(comp_count[root]);
            for (size_t i = 0; i < ext.value.unique_verts.size(); ++i) {
                if (dsu.find(i) != root) continue;
                remap.emplace(i, verts.size());
                verts.push_back(ext.value.unique_verts[i]);
            }
            std::vector<Tri32> tris;
            for (const auto& t : ext.value.tris) {
                if (dsu.find(t[0]) != root) continue;
                tris.push_back({static_cast<uint32_t>(remap[t[0]]), static_cast<uint32_t>(remap[t[1]]),
                                static_cast<uint32_t>(remap[t[2]])});
            }
            absorb(identify_owner(MeshView{verts, tris}, registry, cfg, subtest_alpha));
        }

        dr.matches.reserve(best.size());
        for (auto& [author_id, m] : best) dr.matches.push_back(std::move(m));
        std::sort(dr.matches.begin(), dr.matches.end(),
                  [](const OwnerMatch& x, const OwnerMatch& y) { return x.score.p_value < y.score.p_value; });
        // A component match rescues the mesh even when the full mesh fails.
        dr.status = any_ok ? Status::Ok : first_failure;
        report.meshes.push_back(std::move(dr));
    }

    // 2. Skeletal animation attribution (aggregates votes across all tracks per clip).
    report.animations.reserve(data->animations_count);
    const double anim_threshold = family_alpha / static_cast<double>(registry.size());
    for (cgltf_size a = 0; a < data->animations_count; ++a) {
        GlbAnimDetectReport adr;
        adr.animation_index = a;
        if (data->animations[a].name) adr.animation_name = data->animations[a].name;
        // At detection time, include all rotation tracks (bone names may have been renamed).
        std::unordered_set<const cgltf_accessor*> seen;
        size_t skipped = 0;
        auto tracks =
            extract_rotation_tracks(data->animations[a], &data->buffers[0], bin_base, data->bin_size, anim_cfg,
                                    /*exclude_ik=*/false, seen, skipped);
        adr.evaluated_tracks = tracks.size();
        if (tracks.empty()) {
            adr.status = Status::TooFewVertices;
            report.animations.push_back(std::move(adr));
            continue;
        }
        adr.matches.reserve(registry.size());
        for (const auto& entry : registry) {
            // Per-pair aggregation across tracks, then one-sample Student's t over
            // the P independent frequency pairs (avoids the multi-bone lock variance).
            std::vector<AnimTrackVotes> votes;
            votes.reserve(tracks.size());
            for (const auto& tr : tracks) {
                auto sc = score_rotation_track(tr.timestamps, tr.rotations, entry.secret_key, anim_cfg);
                if (sc.ok()) votes.push_back(sc.value);
            }
            GlbAnimMatch am;
            am.author_id = std::string(entry.author_id);
            auto cs = score_animation_clip(votes);
            if (cs.ok() && cs.value.active_pairs >= 4) {
                am.active_pairs = cs.value.active_pairs;
                am.z_score = cs.value.z_equiv;
                am.p_value = cs.value.p_value;
                am.matched = (am.p_value < anim_threshold);
            }
            adr.matches.push_back(std::move(am));
        }
        std::sort(adr.matches.begin(), adr.matches.end(),
                  [](const GlbAnimMatch& x, const GlbAnimMatch& y) { return x.p_value < y.p_value; });
        adr.status = Status::Ok;
        report.animations.push_back(std::move(adr));
    }
    return Result<GlbDetectReport>::success(std::move(report));
}

Result<GlbDetectReport> identify_glb_file(const std::filesystem::path& input_path, std::span<const KeyEntry> registry,
                                          const HybridConfig& cfg, double family_alpha, const AnimConfig& anim_cfg) {
    auto bytes = read_file_bytes(input_path);
    if (!bytes.ok()) return Result<GlbDetectReport>::failure(bytes.status);
    return identify_glb_buffer(bytes.value, registry, cfg, family_alpha, anim_cfg);
}

}  // namespace submark