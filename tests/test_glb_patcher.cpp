// SPDX-License-Identifier: MIT
// submark tests — GLB patcher: in-place patching, detection, and error handling.

#include <catch2/catch_test_macros.hpp>
#include <submark/glb_patcher.hpp>
#include <submark/hybrid.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using submark::AnimConfig;
using submark::GlbPatchOptions;
using submark::HybridConfig;
using submark::KeyEntry;
using submark::Quatd;
using submark::Status;
using submark::Tri32;
using submark::Vec3d;

namespace {

std::span<const std::byte> as_bytes(std::string_view s) noexcept {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

void append_u32_le(std::vector<std::byte>& dst, uint32_t v) {
    for (int i = 0; i < 4; ++i) dst.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFU));
}

void append_f32_le(std::vector<std::byte>& dst, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u32_le(dst, bits);
}

float read_f32_le(std::span<const std::byte> src, size_t offset) noexcept {
    uint32_t bits = 0;
    for (size_t i = 0; i < 4; ++i) bits |= static_cast<uint32_t>(static_cast<uint8_t>(src[offset + i])) << (8 * i);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

Vec3d normalize_v3(Vec3d v) noexcept {
    double n = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return {v.x / n, v.y / n, v.z / n};
}

Vec3d cross_v3(Vec3d a, Vec3d b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vec3d sub_v3(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

double dot_v3(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

Quatd q_norm(Quatd q) noexcept {
    double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

Quatd q_mul(Quatd a, Quatd b) noexcept {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

Quatd exp_vec(double wx, double wy, double wz) noexcept {
    double th = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (th < 1e-12) return {1.0, 0.0, 0.0, 0.0};
    double s = std::sin(0.5 * th) / th;
    return q_norm({std::cos(0.5 * th), wx * s, wy * s, wz * s});
}

std::pair<std::vector<Vec3d>, std::vector<Tri32>> make_closed_mesh(int subdivisions) {
    const double phi = (1.0 + std::sqrt(5.0)) * 0.5;
    std::vector<Vec3d> v = {
        {-1, phi, 0},  {1, phi, 0},  {-1, -phi, 0}, {1, -phi, 0}, {0, -1, phi},  {0, 1, phi},
        {0, -1, -phi}, {0, 1, -phi}, {phi, 0, -1},  {phi, 0, 1},  {-phi, 0, -1}, {-phi, 0, 1},
    };
    for (auto& p : v) p = normalize_v3(p);
    std::vector<Tri32> f = {
        {0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1},
    };
    for (auto& t : f) {
        Vec3d n = cross_v3(sub_v3(v[t[1]], v[t[0]]), sub_v3(v[t[2]], v[t[0]]));
        if (dot_v3(n, v[t[0]]) < 0.0) std::swap(t[1], t[2]);
    }
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> cache;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            if (a > b) std::swap(a, b);
            auto it = cache.find({a, b});
            if (it != cache.end()) return it->second;
            auto idx = static_cast<uint32_t>(v.size());
            v.push_back(normalize_v3({v[a].x + v[b].x, v[a].y + v[b].y, v[a].z + v[b].z}));
            cache[{a, b}] = idx;
            return idx;
        };
        std::vector<Tri32> nf;
        nf.reserve(f.size() * 4);
        for (const auto& t : f) {
            uint32_t a = midpoint(t[0], t[1]);
            uint32_t b = midpoint(t[1], t[2]);
            uint32_t c = midpoint(t[2], t[0]);
            nf.push_back({t[0], a, c});
            nf.push_back({a, t[1], b});
            nf.push_back({c, b, t[2]});
            nf.push_back({a, b, c});
        }
        f = std::move(nf);
    }
    for (auto& p : v) {
        double r = 1.0 + 0.35 * std::sin(2.0 * p.x + 0.5) * std::cos(2.0 * p.y) + 0.25 * std::cos(3.0 * p.z - p.x) +
                   0.18 * (p.x * p.y + 0.6 * p.z * p.z) + 0.12 * std::sin(5.0 * p.y + 3.0 * p.x);
        p = {p.x * r * 1.4, p.y * r * 0.9, p.z * r * 1.15};
    }
    return {std::move(v), std::move(f)};
}

std::vector<Quatd> make_bone_rotations(int num_frames, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_phase(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_amp(0.6, 1.4);
    constexpr int kHarmonics = 28;
    double amp[kHarmonics][3]{};
    double phase[kHarmonics][3]{};
    for (int k = 1; k < kHarmonics; ++k) {
        double base = 0.26 / std::pow(static_cast<double>(k), 1.15);
        for (int c = 0; c < 3; ++c) {
            amp[k][c] = base * u_amp(rng);
            phase[k][c] = u_phase(rng);
        }
    }
    Quatd base = q_norm({0.95, 0.15, -0.22, 0.16});
    std::vector<Quatd> rots(static_cast<size_t>(num_frames));
    for (int i = 0; i < num_frames; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(num_frames - 1);
        double w[3] = {0.0, 0.0, 0.0};
        for (int k = 1; k < kHarmonics; ++k) {
            double ang = std::numbers::pi * static_cast<double>(k) * u;
            for (int c = 0; c < 3; ++c) w[c] += amp[k][c] * std::cos(ang + phase[k][c]);
        }
        rots[static_cast<size_t>(i)] = q_mul(base, exp_vec(w[0], w[1], w[2]));
    }
    return rots;
}

// Wraps a JSON string and binary payload into a valid glTF 2.0 .glb container.
std::pair<std::vector<std::byte>, size_t> pack_glb(std::string json_text, std::vector<std::byte> bin_payload) {
    while ((json_text.size() % 4) != 0) json_text.push_back(' ');
    while ((bin_payload.size() % 4) != 0) bin_payload.push_back(std::byte{0});
    const uint32_t json_len = static_cast<uint32_t>(json_text.size());
    const uint32_t bin_len = static_cast<uint32_t>(bin_payload.size());
    const uint32_t total_len = 12U + 8U + json_len + 8U + bin_len;
    std::vector<std::byte> glb;
    glb.reserve(total_len);
    // 12-byte GLB header: "glTF", version 2, total_len
    append_u32_le(glb, 0x46546C67U);
    append_u32_le(glb, 2U);
    append_u32_le(glb, total_len);
    // Chunk 0: JSON
    append_u32_le(glb, json_len);
    append_u32_le(glb, 0x4E4F534AU);
    for (char c : json_text) glb.push_back(static_cast<std::byte>(c));
    const size_t json_chunk_end = glb.size();
    // Chunk 1: BIN
    append_u32_le(glb, bin_len);
    append_u32_le(glb, 0x004E4942U);
    glb.insert(glb.end(), bin_payload.begin(), bin_payload.end());
    return {std::move(glb), json_chunk_end};
}

struct BuiltGlb {
    std::vector<std::byte> bytes;
    size_t json_chunk_end = 0;   // Byte offset immediately after JSON chunk (header + JSON)
    size_t pos_file_offset = 0;  // File offset of POSITION float32 array in BIN chunk
    size_t pos_vertex_count = 0;
    float pos_min[3]{};
    float pos_max[3]{};
    size_t spine_rot_file_offset = 0;
    size_t ik_rot_file_offset = 0;
    size_t rot_byte_len = 0;
};

BuiltGlb build_synthetic_rigged_glb(int subdivisions = 4, int anim_frames = 120) {
    auto [verts, tris] = make_closed_mesh(subdivisions);
    constexpr int kBoneCount = 5;
    static constexpr std::array<const char*, kBoneCount> kBoneNames = {
        "spine_01", "chest", "neck", "head", "mixamorig:LeftFoot",
    };
    std::vector<std::byte> bin;
    BuiltGlb out;
    out.pos_vertex_count = verts.size();
    // BufferView 0: POSITION (float32 VEC3)
    const size_t pos_bv_off = bin.size();
    out.pos_min[0] = out.pos_min[1] = out.pos_min[2] = std::numeric_limits<float>::max();
    out.pos_max[0] = out.pos_max[1] = out.pos_max[2] = std::numeric_limits<float>::lowest();
    for (const auto& v : verts) {
        const float f[3] = {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
        for (int c = 0; c < 3; ++c) {
            out.pos_min[c] = std::min(out.pos_min[c], f[c]);
            out.pos_max[c] = std::max(out.pos_max[c], f[c]);
            append_f32_le(bin, f[c]);
        }
    }
    const size_t pos_bv_len = bin.size() - pos_bv_off;
    // BufferView 1: INDICES (uint32 SCALAR)
    const size_t idx_bv_off = bin.size();
    for (const auto& t : tris) {
        append_u32_le(bin, t[0]);
        append_u32_le(bin, t[1]);
        append_u32_le(bin, t[2]);
    }
    const size_t idx_bv_len = bin.size() - idx_bv_off;
    // BufferView 2: Animation timestamps (float32 SCALAR)
    const size_t time_bv_off = bin.size();
    const float duration = 2.0f;
    for (int i = 0; i < anim_frames; ++i) {
        float t = duration * static_cast<float>(i) / static_cast<float>(anim_frames - 1);
        append_f32_le(bin, t);
    }
    const size_t time_bv_len = bin.size() - time_bv_off;
    // BufferViews 3..7: Rotation tracks (glTF VEC4 float32 in [x, y, z, w] order)
    std::array<size_t, kBoneCount> rot_bv_off{};
    const size_t rot_bv_len = static_cast<size_t>(anim_frames) * 4 * sizeof(float);
    for (int b = 0; b < kBoneCount; ++b) {
        rot_bv_off[static_cast<size_t>(b)] = bin.size();
        auto rots = make_bone_rotations(anim_frames, 7000ULL + static_cast<uint64_t>(b));
        for (const auto& q : rots) {
            append_f32_le(bin, static_cast<float>(q.x));
            append_f32_le(bin, static_cast<float>(q.y));
            append_f32_le(bin, static_cast<float>(q.z));
            append_f32_le(bin, static_cast<float>(q.w));
        }
    }
    const size_t unpadded_bin_len = bin.size();
    std::ostringstream j;
    j.imbue(std::locale::classic());
    j << std::setprecision(9);
    j << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1,2,3,4,5]}],)";
    j << R"("nodes":[{"name":"HeroNode","mesh":0})";
    for (int b = 0; b < kBoneCount; ++b) j << R"(, {"name":")" << kBoneNames[static_cast<size_t>(b)] << R"("})";
    j << "],";
    j << R"("buffers": [{"byteLength":)" << unpadded_bin_len << "}],";
    j << R"("bufferViews":[)"
      << R"({"buffer":0,"byteOffset":)" << pos_bv_off << R"(,"byteLength":)" << pos_bv_len << R"(,"target":34962},)"
      << R"({"buffer":0,"byteOffset":)" << idx_bv_off << R"(,"byteLength":)" << idx_bv_len << R"(,"target":34963},)"
      << R"({"buffer":0,"byteOffset":)" << time_bv_off << R"(,"byteLength":)" << time_bv_len << "}";
    for (int b = 0; b < kBoneCount; ++b)
        j << R"(, {"buffer":0,"byteOffset":)" << rot_bv_off[static_cast<size_t>(b)] << R"(,"byteLength":)" << rot_bv_len
          << "}";
    j << "],";
    j << R"("accessors":[)"
      << R"({"bufferView":0,"componentType":5126,"count":)" << verts.size() << R"(,"type":"VEC3","min":[)"
      << out.pos_min[0] << "," << out.pos_min[1] << "," << out.pos_min[2] << R"("],"max":[)" << out.pos_max[0] << ","
      << out.pos_max[1] << "," << out.pos_max[2] << "]}, "
      << R"({"bufferView":1,"componentType":5125,"count":)" << (tris.size() * 3) << R"(,"type":"SCALAR"},)"
      << R"({"bufferView":2,"componentType":5126,"count":)" << anim_frames << R"(,"type":"SCALAR","min":[0.0],"max":[)"
      << duration << "]}";
    for (int b = 0; b < kBoneCount; ++b)
        j << R"(,{"bufferView":)" << (3 + b) << R"(,"componentType":5126,"count":)" << anim_frames
          << R"(,"type":"VEC4"})";
    j << "],";
    j << R"("meshes":[{"name":"HeroBody","primitives":[{"attributes": {"POSITION":0},"indices":1,"mode":4}]}],)";
    j << R"("animations":[{"name":"WalkCycle","samplers":[)";
    for (int b = 0; b < kBoneCount; ++b) {
        if (b > 0) j << ",";
        j << R"({"input":2,"interpolation":"LINEAR","output":)" << (3 + b) << "}";
    }
    j << R"(],"channels":[)";
    for (int b = 0; b < kBoneCount; ++b) {
        if (b > 0) j << ",";
        j << R"({"sampler":)" << b << R"(,"target":{"node":)" << (1 + b) << R"(,"path":"rotation"}})";
    }
    j << "]}]}";
    auto [glb_bytes, json_end] = pack_glb(j.str(), std::move(bin));
    const size_t bin_data_file_offset = json_end + 8;  // 8-byte BIN chunk header
    out.bytes = std::move(glb_bytes);
    out.json_chunk_end = json_end;
    out.pos_file_offset = bin_data_file_offset + pos_bv_off;
    out.spine_rot_file_offset = bin_data_file_offset + rot_bv_off[0];
    out.ik_rot_file_offset = bin_data_file_offset + rot_bv_off[kBoneCount - 1];
    out.rot_byte_len = rot_bv_len;
    return out;
}

// Builds a single-mesh GLB that simulates a Blender Ctrl+J join: a (optionally
// watermarked) prop fused with a large unwatermarked decor object into one
// buffer, with vertex permutation and winding flip applied at export.
struct CtrlJScene {
    std::vector<std::byte> glb;
    std::vector<Vec3d> merged_verts;   ///< Pre-permutation merged vertices (for detect_hybrid).
    std::vector<Tri32> merged_tris;    ///< Pre-permutation merged triangles.
};

CtrlJScene build_ctrlj_scene(bool watermark_prop) {
    auto [prop_v, prop_t] = make_closed_mesh(/*subdivisions=*/4);  // 2562 verts
    if (watermark_prop) {
        HybridConfig cfg{};
        cfg.enable_spectral = false;
        std::vector<Vec3d> wm(prop_v.size());
        auto res = submark::embed_hybrid(submark::MeshView{prop_v, prop_t}, as_bytes("ctrlj_owner_key"), cfg, wm);
        REQUIRE(res.ok());
        prop_v = std::move(wm);
    }
    // Affine transform + mirror (x-flip) applied to the prop.
    for (auto& p : prop_v) p = Vec3d{-1.2 * p.x + 0.3, 0.8 * p.y - 0.2, 1.5 * p.z + 0.1};
    auto [decor_v, decor_t] = make_closed_mesh(/*subdivisions=*/4);
    for (auto& p : decor_v) p = Vec3d{3.0 * p.x + 40.0, 3.0 * p.y, 3.0 * p.z};  // large decor far from the prop

    std::vector<Vec3d> verts;
    std::vector<Tri32> tris;
    const uint32_t prop_base = static_cast<uint32_t>(verts.size());
    verts.insert(verts.end(), prop_v.begin(), prop_v.end());
    for (const auto& t : prop_t)
        tris.push_back({t[0] + prop_base, t[1] + prop_base, t[2] + prop_base});
    const uint32_t decor_base = static_cast<uint32_t>(verts.size());
    verts.insert(verts.end(), decor_v.begin(), decor_v.end());
    for (const auto& t : decor_t)
        tris.push_back({t[0] + decor_base, t[1] + decor_base, t[2] + decor_base});

    // Vertex permutation + winding flip at export (Blender join artifacts).
    // perm[old] = new position; shuffled[new] = verts[old]; remap[old] = new.
    std::mt19937 rng(0xC771B);  // deterministic shuffle
    std::vector<uint32_t> perm(verts.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<Vec3d> shuffled(verts.size());
    std::vector<uint32_t> remap(verts.size());
    for (size_t old = 0; old < verts.size(); ++old) {
        shuffled[static_cast<size_t>(perm[old])] = verts[old];
        remap[old] = perm[static_cast<size_t>(old)];
    }
    // Keep the pre-permutation merged mesh for direct detect_hybrid checks.
    std::vector<Vec3d> merged_verts = verts;
    std::vector<Tri32> merged_tris = tris;
    for (auto& t : tris) {
        uint32_t a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
        t = {a, c, b};  // flipped winding through the permutation
    }

    std::vector<std::byte> bin;
    bin.reserve(verts.size() * 12 + tris.size() * 12);
    for (const auto& p : shuffled) {
        append_f32_le(bin, static_cast<float>(p.x));
        append_f32_le(bin, static_cast<float>(p.y));
        append_f32_le(bin, static_cast<float>(p.z));
    }
    for (const auto& t : tris) {
        append_u32_le(bin, t[0]);
        append_u32_le(bin, t[1]);
        append_u32_le(bin, t[2]);
    }
    size_t bin_len = bin.size();
    while ((bin_len % 4) != 0) ++bin_len;  // pack_glb pads to 4 bytes; JSON must match
    std::string json = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":)" + std::to_string(bin_len) +
                       R"(}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
                       std::to_string(verts.size() * 12) + R"(},{"buffer":0,"byteOffset":)" +
                       std::to_string(verts.size() * 12) + R"(,"byteLength":)" + std::to_string(tris.size() * 12) +
                       R"(}],"accessors":[{"bufferView":0,"byteOffset":0,"componentType":5126,"count":)" +
                       std::to_string(verts.size()) + R"(,"type":"VEC3"},{"bufferView":1,"byteOffset":0,)" +
                       R"("componentType":5125,"count":)" + std::to_string(tris.size() * 3) +
                       R"(,"type":"SCALAR"}],"meshes":[{"name":"CtrlJScene","primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":4}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0})";
    CtrlJScene scene;
    scene.merged_verts = std::move(merged_verts);
    scene.merged_tris = std::move(merged_tris);
    auto [glb, _] = pack_glb(json, std::move(bin));
    scene.glb = std::move(glb);
    return scene;
}

}  // namespace

// Blender Ctrl+J resistance: a watermarked prop joined with a large
// unwatermarked decor must still be attributed through the Union-Find
// component decomposition, with Bonferroni-corrected thresholds.
TEST_CASE("Union-Find Ctrl+J join: full-mesh dilution is rescued by component submeshes", "[glb][ctrlj]") {
    std::vector<std::string> authors;
    std::vector<std::string> keys;
    authors.push_back("owner");
    keys.push_back("ctrlj_owner_key");
    for (int i = 0; i < 19; ++i) {
        authors.push_back("decoy_" + std::to_string(i));
        keys.push_back("ctrlj_decoy_key_" + std::to_string(i));
    }
    std::vector<KeyEntry> registry;
    for (size_t i = 0; i < authors.size(); ++i) registry.push_back({authors[i], as_bytes(keys[i])});
    HybridConfig cfg{};
    cfg.enable_spectral = false;
    constexpr double family_alpha = 1e-4;

    SECTION("Watermarked prop joined with large decor is still attributed") {
        CtrlJScene scene = build_ctrlj_scene(/*watermark_prop=*/true);
        // (a) Blind detection on the merged mesh alone fails: the decor dilutes
        // the prop signal below the acceptance threshold.
        auto whole = submark::detect_hybrid(submark::MeshView{scene.merged_verts, scene.merged_tris},
                                            as_bytes(keys[0]), cfg);
        REQUIRE(whole.ok());
        CHECK(whole.value.radial_t < 4.0);
        CHECK_FALSE(whole.value.p_value < family_alpha / registry.size());
        // (b) Attribution via Union-Find components succeeds.
        auto det = submark::identify_glb_buffer(scene.glb, registry, cfg, family_alpha);
        REQUIRE(det.ok());
        REQUIRE(det.value.meshes.size() == 1);
        CHECK(det.value.meshes[0].unique_vertices == 5124);  // 2562 prop + 2562 decor, no welding across
        CHECK(det.value.meshes[0].evaluated_components == 3);  // full mesh + 2 components
        REQUIRE_FALSE(det.value.meshes[0].matches.empty());
        CHECK(det.value.meshes[0].matches[0].author_id == "owner");
        CHECK(det.value.meshes[0].matches[0].matched);
        CHECK(det.value.meshes[0].matches[0].score.p_value < family_alpha / (3.0 * 20.0));
        for (size_t i = 1; i < det.value.meshes[0].matches.size(); ++i)
            CHECK_FALSE(det.value.meshes[0].matches[i].matched);
    }

    SECTION("Unwatermarked Ctrl+J scene produces zero false positives") {
        CtrlJScene scene = build_ctrlj_scene(/*watermark_prop=*/false);
        auto det = submark::identify_glb_buffer(scene.glb, registry, cfg, family_alpha);
        REQUIRE(det.ok());
        REQUIRE(det.value.meshes.size() == 1);
        CHECK(det.value.meshes[0].unique_vertices == 5124);
        CHECK(det.value.meshes[0].evaluated_components == 3);
        for (const auto& m : det.value.meshes[0].matches) CHECK_FALSE(m.matched);
    }
}

TEST_CASE("GLB in-place patching preserves JSON chunk, IK bone bytes, and accessor bounds", "[glb]") {
    BuiltGlb built = build_synthetic_rigged_glb(/*subdivisions=*/4, /*anim_frames=*/120);
    const std::vector<std::byte> original = built.bytes;
    std::vector<std::byte> patched = built.bytes;
    std::vector<std::string> authors;
    std::vector<std::string> keys;
    for (int i = 0; i < 10; ++i) {
        authors.push_back("studio_" + std::to_string(i));
        keys.push_back("glb_secret_key_" + std::to_string(i));
    }
    std::vector<KeyEntry> registry;
    for (size_t i = 0; i < authors.size(); ++i) registry.push_back({authors[i], as_bytes(keys[i])});
    GlbPatchOptions opts{};
    opts.watermark.enable_spectral = false;  // Keep CI fast; hybrid spectral covered below.
    opts.clamp_to_accessor_bounds = true;
    opts.embed_animations = true;
    opts.exclude_ik_bones = true;
    auto embed_res = submark::embed_glb_buffer(patched, as_bytes(keys[3]), opts);
    REQUIRE(embed_res.ok());
    CHECK(embed_res.value.patched_mesh_count == 1);
    CHECK(embed_res.value.patched_track_count == 4);
    REQUIRE(embed_res.value.meshes.size() == 1);
    CHECK(embed_res.value.meshes[0].mesh_name == "HeroBody");
    CHECK(embed_res.value.meshes[0].status == Status::Ok);
    REQUIRE(embed_res.value.animations.size() == 1);
    CHECK(embed_res.value.animations[0].animation_name == "WalkCycle");
    CHECK(embed_res.value.animations[0].patched_tracks == 4);
    CHECK(embed_res.value.animations[0].skipped_tracks == 1);
    // 1. Total length, 12-byte GLB header, and entire JSON chunk must be
    //    bit-for-bit identical.
    REQUIRE(patched.size() == original.size());
    CHECK(std::memcmp(original.data(), patched.data(), built.json_chunk_end) == 0);
    // 2. Excluded IK bone (mixamorig:LeftFoot) must remain bit-for-bit untouched.
    CHECK(std::memcmp(original.data() + built.ik_rot_file_offset, patched.data() + built.ik_rot_file_offset,
                      built.rot_byte_len) == 0);
    // 3. Eligible upper-body bone (spine_01) must have been modified in place.
    CHECK(std::memcmp(original.data() + built.spine_rot_file_offset, patched.data() + built.spine_rot_file_offset,
                      built.rot_byte_len) != 0);
    // 4. Every patched POSITION float32 must respect the JSON accessor [min, max] bounds.
    for (size_t i = 0; i < built.pos_vertex_count; ++i) {
        size_t off = built.pos_file_offset + i * 12;
        for (int c = 0; c < 3; ++c) {
            float val = read_f32_le(patched, off + static_cast<size_t>(c) * 4);
            CHECK(val >= built.pos_min[c]);
            CHECK(val <= built.pos_max[c]);
        }
    }
    // 5. Blind identification on the patched GLB must attribute both mesh and
    //    animation to studio_3.
    auto det = submark::identify_glb_buffer(patched, registry, opts.watermark, 1e-4, opts.animation);
    REQUIRE(det.ok());
    REQUIRE(det.value.meshes.size() == 1);
    REQUIRE(det.value.meshes[0].status == Status::Ok);
    CHECK(det.value.meshes[0].matches[0].author_id == "studio_3");
    CHECK(det.value.meshes[0].matches[0].matched);
    for (size_t i = 1; i < det.value.meshes[0].matches.size(); ++i) CHECK_FALSE(det.value.meshes[0].matches[i].matched);
    REQUIRE(det.value.animations.size() == 1);
    REQUIRE(det.value.animations[0].status == Status::Ok);
    CHECK(det.value.animations[0].evaluated_tracks == 5);  // Includes renamed/all tracks at detection
    CHECK(det.value.animations[0].matches[0].author_id == "studio_3");
    CHECK(det.value.animations[0].matches[0].matched);
    CHECK(det.value.animations[0].matches[0].z_score > 5.0);
    for (size_t i = 1; i < det.value.animations[0].matches.size(); ++i)
        CHECK_FALSE(det.value.animations[0].matches[i].matched);
    // 6. Unwatermarked GLB must produce zero false matches.
    auto det_clean = submark::identify_glb_buffer(original, registry, opts.watermark, 1e-4, opts.animation);
    REQUIRE(det_clean.ok());
    for (const auto& m : det_clean.value.meshes[0].matches) CHECK_FALSE(m.matched);
    for (const auto& m : det_clean.value.animations[0].matches) CHECK_FALSE(m.matched);
}

// Experimental opt-in channel: the spectral LBO embedding requires a
// fixed-point LBO solver (detector-in-the-loop) to stay stable across
// re-whitening passes. Kept compiled and runnable on demand, hidden from
// the default test run.
// v0.2: requires fixed-point LBO solver.
TEST_CASE("GLB hybrid spectral+radial patching preserves JSON chunk and detects cleanly",
          "[.experimental][glb][spectral]") {
    BuiltGlb built = build_synthetic_rigged_glb(/*subdivisions=*/3, /*anim_frames=*/64);
    const std::vector<std::byte> original = built.bytes;
    std::vector<std::byte> patched = built.bytes;
    const std::string key = "hybrid_glb_key";
    const std::string wrong = "hybrid_wrong_key";
    std::array<KeyEntry, 2> registry{{{"owner", as_bytes(key)}, {"other", as_bytes(wrong)}}};
    GlbPatchOptions opts{};
    opts.watermark.enable_spectral = true;
    opts.embed_animations = false;
    auto emb = submark::embed_glb_buffer(patched, as_bytes(key), opts);
    REQUIRE(emb.ok());
    CHECK(emb.value.patched_mesh_count == 1);
    CHECK(emb.value.meshes[0].stats.active_spectral_pairs >= 4);
    CHECK(std::memcmp(original.data(), patched.data(), built.json_chunk_end) == 0);
    // Force spectral path at detection by raising radial_fast_accept_t above any radial score.
    HybridConfig det_cfg = opts.watermark;
    det_cfg.radial_fast_accept_t = 1e9;
    auto det = submark::identify_glb_buffer(patched, registry, det_cfg, 1e-4);
    REQUIRE(det.ok());
    CHECK(det.value.meshes[0].matches[0].author_id == "owner");
    CHECK(det.value.meshes[0].matches[0].matched);
    CHECK(det.value.meshes[0].matches[0].score.spectral_z > 3.0);
}

TEST_CASE("GLB patcher rejects corrupted containers, empty keys, and unsupported encodings", "[glb][errors]") {
    const std::string key = "error_check_key";
    SECTION("Empty buffer") {
        std::vector<std::byte> empty;
        CHECK(submark::embed_glb_buffer(empty, as_bytes(key)).status == Status::IoError);
    }
    SECTION("Corrupted magic header") {
        std::vector<std::byte> junk(64, std::byte{0x42});
        CHECK(submark::embed_glb_buffer(junk, as_bytes(key)).status == Status::IoError);
    }
    SECTION("Empty secret key") {
        BuiltGlb built = build_synthetic_rigged_glb(/*subdivisions=*/3, /*anim_frames=*/32);
        CHECK(submark::embed_glb_buffer(built.bytes, {}).status == Status::InvalidConfig);
    }
    SECTION("External buffer URI is rejected as UnsupportedFormat") {
        std::string json = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":16,"uri":"ext.bin"}]})";
        auto [glb, _] = pack_glb(json, std::vector<std::byte>(16, std::byte{0}));
        CHECK(submark::embed_glb_buffer(glb, as_bytes(key)).status == Status::UnsupportedFormat);
    }
    SECTION("Non-float32 quantized POSITION accessor is skipped with UnsupportedFormat") {
        std::string json = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":24}],)"
                           R"("bufferViews": [{"buffer":0,"byteOffset":0,"byteLength":24}],)"
                           R"("accessors": [{"bufferView":0,"componentType":5122,"count":3,"type":"VEC3"}],)"
                           R"("meshes": [{"name":"Quantized","primitives":[{"attributes":{"POSITION":0},"mode":4}]}]})";
        auto [glb, _] = pack_glb(json, std::vector<std::byte>(24, std::byte{0}));
        auto res = submark::embed_glb_buffer(glb, as_bytes(key));
        REQUIRE(res.ok());
        CHECK(res.value.patched_mesh_count == 0);
        REQUIRE(res.value.meshes.size() == 1);
        CHECK(res.value.meshes[0].status == Status::UnsupportedFormat);
    }
}
