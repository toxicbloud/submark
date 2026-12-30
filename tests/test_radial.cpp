// SPDX-License-Identifier: MIT
// submark tests — radial channel: round-trip, invariances, calibration, registry, errors.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <submark/hybrid.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using submark::HybridConfig;
using submark::KeyEntry;
using submark::MeshView;
using submark::RadialConfig;
using submark::Status;
using submark::Tri32;
using submark::Vec3d;
using submark::WhiteningMode;

namespace {

struct OwnedMesh {
    std::vector<Vec3d> verts;
    std::vector<Tri32> tris;

    [[nodiscard]] MeshView view() const noexcept { return {verts, tris}; }
};

struct Mat3 {
    double m[3][3]{};

    [[nodiscard]] Vec3d apply(const Vec3d& v) const noexcept {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }

    [[nodiscard]] double det() const noexcept {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }
};

Mat3 mul(const Mat3& A, const Mat3& B) noexcept {
    Mat3 C{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) C.m[i][j] += A.m[i][k] * B.m[k][j];
    return C;
}

Mat3 rotation_matrix(Vec3d axis, double angle) noexcept {
    double n = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    double x = axis.x / n, y = axis.y / n, z = axis.z / n;
    double c = std::cos(angle), s = std::sin(angle), t = 1.0 - c;
    return {{
        {t * x * x + c, t * x * y - s * z, t * x * z + s * y},
        {t * x * y + s * z, t * y * y + c, t * y * z - s * x},
        {t * x * z - s * y, t * y * z + s * x, t * z * z + c},
    }};
}

Vec3d sub(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

Vec3d cross(Vec3d a, Vec3d b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

double dot(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3d normalize(Vec3d v) noexcept {
    double n = std::sqrt(dot(v, v));
    return {v.x / n, v.y / n, v.z / n};
}

std::span<const std::byte> as_bytes(std::string_view s) noexcept {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

// Closed watertight organic mesh: 4 icosphere subdivisions -> 2,562 verts, 5,120 tris.
OwnedMesh make_test_mesh(int subdivisions = 4) {
    const double phi = (1.0 + std::sqrt(5.0)) * 0.5;
    std::vector<Vec3d> v = {
        {-1, phi, 0},  {1, phi, 0},  {-1, -phi, 0}, {1, -phi, 0}, {0, -1, phi},  {0, 1, phi},
        {0, -1, -phi}, {0, 1, -phi}, {phi, 0, -1},  {phi, 0, 1},  {-phi, 0, -1}, {-phi, 0, 1},
    };
    for (auto& p : v) p = normalize(p);
    std::vector<Tri32> f = {
        {0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1},
    };
    for (auto& t : f) {
        Vec3d n = cross(sub(v[t[1]], v[t[0]]), sub(v[t[2]], v[t[0]]));
        if (dot(n, v[t[0]]) < 0.0) std::swap(t[1], t[2]);
    }
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> cache;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            if (a > b) std::swap(a, b);
            auto it = cache.find({a, b});
            if (it != cache.end()) return it->second;
            auto idx = static_cast<uint32_t>(v.size());
            v.push_back(normalize({v[a].x + v[b].x, v[a].y + v[b].y, v[a].z + v[b].z}));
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

OwnedMesh subdivide_half_x(const OwnedMesh& in) {
    OwnedMesh out = in;
    double mean_x = 0.0;
    for (const auto& p : in.verts) mean_x += p.x;
    mean_x /= static_cast<double>(in.verts.size());
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> cache;
    auto midpoint = [&](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        auto it = cache.find({a, b});
        if (it != cache.end()) return it->second;
        auto idx = static_cast<uint32_t>(out.verts.size());
        out.verts.push_back({0.5 * (out.verts[a].x + out.verts[b].x), 0.5 * (out.verts[a].y + out.verts[b].y),
                             0.5 * (out.verts[a].z + out.verts[b].z)});
        cache[{a, b}] = idx;
        return idx;
    };
    std::vector<Tri32> next_tris;
    next_tris.reserve(in.tris.size() * 2);
    for (const auto& t : in.tris) {
        double cx = (in.verts[t[0]].x + in.verts[t[1]].x + in.verts[t[2]].x) / 3.0;
        if (cx > mean_x) {
            uint32_t m01 = midpoint(t[0], t[1]);
            uint32_t m12 = midpoint(t[1], t[2]);
            uint32_t m20 = midpoint(t[2], t[0]);
            next_tris.push_back({t[0], m01, m20});
            next_tris.push_back({m01, t[1], m12});
            next_tris.push_back({m20, m12, t[2]});
            next_tris.push_back({m01, m12, m20});
        } else {
            next_tris.push_back(t);
        }
    }
    out.tris = std::move(next_tris);
    return out;
}

}  // namespace

TEST_CASE("Radial embed/detect round-trip and in-place aliasing", "[radial]") {
    OwnedMesh orig = make_test_mesh();
    RadialConfig cfg{};
    const std::string_view key = "studio_primary_secret_2026";

    OwnedMesh wm = orig;
    auto embed_res = submark::embed_radial(orig.view(), as_bytes(key), cfg, wm.verts);
    REQUIRE(embed_res.ok());
    CHECK(embed_res.value.whitening_mode == WhiteningMode::Volumetric);
    CHECK(embed_res.value.rms_displacement_rel < 2e-3);
    CHECK(embed_res.value.max_displacement_rel < 1e-2);

    // Verify in-place aliasing produces identical vertices.
    OwnedMesh wm_inplace = orig;
    auto alias_res = submark::embed_radial(wm_inplace.view(), as_bytes(key), cfg, wm_inplace.verts);
    REQUIRE(alias_res.ok());
    for (size_t i = 0; i < wm.verts.size(); ++i) {
        CHECK_THAT(wm_inplace.verts[i].x, Catch::Matchers::WithinAbs(wm.verts[i].x, 1e-12));
        CHECK_THAT(wm_inplace.verts[i].y, Catch::Matchers::WithinAbs(wm.verts[i].y, 1e-12));
        CHECK_THAT(wm_inplace.verts[i].z, Catch::Matchers::WithinAbs(wm.verts[i].z, 1e-12));
    }

    auto det = submark::detect_radial(wm.view(), as_bytes(key), cfg);
    REQUIRE(det.ok());
    CHECK(det.value.whitening_mode == WhiteningMode::Volumetric);
    CHECK(det.value.radial_t > 8.0);
    CHECK(det.value.p_value < 1e-8);
}

TEST_CASE("Radial channel is invariant to invertible affine transforms and reflections", "[radial][affine]") {
    OwnedMesh orig = make_test_mesh();
    RadialConfig cfg{};
    const std::string_view key = "affine_invariance_key";

    OwnedMesh wm = orig;
    REQUIRE(submark::embed_radial(orig.view(), as_bytes(key), cfg, wm.verts).ok());
    auto baseline = submark::detect_radial(wm.view(), as_bytes(key), cfg);
    REQUIRE(baseline.ok());

    std::mt19937_64 rng(20261229ULL);
    std::uniform_real_distribution<double> u_angle(0.0, 6.283185307179586);
    std::uniform_real_distribution<double> u_axis(-1.0, 1.0);
    std::uniform_real_distribution<double> u_scale(0.35, 3.5);
    std::uniform_real_distribution<double> u_shear(-0.45, 0.45);
    std::uniform_real_distribution<double> u_trans(-250.0, 250.0);
    for (int trial = 0; trial < 20; ++trial) {
        Vec3d axis{u_axis(rng), u_axis(rng), u_axis(rng)};
        if (dot(axis, axis) < 1e-3) axis = {1.0, 0.0, 0.0};
        Mat3 R = rotation_matrix(axis, u_angle(rng));
        // Flip X sign on odd trials to enforce reflections (det(A) < 0).
        double mirror = (trial % 2 == 1) ? -1.0 : 1.0;
        Mat3 D{{{mirror * u_scale(rng), 0.0, 0.0}, {0.0, u_scale(rng), 0.0}, {0.0, 0.0, u_scale(rng)}}};
        Mat3 Sh{
            {{1.0, u_shear(rng), u_shear(rng)}, {u_shear(rng), 1.0, u_shear(rng)}, {u_shear(rng), u_shear(rng), 1.0}}};
        Mat3 A = mul(R, mul(Sh, D));
        if (std::abs(A.det()) < 0.05) continue;
        Vec3d tr{u_trans(rng), u_trans(rng), u_trans(rng)};
        OwnedMesh attacked = wm;
        for (auto& p : attacked.verts) {
            Vec3d q = A.apply(p);
            p = {q.x + tr.x, q.y + tr.y, q.z + tr.z};
        }
        auto det = submark::detect_radial(attacked.view(), as_bytes(key), cfg);
        REQUIRE(det.ok());
        CHECK(det.value.whitening_mode == WhiteningMode::Volumetric);
        CHECK_THAT(det.value.radial_t, Catch::Matchers::WithinAbs(baseline.value.radial_t, 1e-2));
    }
}

TEST_CASE("Radial channel is invariant to vertex/triangle permutation and global winding flip",
          "[radial][permutation]") {
    OwnedMesh orig = make_test_mesh();
    RadialConfig cfg{};
    const std::string_view key = "permutation_key";

    OwnedMesh wm = orig;
    REQUIRE(submark::embed_radial(orig.view(), as_bytes(key), cfg, wm.verts).ok());
    auto baseline = submark::detect_radial(wm.view(), as_bytes(key), cfg);
    REQUIRE(baseline.ok());

    const size_t n = wm.verts.size();
    std::vector<uint32_t> perm(n), inv_perm(n);
    std::iota(perm.begin(), perm.end(), 0U);
    std::mt19937_64 rng(99112233ULL);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < n; ++i) inv_perm[perm[i]] = static_cast<uint32_t>(i);

    OwnedMesh shuffled;
    shuffled.verts.resize(n);
    for (size_t i = 0; i < n; ++i) shuffled.verts[i] = wm.verts[perm[i]];
    shuffled.tris.reserve(wm.tris.size());
    for (const auto& t : wm.tris) {
        // Reverse winding globally (flips signed volume sign; moments must stay
        // identical).
        shuffled.tris.push_back({inv_perm[t[0]], inv_perm[t[2]], inv_perm[t[1]]});
    }
    std::shuffle(shuffled.tris.begin(), shuffled.tris.end(), rng);

    auto det = submark::detect_radial(shuffled.view(), as_bytes(key), cfg);
    REQUIRE(det.ok());
    CHECK_THAT(det.value.radial_t, Catch::Matchers::WithinAbs(baseline.value.radial_t, 1e-6));
}

TEST_CASE("Volumetric mode survives asymmetric 1-to-4 subdivision", "[radial][remesh]") {
    OwnedMesh orig = make_test_mesh();
    RadialConfig cfg{};
    const std::string_view key = "remesh_survival_key";

    OwnedMesh wm = orig;
    REQUIRE(submark::embed_radial(orig.view(), as_bytes(key), cfg, wm.verts).ok());

    OwnedMesh subdiv = subdivide_half_x(wm);
    REQUIRE(subdiv.verts.size() > wm.verts.size() + 1000);
    auto det = submark::detect_radial(subdiv.view(), as_bytes(key), cfg);
    REQUIRE(det.ok());
    CHECK(det.value.whitening_mode == WhiteningMode::Volumetric);
    CHECK(det.value.radial_t > 5.0);
    CHECK(det.value.p_value < 1e-5);
}

TEST_CASE("H0 calibration over 500 random keys shows no systematic bias", "[radial][calibration]") {
    OwnedMesh orig = make_test_mesh();
    RadialConfig cfg{};
    const std::string_view true_key = "owner_real_secret";

    OwnedMesh wm = orig;
    REQUIRE(submark::embed_radial(orig.view(), as_bytes(true_key), cfg, wm.verts).ok());

    constexpr int num_trials = 500;
    double sum_t = 0.0;
    double sum_t2 = 0.0;
    int fp_at_01 = 0;
    for (int i = 0; i < num_trials; ++i) {
        std::string probe = "h0_wrong_key_" + std::to_string(i);
        auto det = submark::detect_radial(wm.view(), as_bytes(probe), cfg);
        REQUIRE(det.ok());
        sum_t += det.value.radial_t;
        sum_t2 += det.value.radial_t * det.value.radial_t;
        if (det.value.p_value < 0.01) ++fp_at_01;
    }
    double mean_t = sum_t / static_cast<double>(num_trials);
    double var_t = (sum_t2 / static_cast<double>(num_trials)) - (mean_t * mean_t);
    double std_t = std::sqrt(var_t);
    CHECK(std::abs(mean_t) < 0.15);
    CHECK(std_t > 0.85);
    CHECK(std_t < 1.25);
    // Expected false positives at alpha=0.01 is 5 / 500; <= 15 avoids flakiness
    // while catching bias.
    CHECK(fp_at_01 <= 15);
}

TEST_CASE("Registry identify_owner ranks true author first with Bonferroni control", "[radial][registry]") {
    OwnedMesh orig = make_test_mesh();
    HybridConfig hcfg{};
    hcfg.enable_spectral = false;

    std::vector<std::string> authors;
    std::vector<std::string> keys;
    for (int i = 0; i < 20; ++i) {
        authors.push_back("studio_" + std::to_string(i));
        keys.push_back("secret_material_" + std::to_string(i));
    }
    std::vector<KeyEntry> registry;
    for (size_t i = 0; i < authors.size(); ++i) registry.push_back({authors[i], as_bytes(keys[i])});

    OwnedMesh wm = orig;
    REQUIRE(submark::embed_hybrid(orig.view(), as_bytes(keys[7]), hcfg, wm.verts).ok());
    auto id_wm = submark::identify_owner(wm.view(), registry, hcfg, 1e-4);
    REQUIRE(id_wm.ok());

    REQUIRE(id_wm.value.size() == registry.size());
    CHECK(id_wm.value[0].author_id == "studio_7");
    CHECK(id_wm.value[0].matched);
    for (size_t i = 1; i < id_wm.value.size(); ++i) CHECK_FALSE(id_wm.value[i].matched);

    // Unwatermarked mesh must yield zero matches.
    auto id_clean = submark::identify_owner(orig.view(), registry, hcfg, 1e-4);
    REQUIRE(id_clean.ok());
    for (const auto& m : id_clean.value) CHECK_FALSE(m.matched);
}

TEST_CASE("Degenerate inputs and invalid configs return explicit Status errors", "[radial][errors]") {
    const std::string_view key = "error_test_key";
    RadialConfig cfg{};

    SECTION("Too few vertices") {
        OwnedMesh tiny;
        tiny.verts.resize(50, {0.0, 0.0, 0.0});
        std::vector<Vec3d> out(50);
        auto r = submark::embed_radial(tiny.view(), as_bytes(key), cfg, out);
        CHECK(r.status == Status::TooFewVertices);
    }
    SECTION("Planar mesh has singular covariance") {
        OwnedMesh flat;
        for (int y = 0; y < 20; ++y)
            for (int x = 0; x < 20; ++x) flat.verts.push_back({static_cast<double>(x), static_cast<double>(y), 0.0});
        std::vector<Vec3d> out(flat.verts.size());
        auto r = submark::embed_radial(flat.view(), as_bytes(key), cfg, out);
        CHECK(r.status == Status::DegenerateGeometry);
    }
    SECTION("Odd num_bins is rejected") {
        OwnedMesh mesh = make_test_mesh(3);
        RadialConfig bad_cfg{};
        bad_cfg.num_bins = 31;
        std::vector<Vec3d> out(mesh.verts.size());
        auto r = submark::embed_radial(mesh.view(), as_bytes(key), bad_cfg, out);
        CHECK(r.status == Status::InvalidConfig);
    }
    SECTION("Out-of-bounds triangle index is rejected") {
        OwnedMesh mesh = make_test_mesh(3);
        mesh.tris[0][2] = static_cast<uint32_t>(mesh.verts.size() + 10);
        std::vector<Vec3d> out(mesh.verts.size());
        auto r = submark::embed_radial(mesh.view(), as_bytes(key), cfg, out);
        CHECK(r.status == Status::InvalidIndex);
    }
}