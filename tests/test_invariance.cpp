// SPDX-License-Identifier: MIT
// submark tests — combined affine (anisotropic scale + shear) + mirror (det < 0)
// + random vertex/face permutation + global winding flip, on closed AND open meshes.
// Guards the whitening reference point: it must be permutation-invariant and
// affine-equivariant so that whitened radii and the radial t-statistic survive.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <submark/hybrid.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <span>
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

// Open mesh: closed icosphere with every third face removed (boundary edges,
// signed volumes no longer telescope; the whitening frame becomes reference-
// dependent unless pref is chosen invariantly).
OwnedMesh make_open_mesh() {
    OwnedMesh closed = make_test_mesh(4);
    OwnedMesh open;
    open.verts = std::move(closed.verts);
    open.tris.reserve(closed.tris.size() * 2 / 3 + 1);
    for (size_t i = 0; i < closed.tris.size(); i += 3) open.tris.push_back(closed.tris[i]);
    return open;
}

// Applies affine A + translation to every vertex, then permutes vertices and
// faces, reverses face winding globally, and shuffles face order.
OwnedMesh attack_mesh(const OwnedMesh& in, const Mat3& A, const Vec3d& tr, std::mt19937_64& rng) {
    OwnedMesh out;
    out.verts.resize(in.verts.size());
    for (size_t i = 0; i < in.verts.size(); ++i) {
        Vec3d q = A.apply(in.verts[i]);
        out.verts[i] = {q.x + tr.x, q.y + tr.y, q.z + tr.z};
    }
    const size_t n = out.verts.size();
    std::vector<uint32_t> perm(n), inv_perm(n);
    std::iota(perm.begin(), perm.end(), 0U);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < n; ++i) inv_perm[perm[i]] = static_cast<uint32_t>(i);

    std::vector<Vec3d> remapped(n);
    for (size_t i = 0; i < n; ++i) remapped[i] = out.verts[perm[i]];
    out.verts = std::move(remapped);

    out.tris.reserve(in.tris.size());
    for (const auto& t : in.tris) {
        // Global winding flip + remap through the inverse permutation.
        out.tris.push_back({inv_perm[t[0]], inv_perm[t[2]], inv_perm[t[1]]});
    }
    std::shuffle(out.tris.begin(), out.tris.end(), rng);
    return out;
}

Mat3 combined_affine_mirror(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u_scale(0.6, 2.5);
    std::uniform_real_distribution<double> u_shear(-0.4, 0.4);
    // Random rotation for good measure (does not affect the statistic but makes
    // the attack strictly harder than axis-aligned scaling).
    std::uniform_real_distribution<double> u_angle(0.0, 6.283185307179586);
    std::uniform_real_distribution<double> u_axis(-1.0, 1.0);
    Vec3d axis{u_axis(rng), u_axis(rng), u_axis(rng)};
    double nl = std::sqrt(dot(axis, axis));
    double x = axis.x / nl, y = axis.y / nl, z = axis.z / nl;
    double c = std::cos(u_angle(rng)), s = std::sin(u_angle(rng)), t = 1.0 - c;
    Mat3 R{};
    R.m[0][0] = t * x * x + c;
    R.m[0][1] = t * x * y - s * z;
    R.m[0][2] = t * x * z + s * y;
    R.m[1][0] = t * x * y + s * z;
    R.m[1][1] = t * y * y + c;
    R.m[1][2] = t * y * z - s * x;
    R.m[2][0] = t * x * z - s * y;
    R.m[2][1] = t * y * z + s * x;
    R.m[2][2] = t * z * z + c;

    Mat3 D{};
    D.m[0][0] = u_scale(rng);
    D.m[1][1] = u_scale(rng);
    D.m[2][2] = u_scale(rng);

    double s1 = u_shear(rng), s2 = u_shear(rng), s3 = u_shear(rng);
    double s4 = u_shear(rng), s5 = u_shear(rng), s6 = u_shear(rng);
    Mat3 Sh{};
    Sh.m[0][0] = 1.0;
    Sh.m[0][1] = s1;
    Sh.m[0][2] = s2;
    Sh.m[1][0] = s3;
    Sh.m[1][1] = 1.0;
    Sh.m[1][2] = s4;
    Sh.m[2][0] = s5;
    Sh.m[2][1] = s6;
    Sh.m[2][2] = 1.0;

    // Forced reflection: mirror the first axis so det(A) < 0 on every trial.
    D.m[0][0] *= -1.0;
    return mul(R, mul(Sh, D));
}

void run_combined_attack_case(const char* case_name, OwnedMesh base, std::uint64_t seed, double tol_t) {
    RadialConfig cfg{};
    const std::string_view key = "combined_invariance_key";
    REQUIRE(base.verts.size() >= 200);

    OwnedMesh wm = base;
    REQUIRE(submark::embed_radial(base.view(), as_bytes(key), cfg, wm.verts).ok());
    auto baseline = submark::detect_radial(wm.view(), as_bytes(key), cfg);
    REQUIRE(baseline.ok());
    CHECK(baseline.value.whitening_mode == WhiteningMode::Volumetric);
    REQUIRE(baseline.value.radial_t > 8.0);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_trans(-250.0, 250.0);
    int accepted = 0;
    for (int trial = 0; trial < 12; ++trial) {
        Mat3 A = combined_affine_mirror(rng);
        REQUIRE(A.det() < 0.0);  // every trial is a true reflection
        Vec3d tr{u_trans(rng), u_trans(rng), u_trans(rng)};
        OwnedMesh attacked = attack_mesh(wm, A, tr, rng);
        auto det = submark::detect_radial(attacked.view(), as_bytes(key), cfg);
        REQUIRE(det.ok());
        CHECK(det.value.whitening_mode == WhiteningMode::Volumetric);
        CHECK_THAT(det.value.radial_t, Catch::Matchers::WithinAbs(baseline.value.radial_t, tol_t));
        ++accepted;
    }
    CHECK(accepted == 12);
    (void)case_name;
}

}  // namespace

TEST_CASE("Whitened radii and radial detection survive affine+mirror+perm+winding on a closed mesh",
          "[invariance][closed]") {
    OwnedMesh closed = make_test_mesh(4);
    run_combined_attack_case("closed", std::move(closed), 42424242ULL, 1e-2);
}

TEST_CASE("Whitened radii and radial detection survive affine+mirror+perm+winding on an open mesh",
          "[invariance][open]") {
    OwnedMesh open = make_open_mesh();
    CHECK(open.tris.size() < make_test_mesh(4).tris.size());  // genuinely non-watertight
    run_combined_attack_case("open", std::move(open), 84848484ULL, 1e-2);
}

TEST_CASE("Radial channel stays invariant under permutation+winding alone on an open mesh",
          "[invariance][open][permutation]") {
    OwnedMesh open = make_open_mesh();
    RadialConfig cfg{};
    const std::string_view key = "open_permutation_key";

    OwnedMesh wm = open;
    REQUIRE(submark::embed_radial(open.view(), as_bytes(key), cfg, wm.verts).ok());
    auto baseline = submark::detect_radial(wm.view(), as_bytes(key), cfg);
    REQUIRE(baseline.ok());
    REQUIRE(baseline.value.whitening_mode == WhiteningMode::Volumetric);

    std::mt19937_64 rng(16161616ULL);
    for (int trial = 0; trial < 8; ++trial) {
        Mat3 I{};
        I.m[0][0] = I.m[1][1] = I.m[2][2] = 1.0;  // identity: permutation + winding only
        OwnedMesh attacked = attack_mesh(wm, I, {0.0, 0.0, 0.0}, rng);
        auto det = submark::detect_radial(attacked.view(), as_bytes(key), cfg);
        REQUIRE(det.ok());
        CHECK(det.value.whitening_mode == WhiteningMode::Volumetric);
        CHECK_THAT(det.value.radial_t, Catch::Matchers::WithinAbs(baseline.value.radial_t, 1e-6));
    }
}

TEST_CASE("Hybrid detection recovers the true key after affine+mirror+perm+winding", "[invariance][hybrid]") {
    for (bool closed_case : {true, false}) {
        OwnedMesh base = closed_case ? make_test_mesh(4) : make_open_mesh();
        HybridConfig hcfg{};
        hcfg.enable_spectral = false;
        const std::string_view key = "hybrid_combined_key";

        OwnedMesh wm = base;
        REQUIRE(submark::embed_hybrid(base.view(), as_bytes(key), hcfg, wm.verts).ok());

        std::mt19937_64 rng(32323232ULL);
        std::uniform_real_distribution<double> u_trans(-250.0, 250.0);
        int accepted = 0;
        for (int trial = 0; trial < 6; ++trial) {
            Mat3 A = combined_affine_mirror(rng);
            Vec3d tr{u_trans(rng), u_trans(rng), u_trans(rng)};
            OwnedMesh attacked = attack_mesh(wm, A, tr, rng);
            auto det = submark::detect_hybrid(attacked.view(), as_bytes(key), hcfg);
            REQUIRE(det.ok());
            CHECK(det.value.radial_t > 5.0);
            CHECK(det.value.p_value < 1e-5);
            ++accepted;
        }
        CHECK(accepted == 6);

        // Wrong keys must stay silent on the attacked mesh.
        Mat3 A = combined_affine_mirror(rng);
        OwnedMesh attacked = attack_mesh(wm, A, {0.0, 0.0, 0.0}, rng);
        auto wrong = submark::detect_hybrid(attacked.view(), as_bytes("totally_wrong_key_xyz"), hcfg);
        REQUIRE(wrong.ok());
        CHECK(wrong.value.p_value > 0.01);
    }
}