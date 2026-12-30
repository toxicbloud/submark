// SPDX-License-Identifier: MIT
// submark tests — animation channel: IK filter, embed invariances, calibration, errors.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <submark/animation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using submark::AnimConfig;
using submark::Quatd;
using submark::Status;

namespace {

std::span<const std::byte> as_bytes(std::string_view s) noexcept {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

Quatd q_norm(Quatd q) noexcept {
    double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

Quatd q_mul(Quatd a, Quatd b) noexcept {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

double angular_distance_rad(Quatd a, Quatd b) noexcept {
    a = q_norm(a);
    b = q_norm(b);
    double d = std::abs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z);
    return 2.0 * std::acos(std::clamp(d, 0.0, 1.0));
}

Quatd axis_angle(double ax, double ay, double az, double rad) noexcept {
    double n = std::sqrt(ax * ax + ay * ay + az * az);
    double s = std::sin(0.5 * rad) / n;
    return q_norm({std::cos(0.5 * rad), ax * s, ay * s, az * s});
}

Quatd exp_vec(double wx, double wy, double wz) noexcept {
    double th = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (th < 1e-12) return {1.0, 0.0, 0.0, 0.0};
    double s = std::sin(0.5 * th) / th;
    return q_norm({std::cos(0.5 * th), wx * s, wy * s, wz * s});
}

struct Track {
    std::vector<double> times;
    std::vector<Quatd> rots;
};

// Generates a smooth mocap-like bone track with harmonic content across DCT
// modes 1..28.
Track make_mocap_track(int num_frames, double duration_sec, uint64_t seed, bool non_uniform = false) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_phase(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_amp(0.6, 1.4);
    constexpr int kHarmonics = 28;
    double amp[kHarmonics][3]{};
    double phase[kHarmonics][3]{};
    for (int k = 1; k < kHarmonics; ++k) {
        double base = 0.28 / std::pow(static_cast<double>(k), 1.15);
        for (int c = 0; c < 3; ++c) {
            amp[k][c] = base * u_amp(rng);
            phase[k][c] = u_phase(rng);
        }
    }
    Quatd base_pose = axis_angle(0.4, -0.7, 0.2, 0.55);
    Track tr;
    tr.times.resize(static_cast<size_t>(num_frames));
    tr.rots.resize(static_cast<size_t>(num_frames));
    for (int i = 0; i < num_frames; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(num_frames - 1);
        if (non_uniform) {
            // Smooth strictly monotonic warp: dense in middle, sparse at edges.
            u = 0.5 * u + 0.5 * (u * u * (3.0 - 2.0 * u));
        }
        tr.times[static_cast<size_t>(i)] = u * duration_sec;
        double w[3] = {0.0, 0.0, 0.0};
        for (int k = 1; k < kHarmonics; ++k) {
            double ang = std::numbers::pi * static_cast<double>(k) * u;
            for (int c = 0; c < 3; ++c) w[c] += amp[k][c] * std::cos(ang + phase[k][c]);
        }
        tr.rots[static_cast<size_t>(i)] = q_mul(base_pose, exp_vec(w[0], w[1], w[2]));
    }
    return tr;
}

double clip_z_score(const std::vector<Track>& clip, std::string_view key, const AnimConfig& cfg) {
    // Aggregate per-pair across bones, then a one-sample Student's t over the P
    // independent frequency pairs (avoids the B-bone lock variance blow-up).
    std::vector<submark::AnimTrackVotes> votes;
    votes.reserve(clip.size());
    for (const auto& tr : clip) {
        auto sc = submark::score_rotation_track(tr.times, tr.rots, as_bytes(key), cfg);
        REQUIRE(sc.ok());
        votes.push_back(sc.value);
    }
    auto cs = submark::score_animation_clip(votes);
    REQUIRE(cs.ok());
    REQUIRE(cs.value.active_pairs >= 4);
    return cs.value.z_equiv;
}

Track resample_track_slerp(const Track& src, int dst_frames) {
    Track dst;
    dst.times.resize(static_cast<size_t>(dst_frames));
    dst.rots.resize(static_cast<size_t>(dst_frames));
    double t0 = src.times.front();
    double span = src.times.back() - t0;
    for (int i = 0; i < dst_frames; ++i) {
        double tau = t0 + span * static_cast<double>(i) / static_cast<double>(dst_frames - 1);
        dst.times[static_cast<size_t>(i)] = tau;
        auto it = std::upper_bound(src.times.begin(), src.times.end(), tau);
        size_t i1 = std::min(static_cast<size_t>(it - src.times.begin()), src.times.size() - 1);
        size_t i0 = (i1 > 0) ? (i1 - 1) : 0;
        double dt = src.times[i1] - src.times[i0];
        double f = (dt > 1e-12) ? std::clamp((tau - src.times[i0]) / dt, 0.0, 1.0) : 0.0;
        Quatd a = src.rots[i0], b = src.rots[i1];
        double d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        if (d < 0.0) {
            b = {-b.w, -b.x, -b.y, -b.z};
            d = -d;
        }
        if (d > 0.9995) {
            dst.rots[static_cast<size_t>(i)] =
                q_norm({a.w + f * (b.w - a.w), a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z)});
        } else {
            double th = std::acos(std::clamp(d, -1.0, 1.0));
            double s0 = std::sin((1.0 - f) * th) / std::sin(th);
            double s1 = std::sin(f * th) / std::sin(th);
            dst.rots[static_cast<size_t>(i)] =
                q_norm({s0 * a.w + s1 * b.w, s0 * a.x + s1 * b.x, s0 * a.y + s1 * b.y, s0 * a.z + s1 * b.z});
        }
    }
    return dst;
}

}  // namespace

TEST_CASE("IK bone exclusion filter handles standard rig conventions without false positives", "[animation][ik]") {
    // Must be excluded (root, lower body, hands, IK helpers)
    CHECK(submark::is_excluded_ik_bone("mixamorig:Hips"));
    CHECK(submark::is_excluded_ik_bone("mixamorig:LeftFoot"));
    CHECK(submark::is_excluded_ik_bone("mixamorig:RightHandThumb1"));
    CHECK(submark::is_excluded_ik_bone("pelvis"));
    CHECK(submark::is_excluded_ik_bone("thigh_l"));
    CHECK(submark::is_excluded_ik_bone("ik_foot_root"));
    CHECK(submark::is_excluded_ik_bone("IKTarget_L"));
    CHECK(submark::is_excluded_ik_bone("DEF-hand.R"));
    CHECK(submark::is_excluded_ik_bone("kneePoleVector"));
    // Must be kept (upper body + deceptive substrings like "ik" in spike / "ring"
    // in spring)
    CHECK_FALSE(submark::is_excluded_ik_bone("mixamorig:Spine2"));
    CHECK_FALSE(submark::is_excluded_ik_bone("spine_03"));
    CHECK_FALSE(submark::is_excluded_ik_bone("clavicle_r"));
    CHECK_FALSE(submark::is_excluded_ik_bone("upperarm_l"));
    CHECK_FALSE(submark::is_excluded_ik_bone("DEF-chest"));
    CHECK_FALSE(submark::is_excluded_ik_bone("neck_01"));
    CHECK_FALSE(submark::is_excluded_ik_bone("head"));
    CHECK_FALSE(submark::is_excluded_ik_bone("helmet_spike_01"));
    CHECK_FALSE(submark::is_excluded_ik_bone("antenna_spring_top"));
}

TEST_CASE("Rotation track embed preserves endpoints, respects max_rad_delta, and supports aliasing", "[animation]") {
    AnimConfig cfg{};
    const std::string_view key = "anim_studio_key_2026";
    Track tr = make_mocap_track(120, 2.0, 1001ULL, /*non_uniform=*/true);
    Track wm = tr;
    auto res = submark::embed_rotation_track(tr.times, tr.rots, as_bytes(key), cfg, wm.rots);
    REQUIRE(res.ok());
    CHECK(res.value == cfg.num_pairs);
    // Exact endpoint preservation for looping animations.
    CHECK(angular_distance_rad(tr.rots.front(), wm.rots.front()) < 1e-10);
    CHECK(angular_distance_rad(tr.rots.back(), wm.rots.back()) < 1e-10);
    // Hard angular distortion bound across all keyframes.
    double max_err = 0.0;
    for (size_t i = 0; i < tr.rots.size(); ++i)
        max_err = std::max(max_err, angular_distance_rad(tr.rots[i], wm.rots[i]));
    CHECK(max_err <= cfg.max_rad_delta + 1e-6);
    // In-place aliasing must yield identical output.
    Track inplace = tr;
    auto alias_res = submark::embed_rotation_track(inplace.times, inplace.rots, as_bytes(key), cfg, inplace.rots);
    REQUIRE(alias_res.ok());
    for (size_t i = 0; i < wm.rots.size(); ++i) CHECK(angular_distance_rad(wm.rots[i], inplace.rots[i]) < 1e-12);
}

TEST_CASE("Multi-bone clip survives 60->24 fps resampling, time scaling, sign flips, and rest-pose rotation",
          "[animation][invariance]") {
    AnimConfig cfg{};
    const std::string_view key = "clip_invariance_secret";
    std::vector<Track> wm_clip;
    for (int b = 0; b < 6; ++b) {
        Track tr = make_mocap_track(180, 3.0, 5000ULL + static_cast<uint64_t>(b),
                                    /*non_uniform=*/true);
        Track wm = tr;
        auto res = submark::embed_rotation_track(tr.times, tr.rots, as_bytes(key), cfg, wm.rots);
        REQUIRE(res.ok());
        wm_clip.push_back(std::move(wm));
    }
    const double base_z = clip_z_score(wm_clip, key, cfg);
    CHECK(base_z > 8.0);

    SECTION("Time shift + playback speed scaling (1.7x faster) + random quaternion sign flips") {
        std::vector<Track> attacked = wm_clip;
        for (size_t b = 0; b < attacked.size(); ++b) {
            for (size_t i = 0; i < attacked[b].times.size(); ++i) {
                attacked[b].times[i] = 12.5 + attacked[b].times[i] / 1.7;
                if ((i + b) % 2 == 1) {
                    auto& q = attacked[b].rots[i];
                    q = {-q.w, -q.x, -q.y, -q.z};
                }
            }
        }
        double z = clip_z_score(attacked, key, cfg);
        CHECK_THAT(z, Catch::Matchers::WithinAbs(base_z, 1e-6));
    }
    SECTION("Left-multiplied constant rest-pose rotation") {
        Quatd offset = axis_angle(-0.3, 0.8, 0.5, 1.35);
        std::vector<Track> rotated = wm_clip;
        for (auto& tr : rotated)
            for (auto& q : tr.rots) q = q_mul(offset, q);
        double z = clip_z_score(rotated, key, cfg);
        CHECK_THAT(z, Catch::Matchers::WithinAbs(base_z, 1e-6));
    }
    SECTION("Resampling from 60 fps (180 frames) down to 24 fps (72 frames)") {
        std::vector<Track> downsampled;
        for (const auto& tr : wm_clip) downsampled.push_back(resample_track_slerp(tr, 72));
        double z = clip_z_score(downsampled, key, cfg);
        CHECK(z > 5.5);
    }
}

TEST_CASE("Animation H0 calibration over 500 wrong keys has zero systematic bias", "[animation][calibration]") {
    AnimConfig cfg{};
    const std::string_view true_key = "real_clip_owner";
    std::vector<Track> wm_clip;
    for (int b = 0; b < 6; ++b) {
        Track tr = make_mocap_track(128, 2.0, 9000ULL + static_cast<uint64_t>(b));
        Track wm = tr;
        REQUIRE(submark::embed_rotation_track(tr.times, tr.rots, as_bytes(true_key), cfg, wm.rots).ok());
        wm_clip.push_back(std::move(wm));
    }
    constexpr int kTrials = 500;
    double sum_z = 0.0, sum_z2 = 0.0;
    int fp_01 = 0;
    for (int i = 0; i < kTrials; ++i) {
        std::string wrong = "wrong_anim_key_" + std::to_string(i);
        double z = clip_z_score(wm_clip, wrong, cfg);
        sum_z += z;
        sum_z2 += z * z;
        double p = 0.5 * std::erfc(z / std::sqrt(2.0));
        if (p < 0.01) ++fp_01;
    }
    double mean_z = sum_z / static_cast<double>(kTrials);
    double std_z = std::sqrt((sum_z2 / static_cast<double>(kTrials)) - mean_z * mean_z);
    CHECK(std::abs(mean_z) < 0.15);
    CHECK(std_z > 0.85);
    CHECK(std_z < 1.20);
    CHECK(fp_01 <= 15);
}

TEST_CASE("Animation API rejects invalid tracks and configurations", "[animation][errors]") {
    AnimConfig cfg{};
    const std::string_view key = "err_key";
    Track tr = make_mocap_track(64, 1.0, 42ULL);
    std::vector<Quatd> out(tr.rots.size());

    SECTION("Mismatched output size") {
        std::vector<Quatd> bad_out(10);
        CHECK(submark::embed_rotation_track(tr.times, tr.rots, as_bytes(key), cfg, bad_out).status ==
              Status::BufferSizeMismatch);
    }
    SECTION("Too few keyframes") {
        Track tiny = make_mocap_track(8, 0.5, 43ULL);
        std::vector<Quatd> tiny_out(tiny.rots.size());
        CHECK(submark::embed_rotation_track(tiny.times, tiny.rots, as_bytes(key), cfg, tiny_out).status ==
              Status::TooFewVertices);
    }
    SECTION("Non-monotonic timestamps") {
        Track bad_t = tr;
        bad_t.times[20] = bad_t.times[19] - 0.05;
        CHECK(submark::embed_rotation_track(bad_t.times, bad_t.rots, as_bytes(key), cfg, out).status ==
              Status::InvalidConfig);
    }
    SECTION("Zero duration track") {
        Track flat_t = tr;
        std::fill(flat_t.times.begin(), flat_t.times.end(), 1.0);
        CHECK(submark::embed_rotation_track(flat_t.times, flat_t.rots, as_bytes(key), cfg, out).status ==
              Status::DegenerateGeometry);
    }
    SECTION("Band range exceeding resample_frames") {
        AnimConfig bad_cfg{};
        bad_cfg.resample_frames = 24;
        bad_cfg.k_min = 4;
        bad_cfg.num_pairs = 12;  // 4 + 24 > 24
        CHECK(submark::embed_rotation_track(tr.times, tr.rots, as_bytes(key), bad_cfg, out).status ==
              Status::InvalidConfig);
    }
}