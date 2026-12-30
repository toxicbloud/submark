// SPDX-License-Identifier: MIT
// submark — animation channel implementation (rotation tracks).
#include "internal.hpp"

#include <submark/animation.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace submark {
namespace {

inline char ascii_lower(char c) noexcept { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }
inline bool is_ascii_alpha(char c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
inline bool is_ascii_upper(char c) noexcept { return c >= 'A' && c <= 'Z'; }
inline bool is_ascii_lower(char c) noexcept { return c >= 'a' && c <= 'z'; }

// Splits bone names on separators ('_', '-', ':', '.', ' ') and camelCase
// transitions.
std::vector<std::string> tokenize_bone_name(std::string_view name) {
    std::vector<std::string> tokens;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            tokens.push_back(cur);
            cur.clear();
        }
    };
    for (size_t i = 0; i < name.size(); ++i) {
        char c = name[i];
        if (!is_ascii_alpha(c)) {
            flush();
            continue;
        }
        // Split on lower->Upper (e.g. LeftFoot) or ACRONYM->Word (e.g. IKTarget).
        if (!cur.empty() && is_ascii_upper(c)) {
            bool prev_lower = is_ascii_lower(name[i - 1]);
            bool next_lower = (i + 1 < name.size()) && is_ascii_lower(name[i + 1]);
            if (prev_lower || next_lower) flush();
        }
        cur.push_back(ascii_lower(c));
    }
    flush();
    return tokens;
}

// Counter-mode CSPRNG seeded by BLAKE2b("submark:anim:v1:" || key).
class AnimKeyStream {
public:
    explicit AnimKeyStream(std::span<const std::byte> key) {
        constexpr std::string_view kDomain = "submark:anim:v1:";
        std::vector<std::byte> buf(kDomain.size() + key.size());
        std::memcpy(buf.data(), kDomain.data(), kDomain.size());
        if (!key.empty()) std::memcpy(buf.data() + kDomain.size(), key.data(), key.size());
        detail::blake2b_hash(buf, seed_);
    }
    uint64_t next_u64() {
        if (pos_ == 8) refill();
        return words_[pos_++];
    }
    double next_unit() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }

private:
    void refill() {
        std::array<std::byte, 40> in{};
        std::memcpy(in.data(), seed_.data(), 32);
        for (int i = 0; i < 8; ++i)
            in[static_cast<size_t>(32 + i)] = static_cast<std::byte>((counter_ >> (8 * i)) & 0xFFU);
        ++counter_;
        std::array<std::byte, 64> digest{};
        detail::blake2b_hash(in, digest);
        for (size_t i = 0; i < 8; ++i) {
            uint64_t v = 0;
            for (size_t b = 0; b < 8; ++b)
                v |= static_cast<uint64_t>(static_cast<uint8_t>(digest[8 * i + b])) << (8 * b);
            words_[i] = v;
        }
        pos_ = 0;
    }
    std::array<std::byte, 32> seed_{};
    std::array<uint64_t, 8> words_{};
    uint64_t counter_ = 0;
    size_t pos_ = 8;
};

std::vector<detail::PairSecret> derive_anim_secrets(std::span<const std::byte> key, int num_pairs, double delta) {
    const auto p = static_cast<size_t>(num_pairs);
    std::vector<double> bits(p);
    for (size_t i = 0; i < p; ++i) bits[i] = (i < p / 2) ? 1.0 : -1.0;
    AnimKeyStream rng(key);
    for (size_t i = p; i-- > 1;) {
        size_t j = static_cast<size_t>(rng.next_u64() % static_cast<uint64_t>(i + 1));
        std::swap(bits[i], bits[j]);
    }
    std::vector<detail::PairSecret> out(p);
    for (size_t i = 0; i < p; ++i) out[i] = {bits[i], rng.next_unit() * 2.0 * delta};
    return out;
}

// --- Quaternion & so(3) Lie algebra utilities ---
Quatd q_conj(const Quatd& q) noexcept { return {q.w, -q.x, -q.y, -q.z}; }
double q_dot(const Quatd& a, const Quatd& b) noexcept { return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z; }
Quatd q_norm(const Quatd& q) noexcept {
    double n = std::sqrt(q_dot(q, q));
    if (n <= 1e-12) return {1.0, 0.0, 0.0, 0.0};
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}
Quatd q_mul(const Quatd& a, const Quatd& b) noexcept {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
Quatd slerp_hemisphere(Quatd a, Quatd b, double t) noexcept {
    double d = q_dot(a, b);
    if (d < 0.0) {
        b = {-b.w, -b.x, -b.y, -b.z};
        d = -d;
    }
    if (d > 0.9995) {
        return q_norm({a.w + t * (b.w - a.w), a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)});
    }
    double theta = std::acos(std::clamp(d, -1.0, 1.0));
    double sin_th = std::sin(theta);
    double s0 = std::sin((1.0 - t) * theta) / sin_th;
    double s1 = std::sin(t * theta) / sin_th;
    return q_norm({s0 * a.w + s1 * b.w, s0 * a.x + s1 * b.x, s0 * a.y + s1 * b.y, s0 * a.z + s1 * b.z});
}

// Smooth logarithm on hemisphere-continuous relative quaternions starting
// from (1,0,0,0).
Vec3d so3_log(const Quatd& q) noexcept {
    double vn = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (vn < 1e-8) {
        if (q.w >= 0.0) return {2.0 * q.x, 2.0 * q.y, 2.0 * q.z};
        return {2.0 * std::numbers::pi, 0.0, 0.0};
    }
    double s = 2.0 * std::atan2(vn, q.w) / vn;
    return {q.x * s, q.y * s, q.z * s};
}
Quatd so3_exp(const Vec3d& w) noexcept {
    double theta = std::sqrt(w.x * w.x + w.y * w.y + w.z * w.z);
    double half = 0.5 * theta;
    double s = (theta < 1e-8) ? 0.5 : (std::sin(half) / theta);
    return q_norm({std::cos(half), w.x * s, w.y * s, w.z * s});
}

Status validate_anim_config(const AnimConfig& cfg) noexcept {
    if (cfg.resample_frames < 16) return Status::InvalidConfig;
    if (cfg.min_keyframes < 4) return Status::InvalidConfig;
    if (cfg.k_min < 1 || cfg.num_pairs < 1) return Status::InvalidConfig;
    if (cfg.k_min + 2 * cfg.num_pairs > cfg.resample_frames) return Status::InvalidConfig;
    if (cfg.qim_delta <= 0.05 || cfg.qim_delta > 1.5) return Status::InvalidConfig;
    if (cfg.max_rad_delta <= 0.0) return Status::InvalidConfig;
    return Status::Ok;
}

Status validate_track_inputs(std::span<const double> timestamps, std::span<const Quatd> rotations,
                             std::span<const std::byte> key, const AnimConfig& cfg) noexcept {
    if (Status s = validate_anim_config(cfg); s != Status::Ok) return s;
    if (key.empty()) return Status::InvalidConfig;
    if (timestamps.size() != rotations.size()) return Status::BufferSizeMismatch;
    if (rotations.size() < static_cast<size_t>(cfg.min_keyframes)) return Status::TooFewVertices;
    for (size_t i = 1; i < timestamps.size(); ++i) {
        if (!std::isfinite(timestamps[i]) || timestamps[i] < timestamps[i - 1]) return Status::InvalidConfig;
    }
    if (!std::isfinite(timestamps.front()) || timestamps.back() - timestamps.front() <= 1e-9) {
        return Status::DegenerateGeometry;
    }
    return Status::Ok;
}

// Normalizes quaternions and enforces hemisphere continuity along the input track.
std::vector<Quatd> normalize_continuous(std::span<const Quatd> rotations) {
    std::vector<Quatd> q(rotations.size());
    q[0] = q_norm(rotations[0]);
    for (size_t i = 1; i < rotations.size(); ++i) {
        Quatd qi = q_norm(rotations[i]);
        if (q_dot(qi, q[i - 1]) < 0.0) qi = {-qi.w, -qi.x, -qi.y, -qi.z};
        q[i] = qi;
    }
    return q;
}

Quatd sample_slerp_at(std::span<const double> timestamps, const std::vector<Quatd>& q_cont, double tau) noexcept {
    if (tau <= timestamps.front()) return q_cont.front();
    if (tau >= timestamps.back()) return q_cont.back();
    auto it = std::upper_bound(timestamps.begin(), timestamps.end(), tau);
    size_t i1 = static_cast<size_t>(it - timestamps.begin());
    size_t i0 = i1 - 1;
    double dt = timestamps[i1] - timestamps[i0];
    double alpha = (dt > 1e-12) ? ((tau - timestamps[i0]) / dt) : 0.0;
    return slerp_hemisphere(q_cont[i0], q_cont[i1], alpha);
}

// Resamples a continuous track onto M uniform timestamps in [t_start, t_end]
// and maps to so(3).
std::vector<Vec3d> resample_to_so3(std::span<const double> timestamps, const std::vector<Quatd>& q_cont, int M) {
    const double t0 = timestamps.front();
    const double span = timestamps.back() - t0;
    const auto m_sz = static_cast<size_t>(M);
    std::vector<Quatd> grid(m_sz);
    for (size_t i = 0; i < m_sz; ++i) {
        double frac = static_cast<double>(i) / static_cast<double>(m_sz - 1);
        Quatd qi = sample_slerp_at(timestamps, q_cont, t0 + frac * span);
        if (i > 0 && q_dot(qi, grid[i - 1]) < 0.0) qi = {-qi.w, -qi.x, -qi.y, -qi.z};
        grid[i] = qi;
    }
    const Quatd q0_inv = q_conj(grid[0]);
    std::vector<Vec3d> omega(m_sz);
    Quatd prev_rel{1.0, 0.0, 0.0, 0.0};
    for (size_t i = 0; i < m_sz; ++i) {
        Quatd rel = q_norm(q_mul(q0_inv, grid[i]));
        if (i > 0 && q_dot(rel, prev_rel) < 0.0) rel = {-rel.w, -rel.x, -rel.y, -rel.z};
        prev_rel = rel;
        omega[i] = so3_log(rel);
    }
    return omega;
}

std::vector<Vec3d> dct1d_vec3(const std::vector<Vec3d>& x) {
    const size_t M = x.size();
    const double inv_m = 1.0 / static_cast<double>(M);
    std::vector<Vec3d> X(M, {0.0, 0.0, 0.0});
    for (size_t k = 0; k < M; ++k) {
        double scale = (k == 0) ? std::sqrt(inv_m) : std::sqrt(2.0 * inv_m);
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (size_t n = 0; n < M; ++n) {
            double c = std::cos(std::numbers::pi * (static_cast<double>(n) + 0.5) * static_cast<double>(k) * inv_m);
            sx += x[n].x * c;
            sy += x[n].y * c;
            sz += x[n].z * c;
        }
        X[k] = {sx * scale, sy * scale, sz * scale};
    }
    return X;
}

std::vector<Vec3d> idct1d_vec3(const std::vector<Vec3d>& X) {
    const size_t M = X.size();
    const double inv_m = 1.0 / static_cast<double>(M);
    std::vector<Vec3d> x(M, {0.0, 0.0, 0.0});
    for (size_t n = 0; n < M; ++n) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (size_t k = 0; k < M; ++k) {
            double scale = (k == 0) ? std::sqrt(inv_m) : std::sqrt(2.0 * inv_m);
            double c =
                scale * std::cos(std::numbers::pi * (static_cast<double>(n) + 0.5) * static_cast<double>(k) * inv_m);
            sx += X[k].x * c;
            sy += X[k].y * c;
            sz += X[k].z * c;
        }
        x[n] = {sx, sy, sz};
    }
    return x;
}

inline double vec3_norm2(const Vec3d& v) noexcept { return v.x * v.x + v.y * v.y + v.z * v.z; }

}  // namespace

bool is_excluded_ik_bone(std::string_view bone_name) noexcept {
    if (bone_name.empty()) return false;
    static constexpr std::array<std::string_view, 29> kExcludedTokens = {
        "root",  "hips",   "hip",   "pelvis", "thigh", "upleg", "leg",    "calf",     "shin",   "knee",
        "foot",  "feet",   "ankle", "toe",    "toes",  "ball",  "hand",   "wrist",    "finger", "thumb",
        "index", "middle", "ring",  "pinky",  "ik",    "pole",  "target", "effector", "ctrl"};
    const auto tokens = tokenize_bone_name(bone_name);
    for (const auto& tok : tokens) {
        for (std::string_view bad : kExcludedTokens) {
            if (tok == bad) return true;
        }
    }
    return false;
}

Result<int> embed_rotation_track(std::span<const double> timestamps, std::span<const Quatd> rotations,
                                 std::span<const std::byte> key, const AnimConfig& cfg, std::span<Quatd> out) {
    if (out.size() != rotations.size()) return Result<int>::failure(Status::BufferSizeMismatch);
    if (Status s = validate_track_inputs(timestamps, rotations, key, cfg); s != Status::Ok)
        return Result<int>::failure(s);

    // Owned copy makes aliasing (out == rotations) safe.
    const std::vector<Quatd> q_cont = normalize_continuous(rotations);
    const auto secrets = derive_anim_secrets(key, cfg.num_pairs, cfg.qim_delta);

    // Two embedding passes. Pass 1 warps the source toward the QIM lattice;
    // pass 2 re-measures the residual error on the pass-1 output and applies a
    // corrective delta. Doing the loop-ramp subtraction and max_rad_delta clamp
    // on every pass keeps the endpoints exact and the angular bound respected
    // while recovering the QIM step that a single pass would otherwise clip.
    constexpr int kEmbedPasses = 2;

    // Reprojection helper: given a d_omega correction on the M-point so(3) grid,
    // write the watermarked track onto the original timestamps in exact so(3).
    const Quatd q0 = q_cont.front();
    const Quatd q0_inv = q_conj(q0);
    const double t_start = timestamps.front();
    const double inv_span = 1.0 / (timestamps.back() - t_start);

    // Current track to be warped, in so(3) coords relative to q_cont[0].
    std::vector<Vec3d> cur_omega_grid;
    {
        const std::vector<Vec3d> og = resample_to_so3(timestamps, q_cont, cfg.resample_frames);
        cur_omega_grid = og;
    }

    // Both passes operate entirely on an owned `cur` buffer; `out` is only
    // written once at the very end. This makes the result fully independent of
    // whether `out` aliases `rotations` (bit-identical in-place and non-in-place).
    std::vector<Quatd> cur = q_cont;  // current warped track, so(3) re-based each pass

    int last_active = 0;
    for (int pass = 0; pass < kEmbedPasses; ++pass) {
        const std::vector<Vec3d> spec = dct1d_vec3(cur_omega_grid);
        std::vector<Vec3d> dspec(spec.size(), {0.0, 0.0, 0.0});
        int active_pairs = 0;
        for (int j = 0; j < cfg.num_pairs; ++j) {
            const auto k0 = static_cast<size_t>(cfg.k_min + 2 * j);
            const auto k1 = k0 + 1;
            const double e0 = vec3_norm2(spec[k0]);
            const double e1 = vec3_norm2(spec[k1]);
            if (e0 < 1e-10 || e1 < 1e-10) continue;
            ++active_pairs;
            const double y = std::log(e0 / e1);
            const auto& sec = secrets[static_cast<size_t>(j)];
            const double t0 = sec.dither + 0.5 * (1.0 + sec.bit) * cfg.qim_delta;
            const double y_star = t0 + 2.0 * cfg.qim_delta * std::round((y - t0) / (2.0 * cfg.qim_delta));
            const double delta = std::clamp(y_star - y, -cfg.qim_delta, cfg.qim_delta);
            const double g0 = std::exp(+0.25 * delta) - 1.0;
            const double g1 = std::exp(-0.25 * delta) - 1.0;
            dspec[k0] = {spec[k0].x * g0, spec[k0].y * g0, spec[k0].z * g0};
            dspec[k1] = {spec[k1].x * g1, spec[k1].y * g1, spec[k1].z * g1};
        }
        last_active = active_pairs;
        if (active_pairs == 0) {
            std::copy(cur.begin(), cur.end(), out.begin());
            return Result<int>::success(0);
        }

        std::vector<Vec3d> d_omega = idct1d_vec3(dspec);
        // Subtract linear ramp so endpoint poses (t_0 and t_{N-1}) remain exact
        // for looping clips.
        const Vec3d d0 = d_omega.front();
        const Vec3d d1 = d_omega.back();
        const size_t M = d_omega.size();
        for (size_t i = 0; i < M; ++i) {
            double a = static_cast<double>(i) / static_cast<double>(M - 1);
            d_omega[i].x -= (1.0 - a) * d0.x + a * d1.x;
            d_omega[i].y -= (1.0 - a) * d0.y + a * d1.y;
            d_omega[i].z -= (1.0 - a) * d0.z + a * d1.z;
        }

        // Reproject the so(3) correction onto the original timestamps, stacking
        // onto the current (owned) track `cur`. The angular clamp is applied to
        // the *total* deviation from the source pose q_cont (not the per-pass
        // correction), so it holds across both passes regardless of how the
        // corrective deltas accumulate. Base pose is always `cur`, and `out` is
        // only written at the end, so the result is independent of `out` aliasing.
        std::vector<Quatd> next(cur.size());
        Quatd prev_rel{1.0, 0.0, 0.0, 0.0};
        for (size_t i = 0; i < cur.size(); ++i) {
            double u = std::clamp((timestamps[i] - t_start) * inv_span, 0.0, 1.0) * static_cast<double>(M - 1);
            auto m0 = std::min(static_cast<size_t>(u), M - 1);
            auto m1 = std::min(m0 + 1, M - 1);
            double f = u - static_cast<double>(m0);
            Vec3d dw{d_omega[m0].x + f * (d_omega[m1].x - d_omega[m0].x),
                     d_omega[m0].y + f * (d_omega[m1].y - d_omega[m0].y),
                     d_omega[m0].z + f * (d_omega[m1].z - d_omega[m0].z)};
            Quatd rel = q_norm(q_mul(q0_inv, cur[i]));
            if (i > 0 && q_dot(rel, prev_rel) < 0.0) rel = {-rel.w, -rel.x, -rel.y, -rel.z};
            prev_rel = rel;
            Vec3d w_base = so3_log(rel);
            Vec3d w_new{w_base.x + dw.x, w_base.y + dw.y, w_base.z + dw.z};
            next[i] = q_norm(q_mul(q0, so3_exp(w_new)));

            // Bound the total angular deviation from the *source* pose q_cont[i]
            // (the pose the detector compares against) to max_rad_delta, by
            // rescaling the geodesic offset toward q_cont[i] along the tangent.
            Quatd rel_src = q_norm(q_mul(q_conj(q_cont[i]), next[i]));
            Vec3d off = so3_log(rel_src);
            double on = std::sqrt(vec3_norm2(off));
            if (on > cfg.max_rad_delta) {
                double s = cfg.max_rad_delta / on;
                Quatd capped = q_norm(q_mul(q_cont[i], so3_exp(Vec3d{off.x * s, off.y * s, off.z * s})));
                next[i] = capped;
            }
        }
        cur.swap(next);

        // Re-measure the warped owned track for the next pass.
        if (pass + 1 < kEmbedPasses)
            cur_omega_grid = resample_to_so3(timestamps, cur, cfg.resample_frames);
    }
    std::copy(cur.begin(), cur.end(), out.begin());
    return Result<int>::success(last_active);
}

Result<AnimTrackVotes> score_rotation_track(std::span<const double> timestamps, std::span<const Quatd> rotations,
                                            std::span<const std::byte> key, const AnimConfig& cfg) {
    if (Status s = validate_track_inputs(timestamps, rotations, key, cfg); s != Status::Ok)
        return Result<AnimTrackVotes>::failure(s);
    const std::vector<Quatd> q_cont = normalize_continuous(rotations);
    const std::vector<Vec3d> omega_grid = resample_to_so3(timestamps, q_cont, cfg.resample_frames);
    const std::vector<Vec3d> spec = dct1d_vec3(omega_grid);
    const auto secrets = derive_anim_secrets(key, cfg.num_pairs, cfg.qim_delta);

    AnimTrackVotes votes{};
    votes.cos_by_pair.assign(static_cast<size_t>(cfg.num_pairs), std::nan(""));
    for (int j = 0; j < cfg.num_pairs; ++j) {
        const auto k0 = static_cast<size_t>(cfg.k_min + 2 * j);
        const auto k1 = k0 + 1;
        const double e0 = vec3_norm2(spec[k0]);
        const double e1 = vec3_norm2(spec[k1]);
        if (e0 < 1e-10 || e1 < 1e-10) continue;
        const double y = std::log(e0 / e1);
        const auto& sec = secrets[static_cast<size_t>(j)];
        const double phase = (std::numbers::pi / cfg.qim_delta) * (y - sec.dither);
        const double c = -sec.bit * std::cos(phase);
        votes.sum_cos += c;
        votes.cos_by_pair[static_cast<size_t>(j)] = c;
        ++votes.active_pairs;
    }
    return Result<AnimTrackVotes>::success(votes);
}

Result<AnimClipScore> score_animation_clip(std::span<const AnimTrackVotes> per_track_votes) {
    if (per_track_votes.empty())
        return Result<AnimClipScore>::failure(Status::InvalidConfig);
    const size_t P = per_track_votes.front().cos_by_pair.size();
    std::vector<double> pair_sum(P, 0.0);
    std::vector<int> pair_count(P, 0);
    for (const auto& v : per_track_votes) {
        if (v.cos_by_pair.size() != P) continue;
        for (size_t j = 0; j < P; ++j) {
            const double c = v.cos_by_pair[j];
            if (std::isnan(c)) continue;
            pair_sum[j] += c;
            ++pair_count[j];
        }
    }
    std::vector<double> xs;
    xs.reserve(P);
    for (size_t j = 0; j < P; ++j)
        if (pair_count[j] > 0) xs.push_back(pair_sum[j] / static_cast<double>(pair_count[j]));

    AnimClipScore out{};
    out.active_pairs = static_cast<int>(xs.size());
    if (xs.size() < 2) {
        // Single pair (or none): no per-pair variance estimate available.
        out.df = 0;
        out.t_stat = 0.0;
        out.z_equiv = 0.0;
        return Result<AnimClipScore>::success(out);
    }
    const double n = static_cast<double>(xs.size());
    double mean = 0.0;
    for (double x : xs) mean += x;
    mean /= n;
    double var = 0.0;
    for (double x : xs) var += (x - mean) * (x - mean);
    var /= (n - 1.0);
    const double sd = std::sqrt(var);
    out.df = static_cast<int>(xs.size()) - 1;
    if (sd <= 1e-12) {
        // Degenerate: every pair mean identical. Report a bounded large z so a
        // perfectly self-consistent watermark still triggers, but avoid inf.
        out.t_stat = (mean < 0.0) ? -1e6 : 1e6;
        out.z_equiv = out.t_stat;
        out.p_value = (mean < 0.0) ? 0.0 : 1.0;
        return Result<AnimClipScore>::success(out);
    }
    // One-sample t over the P independent pair means. A negative mean (votes
    // for the key) gives a negative t; callers test the lower tail.
    const double t = mean / (sd / std::sqrt(n));
    out.t_stat = t;
    out.z_equiv = t;  // normal-equivalent; under H0 ~ Student(df), std ~ 1
    out.p_value = detail::student_t_upper_tail(t, out.df);
    return Result<AnimClipScore>::success(out);
}

}  // namespace submark