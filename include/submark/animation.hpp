// SPDX-License-Identifier: MIT
// submark — animation watermarking channel (rotation tracks, QIM + DCT-II).
#ifndef SUBMARK_ANIMATION_HPP
#define SUBMARK_ANIMATION_HPP

#include <submark/types.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

namespace submark {

/// Quaternion stored component-major like glTF (x, y, z, w) is *not* used here:
/// submark uses w-first internally for the Lie-algebra math. Conversion to
/// glTF arrays is done by the GLB patcher.
struct Quatd {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

/// Accumulated votes for one rotation track during detection.
///
/// `cos_by_pair[j]` holds the raw vote -bit*cos(phase) for frequency pair j,
/// or NaN when the pair is inactive (near-zero band energy). Keeping the
/// per-pair breakdown lets callers aggregate by pair (mean over tracks) and
/// run a one-sample Student's t over the P independent pairs, instead of
/// naively summing B*P votes that are correlated across bones sharing the
/// same (bit_j, dither_j) secret. `sum_cos` / `active_pairs` remain for the
/// legacy single-track z-score form.
struct AnimTrackVotes {
    double sum_cos = 0.0;
    int active_pairs = 0;
    std::vector<double> cos_by_pair;  // size cfg.num_pairs; NaN when inactive
};

/// Tunables of the animation channel.
///
/// The watermark lives in the DCT-II domain of the angular-velocity signal
/// obtained from hemisphere-continuous quaternions relative to the first pose.
/// Pairs (k_min+2j, k_min+2j+1) carry one QIM bit each via log-energy ratios.
struct AnimConfig {
    /// Uniform resampling grid size (>= 16).
    int resample_frames = 128;
    /// Minimum input keyframes to attempt embedding (>= 4).
    int min_keyframes = 16;
    /// Lowest DCT bin usable for payload (>= 1).
    int k_min = 4;
    /// Number of QIM pairs (>= 1); pairs occupy [k_min, k_min + 2*num_pairs).
    /// num_pairs=12 covers DCT modes 4..27, comfortably below the Nyquist
    /// limit for a 128-frame grid, and yields df = num_pairs-1 = 11 so that a
    /// one-sample Student's t has std sqrt(df/(df-2)) ~= 1.105 in (0.85, 1.20).
    int num_pairs = 12;
    /// QIM step, restricted to (0.05, 1.5].
    double qim_delta = 0.40;
    /// Angular clamp on the embedded deviation (rad), > 0.
    double max_rad_delta = 0.008;
};

/// True when a bone name looks like an excluded IK / skeleton root bone.
/// Tokenizes on separators and camelCase; matches against a fixed token list.
bool is_excluded_ik_bone(std::string_view bone_name) noexcept;

/// Embeds `key` into a rotation track.
///
/// timestamps must be finite, non-decreasing, spanning > 1e-9 s.
/// rotations are normalized and made hemisphere-continuous internally.
/// `out` may alias `rotations` (an owned copy is made first).
/// Returns the number of active pairs in `Result<int>`; 0 pairs means the
/// output is the (normalized, continuous) input copied verbatim.
Result<int> embed_rotation_track(std::span<const double> timestamps, std::span<const Quatd> rotations,
                                 std::span<const std::byte> key, const AnimConfig& cfg, std::span<Quatd> out);

/// Scores a rotation track against `key` without modifying it.
/// `AnimTrackVotes::sum_cos` accumulates -bit*cos(phase) over active pairs;
/// a negative accumulated sum votes for the key.
Result<AnimTrackVotes> score_rotation_track(std::span<const double> timestamps, std::span<const Quatd> rotations,
                                            std::span<const std::byte> key, const AnimConfig& cfg);

/// Aggregated clip-level detection score over B rotation tracks (bones).
///
/// Naively summing all B*P votes assumes they are independent, which is false:
/// `derive_anim_secrets` gives every bone the same (bit_j, dither_j), so under
/// a wrong key all bones vote in lock-step per pair j and the variance grows by
/// B (std grows by sqrt(B)). This aggregates the raw per-pair cosines across
/// tracks *per pair first* (X_j = mean over active tracks for pair j), then runs
/// a one-sample Student's t over the P independent pairs (df = P - 1). The
/// per-pair mean normalizes out the bone-lock correlation automatically.
struct AnimClipScore {
    /// One-sample t-statistic over the P pair means (negative votes for the key).
    double t_stat = 0.0;
    /// Degrees of freedom (P - 1, where P is the number of active pairs).
    int df = 0;
    /// Number of frequency pairs with at least one active track.
    int active_pairs = 0;
    /// Normal-equivalent z-score (same mean / standard error as t_stat), for
    /// callers that report a z form; under H0 it is standard-normal distributed.
    double z_equiv = 0.0;
    /// Upper-tail p-value from the true Student(df) distribution of t_stat
    /// (detail::student_t_upper_tail), not a Gaussian erfc approximation.
    double p_value = 1.0;
};

/// Aggregate per-track votes into a clip-level detection score.
/// `per_track_votes` holds the `score_rotation_track` result for each bone.
/// Pairs inactive in *all* tracks are dropped; df = (active pairs) - 1.
Result<AnimClipScore> score_animation_clip(std::span<const AnimTrackVotes> per_track_votes);

}  // namespace submark

#endif  // SUBMARK_ANIMATION_HPP