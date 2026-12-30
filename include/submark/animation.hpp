// SPDX-License-Identifier: MIT
// submark — animation watermarking channel (rotation tracks, QIM + DCT-II).
#ifndef SUBMARK_ANIMATION_HPP
#define SUBMARK_ANIMATION_HPP

#include <submark/types.hpp>

#include <string_view>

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
struct AnimTrackVotes {
    double sum_cos = 0.0;
    int active_pairs = 0;
};

/// Tunables of the animation channel.
///
/// The watermark lives in the DCT-II domain of the angular-velocity signal
/// obtained from hemisphere-continuous quaternions relative to the first pose.
/// Pairs (k_min+2j, k_min+2j+1) carry one QIM bit each via log-energy ratios.
struct AnimConfig {
    /// Uniform resampling grid size (>= 16).
    int resample_frames = 24;
    /// Minimum input keyframes to attempt embedding (>= 4).
    int min_keyframes = 4;
    /// Lowest DCT bin usable for payload (>= 1).
    int k_min = 2;
    /// Number of QIM pairs (>= 1); pairs occupy [k_min, k_min + 2*num_pairs).
    int num_pairs = 4;
    /// QIM step, restricted to (0.05, 1.5].
    double qim_delta = 0.50;
    /// Angular clamp on the embedded deviation (rad), > 0.
    double max_rad_delta = 0.15;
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

}  // namespace submark

#endif  // SUBMARK_ANIMATION_HPP