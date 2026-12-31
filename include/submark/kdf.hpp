// SPDX-License-Identifier: MIT
// submark — per-asset key derivation for traitor tracing.
// Public KDF API: master_key + asset_id -> dedicated watermark secret key.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

namespace submark {

/// Length of a derived asset key in bytes (BLAKE2b-256 digest).
inline constexpr std::size_t kAssetKeyBytes = 32;

/// Derives a dedicated per-asset watermark secret key from a master key.
///
/// Domain-separated BLAKE2b-256 with uint64 little-endian length prefixes:
/// @code
///   digest = BLAKE2b-256("submark:kdf:v1:"
///                        || LE64(|master_key|) || master_key
///                        || LE64(|asset_id|)   || asset_id)
/// @endcode
///
/// The length prefixes make the serialization injective: no ambiguity can
/// arise at the master_key / asset_id boundary, so distinct (master, asset)
/// pairs always map to distinct inputs. The domain string keeps derived keys
/// cryptographically separate from the channel keys ("submark:radial:v1:",
/// "submark:spectral:v1:").
///
/// Typical traitor-tracing flow: each licensed studio holds only the derived
/// key for its own asset; embedding and identification use that key, and the
/// master key never leaves the licensor.
///
/// @param master_key Master secret bytes (any non-empty length).
/// @param asset_id   Asset identifier (UTF-8 recommended; bytes are hashed as-is).
/// @return 32-byte derived key (kAssetKeyBytes).
/// @complexity O(|master_key| + |asset_id|), two BLAKE2b-256 compressions.
std::vector<std::byte> derive_asset_key(std::span<const std::byte> master_key, std::string_view asset_id);

}  // namespace submark