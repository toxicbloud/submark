// SPDX-License-Identifier: MIT
// submark — derive_asset_key: BLAKE2b-256 KDF, domain "submark:kdf:v1:",
// with uint64 little-endian length prefixes for injective serialization.

#include <submark/kdf.hpp>

#include "internal.hpp"

namespace submark {

std::vector<std::byte> derive_asset_key(std::span<const std::byte> master_key, std::string_view asset_id) {
    constexpr std::string_view kDomain = "submark:kdf:v1:";

    std::vector<std::byte> buf;
    buf.reserve(kDomain.size() + 8 + master_key.size() + 8 + asset_id.size());
    for (char c : kDomain) buf.push_back(static_cast<std::byte>(static_cast<uint8_t>(c)));

    const auto push_le64 = [&buf](uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFU));
    };

    push_le64(master_key.size());
    for (std::byte b : master_key) buf.push_back(b);
    push_le64(asset_id.size());
    for (char c : asset_id) buf.push_back(static_cast<std::byte>(static_cast<uint8_t>(c)));

    std::vector<std::byte> out(kAssetKeyBytes);
    submark::detail::blake2b_hash(buf, out);
    return out;
}

}  // namespace submark