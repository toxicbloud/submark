// SPDX-License-Identifier: MIT
// submark tests — per-asset KDF: golden vector, determinism, injectivity.

#include <catch2/catch_test_macros.hpp>
#include <submark/kdf.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace {

std::vector<std::byte> bytes_of(std::string_view s) {
    std::vector<std::byte> out(s.size());
    for (size_t i = 0; i < s.size(); ++i) out[i] = static_cast<std::byte>(static_cast<uint8_t>(s[i]));
    return out;
}

std::string hex_of(const std::vector<std::byte>& b) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(b.size() * 2);
    for (std::byte x : b) {
        const uint8_t v = static_cast<uint8_t>(x);
        out.push_back(kHex[v >> 4]);
        out.push_back(kHex[v & 0x0F]);
    }
    return out;
}

}  // namespace

TEST_CASE("derive_asset_key matches the golden BLAKE2b-256 vector", "[kdf]") {
    // Independent reference: python hashlib
    //   blake2b(b"submark:kdf:v1:" + LE64(len(m)) + m + LE64(len(a)) + a, digest_size=32)
    const std::vector<std::byte> key =
        submark::derive_asset_key(bytes_of("submark_master_secret"), "hero_asset_001");
    REQUIRE(key.size() == submark::kAssetKeyBytes);
    CHECK(hex_of(key) == "dd35b337de9906632bde3f604d503410f0884e61e7b994d5734f241ca91aeada");
}

TEST_CASE("derive_asset_key is deterministic and separates masters, assets, and empty inputs", "[kdf]") {
    const auto m = bytes_of("master_key_A");
    const auto k1 = submark::derive_asset_key(m, "asset_1");
    const auto k1b = submark::derive_asset_key(m, "asset_1");
    CHECK(k1 == k1b);  // deterministic

    const auto k2 = submark::derive_asset_key(m, "asset_2");
    CHECK(k1 != k2);  // asset separation

    const auto k3 = submark::derive_asset_key(bytes_of("master_key_B"), "asset_1");
    CHECK(k1 != k3);  // master separation

    const auto k4 = submark::derive_asset_key({}, "");
    const auto k5 = submark::derive_asset_key({}, "x");
    CHECK(k4 != k5);
}

TEST_CASE("derive_asset_key serialization is injective at the master/asset boundary", "[kdf]") {
    // Without LE64 length prefixes, ("ab", "c") and ("abc", "") would both
    // serialize to "abc" and collide. The prefixes must keep them apart.
    const auto a = submark::derive_asset_key(bytes_of("ab"), "c");
    const auto b = submark::derive_asset_key(bytes_of("abc"), "");
    CHECK(a != b);
    const auto c = submark::derive_asset_key(bytes_of("a"), "bc");
    CHECK(a != c);
    CHECK(b != c);
}