// SPDX-License-Identifier: MIT
// submark — BLAKE2b-256 + dérivation de clés par canal (domaines submark:*:v1:).

#include "internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace submark::detail {
namespace {

constexpr std::array<uint64_t, 8> kBlake2bIV = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

constexpr uint8_t kSigma[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

inline uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline void mix_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d, uint64_t x, uint64_t y) noexcept {
    a = a + b + x;
    d = std::rotr(d ^ a, 32);
    c = c + d;
    b = std::rotr(b ^ c, 24);
    a = a + b + y;
    d = std::rotr(d ^ a, 16);
    c = c + d;
    b = std::rotr(b ^ c, 63);
}

void compress(std::array<uint64_t, 8>& h, const uint8_t block[128], uint64_t t0, uint64_t t1, bool last) noexcept {
    uint64_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = load_le64(block + 8 * i);
    uint64_t v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = kBlake2bIV[i];
    }
    v[12] ^= t0;
    v[13] ^= t1;
    if (last) v[14] = ~v[14];
    for (int r = 0; r < 12; ++r) {
        const auto& s = kSigma[r];
        mix_g(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        mix_g(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        mix_g(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        mix_g(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        mix_g(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        mix_g(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        mix_g(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        mix_g(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

// CSPRNG en mode compteur amorcé par BLAKE2b(domain || key).
class Blake2Stream {
public:
    Blake2Stream(std::string_view domain, std::span<const std::byte> key) {
        std::vector<std::byte> buf(domain.size() + key.size());
        std::memcpy(buf.data(), domain.data(), domain.size());
        if (!key.empty()) std::memcpy(buf.data() + domain.size(), key.data(), key.size());
        blake2b_hash(buf, seed_);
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
        for (int i = 0; i < 8; ++i) in[32 + i] = static_cast<std::byte>((counter_ >> (8 * i)) & 0xFFU);
        ++counter_;
        std::array<std::byte, 64> digest{};
        blake2b_hash(in, digest);
        for (int i = 0; i < 8; ++i) words_[i] = load_le64(reinterpret_cast<const uint8_t*>(digest.data() + 8 * i));
        pos_ = 0;
    }
    std::array<std::byte, 32> seed_{};
    std::array<uint64_t, 8> words_{};
    uint64_t counter_ = 0;
    size_t pos_ = 8;
};

}  // namespace

void blake2b_hash(std::span<const std::byte> data, std::span<std::byte> out) {
    const size_t out_len = std::clamp<size_t>(out.size(), 1, 64);
    std::array<uint64_t, 8> h = kBlake2bIV;
    h[0] ^= 0x01010000ULL ^ static_cast<uint64_t>(out_len);
    const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
    size_t rem = data.size();
    uint64_t t0 = 0, t1 = 0;
    while (rem > 128) {
        t0 += 128;
        if (t0 < 128) ++t1;
        compress(h, ptr, t0, t1, false);
        ptr += 128;
        rem -= 128;
    }
    uint8_t last_block[128]{};
    if (rem > 0) std::memcpy(last_block, ptr, rem);
    t0 += static_cast<uint64_t>(rem);
    if (t0 < static_cast<uint64_t>(rem)) ++t1;
    compress(h, last_block, t0, t1, true);
    for (size_t i = 0; i < out_len; ++i) out[i] = static_cast<std::byte>((h[i / 8] >> (8 * (i % 8))) & 0xFFU);
}

std::vector<double> derive_balanced_signs(std::span<const std::byte> key, int count) {
    std::vector<double> signs(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) signs[static_cast<size_t>(i)] = (i < count / 2) ? 1.0 : -1.0;
    Blake2Stream rng("submark:radial:v1:", key);
    for (int i = count - 1; i > 0; --i) {
        int j = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(i + 1));
        std::swap(signs[static_cast<size_t>(i)], signs[static_cast<size_t>(j)]);
    }
    return signs;
}

std::vector<PairSecret> derive_pair_secrets(std::span<const std::byte> key, int num_pairs, double delta) {
    std::vector<double> bits(static_cast<size_t>(num_pairs));
    for (int i = 0; i < num_pairs; ++i) bits[static_cast<size_t>(i)] = (i < num_pairs / 2) ? 1.0 : -1.0;
    Blake2Stream rng("submark:spectral:v1:", key);
    for (int i = num_pairs - 1; i > 0; --i) {
        int j = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(i + 1));
        std::swap(bits[static_cast<size_t>(i)], bits[static_cast<size_t>(j)]);
    }
    std::vector<PairSecret> out(static_cast<size_t>(num_pairs));
    for (int i = 0; i < num_pairs; ++i)
        out[static_cast<size_t>(i)] = {bits[static_cast<size_t>(i)], rng.next_unit() * 2.0 * delta};
    return out;
}

}  // namespace submark::detail