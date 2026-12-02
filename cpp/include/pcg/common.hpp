#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <array>
#include <openssl/evp.h>

namespace pcg {

inline uint64_t fnv1a64(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

inline int64_t derive_seed_fnv1a64(int64_t root_seed, std::string_view domain, int64_t ordinal) {
    std::string payload = std::to_string(root_seed);
    payload.push_back(':');
    payload.append(domain);
    payload.push_back(':');
    payload.append(std::to_string(ordinal));
    uint64_t h = fnv1a64(payload.data(), payload.size());
    return static_cast<int64_t>(h & 0x7FFFFFFFFFFFFFFFULL);
}

inline std::string sha256_hex(const void* data, size_t len) {
    uint8_t digest[EVP_MAX_MD_SIZE];
    unsigned int digest_len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    EVP_DigestUpdate(ctx, data, len);
    EVP_DigestFinal_ex(ctx, digest, &digest_len);
    EVP_MD_CTX_free(ctx);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(digest_len * 2);
    for (unsigned int i = 0; i < digest_len; ++i) {
        out[2 * i] = kHex[(digest[i] >> 4) & 0xF];
        out[2 * i + 1] = kHex[digest[i] & 0xF];
    }
    return out;
}

class Sha256Stream {
public:
    Sha256Stream() {
        ctx_ = EVP_MD_CTX_new();
        EVP_DigestInit_ex(ctx_, EVP_sha256(), nullptr);
    }
    ~Sha256Stream() {
        if (ctx_) EVP_MD_CTX_free(ctx_);
    }
    Sha256Stream(const Sha256Stream&) = delete;
    Sha256Stream& operator=(const Sha256Stream&) = delete;

    void update(const void* data, size_t len) {
        EVP_DigestUpdate(ctx_, data, len);
    }

    std::string finalize_hex() {
        uint8_t digest[EVP_MAX_MD_SIZE];
        unsigned int digest_len = 0;
        EVP_DigestFinal_ex(ctx_, digest, &digest_len);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.resize(digest_len * 2);
        for (unsigned int i = 0; i < digest_len; ++i) {
            out[2 * i] = kHex[(digest[i] >> 4) & 0xF];
            out[2 * i + 1] = kHex[digest[i] & 0xF];
        }
        return out;
    }

private:
    EVP_MD_CTX* ctx_ = nullptr;
};

} // namespace pcg
