#pragma once

#include <cmath>
#include <cstdint>

namespace pcg {

/**
 * Bit-exact java.util.Random (48-bit LCG + polar Box-Muller nextGaussian).
 */
class JavaRandom {
public:
    static constexpr uint64_t kMultiplier = 0x5DEECE66DULL;
    static constexpr uint64_t kAddend = 0xBULL;
    static constexpr uint64_t kMask = (1ULL << 48) - 1ULL;

    JavaRandom() { set_seed(0); }
    explicit JavaRandom(int64_t seed) { set_seed(seed); }

    void set_seed(int64_t seed) noexcept {
        seed_ = (static_cast<uint64_t>(seed) ^ kMultiplier) & kMask;
        have_next_next_gaussian_ = false;
        next_next_gaussian_ = 0.0;
    }

    uint32_t next(int bits) noexcept {
        seed_ = (seed_ * kMultiplier + kAddend) & kMask;
        return static_cast<uint32_t>(seed_ >> (48 - bits));
    }

    double next_double() noexcept {
        uint64_t hi = static_cast<uint64_t>(next(26)) << 27;
        uint64_t lo = static_cast<uint64_t>(next(27));
        return static_cast<double>(hi + lo) * (1.0 / static_cast<double>(1ULL << 53));
    }

    double next_gaussian() noexcept {
        if (have_next_next_gaussian_) {
            have_next_next_gaussian_ = false;
            return next_next_next_return();
        }
        double v1, v2, s;
        do {
            v1 = 2.0 * next_double() - 1.0;
            v2 = 2.0 * next_double() - 1.0;
            s = v1 * v1 + v2 * v2;
        } while (s >= 1.0 || s == 0.0);
        double multiplier = std::sqrt(-2.0 * std::log(s) / s);
        next_next_gaussian_ = v2 * multiplier;
        have_next_next_gaussian_ = true;
        return v1 * multiplier;
    }

private:
    double next_next_next_return() const noexcept {
        return next_next_gaussian_;
    }

    uint64_t seed_ = 0;
    double next_next_gaussian_ = 0.0;
    bool have_next_next_gaussian_ = false;
};

} // namespace pcg
