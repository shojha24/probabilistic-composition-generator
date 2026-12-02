#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcg {

/**
 * Bit-exact CPython random.Random (MT19937) implementation.
 * Matches Modules/_randommodule.c in CPython 3.x.
 */
class PyRandom {
public:
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfU;
    static constexpr uint32_t UPPER_MASK = 0x80000000U;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffU;

    PyRandom() { seed_u64(0); }
    explicit PyRandom(int64_t s) { seed_i64(s); }
    explicit PyRandom(uint64_t s) { seed_u64(s); }

    void seed_i64(int64_t s) {
        uint64_t mag = (s < 0) ? static_cast<uint64_t>(-(s + 1)) + 1ULL : static_cast<uint64_t>(s);
        seed_u64(mag);
    }

    void seed_u64(uint64_t s) {
        if (s == 0) {
            uint32_t key[1] = {0};
            init_by_array(key, 1);
            return;
        }
        uint32_t key[2];
        size_t len = 0;
        while (s > 0) {
            key[len++] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            s >>= 32;
        }
        init_by_array(key, len);
    }

    void seed_words(const uint32_t* words, size_t len) {
        if (len == 0) {
            uint32_t zero[1] = {0};
            init_by_array(zero, 1);
        } else {
            init_by_array(words, len);
        }
    }

    void set_raw_state(const uint32_t* state625) noexcept {
        for (int i = 0; i < N; ++i) mt_[i] = state625[i];
        mti_ = static_cast<int>(state625[N]);
    }

    void get_raw_state(uint32_t* state625) const noexcept {
        for (int i = 0; i < N; ++i) state625[i] = mt_[i];
        state625[N] = static_cast<uint32_t>(mti_);
    }

    uint32_t genrand_int32() noexcept {
        uint32_t y;
        static constexpr uint32_t mag01[2] = {0x0U, MATRIX_A};

        if (mti_ >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt_[N - 1] & UPPER_MASK) | (mt_[0] & LOWER_MASK);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            mti_ = 0;
        }

        y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

    double random() noexcept {
        uint32_t a = genrand_int32() >> 5;
        uint32_t b = genrand_int32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    uint64_t getrandbits(int k) noexcept {
        if (k <= 0) return 0;
        if (k <= 32) {
            return static_cast<uint64_t>(genrand_int32() >> (32 - k));
        }
        // k in (32, 64]
        uint32_t lo = genrand_int32();
        uint32_t hi = genrand_int32() >> (64 - k);
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    uint64_t randbelow(uint64_t n) noexcept {
        if (n == 0) return 0;
        int k = 64 - __builtin_clzll(n);
        uint64_t r = getrandbits(k);
        while (r >= n) {
            r = getrandbits(k);
        }
        return r;
    }

    int64_t randint(int64_t a, int64_t b) noexcept {
        uint64_t width = static_cast<uint64_t>(b - a) + 1ULL;
        return a + static_cast<int64_t>(randbelow(width));
    }

    double uniform(double a, double b) noexcept {
        return a + (b - a) * random();
    }

    size_t choices_index(const double* weights, size_t n) noexcept {
        if (n <= 1) return 0;
        double total = 0.0;
        // Stack buffer for small n, heap fallback if n > 256
        double stack_cum[256];
        std::vector<double> heap_cum;
        double* cum = stack_cum;
        if (n > 256) {
            heap_cum.resize(n);
            cum = heap_cum.data();
        }
        for (size_t i = 0; i < n; ++i) {
            total += weights[i];
            cum[i] = total;
        }
        double x = random() * total;
        size_t lo = 0;
        size_t hi = n - 1;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (x < cum[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }

private:
    void init_genrand(uint32_t s) noexcept {
        mt_[0] = s;
        for (mti_ = 1; mti_ < N; ++mti_) {
            mt_[mti_] = 1812433253U * (mt_[mti_ - 1] ^ (mt_[mti_ - 1] >> 30)) + static_cast<uint32_t>(mti_);
        }
    }

    void init_by_array(const uint32_t* init_key, size_t key_length) noexcept {
        init_genrand(19650218U);
        size_t i = 1;
        size_t j = 0;
        size_t k = (static_cast<size_t>(N) > key_length) ? static_cast<size_t>(N) : key_length;
        for (; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + init_key[j] + static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= static_cast<size_t>(N)) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
            ++i;
            if (i >= static_cast<size_t>(N)) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000U;
    }

    uint32_t mt_[N]{};
    int mti_ = N + 1;
};

} // namespace pcg
