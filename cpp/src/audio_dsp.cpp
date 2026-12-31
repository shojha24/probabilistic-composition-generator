#include "pcg/audio_dsp.hpp"
#include "pcg/common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pcg {
namespace {

constexpr double kPi = 3.14159265358979323846;

// -----------------------------------------------------------------------------
// Dynamic library loaders (zero -dev apt package dependency)
// -----------------------------------------------------------------------------

struct FlacFrameHeader {
    uint32_t blocksize;
    uint32_t sample_rate;
    uint32_t channels;
    int channel_assignment;
    uint32_t bits_per_sample;
};

using FlacWriteCb = int (*)(const void*, const FlacFrameHeader*, const int32_t* const*, void*);
using FlacErrorCb = void (*)(const void*, int, void*);

struct FlacApi {
    void* handle = nullptr;
    void* (*encoder_new)() = nullptr;
    void (*encoder_delete)(void*) = nullptr;
    int (*set_channels)(void*, unsigned) = nullptr;
    int (*set_bits_per_sample)(void*, unsigned) = nullptr;
    int (*set_sample_rate)(void*, unsigned) = nullptr;
    int (*set_compression_level)(void*, unsigned) = nullptr;
    int (*set_total_samples_estimate)(void*, uint64_t) = nullptr;
    int (*init_file)(void*, const char*, void*, void*) = nullptr;
    int (*process_interleaved)(void*, const int32_t*, unsigned) = nullptr;
    int (*finish)(void*) = nullptr;

    void* (*decoder_new)() = nullptr;
    void (*decoder_delete)(void*) = nullptr;
    int (*decoder_init_file)(void*, const char*, FlacWriteCb, void*, FlacErrorCb, void*) = nullptr;
    int (*decoder_process_until_end)(void*) = nullptr;
    int (*decoder_finish)(void*) = nullptr;

    static const FlacApi& get() {
        static FlacApi api = []() {
            FlacApi a;
            a.handle = dlopen("libFLAC.so.12", RTLD_LAZY);
            if (!a.handle) a.handle = dlopen("libFLAC.so", RTLD_LAZY);
            if (!a.handle) throw std::runtime_error("Failed to dlopen libFLAC.so.12");
            a.encoder_new = reinterpret_cast<void*(*)()>(dlsym(a.handle, "FLAC__stream_encoder_new"));
            a.encoder_delete = reinterpret_cast<void(*)(void*)>(dlsym(a.handle, "FLAC__stream_encoder_delete"));
            a.set_channels = reinterpret_cast<int(*)(void*, unsigned)>(dlsym(a.handle, "FLAC__stream_encoder_set_channels"));
            a.set_bits_per_sample = reinterpret_cast<int(*)(void*, unsigned)>(dlsym(a.handle, "FLAC__stream_encoder_set_bits_per_sample"));
            a.set_sample_rate = reinterpret_cast<int(*)(void*, unsigned)>(dlsym(a.handle, "FLAC__stream_encoder_set_sample_rate"));
            a.set_compression_level = reinterpret_cast<int(*)(void*, unsigned)>(dlsym(a.handle, "FLAC__stream_encoder_set_compression_level"));
            a.set_total_samples_estimate = reinterpret_cast<int(*)(void*, uint64_t)>(dlsym(a.handle, "FLAC__stream_encoder_set_total_samples_estimate"));
            a.init_file = reinterpret_cast<int(*)(void*, const char*, void*, void*)>(dlsym(a.handle, "FLAC__stream_encoder_init_file"));
            a.process_interleaved = reinterpret_cast<int(*)(void*, const int32_t*, unsigned)>(dlsym(a.handle, "FLAC__stream_encoder_process_interleaved"));
            a.finish = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "FLAC__stream_encoder_finish"));

            a.decoder_new = reinterpret_cast<void*(*)()>(dlsym(a.handle, "FLAC__stream_decoder_new"));
            a.decoder_delete = reinterpret_cast<void(*)(void*)>(dlsym(a.handle, "FLAC__stream_decoder_delete"));
            a.decoder_init_file = reinterpret_cast<int(*)(void*, const char*, FlacWriteCb, void*, FlacErrorCb, void*)>(dlsym(a.handle, "FLAC__stream_decoder_init_file"));
            a.decoder_process_until_end = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "FLAC__stream_decoder_process_until_end_of_stream"));
            a.decoder_finish = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "FLAC__stream_decoder_finish"));
            if (!a.encoder_new || !a.init_file || !a.process_interleaved || !a.finish ||
                !a.decoder_new || !a.decoder_init_file || !a.decoder_process_until_end || !a.decoder_finish) {
                throw std::runtime_error("Missing symbols in libFLAC");
            }
            return a;
        }();
        return api;
    }
};

struct FftwApi {
    void* handle = nullptr;
    float* (*alloc_real)(size_t) = nullptr;
    void* (*alloc_complex)(size_t) = nullptr;
    void (*free_mem)(void*) = nullptr;
    void* (*plan_r2c_1d)(int, float*, void*, unsigned) = nullptr;
    void* (*plan_c2r_1d)(int, void*, float*, unsigned) = nullptr;
    void (*execute)(void*) = nullptr;
    void (*execute_r2c)(void*, float*, void*) = nullptr;
    void (*execute_c2r)(void*, void*, float*) = nullptr;
    void (*destroy_plan)(void*) = nullptr;
    std::mutex plan_mutex;

    static FftwApi& get() {
        static FftwApi api;
        static std::once_flag flag;
        std::call_once(flag, [&]() {
            api.handle = dlopen("libfftw3f.so.3", RTLD_LAZY);
            if (!api.handle) api.handle = dlopen("libfftw3f.so", RTLD_LAZY);
            if (!api.handle) throw std::runtime_error("Failed to dlopen libfftw3f.so.3");
            api.alloc_real = reinterpret_cast<float*(*)(size_t)>(dlsym(api.handle, "fftwf_alloc_real"));
            api.alloc_complex = reinterpret_cast<void*(*)(size_t)>(dlsym(api.handle, "fftwf_alloc_complex"));
            api.free_mem = reinterpret_cast<void(*)(void*)>(dlsym(api.handle, "fftwf_free"));
            api.plan_r2c_1d = reinterpret_cast<void*(*)(int, float*, void*, unsigned)>(dlsym(api.handle, "fftwf_plan_dft_r2c_1d"));
            api.plan_c2r_1d = reinterpret_cast<void*(*)(int, void*, float*, unsigned)>(dlsym(api.handle, "fftwf_plan_dft_c2r_1d"));
            api.execute = reinterpret_cast<void(*)(void*)>(dlsym(api.handle, "fftwf_execute"));
            api.execute_r2c = reinterpret_cast<void(*)(void*, float*, void*)>(dlsym(api.handle, "fftwf_execute_dft_r2c"));
            api.execute_c2r = reinterpret_cast<void(*)(void*, void*, float*)>(dlsym(api.handle, "fftwf_execute_dft_c2r"));
            api.destroy_plan = reinterpret_cast<void(*)(void*)>(dlsym(api.handle, "fftwf_destroy_plan"));
        });
        return api;
    }
};

struct SrcData {
    const float* data_in;
    float* data_out;
    long input_frames;
    long output_frames;
    long input_frames_used;
    long output_frames_gen;
    int end_of_input;
    double src_ratio;
};

struct SrcApi {
    void* handle = nullptr;
    int (*src_simple)(SrcData*, int, int) = nullptr;

    static const SrcApi& get() {
        static SrcApi api = []() {
            SrcApi a;
            a.handle = dlopen("libsamplerate.so.0", RTLD_LAZY);
            if (!a.handle) a.handle = dlopen("libsamplerate.so", RTLD_LAZY);
            if (!a.handle) throw std::runtime_error("Failed to dlopen libsamplerate.so.0");
            a.src_simple = reinterpret_cast<int(*)(SrcData*, int, int)>(dlsym(a.handle, "src_simple"));
            if (!a.src_simple) throw std::runtime_error("Missing src_simple in libsamplerate");
            return a;
        }();
        return api;
    }
};

// -----------------------------------------------------------------------------
// RBJ Biquad Filter
// -----------------------------------------------------------------------------

struct Biquad {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void reset() noexcept { z1 = 0.0; z2 = 0.0; }

    static Biquad lowpass(double sr, double f0, double q = 0.7071067811865476) {
        double w0 = 2.0 * kPi * f0 / sr;
        double cosw = std::cos(w0);
        double sinw = std::sin(w0);
        double alpha = sinw / (2.0 * q);
        double a0 = 1.0 + alpha;
        Biquad bq;
        bq.b0 = ((1.0 - cosw) * 0.5) / a0;
        bq.b1 = (1.0 - cosw) / a0;
        bq.b2 = bq.b0;
        bq.a1 = (-2.0 * cosw) / a0;
        bq.a2 = (1.0 - alpha) / a0;
        return bq;
    }

    static Biquad highpass(double sr, double f0, double q = 0.7071067811865476) {
        double w0 = 2.0 * kPi * f0 / sr;
        double cosw = std::cos(w0);
        double sinw = std::sin(w0);
        double alpha = sinw / (2.0 * q);
        double a0 = 1.0 + alpha;
        Biquad bq;
        bq.b0 = ((1.0 + cosw) * 0.5) / a0;
        bq.b1 = -(1.0 + cosw) / a0;
        bq.b2 = bq.b0;
        bq.a1 = (-2.0 * cosw) / a0;
        bq.a2 = (1.0 - alpha) / a0;
        return bq;
    }

    static Biquad lowshelf(double sr, double f0, double gain_db, double q = 0.7071067811865476) {
        double A = std::pow(10.0, gain_db / 40.0);
        double w0 = 2.0 * kPi * f0 / sr;
        double cosw = std::cos(w0);
        double sinw = std::sin(w0);
        double alpha = sinw / (2.0 * q);
        double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        double a0 = (A + 1.0) + (A - 1.0) * cosw + two_sqrt_a_alpha;
        Biquad bq;
        bq.b0 = (A * ((A + 1.0) - (A - 1.0) * cosw + two_sqrt_a_alpha)) / a0;
        bq.b1 = (2.0 * A * ((A - 1.0) - (A + 1.0) * cosw)) / a0;
        bq.b2 = (A * ((A + 1.0) - (A - 1.0) * cosw - two_sqrt_a_alpha)) / a0;
        bq.a1 = (-2.0 * ((A - 1.0) + (A + 1.0) * cosw)) / a0;
        bq.a2 = ((A + 1.0) + (A - 1.0) * cosw - two_sqrt_a_alpha) / a0;
        return bq;
    }

    static Biquad highshelf(double sr, double f0, double gain_db, double q = 0.7071067811865476) {
        double A = std::pow(10.0, gain_db / 40.0);
        double w0 = 2.0 * kPi * f0 / sr;
        double cosw = std::cos(w0);
        double sinw = std::sin(w0);
        double alpha = sinw / (2.0 * q);
        double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        double a0 = (A + 1.0) - (A - 1.0) * cosw + two_sqrt_a_alpha;
        Biquad bq;
        bq.b0 = (A * ((A + 1.0) + (A - 1.0) * cosw + two_sqrt_a_alpha)) / a0;
        bq.b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cosw)) / a0;
        bq.b2 = (A * ((A + 1.0) + (A - 1.0) * cosw - two_sqrt_a_alpha)) / a0;
        bq.a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cosw)) / a0;
        bq.a2 = ((A + 1.0) - (A - 1.0) * cosw - two_sqrt_a_alpha) / a0;
        return bq;
    }

    static Biquad peaking(double sr, double f0, double gain_db, double q = 0.7071067811865476) {
        double A = std::pow(10.0, gain_db / 40.0);
        double w0 = 2.0 * kPi * f0 / sr;
        double cosw = std::cos(w0);
        double sinw = std::sin(w0);
        double alpha = sinw / (2.0 * q);
        double a0 = 1.0 + alpha / A;
        Biquad bq;
        bq.b0 = (1.0 + alpha * A) / a0;
        bq.b1 = (-2.0 * cosw) / a0;
        bq.b2 = (1.0 - alpha * A) / a0;
        bq.a1 = (-2.0 * cosw) / a0;
        bq.a2 = (1.0 - alpha / A) / a0;
        return bq;
    }

    inline float process(float x) noexcept {
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return static_cast<float>(y);
    }

    void process_inplace(float* buf, size_t n) noexcept {
        double lb0 = b0, lb1 = b1, lb2 = b2, la1 = a1, la2 = a2;
        double lz1 = z1, lz2 = z2;
        for (size_t i = 0; i < n; ++i) {
            double x = buf[i];
            double y = lb0 * x + lz1;
            lz1 = lb1 * x - la1 * y + lz2;
            lz2 = lb2 * x - la2 * y;
            buf[i] = static_cast<float>(y);
        }
        z1 = lz1;
        z2 = lz2;
    }
};

// -----------------------------------------------------------------------------
// Synthetic RIR + Partitioned FFT Convolution Reverb
// -----------------------------------------------------------------------------

std::vector<float> generate_synthetic_rir(const std::string& reverb_type, int sample_rate_hz) {
    double duration_s = 0.4;
    double tau = 0.08;
    if (reverb_type == "hall") {
        duration_s = 1.2;
        tau = 0.25;
    } else if (reverb_type == "plate") {
        duration_s = 0.8;
        tau = 0.15;
    }
    size_t num_samples = static_cast<size_t>(duration_s * sample_rate_hz);
    std::vector<float> rir(num_samples);
    uint32_t state = 123456789u;
    double energy = 0.0;
    for (size_t n = 0; n < num_samples; ++n) {
        state = state * 1664525u + 1013904223u;
        double noise = (static_cast<double>(state) / 4294967296.0) * 2.0 - 1.0;
        double t = static_cast<double>(n) / static_cast<double>(sample_rate_hz);
        double env = std::exp(-t / tau);
        double val = noise * env * 0.7;
        rir[n] = static_cast<float>(val);
        energy += std::abs(val);
    }
    if (energy > 1e-12) {
        float norm = static_cast<float>(1.0 / energy);
        for (float& v : rir) v *= norm;
    }
    return rir;
}

struct CachedFftwPlans {
    static constexpr size_t B = 2048;
    static constexpr size_t N = 2 * B;
    static constexpr size_t C = N / 2 + 1;
    void* plan_fwd = nullptr;
    void* plan_inv = nullptr;

    static const CachedFftwPlans& get() {
        static CachedFftwPlans plans = []() {
            FftwApi& fftw = FftwApi::get();
            std::lock_guard<std::mutex> lock(fftw.plan_mutex);
            float* tmp_td = fftw.alloc_real(N);
            void* tmp_fd = fftw.alloc_complex(C);
            CachedFftwPlans p;
            p.plan_fwd = fftw.plan_r2c_1d(static_cast<int>(N), tmp_td, tmp_fd, 64u);
            p.plan_inv = fftw.plan_c2r_1d(static_cast<int>(N), tmp_fd, tmp_td, 64u);
            fftw.free_mem(tmp_td);
            fftw.free_mem(tmp_fd);
            return p;
        }();
        return plans;
    }
};

struct CachedRirSpectra {
    size_t num_parts = 0;
    std::vector<float> specs; // num_parts * C * 2
};

std::shared_ptr<const CachedRirSpectra> get_cached_rir_spectra(const std::string& reverb_type, int sample_rate_hz) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<const CachedRirSpectra>> cache;
    std::string key = reverb_type + "_" + std::to_string(sample_rate_hz);
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }

    std::vector<float> rir = generate_synthetic_rir(reverb_type, sample_rate_hz);
    FftwApi& fftw = FftwApi::get();
    const auto& plans = CachedFftwPlans::get();
    constexpr size_t B = CachedFftwPlans::B;
    constexpr size_t N = CachedFftwPlans::N;
    constexpr size_t C = CachedFftwPlans::C;

    auto entry = std::make_shared<CachedRirSpectra>();
    entry->num_parts = (rir.size() + B - 1) / B;
    entry->specs.assign(entry->num_parts * C * 2, 0.0f);

    float* td_buf = fftw.alloc_real(N);
    auto* fd_buf = static_cast<float(*)[2]>(fftw.alloc_complex(C));
    for (size_t p = 0; p < entry->num_parts; ++p) {
        std::memset(td_buf, 0, N * sizeof(float));
        size_t start = p * B;
        size_t len = std::min(B, rir.size() - start);
        std::memcpy(td_buf, rir.data() + start, len * sizeof(float));
        fftw.execute_r2c(plans.plan_fwd, td_buf, fd_buf);
        std::memcpy(&entry->specs[p * C * 2], fd_buf, C * 2 * sizeof(float));
    }
    fftw.free_mem(td_buf);
    fftw.free_mem(fd_buf);

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto [it, inserted] = cache.emplace(key, entry);
    return it->second;
}

void fft_convolve_inplace(std::vector<float>& wet, const CachedRirSpectra& rir_spec) {
    if (wet.empty() || rir_spec.num_parts == 0) return;
    FftwApi& fftw = FftwApi::get();
    const auto& plans = CachedFftwPlans::get();

    constexpr size_t B = CachedFftwPlans::B;
    constexpr size_t N = CachedFftwPlans::N;
    constexpr size_t C = CachedFftwPlans::C;
    const size_t num_parts = rir_spec.num_parts;

    // Thread-local FFTW buffers so zero alloc/free per song!
    struct TlsFftBufs {
        float* td = nullptr;
        float (*fd)[2] = nullptr;
        float (*acc)[2] = nullptr;
        TlsFftBufs() {
            FftwApi& f = FftwApi::get();
            td = f.alloc_real(N);
            fd = static_cast<float(*)[2]>(f.alloc_complex(C));
            acc = static_cast<float(*)[2]>(f.alloc_complex(C));
        }
        ~TlsFftBufs() {
            FftwApi& f = FftwApi::get();
            if (td) f.free_mem(td);
            if (fd) f.free_mem(fd);
            if (acc) f.free_mem(acc);
        }
    };
    thread_local TlsFftBufs tls;

    std::vector<float> in_specs(num_parts * C * 2, 0.0f);
    std::vector<float> overlap(B, 0.0f);
    const size_t n_samples = wet.size();
    const size_t n_blocks = (n_samples + B - 1) / B;
    const float inv_n = 1.0f / static_cast<float>(N);
    const float* rir_specs = rir_spec.specs.data();

    size_t ring_idx = 0;
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        size_t offset = blk * B;
        size_t copy_len = std::min(B, n_samples - offset);
        std::memset(tls.td, 0, N * sizeof(float));
        std::memcpy(tls.td, wet.data() + offset, copy_len * sizeof(float));
        fftw.execute_r2c(plans.plan_fwd, tls.td, tls.fd);

        std::memcpy(&in_specs[ring_idx * C * 2], tls.fd, C * 2 * sizeof(float));
        std::memset(tls.acc, 0, C * 2 * sizeof(float));

        for (size_t p = 0; p < num_parts; ++p) {
            size_t idx = (ring_idx + num_parts - p) % num_parts;
            const float* X = &in_specs[idx * C * 2];
            const float* H = &rir_specs[p * C * 2];
            for (size_t k = 0; k < C; ++k) {
                float xr = X[2 * k], xi = X[2 * k + 1];
                float hr = H[2 * k], hi = H[2 * k + 1];
                tls.acc[k][0] += xr * hr - xi * hi;
                tls.acc[k][1] += xr * hi + xi * hr;
            }
        }

        fftw.execute_c2r(plans.plan_inv, tls.acc, tls.td);
        for (size_t i = 0; i < copy_len; ++i) {
            wet[offset + i] = tls.td[i] * inv_n + overlap[i];
        }
        for (size_t i = 0; i < B; ++i) {
            overlap[i] = tls.td[B + i] * inv_n;
        }
        ring_idx = (ring_idx + 1) % num_parts;
    }
}

// -----------------------------------------------------------------------------
// ITU-R BS.1770-4 / EBU R128 Integrated Loudness + 4x True-Peak
// -----------------------------------------------------------------------------

void make_k_weighting_biquads(double sr, Biquad& pre_filter, Biquad& rlb_filter) {
    // Stage 1: High-shelf (+3.999843853973347 dB, f0=1681.974450955533, Q=0.7071752369554196)
    const double db = 3.999843853973347;
    const double f0 = 1681.974450955533;
    const double Q = 0.7071752369554196;
    const double K = std::tan(kPi * f0 / sr);
    const double Vh = std::pow(10.0, db / 20.0);
    const double Vb = std::pow(Vh, 0.4996667741545416);
    const double a0 = 1.0 + K / Q + K * K;
    pre_filter.b0 = (Vh + Vb * K / Q + K * K) / a0;
    pre_filter.b1 = 2.0 * (K * K - Vh) / a0;
    pre_filter.b2 = (Vh - Vb * K / Q + K * K) / a0;
    pre_filter.a1 = 2.0 * (K * K - 1.0) / a0;
    pre_filter.a2 = (1.0 - K / Q + K * K) / a0;

    // Stage 2: RLB high-pass (f0=38.13547087602444, Q=0.5003270373238773)
    const double f0_hp = 38.13547087602444;
    const double Q_hp = 0.5003270373238773;
    const double K_hp = std::tan(kPi * f0_hp / sr);
    const double a0_hp = 1.0 + K_hp / Q_hp + K_hp * K_hp;
    rlb_filter.b0 = 1.0 / a0_hp;
    rlb_filter.b1 = -2.0 / a0_hp;
    rlb_filter.b2 = 1.0 / a0_hp;
    rlb_filter.a1 = 2.0 * (K_hp * K_hp - 1.0) / a0_hp;
    rlb_filter.a2 = (1.0 - K_hp / Q_hp + K_hp * K_hp) / a0_hp;
}

double compute_integrated_lufs(const float* left, const float* right, size_t n, int channels, int sr) {
    if (n == 0) return -70.0;
    Biquad pre_l, rlb_l, pre_r, rlb_r;
    make_k_weighting_biquads(sr, pre_l, rlb_l);
    make_k_weighting_biquads(sr, pre_r, rlb_r);

    const size_t step = std::max<size_t>(1, static_cast<size_t>(std::llround(0.1 * sr)));
    const size_t block_len = step * 4; // 400 ms

    std::vector<double> step_energy_l;
    std::vector<double> step_energy_r;
    step_energy_l.reserve(n / step + 1);
    if (channels == 2) step_energy_r.reserve(n / step + 1);

    for (size_t start = 0; start < n; start += step) {
        size_t end = std::min(n, start + step);
        double sum_l = 0.0;
        double sum_r = 0.0;
        for (size_t i = start; i < end; ++i) {
            float xl = rlb_l.process(pre_l.process(left[i]));
            sum_l += static_cast<double>(xl) * xl;
            if (channels == 2 && right) {
                float xr = rlb_r.process(pre_r.process(right[i]));
                sum_r += static_cast<double>(xr) * xr;
            }
        }
        step_energy_l.push_back(sum_l);
        if (channels == 2) step_energy_r.push_back(sum_r);
    }

    const size_t num_steps = step_energy_l.size();
    if (num_steps < 4) {
        double mean_l = 0.0, mean_r = 0.0;
        for (double e : step_energy_l) mean_l += e;
        mean_l /= static_cast<double>(n);
        if (channels == 2) {
            for (double e : step_energy_r) mean_r += e;
            mean_r /= static_cast<double>(n);
        }
        double z = mean_l + mean_r;
        if (z <= 1e-12) return -70.0;
        return -0.691 + 10.0 * std::log10(z);
    }

    std::vector<double> block_z;
    block_z.reserve(num_steps - 3);
    for (size_t b = 0; b + 3 < num_steps; ++b) {
        double e_l = (step_energy_l[b] + step_energy_l[b + 1] + step_energy_l[b + 2] + step_energy_l[b + 3]) / static_cast<double>(block_len);
        double e_r = 0.0;
        if (channels == 2) {
            e_r = (step_energy_r[b] + step_energy_r[b + 1] + step_energy_r[b + 2] + step_energy_r[b + 3]) / static_cast<double>(block_len);
        }
        double z = e_l + e_r;
        if (z > 1e-12) {
            double l = -0.691 + 10.0 * std::log10(z);
            if (l >= -70.0) block_z.push_back(z);
        }
    }
    if (block_z.empty()) return -70.0;

    double abs_mean = 0.0;
    for (double z : block_z) abs_mean += z;
    abs_mean /= static_cast<double>(block_z.size());
    double gamma_r = -0.691 + 10.0 * std::log10(abs_mean) - 10.0;
    double z_thresh = std::pow(10.0, (gamma_r + 0.691) / 10.0);

    double rel_sum = 0.0;
    size_t rel_cnt = 0;
    for (double z : block_z) {
        if (z >= z_thresh) {
            rel_sum += z;
            ++rel_cnt;
        }
    }
    if (rel_cnt == 0) return -70.0;
    return -0.691 + 10.0 * std::log10(rel_sum / static_cast<double>(rel_cnt));
}

// ITU-R BS.1770-4 4x oversampling polyphase FIR coefficients (4 phases x 12 taps)
constexpr float kTruePeakFir[4][12] = {
    {0.0017089843750f, -0.0291748046875f, -0.0189208984375f, -0.0083007812500f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
};

// Clean 4x windowed-sinc polyphase filter (4 phases x 12 taps) for true peak
struct Polyphase4x {
    float taps[4][12];
    Polyphase4x() {
        for (int p = 0; p < 4; ++p) {
            double sum = 0.0;
            for (int k = 0; k < 12; ++k) {
                double t = (static_cast<double>(k) - 5.0) - static_cast<double>(p) / 4.0;
                double sinc = (std::abs(t) < 1e-9) ? 1.0 : std::sin(kPi * t) / (kPi * t);
                double win = 0.54 - 0.46 * std::cos(2.0 * kPi * (static_cast<double>(k) + (1.0 - p / 4.0) * 0.0) / 11.0);
                double v = sinc * win;
                taps[p][k] = static_cast<float>(v);
                sum += v;
            }
            for (int k = 0; k < 12; ++k) {
                taps[p][k] = static_cast<float>(taps[p][k] / sum);
            }
        }
    }
};

float measure_true_peak(const float* buf, size_t n) {
    static const Polyphase4x poly;
    float peak = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float ax = std::abs(buf[i]);
        if (ax > peak) peak = ax;
        if (ax > 0.25f && i >= 6 && i + 6 < n) {
            for (int p = 1; p < 4; ++p) {
                float acc = 0.0f;
                for (int k = 0; k < 12; ++k) {
                    acc += buf[i + static_cast<size_t>(k) - 5] * poly.taps[p][k];
                }
                float ap = std::abs(acc);
                if (ap > peak) peak = ap;
            }
        }
    }
    return peak;
}

void apply_lookahead_limiter(float* left, float* right, size_t n, int channels, int sr, float ceiling_lin) {
    if (n == 0) return;
    const size_t lookahead = std::max<size_t>(1, static_cast<size_t>(0.005 * sr)); // 5 ms
    const float release_coeff = static_cast<float>(std::exp(-1.0 / (0.050 * sr)));
    float gain = 1.0f;

    // Pass 1: smooth lookahead gain reduction
    for (size_t i = 0; i < n; ++i) {
        size_t end = std::min(n, i + lookahead);
        float max_p = 0.0f;
        for (size_t j = i; j < end; ++j) {
            float al = std::abs(left[j]);
            if (al > max_p) max_p = al;
            if (channels == 2 && right) {
                float ar = std::abs(right[j]);
                if (ar > max_p) max_p = ar;
            }
        }
        float target_gain = (max_p > ceiling_lin) ? (ceiling_lin / max_p) : 1.0f;
        if (target_gain < gain) {
            gain = target_gain;
        } else {
            gain = release_coeff * gain + (1.0f - release_coeff) * target_gain;
        }
        left[i] *= gain;
        if (channels == 2 && right) right[i] *= gain;
    }

    // Pass 2: safety true-peak trim if inter-sample peak still slightly exceeds ceiling
    float tp = measure_true_peak(left, n);
    if (channels == 2 && right) {
        tp = std::max(tp, measure_true_peak(right, n));
    }
    if (tp > ceiling_lin) {
        float trim = (ceiling_lin * 0.998f) / tp;
        for (size_t i = 0; i < n; ++i) {
            left[i] *= trim;
            if (channels == 2 && right) right[i] *= trim;
        }
    }
}

// -----------------------------------------------------------------------------
// Compand (Spec 22 §3.1 calibrated: matches FFmpeg compand=attacks=0.008:decays=0.12:points=-80/-80|-54/-54|-30/-18|-14/-11|0/-9.5)
// -----------------------------------------------------------------------------

void apply_bus_compand(float* left, float* right, size_t n, int channels, int sr) {
    const double alpha_a = 1.0 - std::exp(-1.0 / (0.008 * sr));
    const double alpha_r = 1.0 - std::exp(-1.0 / (0.12 * sr));
    double env = 0.0;

    auto transfer_db = [](double in_db) -> double {
        if (in_db <= -54.0) return in_db;
        if (in_db <= -30.0) {
            // (-54,-54) to (-30,-18): smooth active-signal onset lift, zero floor lift below -54 dB
            return -54.0 + (in_db + 54.0) * (36.0 / 24.0);
        }
        if (in_db <= -14.0) {
            // (-30,-18) to (-14,-11): 2.29:1 chord-body glue
            return -18.0 + (in_db + 30.0) * (7.0 / 16.0);
        }
        if (in_db <= 0.0) {
            // (-14,-11) to (0,-9.5): firm peak/transient glue
            return -11.0 + (in_db + 14.0) * (1.5 / 14.0);
        }
        return -9.5;
    };

    for (size_t i = 0; i < n; ++i) {
        double level = std::abs(static_cast<double>(left[i]));
        if (channels == 2 && right) {
            level = std::max(level, std::abs(static_cast<double>(right[i])));
        }
        double alpha = (level > env) ? alpha_a : alpha_r;
        env += alpha * (level - env);
        double gain = 1.0;
        if (env > 1e-6) {
            double in_db = 20.0 * std::log10(env);
            double out_db = transfer_db(in_db);
            gain = std::pow(10.0, (out_db - in_db) / 20.0);
        }
        left[i] = static_cast<float>(left[i] * gain);
        if (channels == 2 && right) {
            right[i] = static_cast<float>(right[i] * gain);
        }
    }
}

// -----------------------------------------------------------------------------
// Deterministic Room / Tape Noise Floor (Spec 20 §4.1)
// -----------------------------------------------------------------------------

void add_noise_floor_channel(
    float* buf,
    size_t n,
    double sr,
    double target_db,
    bool tape_bandlimit,
    uint64_t seed
) {
    if (n == 0) return;
    uint64_t state = seed ? seed : 0x9e3779b97f4a7c15ULL;
    auto next_white = [&state]() -> double {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t x = state * 2685821657736338717ULL;
        // Convert top 53 bits to [-1.0, 1.0]
        double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        return u * 2.0 - 1.0;
    };

    std::vector<float> noise(n);
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0, b4 = 0.0, b5 = 0.0, b6 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double white = next_white();
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        double pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        noise[i] = static_cast<float>(pink);
    }

    // High-pass both pink and tape noise at 150 Hz so ambient floor does not inflate Octaves 1-2 bass CQT
    Biquad hp = Biquad::highpass(sr, 150.0);
    hp.process_inplace(noise.data(), n);
    if (tape_bandlimit) {
        Biquad lp = Biquad::lowpass(sr, 6500.0);
        lp.process_inplace(noise.data(), n);
    }

    double energy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(noise[i]);
        energy += v * v;
    }
    double rms = std::sqrt(energy / static_cast<double>(n));
    if (rms <= 1e-12) return;
    float scale = static_cast<float>(std::pow(10.0, target_db / 20.0) / rms);
    for (size_t i = 0; i < n; ++i) {
        buf[i] += noise[i] * scale;
    }
}

void apply_noise_floor(
    float* left,
    float* right,
    size_t n,
    int channels,
    int sr,
    double target_db,
    const std::string& noise_type,
    uint64_t seed
) {
    if (n == 0 || target_db <= -100.0 || noise_type.empty() || noise_type == "none" || noise_type == "off") {
        return;
    }
    bool tape = (noise_type == "tape");
    add_noise_floor_channel(left, n, static_cast<double>(sr), target_db, tape, seed);
    if (channels == 2 && right) {
        add_noise_floor_channel(right, n, static_cast<double>(sr), target_db, tape, seed ^ 0x517cc1b727220a95ULL);
    }
}

// -----------------------------------------------------------------------------
// Simple WAV Reader (16-bit/24-bit/32-bit PCM or 32-bit float)
// -----------------------------------------------------------------------------

std::vector<float> read_wav_mono(const std::string& path, int& out_sr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open WAV: " + path);
    char riff[12];
    ifs.read(riff, 12);
    if (!ifs || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Invalid WAV header: " + path);
    }
    uint16_t audio_fmt = 1, num_channels = 1, bits_per_sample = 16;
    uint32_t sample_rate = 22050;
    std::vector<float> out;

    while (ifs) {
        char chunk_id[4];
        uint32_t chunk_size = 0;
        ifs.read(chunk_id, 4);
        ifs.read(reinterpret_cast<char*>(&chunk_size), 4);
        if (!ifs) break;

        if (std::memcmp(chunk_id, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(chunk_size);
            ifs.read(reinterpret_cast<char*>(fmt.data()), chunk_size);
            if (chunk_size >= 16) {
                std::memcpy(&audio_fmt, &fmt[0], 2);
                std::memcpy(&num_channels, &fmt[2], 2);
                std::memcpy(&sample_rate, &fmt[4], 4);
                std::memcpy(&bits_per_sample, &fmt[14], 2);
            }
            out_sr = static_cast<int>(sample_rate);
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            std::vector<uint8_t> data(chunk_size);
            ifs.read(reinterpret_cast<char*>(data.data()), chunk_size);
            size_t bytes_per_sample = bits_per_sample / 8;
            size_t frame_bytes = bytes_per_sample * num_channels;
            size_t num_frames = (frame_bytes > 0) ? (chunk_size / frame_bytes) : 0;
            out.resize(num_frames);
            for (size_t i = 0; i < num_frames; ++i) {
                double sum = 0.0;
                for (uint16_t ch = 0; ch < num_channels; ++ch) {
                    const uint8_t* ptr = &data[i * frame_bytes + ch * bytes_per_sample];
                    double val = 0.0;
                    if (audio_fmt == 3 && bits_per_sample == 32) {
                        float f = 0.0f;
                        std::memcpy(&f, ptr, 4);
                        val = f;
                    } else if (bits_per_sample == 16) {
                        int16_t s = 0;
                        std::memcpy(&s, ptr, 2);
                        val = static_cast<double>(s) / 32768.0;
                    } else if (bits_per_sample == 24) {
                        int32_t s = (ptr[0]) | (ptr[1] << 8) | (static_cast<int8_t>(ptr[2]) << 16);
                        val = static_cast<double>(s) / 8388608.0;
                    } else if (bits_per_sample == 32) {
                        int32_t s = 0;
                        std::memcpy(&s, ptr, 4);
                        val = static_cast<double>(s) / 2147483648.0;
                    }
                    sum += val;
                }
                out[i] = static_cast<float>(sum / num_channels);
            }
        } else {
            ifs.seekg(chunk_size, std::ios::cur);
        }
        if (chunk_size & 1) ifs.seekg(1, std::ios::cur);
    }
    return out;
}

struct FlacDecodeCtx {
    std::vector<float> mono;
    int sample_rate = 0;
    bool had_error = false;
};

int flac_decode_write_cb(
    const void*,
    const FlacFrameHeader* frame,
    const int32_t* const* buffer,
    void* client_data
) {
    auto* ctx = static_cast<FlacDecodeCtx*>(client_data);
    const uint32_t n = frame->blocksize;
    const uint32_t ch = frame->channels;
    const uint32_t bps = frame->bits_per_sample;
    if (ctx->sample_rate == 0) {
        ctx->sample_rate = static_cast<int>(frame->sample_rate);
    }
    if (n == 0 || ch == 0 || bps == 0) return 0;

    const double inv_scale = 1.0 / static_cast<double>(1ULL << (bps - 1));
    const size_t base = ctx->mono.size();
    ctx->mono.resize(base + n);
    if (ch == 1) {
        const int32_t* c0 = buffer[0];
        for (uint32_t i = 0; i < n; ++i) {
            ctx->mono[base + i] = static_cast<float>(static_cast<double>(c0[i]) * inv_scale);
        }
    } else {
        const double inv_ch_scale = inv_scale / static_cast<double>(ch);
        for (uint32_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (uint32_t c = 0; c < ch; ++c) {
                sum += static_cast<double>(buffer[c][i]);
            }
            ctx->mono[base + i] = static_cast<float>(sum * inv_ch_scale);
        }
    }
    return 0; // FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE
}

void flac_decode_error_cb(const void*, int, void* client_data) {
    auto* ctx = static_cast<FlacDecodeCtx*>(client_data);
    ctx->had_error = true;
}

std::vector<float> read_flac_mono(const std::string& path, int& out_sr) {
    const FlacApi& flac = FlacApi::get();
    void* dec = flac.decoder_new();
    if (!dec) throw std::runtime_error("FLAC__stream_decoder_new failed");

    FlacDecodeCtx ctx;
    ctx.mono.reserve(static_cast<size_t>(std::max(out_sr, 22050)) * 120);

    int init_st = flac.decoder_init_file(
        dec, path.c_str(), flac_decode_write_cb, nullptr, flac_decode_error_cb, &ctx
    );
    if (init_st != 0) {
        flac.decoder_delete(dec);
        throw std::runtime_error("FLAC__stream_decoder_init_file failed: " + path);
    }

    int ok = flac.decoder_process_until_end(dec);
    flac.decoder_finish(dec);
    flac.decoder_delete(dec);

    if (!ok || ctx.had_error) {
        throw std::runtime_error("FLAC decoding failed: " + path);
    }
    if (ctx.sample_rate > 0) out_sr = ctx.sample_rate;
    return std::move(ctx.mono);
}

std::vector<float> read_audio_mono(const std::string& path, int& out_sr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open audio file: " + path);
    char magic[4] = {0, 0, 0, 0};
    ifs.read(magic, 4);
    ifs.close();
    if (std::memcmp(magic, "fLaC", 4) == 0) {
        return read_flac_mono(path, out_sr);
    }
    return read_wav_mono(path, out_sr);
}

std::string sha256_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for sha256: " + path);
    Sha256Stream stream;
    char buf[65536];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        std::streamsize got = ifs.gcount();
        if (got > 0) stream.update(buf, static_cast<size_t>(got));
    }
    return stream.finalize_hex();
}

} // namespace

FlacResult encode_flac_from_float(
    const float* left,
    const float* right,
    size_t num_frames,
    const std::string& out_flac_path,
    int sample_rate_hz,
    int bit_depth,
    int channels
) {
    std::filesystem::path p(out_flac_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    const FlacApi& flac = FlacApi::get();
    void* enc = flac.encoder_new();
    if (!enc) throw std::runtime_error("FLAC__stream_encoder_new failed");

    flac.set_channels(enc, static_cast<unsigned>(channels));
    flac.set_bits_per_sample(enc, static_cast<unsigned>(bit_depth));
    flac.set_sample_rate(enc, static_cast<unsigned>(sample_rate_hz));
    flac.set_compression_level(enc, 5);
    flac.set_total_samples_estimate(enc, static_cast<uint64_t>(num_frames));

    int init_st = flac.init_file(enc, out_flac_path.c_str(), nullptr, nullptr);
    if (init_st != 0) {
        flac.encoder_delete(enc);
        throw std::runtime_error("FLAC__stream_encoder_init_file failed: " + out_flac_path);
    }

    constexpr size_t kChunk = 8192;
    std::vector<int32_t> pcm(kChunk * static_cast<size_t>(channels));
    const double scale = (bit_depth == 16) ? 32767.0 : 8388607.0;
    const int32_t min_v = (bit_depth == 16) ? -32768 : -8388608;
    const int32_t max_v = (bit_depth == 16) ? 32767 : 8388607;

    for (size_t off = 0; off < num_frames; off += kChunk) {
        size_t cnt = std::min(kChunk, num_frames - off);
        if (channels == 1) {
            for (size_t i = 0; i < cnt; ++i) {
                long v = std::lrint(static_cast<double>(left[off + i]) * scale);
                if (v < min_v) v = min_v;
                if (v > max_v) v = max_v;
                pcm[i] = static_cast<int32_t>(v);
            }
        } else {
            for (size_t i = 0; i < cnt; ++i) {
                long vl = std::lrint(static_cast<double>(left[off + i]) * scale);
                long vr = std::lrint(static_cast<double>((right ? right[off + i] : left[off + i])) * scale);
                if (vl < min_v) vl = min_v;
                if (vl > max_v) vl = max_v;
                if (vr < min_v) vr = min_v;
                if (vr > max_v) vr = max_v;
                pcm[2 * i] = static_cast<int32_t>(vl);
                pcm[2 * i + 1] = static_cast<int32_t>(vr);
            }
        }
        flac.process_interleaved(enc, pcm.data(), static_cast<unsigned>(cnt));
    }

    flac.finish(enc);
    flac.encoder_delete(enc);

    FlacResult res;
    res.path = std::filesystem::absolute(p).string();
    res.sha256 = sha256_file(res.path);
    return res;
}

FlacResult mix_and_encode_flac(
    const std::vector<StemBuffer>& stems,
    const std::string& out_flac_path,
    const MixConfig& cfg
) {
    auto t0 = std::chrono::steady_clock::now();
    if (stems.empty()) {
        throw std::invalid_argument("cannot mix an empty role selection");
    }

    size_t max_len = 0;
    size_t v0_len = 0;
    for (const auto& s : stems) {
        if (s.mono.size() > max_len) max_len = s.mono.size();
        if (s.role == "V0" && s.mono.size() > v0_len) v0_len = s.mono.size();
    }
    // v6.1: Never let a trailing V9 cymbal/percussion ring pad the mix past V0 (chords) duration
    if (v0_len > 0 && max_len > v0_len) {
        max_len = v0_len;
    }
    if (max_len == 0) max_len = 1;

    std::vector<float> left(max_len, 0.0f);
    std::vector<float> right;
    if (cfg.channels == 2) right.assign(max_len, 0.0f);

    const double sr = static_cast<double>(cfg.sample_rate_hz);

    for (const auto& s : stems) {
        if (s.mono.empty()) continue;
        std::vector<float> work = s.mono;

        double gain_db = 0.0;
        auto it = cfg.role_gains_db.find(s.role);
        if (it != cfg.role_gains_db.end()) gain_db = it->second;
        const float gain_lin = static_cast<float>(std::pow(10.0, gain_db / 20.0));
        for (float& x : work) x *= gain_lin;

        if (s.role == "V1") {
            for (float& x : work) {
                x = x - 0.05f * x * x * x;
            }
            Biquad lp = Biquad::lowpass(sr, 3500.0);
            lp.process_inplace(work.data(), work.size());
        } else if (s.role == "V2") {
            // Spec 22 §5.2 / v6.1: Vocal-band mid presence on V2 stem (LPF lifted to 9 kHz to preserve upper-extension harmonics)
            Biquad hp = Biquad::highpass(sr, 220.0);
            Biquad pk = Biquad::peaking(sr, 1200.0, 1.5, 1.0);
            Biquad lp = Biquad::lowpass(sr, 9000.0);
            hp.process_inplace(work.data(), work.size());
            pk.process_inplace(work.data(), work.size());
            lp.process_inplace(work.data(), work.size());
        } else if (s.role == "V0") {
            if (cfg.power_chord_distortion) {
                const std::string& amp = cfg.amp_profile.empty() ? std::string("classic_rock") : cfg.amp_profile;
                if (amp == "acoustic_dry") {
                    // Clean / acoustic power chord bypass
                } else if (amp == "clean_crunch") {
                    Biquad ls1 = Biquad::lowshelf(sr, 100.0, -2.0);
                    ls1.process_inplace(work.data(), work.size());
                    for (float& x : work) {
                        float c = std::max(-1.0f, std::min(1.0f, x));
                        x = 1.2f * c * (1.0f - (c * c) * 0.25f);
                    }
                    Biquad hs = Biquad::highshelf(sr, 5500.0, -1.5);
                    hs.process_inplace(work.data(), work.size());
                } else if (amp == "high_gain_metal") {
                    Biquad ls1 = Biquad::lowshelf(sr, 110.0, -3.5);
                    ls1.process_inplace(work.data(), work.size());
                    for (float& x : work) {
                        x = std::tanh(3.2f * x);
                    }
                    Biquad scoop = Biquad::peaking(sr, 800.0, -3.0, 1.0);
                    Biquad lp = Biquad::lowpass(sr, 4200.0);
                    scoop.process_inplace(work.data(), work.size());
                    lp.process_inplace(work.data(), work.size());
                } else {
                    // classic_rock (default)
                    Biquad ls1 = Biquad::lowshelf(sr, 100.0, -3.0);
                    ls1.process_inplace(work.data(), work.size());
                    for (float& x : work) {
                        float c = std::max(-1.0f, std::min(1.0f, x));
                        x = 1.5f * c * (1.0f - (c * c) / 3.0f);
                    }
                    Biquad hs = Biquad::highshelf(sr, 5000.0, -2.5);
                    Biquad ls2 = Biquad::lowshelf(sr, 250.0, 1.0);
                    hs.process_inplace(work.data(), work.size());
                    ls2.process_inplace(work.data(), work.size());
                }
            }
            if (std::abs(cfg.v0_cab_presence_db) > 0.01) {
                Biquad cab = Biquad::peaking(sr, 3000.0, cfg.v0_cab_presence_db, 1.0);
                cab.process_inplace(work.data(), work.size());
            }
        }

        const size_t n = std::min(work.size(), max_len);
        if (cfg.channels == 2) {
            float pan_l = 0.5f, pan_r = 0.5f;
            if (s.role == "V0") {
                pan_l = 0.6f; pan_r = 0.4f;
            } else if (s.role == "V9") {
                pan_l = 0.4f; pan_r = 0.6f;
            }
            for (size_t i = 0; i < n; ++i) {
                left[i] += pan_l * work[i];
                right[i] += pan_r * work[i];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                left[i] += work[i];
            }
        }
    }

    // Split-band convolution reverb
    if (!cfg.reverb.empty() && cfg.reverb != "none" && cfg.reverb != "off" && cfg.reverb != "false") {
        auto rir_spec = get_cached_rir_spectra(cfg.reverb, cfg.sample_rate_hz);
        std::vector<float> wet_l = left;
        Biquad hp_l = Biquad::highpass(sr, 150.0);
        hp_l.process_inplace(wet_l.data(), wet_l.size());
        fft_convolve_inplace(wet_l, *rir_spec);
        for (size_t i = 0; i < max_len; ++i) {
            left[i] = 0.82f * left[i] + 0.18f * wet_l[i];
        }
        if (cfg.channels == 2) {
            std::vector<float> wet_r = right;
            Biquad hp_r = Biquad::highpass(sr, 150.0);
            hp_r.process_inplace(wet_r.data(), wet_r.size());
            fft_convolve_inplace(wet_r, *rir_spec);
            for (size_t i = 0; i < max_len; ++i) {
                right[i] = 0.82f * right[i] + 0.18f * wet_r[i];
            }
        }
    }

    // Micro-tuning pitch drift via libsamplerate
    if (std::abs(cfg.detune_cents) > 0.001) {
        double factor = std::pow(2.0, cfg.detune_cents / 1200.0);
        long target_rate = std::llround(sr * factor);
        double ratio = sr / static_cast<double>(target_rate);
        const SrcApi& src = SrcApi::get();
        long out_frames = static_cast<long>(std::ceil(static_cast<double>(max_len) * ratio)) + 16;

        if (cfg.channels == 2) {
            std::vector<float> interleaved_in(max_len * 2);
            for (size_t i = 0; i < max_len; ++i) {
                interleaved_in[2 * i] = left[i];
                interleaved_in[2 * i + 1] = right[i];
            }
            std::vector<float> interleaved_out(static_cast<size_t>(out_frames) * 2, 0.0f);
            SrcData sd{};
            sd.data_in = interleaved_in.data();
            sd.data_out = interleaved_out.data();
            sd.input_frames = static_cast<long>(max_len);
            sd.output_frames = out_frames;
            sd.end_of_input = 1;
            sd.src_ratio = ratio;
            src.src_simple(&sd, 2, 2); // SRC_SINC_FASTEST
            max_len = static_cast<size_t>(sd.output_frames_gen);
            left.resize(max_len);
            right.resize(max_len);
            for (size_t i = 0; i < max_len; ++i) {
                left[i] = interleaved_out[2 * i];
                right[i] = interleaved_out[2 * i + 1];
            }
        } else {
            std::vector<float> out_buf(static_cast<size_t>(out_frames), 0.0f);
            SrcData sd{};
            sd.data_in = left.data();
            sd.data_out = out_buf.data();
            sd.input_frames = static_cast<long>(max_len);
            sd.output_frames = out_frames;
            sd.end_of_input = 1;
            sd.src_ratio = ratio;
            src.src_simple(&sd, 2, 1); // SRC_SINC_FASTEST
            max_len = static_cast<size_t>(sd.output_frames_gen);
            out_buf.resize(max_len);
            left = std::move(out_buf);
        }
    }

    // Studio Production FX (Spec 22 §3.1 calibrated: 140Hz -4.0dB low-shelf, 650Hz +5.8dB mid bell, 1800Hz +3.6dB high-shelf, EQ tilt, tape saturation, bracketed bus compand)
    if (cfg.production_fx) {
        {
            Biquad sub_l = Biquad::lowshelf(sr, 140.0, -4.0);
            Biquad mid_l = Biquad::peaking(sr, 650.0, 5.8, 0.65);
            Biquad pres_l = Biquad::highshelf(sr, 1800.0, 2.6);
            sub_l.process_inplace(left.data(), max_len);
            mid_l.process_inplace(left.data(), max_len);
            pres_l.process_inplace(left.data(), max_len);
            if (cfg.channels == 2) {
                Biquad sub_r = Biquad::lowshelf(sr, 140.0, -4.0);
                Biquad mid_r = Biquad::peaking(sr, 650.0, 5.8, 0.65);
                Biquad pres_r = Biquad::highshelf(sr, 1800.0, 2.6);
                sub_r.process_inplace(right.data(), max_len);
                mid_r.process_inplace(right.data(), max_len);
                pres_r.process_inplace(right.data(), max_len);
            }
        }
        if (std::abs(cfg.eq_tilt_db) > 0.01) {
            Biquad ls_l = Biquad::lowshelf(sr, 1500.0, cfg.eq_tilt_db);
            Biquad hs_l = Biquad::highshelf(sr, 1500.0, -cfg.eq_tilt_db);
            ls_l.process_inplace(left.data(), max_len);
            hs_l.process_inplace(left.data(), max_len);
            if (cfg.channels == 2) {
                Biquad ls_r = Biquad::lowshelf(sr, 1500.0, cfg.eq_tilt_db);
                Biquad hs_r = Biquad::highshelf(sr, 1500.0, -cfg.eq_tilt_db);
                ls_r.process_inplace(right.data(), max_len);
                hs_r.process_inplace(right.data(), max_len);
            }
        }
        for (size_t i = 0; i < max_len; ++i) {
            float xl = left[i];
            left[i] = xl - 0.1f * xl * xl * xl;
        }
        if (cfg.channels == 2) {
            for (size_t i = 0; i < max_len; ++i) {
                float xr = right[i];
                right[i] = xr - 0.1f * xr * xr * xr;
            }
        }
        apply_bus_compand(left.data(), cfg.channels == 2 ? right.data() : nullptr, max_len, cfg.channels, cfg.sample_rate_hz);
    }

    // Optional vintage_lofi bandwidth profile (Spec 21 §5.1.A)
    if (cfg.codec_profile == "vintage_lofi") {
        Biquad hp_l = Biquad::highpass(sr, 60.0);
        Biquad lp_l = Biquad::lowpass(sr, 7500.0);
        hp_l.process_inplace(left.data(), max_len);
        lp_l.process_inplace(left.data(), max_len);
        if (cfg.channels == 2) {
            Biquad hp_r = Biquad::highpass(sr, 60.0);
            Biquad lp_r = Biquad::lowpass(sr, 7500.0);
            hp_r.process_inplace(right.data(), max_len);
            lp_r.process_inplace(right.data(), max_len);
        }
    }

    // Two-pass EBU R128 loudness normalization + signal-modulated analog room/amp air + post-loudnorm noise floor + true-peak limiter
    double lufs = compute_integrated_lufs(left.data(), cfg.channels == 2 ? right.data() : nullptr, max_len, cfg.channels, cfg.sample_rate_hz);
    if (lufs > -69.5) {
        double delta_db = cfg.loudness_target_lufs - lufs;
        float gain = static_cast<float>(std::pow(10.0, delta_db / 20.0));
        for (size_t i = 0; i < max_len; ++i) {
            left[i] *= gain;
            if (cfg.channels == 2) right[i] *= gain;
        }
    }
    if (cfg.production_fx && max_len > 0) {
        // Spec 22 §3.1: Warm post-loudnorm tape drive + envelope-gated mid-focused room/amp air
        // Fills inter-harmonic CQT bins on active chord frames while dropping to 0.0 during N silence.
        const float tanh_norm = 1.0f / std::tanh(3.0f);
        const double alpha_env_a = 1.0 - std::exp(-1.0 / (0.015 * sr));
        const double alpha_env_r = 1.0 - std::exp(-1.0 / (0.110 * sr));
        std::vector<float> env(max_len, 0.0f);
        double sq_env = 0.0;
        for (size_t i = 0; i < max_len; ++i) {
            double s = static_cast<double>(left[i]);
            if (cfg.channels == 2) s = 0.5 * (s + static_cast<double>(right[i]));
            double s2 = s * s;
            double a_e = (s2 > sq_env) ? alpha_env_a : alpha_env_r;
            sq_env += a_e * (s2 - sq_env);
            double e = std::sqrt(std::max(0.0, sq_env));
            double eg = std::max(0.0, e - 0.020); // -34 dBFS gate -> 0 during N
            env[i] = static_cast<float>(eg > 0.0 ? std::pow(eg, 0.35) : 0.0);
        }
        // Generate deterministic pink-shaped room/amp air calibrated to Real 1,217 Bass/Mid/High CQT bands
        std::vector<float> air(max_len, 0.0f);
        uint64_t air_seed = (cfg.noise_seed ? cfg.noise_seed : 0x22022022ULL) ^ 0xa5a5a5a55a5a5a5aULL;
        add_noise_floor_channel(air.data(), max_len, sr, 0.0, false, air_seed);
        Biquad air_hp = Biquad::highpass(sr, 70.0);
        Biquad air_mid = Biquad::peaking(sr, 650.0, 9.8, 0.60);
        Biquad air_lp = Biquad::lowpass(sr, 2100.0);
        air_hp.process_inplace(air.data(), max_len);
        air_mid.process_inplace(air.data(), max_len);
        air_lp.process_inplace(air.data(), max_len);
        double air_sq = 0.0;
        for (size_t i = 0; i < max_len; ++i) air_sq += static_cast<double>(air[i]) * air[i];
        float air_scale = static_cast<float>(0.068 / std::sqrt(air_sq / static_cast<double>(max_len) + 1e-12));
        for (size_t i = 0; i < max_len; ++i) {
            float a = air_scale * env[i] * air[i];
            left[i] = std::tanh(3.0f * left[i]) * tanh_norm + a;
            if (cfg.channels == 2) {
                right[i] = std::tanh(3.0f * right[i]) * tanh_norm + a;
            }
        }
        // Re-normalize to exact loudness_target_lufs (-18 LUFS) after tape drive + room air
        double post_lufs = compute_integrated_lufs(left.data(), cfg.channels == 2 ? right.data() : nullptr, max_len, cfg.channels, cfg.sample_rate_hz);
        if (post_lufs > -69.5) {
            double post_delta = cfg.loudness_target_lufs - post_lufs;
            float post_gain = static_cast<float>(std::pow(10.0, post_delta / 20.0));
            for (size_t i = 0; i < max_len; ++i) {
                left[i] *= post_gain;
                if (cfg.channels == 2) right[i] *= post_gain;
            }
        }
    }
    apply_noise_floor(
        left.data(),
        cfg.channels == 2 ? right.data() : nullptr,
        max_len,
        cfg.channels,
        cfg.sample_rate_hz,
        cfg.noise_floor_db,
        cfg.noise_floor_type,
        cfg.noise_seed
    );
    float ceiling_lin = static_cast<float>(std::pow(10.0, cfg.true_peak_ceiling_dbtp / 20.0));
    apply_lookahead_limiter(left.data(), cfg.channels == 2 ? right.data() : nullptr, max_len, cfg.channels, cfg.sample_rate_hz, ceiling_lin);

    auto t1 = std::chrono::steady_clock::now();
    double dsp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    FlacResult res = encode_flac_from_float(
        left.data(),
        cfg.channels == 2 ? right.data() : nullptr,
        max_len,
        out_flac_path,
        cfg.sample_rate_hz,
        cfg.bit_depth,
        cfg.channels
    );
    auto t2 = std::chrono::steady_clock::now();
    res.dsp_ms = dsp_ms;
    res.flac_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return res;
}

FlacResult mix_wav_paths_and_encode_flac(
    const std::vector<std::pair<std::string, std::string>>& track_wav_paths,
    const std::string& out_flac_path,
    const MixConfig& cfg
) {
    auto track_to_role = [](const std::string& track) -> std::string {
        if (track == "chords" || track == "V0") return "V0";
        if (track == "bass" || track == "V1") return "V1";
        if (track == "melody" || track == "V2") return "V2";
        if (track == "percussion" || track == "V9") return "V9";
        return track;
    };

    std::vector<StemBuffer> stems;
    stems.reserve(track_wav_paths.size());
    for (const auto& [track, audio_path] : track_wav_paths) {
        int sr = cfg.sample_rate_hz;
        StemBuffer sb;
        sb.role = track_to_role(track);
        sb.mono = read_audio_mono(audio_path, sr);
        stems.push_back(std::move(sb));
    }
    return mix_and_encode_flac(stems, out_flac_path, cfg);
}

std::vector<MixStemsOutput> mix_stems_batch_native(
    const std::vector<MixStemsJob>& jobs,
    int num_workers
) {
    if (jobs.empty()) return {};
    auto track_to_role = [](const std::string& track) -> std::string {
        if (track == "chords" || track == "V0") return "V0";
        if (track == "bass" || track == "V1") return "V1";
        if (track == "melody" || track == "V2") return "V2";
        if (track == "percussion" || track == "V9") return "V9";
        return track;
    };

    std::vector<MixStemsOutput> outputs(jobs.size());
    int eff_workers = std::max(1, std::min<int>(num_workers, static_cast<int>(jobs.size())));
    std::atomic<size_t> next_idx{0};
    std::mutex exc_mutex;
    std::exception_ptr first_exc = nullptr;

    auto worker_fn = [&]() {
        while (true) {
            {
                std::lock_guard<std::mutex> lock(exc_mutex);
                if (first_exc) return;
            }
            size_t idx = next_idx.fetch_add(1);
            if (idx >= jobs.size()) return;
            try {
                const auto& job = jobs[idx];
                MixStemsOutput out;
                out.ordinal = job.ordinal;
                std::vector<StemBuffer> stems;
                stems.reserve(job.track_paths.size());

                auto td0 = std::chrono::steady_clock::now();
                for (const auto& [track, stem_path] : job.track_paths) {
                    int sr = job.mix_config.sample_rate_hz;
                    StemBuffer sb;
                    sb.role = track_to_role(track);
                    sb.mono = read_audio_mono(stem_path, sr);
                    stems.push_back(std::move(sb));

                    FlacResult sr_rec;
                    sr_rec.path = std::filesystem::absolute(std::filesystem::path(stem_path)).string();
                    sr_rec.sha256 = sha256_file(sr_rec.path);
                    out.stem_records[track] = std::move(sr_rec);
                }
                auto td1 = std::chrono::steady_clock::now();
                out.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

                out.mix_flac = mix_and_encode_flac(stems, job.out_mix_flac_path, job.mix_config);
                outputs[idx] = std::move(out);
            } catch (...) {
                std::lock_guard<std::mutex> lock(exc_mutex);
                if (!first_exc) first_exc = std::current_exception();
                return;
            }
        }
    };

    if (eff_workers == 1) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(eff_workers);
        for (int t = 0; t < eff_workers; ++t) threads.emplace_back(worker_fn);
        for (auto& th : threads) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
    return outputs;
}

} // namespace pcg
