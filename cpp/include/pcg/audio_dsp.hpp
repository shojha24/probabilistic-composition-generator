#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pcg {

struct StemBuffer {
    std::string role;          // "V0", "V1", "V2", "V9"
    std::vector<float> mono;   // normalized [-1.0f, 1.0f]
};

struct MixConfig {
    int sample_rate_hz = 22050;
    int bit_depth = 16;
    int channels = 1;
    double loudness_target_lufs = -18.0;
    double true_peak_ceiling_dbtp = -1.0;
    std::string reverb;        // "", "room", "plate", "hall"
    double detune_cents = 0.0;
    bool production_fx = false;
    double eq_tilt_db = 0.0;
    double v0_cab_presence_db = 0.0; // +/-1.5 dB @ 3 kHz on V0 (Spec 22 §5.3)
    bool power_chord_distortion = false;
    std::string amp_profile;        // "", "clean_crunch", "classic_rock", "high_gain_metal", "acoustic_dry"
    std::string codec_profile;      // "", "clean", "vintage_lofi"
    double noise_floor_db = -120.0; // <= -100.0 disables noise floor (Spec 20/21)
    std::string noise_floor_type;   // "", "pink", "tape"
    uint64_t noise_seed = 0;
    std::unordered_map<std::string, double> role_gains_db;
};

struct FlacResult {
    std::string path;
    std::string sha256;
    double dsp_ms = 0.0;
    double flac_ms = 0.0;
};

/**
 * Encode planar float buffers (left, optional right) to FLAC on disk and return path + sha256.
 */
FlacResult encode_flac_from_float(
    const float* left,
    const float* right,
    size_t num_frames,
    const std::string& out_flac_path,
    int sample_rate_hz,
    int bit_depth,
    int channels
);

/**
 * T1: Full mixing & mastering DSP graph + FLAC encode + SHA-256.
 */
FlacResult mix_and_encode_flac(
    const std::vector<StemBuffer>& stems,
    const std::string& out_flac_path,
    const MixConfig& cfg
);

/**
 * Load WAV or FLAC stems from disk, mix with DSP graph, and encode mix FLAC.
 */
FlacResult mix_wav_paths_and_encode_flac(
    const std::vector<std::pair<std::string, std::string>>& track_wav_paths,
    const std::string& out_flac_path,
    const MixConfig& cfg
);

struct MixStemsJob {
    int64_t ordinal = 0;
    std::vector<std::pair<std::string, std::string>> track_paths; // (track, path to .wav or .flac)
    std::string out_mix_flac_path;
    MixConfig mix_config;
};

struct MixStemsOutput {
    int64_t ordinal = 0;
    std::unordered_map<std::string, FlacResult> stem_records;
    FlacResult mix_flac;
    double decode_ms = 0.0;
};

/**
 * Multi-threaded batch mixer for pre-rendered WAV/FLAC stems on disk.
 */
std::vector<MixStemsOutput> mix_stems_batch_native(
    const std::vector<MixStemsJob>& jobs,
    int num_workers = 14
);

} // namespace pcg
