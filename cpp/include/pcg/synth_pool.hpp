#pragma once

#include "pcg/audio_dsp.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace pcg {

struct SongStemInput {
    std::string track;          // "chords", "bass", "melody", "percussion", or "mixed"
    std::string role;           // "V0", "V1", "V2", "V9"
    std::string soundfont_path; // optional per-stem override (Spec 22 §5.1); falls back to SongAudioJob::soundfont_path
    std::string midi_path;      // optional if midi_bytes is non-empty
    std::vector<uint8_t> midi_bytes;
    std::string out_flac_path;  // empty if no stem flac requested (e.g. mixed)
};

struct SongAudioJob {
    int64_t ordinal = 0;
    std::string soundfont_path;
    double detune_cents = 0.0; // v6.1: pitch-only FluidSynth tuning (zero time-stretch / label drift)
    std::vector<SongStemInput> stems;
    std::vector<std::string> selected_roles;
    bool render_mix = true;
    std::string out_mix_flac_path;
    MixConfig mix_config;
};

struct SongAudioOutput {
    int64_t ordinal = 0;
    std::unordered_map<std::string, FlacResult> stem_flacs;
    FlacResult mix_flac;
    bool has_mix = false;
    double synth_ms = 0.0;
    double stem_flac_ms = 0.0;
    double mix_dsp_ms = 0.0;
    double mix_flac_ms = 0.0;
};

/**
 * T3 + T1: Concurrent SoundFont-capped FluidSynth pool -> in-memory stem FLAC + mix FLAC.
 */
std::vector<SongAudioOutput> render_audio_batch_native(
    const std::vector<SongAudioJob>& jobs,
    int num_workers = 14
);

} // namespace pcg
