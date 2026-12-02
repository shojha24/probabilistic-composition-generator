#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pcg {

struct MidiFileRecord {
    int64_t ordinal = 0;
    std::string path;
    std::string sha256;
    std::string humanization_seed;
};

/**
 * T5: Parse a scores.txt file (START_SONG_N ... END_SONG), convert Staccato to MIDI events,
 * apply all 11 Sim2Real humanization rules with bit-exact java.util.Random, and write
 * SMF Type-1 .mid files in parallel across std::threads.
 */
std::vector<MidiFileRecord> render_midi_scores_native(
    const std::string& score_path,
    const std::string& output_dir,
    int64_t root_seed,
    int num_workers = 14
);

/**
 * Humanize a single Staccato string and return raw SMF Type-1 bytes (for in-memory handoff).
 */
std::vector<uint8_t> render_staccato_to_midi_bytes_native(
    const std::string& staccato,
    int64_t root_seed,
    int64_t ordinal
);

} // namespace pcg
