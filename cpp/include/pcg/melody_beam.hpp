#pragma once

#include <cstdint>
#include <vector>

namespace pcg {

enum class MelodyRole : uint8_t {
    ChordTone = 0,
    Extension = 1,
    Held = 2,
    Approach = 3,
    Passing = 4,
    Neighbor = 5,
    Enclosure = 6,
    Suspension = 7,
    Appoggiatura = 8,
    ScaleTone = 9,
    Rest = 10
};

enum class MetricStrength : uint8_t {
    Strong = 0,
    Medium = 1,
    Weak = 2,
    Offbeat = 3
};

struct MelodyCandPOD {
    int16_t midi;              // -1 for rest
    double weight;             // raw candidate weight
    uint8_t role;              // MelodyRole
    uint8_t metric_strength;   // MetricStrength
    int8_t resolution_target;  // -1 if none, else 0..11
};

struct MelodyBeamProfile {
    int hard_min = 60;
    int hard_max = 84;
    int tessitura_min = 64;
    int tessitura_max = 79;
    int max_leap_semitones = 12;
    int beam_width = 8;
    double stepwise_bonus = 2.0;
    double repeat_penalty = -0.6;
};

struct SlotKeyContextPOD {
    uint16_t scale_pc_mask = 0; // 12-bit mask of local_key.scale_pcs (0 if none)
};

/**
 * T4: O(1)-state arena beam decoder matching melody_module.py:_choose_sequence_beam bit-for-bit.
 * Returns chosen candidate index per slot.
 */
std::vector<uint16_t> choose_sequence_beam_native(
    const std::vector<std::vector<MelodyCandPOD>>& candidate_lists,
    const std::vector<SlotKeyContextPOD>& contexts,
    const MelodyBeamProfile& profile,
    const std::vector<uint32_t>& tie_mt_state
);

} // namespace pcg
