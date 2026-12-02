#pragma once

#include "pcg/py_random.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace pcg {

double vl_distance_native(
    const std::vector<int>& a,
    const std::vector<int>& b,
    double unmatched_penalty = 2.0
);

bool low_interval_limit_ok_native(const std::vector<int>& midi);
bool semitone_cluster_ok_native(const std::vector<int>& midi, int min_gap = 13);
double spacing_penalty_native(const std::vector<int>& midi, int max_close_pairs = 2);

struct DoublingResult {
    std::vector<std::vector<std::pair<int, int>>> variants; // (role_idx, pitch)
    std::vector<uint32_t> mt_state;                         // 625 words: 624 mt + mti
};

DoublingResult apply_doubling_variants_native(
    const std::vector<std::pair<int, int>>& assignment, // (role_idx, pitch)
    const std::vector<int>& valid_roles,                // role_idx list
    const std::vector<std::string>& valid_role_names,   // parallel role names for fallback sort tie-break
    const std::vector<std::pair<int, std::vector<int>>>& role_options, // (role_idx, sorted pitches)
    int window_lo,
    int window_hi,
    int max_doublings,
    const std::vector<uint32_t>& mt_state_in,
    int anchor_center,
    int anchor_shift,
    int max_variants,
    int forced_dct_role_idx,                            // -1 if none
    const std::vector<int>& forced_dct_options
);

struct GuitarRealizeResult {
    bool valid = false;
    std::vector<int> pitches;
    std::vector<int> degree_indices;
    std::vector<int> strings;
    int root_fret = 0;
};

GuitarRealizeResult realize_guitar_shape_native(
    const int frets[6],        // -1 for 'x'
    const int deg_indices[6],
    int root_string_idx,       // 0..5
    int native_root_pc,        // -1 if unset
    bool open_only,
    int chord_root_pc,
    int max_fret,
    int octave_offset
);

std::vector<std::vector<std::pair<int, int>>> beam_octave_assignment_native(
    const std::vector<std::pair<int, int>>& role_pcs, // (role_idx, pc)
    int window_lo,
    int window_hi,
    int anchor_center,
    const std::vector<int>& prev_midi,
    int beam_width,
    int anchor_shift,
    const std::string& template_name,
    const std::vector<std::tuple<int, int, int>>& role_windows // (role_idx, lo, hi)
);

struct FreePlacementCand {
    std::vector<int> pitches;
    std::vector<int> roles;
    std::vector<int> lh_pitches;
    std::vector<int> rh_pitches;
    bool forced_dct_copy = false;
};

struct PlacementCoreResult {
    std::vector<FreePlacementCand> candidates;
    bool any_clash_clean = false;
    std::vector<uint32_t> mt_state;
};

PlacementCoreResult free_placement_core_native(
    const std::vector<std::pair<int, int>>& role_pcs,
    int window_lo,
    int window_hi,
    int anchor_center,
    const std::vector<int>& prev_midi,
    const std::vector<int>& valid_doubling_roles,
    const std::vector<std::string>& valid_doubling_role_names,
    const std::vector<std::pair<int, int>>& role_pc_lookup,
    int max_doublings,
    const std::vector<uint32_t>& mt_state_in,
    int beam_width,
    int max_candidates,
    int anchor_shift,
    const std::string& template_name,
    int forced_dct_role_idx,
    const std::vector<std::pair<int, int>>& clash_edges,
    int cluster_min_gap,
    int max_base_assignments
);

PlacementCoreResult hand_split_core_native(
    const std::vector<std::pair<int, int>>& role_pcs,
    int lh_lo,
    int lh_hi,
    int rh_lo,
    int rh_hi,
    int lh_max_voices,
    int rh_max_voices,
    int max_hand_span,
    int anchor_center,
    const std::vector<int>& prev_midi,
    const std::vector<int>& valid_doubling_roles,
    const std::vector<std::string>& valid_doubling_role_names,
    const std::vector<std::pair<int, int>>& role_pc_lookup,
    int max_doublings,
    const std::vector<uint32_t>& mt_state_in,
    int beam_width,
    int max_candidates,
    int anchor_shift,
    const std::string& template_name,
    const std::vector<std::tuple<int, int, int>>& role_windows,
    int forced_dct_role_idx,
    const std::vector<std::pair<int, int>>& clash_edges,
    int cluster_min_gap,
    int max_base_assignments
);

std::vector<double> compute_select_base_costs_native(
    const std::vector<std::vector<int>>& cand_pitches,
    const std::vector<std::vector<int>>& cand_roles,
    const std::vector<int>& prev_midi,
    bool has_prev_chord,
    double w_vl,
    double unmatched_penalty,
    double trans_bonus,
    double w_drift,
    int center,
    int drift_free,
    double w_space,
    int max_close_pairs,
    int spacing_floor,
    int spacing_floor_low,
    int required_voices,
    double voice_excess_base,
    double voice_excess_growth
);

} // namespace pcg
