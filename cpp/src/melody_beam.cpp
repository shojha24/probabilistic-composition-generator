#include "pcg/melody_beam.hpp"
#include "pcg/py_random.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pcg {
namespace {

inline bool is_ornamental_role(uint8_t r) noexcept {
    return r == static_cast<uint8_t>(MelodyRole::Approach) ||
           r == static_cast<uint8_t>(MelodyRole::Passing) ||
           r == static_cast<uint8_t>(MelodyRole::Neighbor) ||
           r == static_cast<uint8_t>(MelodyRole::Enclosure) ||
           r == static_cast<uint8_t>(MelodyRole::Suspension) ||
           r == static_cast<uint8_t>(MelodyRole::Appoggiatura);
}

inline double candidate_score(
    const MelodyCandPOD& cand,
    int16_t previous_midi,
    const MelodyBeamProfile& profile,
    uint16_t scale_pc_mask,
    bool is_last,
    bool across_rest
) noexcept {
    double log_w = std::log(std::max(cand.weight, 0.0001));
    if (cand.midi < 0) {
        return log_w - (cand.metric_strength == static_cast<uint8_t>(MetricStrength::Strong) ? 1.5 : 0.0);
    }

    double score = log_w;
    if (previous_midi >= 0) {
        int leap = std::abs(static_cast<int>(cand.midi) - static_cast<int>(previous_midi));
        double penalty_rate = across_rest ? 0.08 : 0.22;
        score -= penalty_rate * static_cast<double>(leap);
        if (leap > profile.max_leap_semitones) {
            score -= 100.0;
        } else if (leap > 5) {
            score -= 0.85;
        } else if (leap >= 3 && leap <= 5) {
            score -= 0.35;
        }
        if (!across_rest && (leap == 1 || leap == 2)) {
            score += profile.stepwise_bonus;
        }
    }

    if (cand.midi >= profile.tessitura_min && cand.midi <= profile.tessitura_max) {
        score += 0.75;
    } else {
        int d_min = std::abs(static_cast<int>(cand.midi) - profile.tessitura_min);
        int d_max = std::abs(static_cast<int>(cand.midi) - profile.tessitura_max);
        score -= 0.18 * static_cast<double>(std::min(d_min, d_max));
    }

    if (scale_pc_mask != 0) {
        int pc = cand.midi % 12;
        if ((scale_pc_mask & (1u << pc)) != 0) {
            score += 0.24;
        } else if (cand.role == static_cast<uint8_t>(MelodyRole::ScaleTone)) {
            score -= 0.25;
        }
    }

    if (cand.metric_strength == static_cast<uint8_t>(MetricStrength::Strong)) {
        if (cand.role == static_cast<uint8_t>(MelodyRole::ChordTone) ||
            cand.role == static_cast<uint8_t>(MelodyRole::Extension) ||
            cand.role == static_cast<uint8_t>(MelodyRole::Held)) {
            score += 0.35;
        } else if (cand.role == static_cast<uint8_t>(MelodyRole::Approach) ||
                   cand.role == static_cast<uint8_t>(MelodyRole::Neighbor)) {
            score -= 0.20;
        }
    } else {
        if (is_ornamental_role(cand.role)) {
            score += 2.10;
        }
    }

    if (cand.role == static_cast<uint8_t>(MelodyRole::Extension)) {
        score += 0.25;
    }
    if (is_last && (cand.role == static_cast<uint8_t>(MelodyRole::ChordTone) ||
                    cand.role == static_cast<uint8_t>(MelodyRole::Extension))) {
        score += 0.55;
    }
    return score;
}

struct BeamNode {
    int32_t parent_idx = -1;
    uint16_t cand_idx = 0;
    int16_t last_midi = -1;
    uint8_t last_role = 0;
    uint8_t last_metric = 0;
    uint8_t repeat_count = 0;
    bool had_rest = false;
    int8_t pending_target_pc = -1;
    double score = 0.0;
    double tie_break = 0.0;
};

} // namespace

std::vector<uint16_t> choose_sequence_beam_native(
    const std::vector<std::vector<MelodyCandPOD>>& candidate_lists,
    const std::vector<SlotKeyContextPOD>& contexts,
    const MelodyBeamProfile& profile,
    const std::vector<uint32_t>& tie_mt_state
) {
    const size_t T = candidate_lists.size();
    if (T == 0) return {};

    PyRandom tie_rng;
    tie_rng.set_raw_state(tie_mt_state.data());

    std::vector<BeamNode> arena;
    arena.reserve(T * static_cast<size_t>(profile.beam_width) + 1);
    arena.push_back(BeamNode{}); // root at index 0

    std::vector<int32_t> active_indices = {0};
    std::vector<BeamNode> expanded;
    std::vector<uint16_t> legal_buf;

    for (size_t t = 0; t < T; ++t) {
        const auto& cands = candidate_lists[t];
        const uint16_t scale_mask = (t < contexts.size()) ? contexts[t].scale_pc_mask : 0;
        const bool is_last = (t + 1 == T);

        expanded.clear();
        for (int32_t node_idx : active_indices) {
            const BeamNode& state = arena[node_idx];
            int16_t previous_midi = state.last_midi;
            bool had_rest = state.had_rest;
            int8_t pending = state.pending_target_pc;

            legal_buf.clear();
            for (uint16_t ci = 0; ci < static_cast<uint16_t>(cands.size()); ++ci) {
                const auto& c = cands[ci];
                if (c.midi < 0) {
                    if (pending < 0) legal_buf.push_back(ci);
                    continue;
                }
                if (c.midi < profile.hard_min || c.midi > profile.hard_max) continue;
                if (previous_midi >= 0 && std::abs(static_cast<int>(c.midi) - static_cast<int>(previous_midi)) > profile.max_leap_semitones) {
                    continue;
                }
                if (pending >= 0 && (c.midi % 12) != (pending % 12)) continue;
                legal_buf.push_back(ci);
            }
            if (legal_buf.empty()) {
                for (uint16_t ci = 0; ci < static_cast<uint16_t>(cands.size()); ++ci) {
                    if (cands[ci].midi < 0) legal_buf.push_back(ci);
                }
            }
            if (legal_buf.empty()) {
                for (uint16_t ci = 0; ci < static_cast<uint16_t>(cands.size()); ++ci) {
                    legal_buf.push_back(ci);
                }
            }

            for (uint16_t ci : legal_buf) {
                const auto& c = cands[ci];
                double val = candidate_score(c, previous_midi, profile, scale_mask, is_last, had_rest);

                if (c.midi >= 0 && previous_midi == c.midi && !had_rest) {
                    uint8_t rc = state.repeat_count;
                    if (rc == 1) val -= 0.30;
                    else if (rc == 2) val += profile.repeat_penalty;
                    else if (rc >= 3) val -= 1.50;
                }

                if (c.midi >= 0 && previous_midi >= 0 && node_idx != 0) {
                    if (state.last_role == static_cast<uint8_t>(MelodyRole::Suspension) &&
                        (state.last_metric == static_cast<uint8_t>(MetricStrength::Strong) ||
                         state.last_metric == static_cast<uint8_t>(MetricStrength::Medium)) &&
                        (c.role == static_cast<uint8_t>(MelodyRole::ChordTone) ||
                         c.role == static_cast<uint8_t>(MelodyRole::Extension))) {
                        int diff = static_cast<int>(previous_midi) - static_cast<int>(c.midi);
                        if (diff == 1 || diff == 2) {
                            val += 0.80;
                        }
                    }
                }

                int8_t next_pending = is_ornamental_role(c.role) ? c.resolution_target : -1;

                BeamNode next_node;
                next_node.parent_idx = node_idx;
                next_node.cand_idx = ci;
                next_node.score = state.score + val;
                next_node.tie_break = tie_rng.random();
                next_node.pending_target_pc = next_pending;

                if (c.midi < 0) {
                    next_node.last_midi = state.last_midi;
                    next_node.last_role = state.last_role;
                    next_node.last_metric = state.last_metric;
                    next_node.repeat_count = state.repeat_count;
                    next_node.had_rest = true;
                } else {
                    next_node.last_midi = c.midi;
                    next_node.last_role = c.role;
                    next_node.last_metric = c.metric_strength;
                    next_node.had_rest = false;
                    if (!state.had_rest && state.last_midi == c.midi) {
                        next_node.repeat_count = static_cast<uint8_t>(std::min<int>(255, state.repeat_count + 1));
                    } else {
                        next_node.repeat_count = 1;
                    }
                }
                expanded.push_back(next_node);
            }
        }

        size_t keep = std::min<size_t>(static_cast<size_t>(profile.beam_width), expanded.size());
        std::partial_sort(
            expanded.begin(),
            expanded.begin() + keep,
            expanded.end(),
            [](const BeamNode& a, const BeamNode& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.tie_break < b.tie_break;
            }
        );

        active_indices.clear();
        for (size_t i = 0; i < keep; ++i) {
            active_indices.push_back(static_cast<int32_t>(arena.size()));
            arena.push_back(expanded[i]);
        }
    }

    if (active_indices.empty()) return {};
    std::vector<uint16_t> result(T);
    int32_t cur = active_indices[0];
    for (size_t rev = 0; rev < T; ++rev) {
        size_t t = T - 1 - rev;
        result[t] = arena[cur].cand_idx;
        cur = arena[cur].parent_idx;
    }
    return result;
}

} // namespace pcg
