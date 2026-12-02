#pragma once

#include <cstdint>
#include <vector>

namespace pcg {

/**
 * T6: Fast C++ Stage 1 interpolated distribution over V dense states.
 * Computes exact bit-identical probabilities to chord_gen.py:stage1_distribution.
 */
std::vector<double> stage1_distribution_native(
    const std::vector<double>& l0,
    const std::vector<int32_t>& l1_idx,
    const std::vector<double>& l1_counts,
    const std::vector<int32_t>& l2_idx,
    const std::vector<double>& l2_counts,
    int32_t ctx1_idx, // -1 if None
    double discount,
    double add_k,
    double temperature,
    double epsilon_floor,
    double self_transition_discount
);

} // namespace pcg
