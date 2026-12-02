#include "pcg/chord_sampler.hpp"

#include <cmath>
#include <vector>

namespace pcg {
namespace {

inline double lam(double n, double discount) noexcept {
    return n / (n + discount);
}

void normalize_addk_sparse(
    size_t V,
    const std::vector<int32_t>& idxs,
    const std::vector<double>& counts,
    double add_k,
    std::vector<double>& dense_out,
    double& n_sum_out
) {
    dense_out.assign(V, 0.0);
    n_sum_out = 0.0;
    if (idxs.empty()) return;
    double denom = 0.0;
    for (size_t i = 0; i < idxs.size(); ++i) {
        n_sum_out += counts[i];
        denom += counts[i] + add_k;
    }
    if (denom <= 0.0) return;
    for (size_t i = 0; i < idxs.size(); ++i) {
        int32_t st = idxs[i];
        if (st >= 0 && static_cast<size_t>(st) < V) {
            dense_out[st] = (counts[i] + add_k) / denom;
        }
    }
}

} // namespace

std::vector<double> stage1_distribution_native(
    const std::vector<double>& l0,
    const std::vector<int32_t>& l1_idx,
    const std::vector<double>& l1_counts,
    const std::vector<int32_t>& l2_idx,
    const std::vector<double>& l2_counts,
    int32_t ctx1_idx,
    double discount,
    double add_k,
    double temperature,
    double epsilon_floor,
    double self_transition_discount
) {
    const size_t V = l0.size();
    if (V == 0) return {};

    std::vector<double> l1, l2;
    double n1 = 0.0, n2 = 0.0;
    normalize_addk_sparse(V, l1_idx, l1_counts, add_k, l1, n1);
    normalize_addk_sparse(V, l2_idx, l2_counts, add_k, l2, n2);

    if (temperature != 1.0 && !l1_idx.empty()) {
        double inv_t = 1.0 / temperature;
        double sum_t = 0.0;
        for (int32_t st : l1_idx) {
            if (st >= 0 && static_cast<size_t>(st) < V && l1[st] > 0.0) {
                l1[st] = std::pow(l1[st], inv_t);
                sum_t += l1[st];
            }
        }
        if (sum_t > 0.0) {
            for (int32_t st : l1_idx) {
                if (st >= 0 && static_cast<size_t>(st) < V) {
                    l1[st] /= sum_t;
                }
            }
        }
    }

    double lam1 = lam(n1, discount);
    double lam2 = lam(n2, discount);

    std::vector<double> result(V, 0.0);
    double total = 0.0;
    for (size_t s = 0; s < V; ++s) {
        double p0 = l0[s];
        double p1 = lam1 * l1[s] + (1.0 - lam1) * p0;
        double pf = lam2 * l2[s] + (1.0 - lam2) * p1;
        result[s] = pf;
        total += pf;
    }

    if (total <= 0.0) {
        return l0;
    }
    for (size_t s = 0; s < V; ++s) {
        result[s] /= total;
    }

    // mix_with_floor
    if (epsilon_floor > 0.0) {
        double mix_sum = 0.0;
        for (size_t s = 0; s < V; ++s) {
            result[s] = (1.0 - epsilon_floor) * result[s] + epsilon_floor * l0[s];
            mix_sum += result[s];
        }
        if (mix_sum > 0.0) {
            for (size_t s = 0; s < V; ++s) result[s] /= mix_sum;
        }
    }

    // self-transition discount
    if (ctx1_idx >= 0 && static_cast<size_t>(ctx1_idx) < V && self_transition_discount < 1.0) {
        double self_prob = result[ctx1_idx];
        if (self_prob > 0.0) {
            double other_total = 0.0;
            for (size_t s = 0; s < V; ++s) {
                if (s != static_cast<size_t>(ctx1_idx)) other_total += result[s];
            }
            if (other_total > 0.0) {
                double removed = self_prob * (1.0 - self_transition_discount);
                result[ctx1_idx] = self_prob * self_transition_discount;
                for (size_t s = 0; s < V; ++s) {
                    if (s != static_cast<size_t>(ctx1_idx)) {
                        result[s] += removed * (result[s] / other_total);
                    }
                }
            }
        }
    }

    return result;
}

} // namespace pcg
