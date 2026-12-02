#include "pcg/voicing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace pcg {
namespace {

// 128-bit MIDI pitch bitset for O(1) variant deduplication
struct PitchBitset {
    uint64_t lo = 0;
    uint64_t hi = 0;

    inline void set(int p) noexcept {
        if (p < 64) lo |= (1ULL << p);
        else hi |= (1ULL << (p - 64));
    }
    inline bool test(int p) const noexcept {
        if (p < 64) return (lo & (1ULL << p)) != 0;
        return (hi & (1ULL << (p - 64))) != 0;
    }
    bool operator==(const PitchBitset& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
};

struct PitchBitsetHash {
    size_t operator()(const PitchBitset& b) const noexcept {
        uint64_t x = b.lo ^ (b.hi * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

uint64_t nCr(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    uint64_t res = 1;
    for (int i = 1; i <= k; ++i) {
        res = res * static_cast<uint64_t>(n - k + i) / static_cast<uint64_t>(i);
    }
    return res;
}

int weighted_octave_choice(
    const int* options,
    size_t n_opts,
    int anchor_center,
    PyRandom& rng,
    int direction_bias
) {
    if (n_opts == 1) return options[0];

    int filtered[64];
    const int* pool = options;
    size_t pool_n = n_opts;

    if (direction_bias > 0) {
        size_t cnt = 0;
        for (size_t i = 0; i < n_opts; ++i) {
            if (options[i] >= anchor_center) filtered[cnt++] = options[i];
        }
        if (cnt > 0 && rng.random() < 0.85) {
            pool = filtered;
            pool_n = cnt;
        }
    } else if (direction_bias < 0) {
        size_t cnt = 0;
        for (size_t i = 0; i < n_opts; ++i) {
            if (options[i] <= anchor_center) filtered[cnt++] = options[i];
        }
        if (cnt > 0 && rng.random() < 0.85) {
            pool = filtered;
            pool_n = cnt;
        }
    }

    double weights[64];
    double total = 0.0;
    for (size_t i = 0; i < pool_n; ++i) {
        double w = 1.0 / (1.0 + static_cast<double>(std::abs(pool[i] - anchor_center)));
        weights[i] = w;
        total += w;
    }
    double r = rng.random() * total;
    double acc = 0.0;
    for (size_t i = 0; i < pool_n; ++i) {
        acc += weights[i];
        if (r <= acc) return pool[i];
    }
    return pool[pool_n - 1];
}

// Role indices matching DEGREE_ORDER: 0=root, 1=3rd, 2=5th, 3=7th, 4=9th, 5=11th, 6=13th
inline bool is_extension_role(int role_idx) noexcept {
    return role_idx >= 3 && role_idx <= 6;
}

} // namespace

double vl_distance_native(
    const std::vector<int>& a,
    const std::vector<int>& b,
    double unmatched_penalty
) {
    if (a.empty() && b.empty()) return 0.0;
    const int n = static_cast<int>(a.size());
    const int m = static_cast<int>(b.size());
    const int size = std::max(n, m);

    // Classic O(N^3) Hungarian (Jonker-Volgenant / Dijkstra potentials) 1-indexed
    constexpr int kStackMax = 32;
    double stack_u[kStackMax + 1]{};
    double stack_v[kStackMax + 1]{};
    int stack_p[kStackMax + 1]{};
    int stack_way[kStackMax + 1]{};
    double stack_minv[kStackMax + 1]{};
    bool stack_used[kStackMax + 1]{};

    std::vector<double> heap_u, heap_v, heap_minv;
    std::vector<int> heap_p, heap_way;
    std::vector<uint8_t> heap_used;

    double* u = stack_u;
    double* v = stack_v;
    int* p = stack_p;
    int* way = stack_way;
    double* minv = stack_minv;
    bool* used = stack_used;

    if (size > kStackMax) {
        heap_u.assign(size + 1, 0.0);
        heap_v.assign(size + 1, 0.0);
        heap_p.assign(size + 1, 0);
        heap_way.assign(size + 1, 0);
        heap_minv.assign(size + 1, 0.0);
        heap_used.assign(size + 1, 0);
        u = heap_u.data();
        v = heap_v.data();
        p = heap_p.data();
        way = heap_way.data();
        minv = heap_minv.data();
    }

    auto cost_at = [&](int i1, int j1) -> double {
        int i = i1 - 1;
        int j = j1 - 1;
        if (i < n && j < m) {
            return static_cast<double>(std::abs(a[i] - b[j]));
        }
        return unmatched_penalty;
    };

    for (int i = 1; i <= size; ++i) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= size; ++j) {
            minv[j] = std::numeric_limits<double>::infinity();
            if (size <= kStackMax) used[j] = false;
            else heap_used[j] = 0;
        }
        do {
            if (size <= kStackMax) used[j0] = true;
            else heap_used[j0] = 1;
            int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= size; ++j) {
                bool is_used = (size <= kStackMax) ? used[j] : (heap_used[j] != 0);
                if (!is_used) {
                    double cur = cost_at(i0, j) - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= size; ++j) {
                bool is_used = (size <= kStackMax) ? used[j] : (heap_used[j] != 0);
                if (is_used) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    double total = 0.0;
    for (int j = 1; j <= size; ++j) {
        if (p[j] > 0) {
            total += cost_at(p[j], j);
        }
    }
    return total;
}

bool low_interval_limit_ok_native(const std::vector<int>& midi) {
    if (midi.size() < 2) return true;
    int buf[32];
    std::vector<int> heap;
    int* s = buf;
    size_t n = midi.size();
    if (n > 32) {
        heap = midi;
        std::sort(heap.begin(), heap.end());
        s = heap.data();
    } else {
        std::copy(midi.begin(), midi.end(), buf);
        std::sort(buf, buf + n);
    }
    for (size_t i = 0; i + 1 < n && s[i] < 55; ++i) {
        int limit = (s[i] < 48) ? 7 : 4;
        if ((s[i + 1] - s[i]) < limit) return false;
    }
    return true;
}

bool semitone_cluster_ok_native(const std::vector<int>& midi, int min_gap) {
    if (midi.size() < 2) return true;
    int buf[32];
    std::vector<int> heap;
    int* s = buf;
    size_t n = midi.size();
    if (n > 32) {
        heap = midi;
        std::sort(heap.begin(), heap.end());
        s = heap.data();
    } else {
        std::copy(midi.begin(), midi.end(), buf);
        std::sort(buf, buf + n);
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            int diff = s[j] - s[i];
            int pc_gap = diff % 12;
            if ((pc_gap == 1 || pc_gap == 11) && diff < min_gap) {
                return false;
            }
        }
    }
    return true;
}

double spacing_penalty_native(const std::vector<int>& midi, int max_close_pairs) {
    if (midi.size() < 2) return 0.0;
    int buf[32];
    std::vector<int> heap;
    int* s = buf;
    size_t n = midi.size();
    if (n > 32) {
        heap = midi;
        std::sort(heap.begin(), heap.end());
        s = heap.data();
    } else {
        std::copy(midi.begin(), midi.end(), buf);
        std::sort(buf, buf + n);
    }
    double penalty = 0.0;
    int close_pairs = 0;
    for (size_t i = 0; i + 1 < n; ++i) {
        int gap = s[i + 1] - s[i];
        if (gap > 12) penalty += 0.3 * static_cast<double>(gap - 12);
        if (gap <= 2) ++close_pairs;
    }
    if (close_pairs > max_close_pairs) {
        penalty += 0.5 * static_cast<double>(close_pairs - max_close_pairs);
    }
    return penalty;
}

DoublingResult apply_doubling_variants_native(
    const std::vector<std::pair<int, int>>& assignment,
    const std::vector<int>& valid_roles,
    const std::vector<std::string>& valid_role_names,
    const std::vector<std::pair<int, std::vector<int>>>& role_options,
    int window_lo,
    int window_hi,
    int max_doublings,
    const std::vector<uint32_t>& mt_state_in,
    int anchor_center,
    int anchor_shift,
    int max_variants,
    int forced_dct_role_idx,
    const std::vector<int>& forced_dct_options
) {
    (void)window_lo;
    (void)window_hi;

    DoublingResult res;
    res.variants.push_back(assignment);
    res.mt_state = mt_state_in;

    if (max_doublings <= 0) {
        return res;
    }

    PyRandom rng;
    // Sync state from CPython tuple (624 words + mti)
    // We expose a helper via PyRandom::seed_words or direct state copy:
    // Actually let's reconstruct PyRandom state by adding a set_state method?
    // Wait: PyRandom doesn't have set_state yet; let's check if we can pass mt_state cleanly!
    // We'll add set_state / get_state to PyRandom or do it in a moment — let's use a clean helper.
    // Wait: let's make sure PyRandom has set_raw_state/get_raw_state!
    // Since we haven't compiled yet, we can add set_raw_state/get_raw_state to py_random.hpp right after this.
    // Let's write the call assuming PyRandom::set_raw_state(mt_state_in) and rng.get_raw_state().
    rng.set_raw_state(mt_state_in.data());

    int ordinary_budget = max_doublings - (forced_dct_role_idx >= 0 ? 1 : 0);
    if (ordinary_budget < 0) ordinary_budget = 0;

    auto find_role_opts = [&](int r_idx) -> const std::vector<int>* {
        for (const auto& kv : role_options) {
            if (kv.first == r_idx) return &kv.second;
        }
        return nullptr;
    };

    std::unordered_set<PitchBitset, PitchBitsetHash> seen_keys;
    PitchBitset base_key;
    for (const auto& rp : assignment) base_key.set(rp.second);
    seen_keys.insert(base_key);

    if (ordinary_budget > 0 && !valid_roles.empty()) {
        PitchBitset avail;
        int avail_count = 0;
        for (int r : valid_roles) {
            const auto* opts = find_role_opts(r);
            if (!opts) continue;
            for (int p : *opts) {
                if (!base_key.test(p) && !avail.test(p)) {
                    avail.set(p);
                    ++avail_count;
                }
            }
        }
        uint64_t max_reachable = 1;
        int upper_n = std::min(ordinary_budget, avail_count);
        for (int n = 1; n <= upper_n; ++n) {
            max_reachable += nCr(avail_count, n);
        }
        int target_variants = static_cast<int>(std::min<uint64_t>(max_variants, max_reachable));
        int attempts = 0;
        int max_attempts = max_variants * 3;

        while (static_cast<int>(res.variants.size()) < target_variants && attempts < max_attempts) {
            ++attempts;
            int n_doublings = static_cast<int>(rng.randint(1, ordinary_budget));
            std::vector<std::pair<int, int>> current = assignment;
            PitchBitset used = base_key;

            for (int d = 0; d < n_doublings; ++d) {
                int eligible[16];
                size_t elig_n = 0;
                for (int cand_r : valid_roles) {
                    if (cand_r == 1) continue; // "3rd"
                    if (is_extension_role(cand_r)) {
                        bool exists = false;
                        for (const auto& cur_rp : current) {
                            if (cur_rp.first == cand_r) { exists = true; break; }
                        }
                        if (exists) continue;
                    }
                    eligible[elig_n++] = cand_r;
                }
                if (elig_n == 0) break;
                int role = eligible[rng.randbelow(elig_n)];
                const auto* all_opts = find_role_opts(role);
                if (!all_opts) continue;
                int opts_buf[64];
                size_t opts_n = 0;
                for (int p : *all_opts) {
                    if (!used.test(p)) opts_buf[opts_n++] = p;
                }
                if (opts_n == 0) continue;
                int p = weighted_octave_choice(opts_buf, opts_n, anchor_center, rng, anchor_shift);
                current.emplace_back(role, p);
                used.set(p);
            }
            if (seen_keys.insert(used).second) {
                res.variants.push_back(std::move(current));
            }
        }
    }

    // Deterministic fallback
    struct FallbackItem {
        int key_dist;
        std::string role_name;
        int role_idx;
        int pitch;
    };
    std::vector<FallbackItem> all_options;
    for (size_t idx = 0; idx < valid_roles.size(); ++idx) {
        int r = valid_roles[idx];
        const auto* opts = find_role_opts(r);
        if (!opts) continue;
        for (int p : *opts) {
            int dist = std::abs(p - anchor_center);
            bool wrong_side = (anchor_shift > 0 && p < anchor_center) ||
                              (anchor_shift < 0 && p > anchor_center);
            all_options.push_back({dist + (wrong_side ? 2 : 0), valid_role_names[idx], r, p});
        }
    }
    std::sort(all_options.begin(), all_options.end(), [](const FallbackItem& a, const FallbackItem& b) {
        if (a.key_dist != b.key_dist) return a.key_dist < b.key_dist;
        if (a.role_name != b.role_name) return a.role_name < b.role_name;
        return a.pitch < b.pitch;
    });

    {
        std::vector<std::pair<int, int>> current = assignment;
        PitchBitset used = base_key;
        int added = 0;
        for (const auto& item : all_options) {
            if (added >= ordinary_budget) break;
            if (used.test(item.pitch)) continue;
            if (item.role_idx == 1) continue; // "3rd"
            if (is_extension_role(item.role_idx)) {
                bool exists = false;
                for (const auto& cur_rp : current) {
                    if (cur_rp.first == item.role_idx) { exists = true; break; }
                }
                if (exists) continue;
            }
            current.emplace_back(item.role_idx, item.pitch);
            used.set(item.pitch);
            ++added;
        }
        if (ordinary_budget > 0 && !valid_roles.empty()) {
            // Python's seen_keys holds frozensets while fallback checks tuple(sorted(used)),
            // so fallback is always appended when random search ran.
            res.variants.push_back(std::move(current));
        } else if (seen_keys.insert(used).second) {
            res.variants.push_back(std::move(current));
        }
    }

    // Forced DCT octave copy
    if (forced_dct_role_idx >= 0 && !forced_dct_options.empty()) {
        std::vector<std::vector<std::pair<int, int>>> forced_variants;
        for (const auto& current : res.variants) {
            int first_dct_pitch = -1;
            PitchBitset used;
            for (const auto& rp : current) {
                used.set(rp.second);
                if (rp.first == forced_dct_role_idx && first_dct_pitch < 0) {
                    first_dct_pitch = rp.second;
                }
            }
            if (first_dct_pitch < 0) continue;
            int best_p = -1;
            int best_dist = std::numeric_limits<int>::max();
            for (int p : forced_dct_options) {
                if (!used.test(p) && std::abs(p - first_dct_pitch) == 12) {
                    int d = std::abs(p - anchor_center);
                    if (d < best_dist || (d == best_dist && p < best_p)) {
                        best_dist = d;
                        best_p = p;
                    }
                }
            }
            if (best_p >= 0) {
                auto v = current;
                v.emplace_back(forced_dct_role_idx, best_p);
                forced_variants.push_back(std::move(v));
            }
        }
        std::vector<std::vector<std::pair<int, int>>> deduped;
        std::unordered_set<PitchBitset, PitchBitsetHash> seen2;
        auto push_unique = [&](std::vector<std::pair<int, int>>& v) {
            PitchBitset k;
            for (const auto& rp : v) k.set(rp.second);
            if (seen2.insert(k).second) {
                deduped.push_back(std::move(v));
            }
        };
        for (auto& v : forced_variants) push_unique(v);
        for (auto& v : res.variants) push_unique(v);
        res.variants = std::move(deduped);
    }

    if (static_cast<int>(res.variants.size()) > max_variants) {
        res.variants.resize(max_variants);
    }
    rng.get_raw_state(res.mt_state.data());
    return res;
}

namespace {

// Template role target fractions matching voicing/candidates.py TEMPLATE_ROLE_TARGETS
// Indexed by role_idx: 0=root, 1=3rd, 2=5th, 3=7th, 4=9th, 5=11th, 6=13th
const std::array<double, 7>& get_template_targets(const std::string& name) {
    static const std::array<double, 7> kBalanced = {0.18, 0.52, 0.30, 0.56, 0.78, 0.84, 0.90};
    static const std::array<double, 7> kClosed = {0.20, 0.43, 0.31, 0.50, 0.60, 0.67, 0.74};
    static const std::array<double, 7> kOpen = {0.12, 0.46, 0.28, 0.61, 0.75, 0.84, 0.94};
    static const std::array<double, 7> kShellSpread = {0.10, 0.48, 0.25, 0.68, 0.78, 0.88, 0.96};
    static const std::array<double, 7> kTensionTop = {0.10, 0.42, 0.24, 0.55, 0.79, 0.90, 0.98};
    static const std::array<double, 7> kWide = {0.08, 0.46, 0.24, 0.64, 0.82, 0.92, 0.98};
    static const std::array<double, 7> kRareFeature = {0.09, 0.64, 0.34, 0.58, 0.75, 0.87, 0.95};
    static const std::array<double, 7> kRootSpread = {0.10, 0.46, 0.78, 0.61, 0.80, 0.90, 0.98};
    static const std::array<double, 7> kJazzShell = {0.16, 0.38, 0.28, 0.50, 0.74, 0.84, 0.94};
    static const std::array<double, 7> kJazzTensionTop = {0.14, 0.36, 0.25, 0.49, 0.78, 0.89, 0.98};
    static const std::array<double, 7> kJazzRare = {0.12, 0.41, 0.29, 0.59, 0.78, 0.89, 0.97};
    static const std::array<double, 7> kJazzOpen = {0.12, 0.41, 0.31, 0.55, 0.76, 0.87, 0.96};

    if (name == "closed") return kClosed;
    if (name == "open") return kOpen;
    if (name == "shell_spread") return kShellSpread;
    if (name == "tension_top") return kTensionTop;
    if (name == "wide") return kWide;
    if (name == "rare_feature") return kRareFeature;
    if (name == "root_spread") return kRootSpread;
    if (name == "jazz_shell") return kJazzShell;
    if (name == "jazz_tension_top") return kJazzTensionTop;
    if (name == "jazz_rare") return kJazzRare;
    if (name == "jazz_open") return kJazzOpen;
    return kBalanced;
}

inline void build_octave_options(int pc, int lo, int hi, std::vector<int>& out) {
    out.clear();
    int mod = ((pc % 12) + 12) % 12;
    int first = lo + ((mod - (lo % 12) + 12) % 12);
    for (int p = first; p <= hi; p += 12) out.push_back(p);
}

inline FreePlacementCand dedup_sorted_cand(
    const std::vector<std::pair<int, int>>& rp_list,
    bool forced_copy,
    std::vector<int> lh_pitches = {},
    std::vector<int> rh_pitches = {}
) {
    std::pair<int, int> tmp[32];
    size_t n = std::min<size_t>(rp_list.size(), 32);
    for (size_t i = 0; i < n; ++i) tmp[i] = rp_list[i];
    std::stable_sort(tmp, tmp + n, [](const auto& a, const auto& b) {
        return a.second < b.second;
    });
    FreePlacementCand c;
    c.pitches.reserve(n);
    c.roles.reserve(n);
    PitchBitset seen;
    for (size_t i = 0; i < n; ++i) {
        int p = tmp[i].second;
        if (seen.test(p)) continue;
        seen.set(p);
        c.pitches.push_back(p);
        c.roles.push_back(tmp[i].first);
    }
    c.lh_pitches = std::move(lh_pitches);
    c.rh_pitches = std::move(rh_pitches);
    c.forced_dct_copy = forced_copy;
    return c;
}

inline bool candidate_clash_ok(
    const FreePlacementCand& c,
    const std::vector<std::pair<int, int>>& clash_edges,
    int min_gap
) {
    for (const auto& [r1, r2] : clash_edges) {
        for (size_t i = 0; i < c.pitches.size(); ++i) {
            if (c.roles[i] != r1) continue;
            for (size_t j = 0; j < c.pitches.size(); ++j) {
                if (c.roles[j] != r2) continue;
                if (std::abs(c.pitches[i] - c.pitches[j]) < min_gap) return false;
            }
        }
    }
    return true;
}

} // namespace

std::vector<std::vector<std::pair<int, int>>> beam_octave_assignment_native(
    const std::vector<std::pair<int, int>>& role_pcs,
    int window_lo,
    int window_hi,
    int anchor_center,
    const std::vector<int>& prev_midi,
    int beam_width,
    int anchor_shift,
    const std::string& template_name,
    const std::vector<std::tuple<int, int, int>>& role_windows
) {
    const auto& targets = get_template_targets(template_name);
    const double template_weight = (template_name == "balanced") ? 0.12 : 0.38;
    const bool is_jazz = (template_name.rfind("jazz_", 0) == 0);
    const double span = static_cast<double>(window_hi - window_lo);

    std::vector<int> prev_sorted = prev_midi;
    std::sort(prev_sorted.begin(), prev_sorted.end());

    struct BeamItem {
        std::vector<std::pair<int, int>> assign;
        double cost = 0.0;
    };
    std::vector<BeamItem> beams(1);
    std::vector<BeamItem> next_beams;
    std::vector<int> opts;

    for (const auto& [role, pc] : role_pcs) {
        build_octave_options(pc, window_lo, window_hi, opts);
        for (const auto& rw : role_windows) {
            if (std::get<0>(rw) == role) {
                int rlo = std::get<1>(rw), rhi = std::get<2>(rw);
                opts.erase(std::remove_if(opts.begin(), opts.end(), [&](int p) {
                    return p < rlo || p > rhi;
                }), opts.end());
                break;
            }
        }
        if (opts.empty()) return {};

        double target_fraction = (role >= 0 && role < 7) ? targets[role] : 0.50;
        if (is_jazz) {
            bool clash_7th = false, clash_root = false, clash_ext = false, clash_core = false;
            for (const auto& [orole, opc] : role_pcs) {
                if (orole == role) continue;
                int d = ((pc - opc) % 12 + 12) % 12;
                if (d == 1 || d == 11) {
                    if (orole == 3) clash_7th = true;
                    if (orole == 0) clash_root = true;
                    if (orole >= 4 && orole <= 6) clash_ext = true;
                    if (orole >= 0 && orole <= 3) clash_core = true;
                }
            }
            if (role == 0 && clash_7th) target_fraction = std::max(target_fraction, 0.82);
            else if (role == 3 && clash_root) target_fraction = std::min(target_fraction, 0.48);
            else if (role >= 0 && role <= 3 && clash_ext) target_fraction = std::min(target_fraction, 0.42);
            else if (role >= 4 && role <= 6 && clash_core) target_fraction = std::max(target_fraction, 0.80);
        }
        const double role_target = static_cast<double>(window_lo) + target_fraction * span;

        next_beams.clear();
        for (const auto& b : beams) {
            for (int p : opts) {
                bool valid_lil = true;
                for (const auto& prev_rp : b.assign) {
                    int prev_p = prev_rp.second;
                    int lower = std::min(prev_p, p);
                    int interval = std::abs(prev_p - p);
                    if ((lower < 48 && interval < 7) || (lower >= 48 && lower < 55 && interval < 4)) {
                        valid_lil = false;
                        break;
                    }
                }
                if (!valid_lil) continue;

                double extra = static_cast<double>(std::abs(p - anchor_center)) * 0.5;
                extra += std::abs(static_cast<double>(p) - role_target) * template_weight;
                if (anchor_shift > 0 && p < anchor_center) {
                    extra += static_cast<double>(anchor_center - p) * 0.9;
                } else if (anchor_shift < 0 && p > anchor_center) {
                    extra += static_cast<double>(p - anchor_center) * 0.9;
                }
                if (!prev_sorted.empty()) {
                    int nearest = std::abs(p - prev_sorted[0]);
                    for (size_t k = 1; k < prev_sorted.size(); ++k) {
                        int d = std::abs(p - prev_sorted[k]);
                        if (d < nearest) nearest = d;
                    }
                    extra += static_cast<double>(nearest) * 0.25;
                }
                BeamItem nb;
                nb.assign = b.assign;
                nb.assign.emplace_back(role, p);
                nb.cost = b.cost + extra;
                next_beams.push_back(std::move(nb));
            }
        }
        std::stable_sort(next_beams.begin(), next_beams.end(), [](const BeamItem& a, const BeamItem& b) {
            return a.cost < b.cost;
        });
        if (static_cast<int>(next_beams.size()) > beam_width) {
            next_beams.resize(beam_width);
        }
        beams.swap(next_beams);
    }

    std::unordered_set<PitchBitset, PitchBitsetHash> seen;
    std::vector<std::vector<std::pair<int, int>>> out;
    out.reserve(beams.size());
    for (auto& b : beams) {
        PitchBitset key;
        for (const auto& rp : b.assign) key.set(rp.second);
        if (seen.insert(key).second) {
            out.push_back(std::move(b.assign));
        }
    }
    return out;
}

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
) {
    PlacementCoreResult res;
    res.mt_state = mt_state_in;

    auto assignments = beam_octave_assignment_native(
        role_pcs, window_lo, window_hi, anchor_center, prev_midi,
        beam_width, anchor_shift, template_name, {}
    );
    if (static_cast<int>(assignments.size()) > max_base_assignments) {
        assignments.resize(max_base_assignments);
    }

    std::vector<std::pair<int, std::vector<int>>> role_opts;
    role_opts.reserve(valid_doubling_roles.size());
    for (int r : valid_doubling_roles) {
        for (const auto& kv : role_pc_lookup) {
            if (kv.first == r) {
                std::vector<int> o;
                build_octave_options(kv.second, window_lo, window_hi, o);
                role_opts.emplace_back(r, std::move(o));
                break;
            }
        }
    }
    std::vector<int> forced_opts;
    if (forced_dct_role_idx >= 0) {
        for (const auto& kv : role_pc_lookup) {
            if (kv.first == forced_dct_role_idx) {
                build_octave_options(kv.second, window_lo, window_hi, forced_opts);
                break;
            }
        }
    }

    std::vector<uint32_t> cur_mt = mt_state_in;
    for (const auto& assign : assignments) {
        int remaining = max_candidates - static_cast<int>(res.candidates.size());
        if (remaining <= 0) break;
        auto dr = apply_doubling_variants_native(
            assign, valid_doubling_roles, valid_doubling_role_names, role_opts,
            window_lo, window_hi, max_doublings, cur_mt,
            anchor_center, anchor_shift, std::min(40, remaining),
            forced_dct_role_idx, forced_opts
        );
        cur_mt = std::move(dr.mt_state);

        int base_dct_cnt = 0;
        if (forced_dct_role_idx >= 0) {
            for (const auto& rp : assign) if (rp.first == forced_dct_role_idx) ++base_dct_cnt;
        }
        for (const auto& variant : dr.variants) {
            int var_dct_cnt = 0;
            if (forced_dct_role_idx >= 0) {
                for (const auto& rp : variant) if (rp.first == forced_dct_role_idx) ++var_dct_cnt;
            }
            bool forced_copy = (forced_dct_role_idx >= 0 && var_dct_cnt > base_dct_cnt);
            auto cand = dedup_sorted_cand(variant, forced_copy);
            if (!clash_edges.empty() && candidate_clash_ok(cand, clash_edges, cluster_min_gap)) {
                res.any_clash_clean = true;
            }
            res.candidates.push_back(std::move(cand));
        }
        if (static_cast<int>(res.candidates.size()) >= max_candidates) break;
    }
    res.mt_state = std::move(cur_mt);
    return res;
}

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
) {
    PlacementCoreResult res;
    res.mt_state = mt_state_in;
    int window_lo = std::min(lh_lo, rh_lo);
    int window_hi = std::max(lh_hi, rh_hi);

    auto assignments = beam_octave_assignment_native(
        role_pcs, window_lo, window_hi, anchor_center, prev_midi,
        beam_width, anchor_shift, template_name, role_windows
    );
    if (static_cast<int>(assignments.size()) > max_base_assignments) {
        assignments.resize(max_base_assignments);
    }

    std::vector<std::pair<int, std::vector<int>>> role_opts;
    role_opts.reserve(valid_doubling_roles.size());
    for (int r : valid_doubling_roles) {
        for (const auto& kv : role_pc_lookup) {
            if (kv.first == r) {
                std::vector<int> o;
                build_octave_options(kv.second, window_lo, window_hi, o);
                role_opts.emplace_back(r, std::move(o));
                break;
            }
        }
    }
    std::vector<int> forced_opts;
    if (forced_dct_role_idx >= 0) {
        for (const auto& kv : role_pc_lookup) {
            if (kv.first == forced_dct_role_idx) {
                build_octave_options(kv.second, window_lo, window_hi, forced_opts);
                break;
            }
        }
    }

    std::vector<uint32_t> cur_mt = mt_state_in;
    for (const auto& assign : assignments) {
        int remaining = max_candidates - static_cast<int>(res.candidates.size());
        if (remaining <= 0) break;
        auto dr = apply_doubling_variants_native(
            assign, valid_doubling_roles, valid_doubling_role_names, role_opts,
            window_lo, window_hi, max_doublings, cur_mt,
            anchor_center, anchor_shift, std::min(40, remaining),
            forced_dct_role_idx, forced_opts
        );
        cur_mt = std::move(dr.mt_state);

        int base_dct_cnt = 0;
        if (forced_dct_role_idx >= 0) {
            for (const auto& rp : assign) if (rp.first == forced_dct_role_idx) ++base_dct_cnt;
        }
        for (auto variant : dr.variants) {
            std::stable_sort(variant.begin(), variant.end(), [](const auto& a, const auto& b) {
                return a.second < b.second;
            });
            int n = static_cast<int>(variant.size());
            int lh_target = (n > 1) ? std::min(lh_max_voices, n - 1) : n;
            for (int split = std::min(lh_target, n); split > 0; --split) {
                int rh_len = n - split;
                if (split > lh_max_voices || rh_len > rh_max_voices || rh_len <= 0) continue;
                int lh_min = variant[0].second, lh_max = variant[split - 1].second;
                int rh_min = variant[split].second, rh_max = variant[n - 1].second;
                if ((lh_max - lh_min) > max_hand_span || (rh_max - rh_min) > max_hand_span) continue;
                if (lh_min < lh_lo || lh_max > lh_hi) continue;
                if (rh_min < rh_lo || rh_max > rh_hi) continue;

                std::vector<int> lh_p(split), rh_p(rh_len);
                for (int i = 0; i < split; ++i) lh_p[i] = variant[i].second;
                for (int i = 0; i < rh_len; ++i) rh_p[i] = variant[split + i].second;

                int var_dct_cnt = 0;
                if (forced_dct_role_idx >= 0) {
                    for (const auto& rp : variant) if (rp.first == forced_dct_role_idx) ++var_dct_cnt;
                }
                bool forced_copy = (forced_dct_role_idx >= 0 && var_dct_cnt > base_dct_cnt);
                auto cand = dedup_sorted_cand(variant, forced_copy, std::move(lh_p), std::move(rh_p));
                if (!clash_edges.empty() && candidate_clash_ok(cand, clash_edges, cluster_min_gap)) {
                    res.any_clash_clean = true;
                }
                res.candidates.push_back(std::move(cand));
                break;
            }
        }
        if (static_cast<int>(res.candidates.size()) >= max_candidates) break;
    }
    res.mt_state = std::move(cur_mt);
    return res;
}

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
) {
    const size_t K = cand_pitches.size();
    std::vector<double> costs(K, 0.0);
    PitchBitset prev_set;
    for (int p : prev_midi) prev_set.set(p);

    for (size_t idx = 0; idx < K; ++idx) {
        const auto& pitches = cand_pitches[idx];
        const auto& roles = cand_roles[idx];
        double cost = 0.0;

        if (!prev_midi.empty()) {
            double vld = vl_distance_native(prev_midi, pitches, unmatched_penalty);
            cost += w_vl * vld;
            if (has_prev_chord) {
                cost -= trans_bonus;
                int common = 0;
                PitchBitset seen_c;
                for (int p : pitches) {
                    if (prev_set.test(p) && !seen_c.test(p)) {
                        seen_c.set(p);
                        ++common;
                    }
                }
                cost -= 0.5 * static_cast<double>(std::min(common, 3));
            }
        }

        // centroid_of + drift_penalty
        double centroid = 0.0;
        if (!pitches.empty()) {
            long sum_p = 0;
            for (int p : pitches) sum_p += p;
            centroid = static_cast<double>(sum_p) / static_cast<double>(pitches.size());
        }
        double dist_c = std::abs(centroid - static_cast<double>(center));
        double dpen = (dist_c <= static_cast<double>(drift_free)) ? 0.0 : (dist_c - static_cast<double>(drift_free));
        cost += w_drift * (dpen * dpen);

        // spacing_penalty + policy_spacing_penalty
        cost += w_space * spacing_penalty_native(pitches, max_close_pairs);
        if (spacing_floor > 0 && pitches.size() >= 2) {
            double psp = 0.0;
            for (size_t i = 0; i + 1 < pitches.size(); ++i) {
                int lower = pitches[i];
                int upper = pitches[i + 1];
                int required = (lower < 48) ? spacing_floor_low : spacing_floor;
                int gap = upper - lower;
                if (gap >= required) continue;
                int shortfall = required - gap;
                int ur = roles[i + 1];
                bool upper_ext = (ur == 4 || ur == 5 || ur == 6);
                double mult = (upper_ext && lower >= 48) ? 0.35 : 0.25;
                psp += static_cast<double>(shortfall) * mult;
            }
            cost += w_space * psp;
        }

        int extra_voices = std::max(0, static_cast<int>(pitches.size()) - required_voices);
        int priced_extras = std::max(0, extra_voices - 1);
        if (priced_extras > 0) {
            cost += voice_excess_base * std::pow(voice_excess_growth, priced_extras);
        }

        costs[idx] = cost;
    }
    return costs;
}

} // namespace pcg
