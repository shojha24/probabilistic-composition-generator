#include "pcg/voicing.hpp"

#include <algorithm>
#include <array>

namespace pcg {
namespace {

constexpr int kOpenStrings[6] = {40, 45, 50, 55, 59, 64};
constexpr int kStringNums[6] = {6, 5, 4, 3, 2, 1};

} // namespace

GuitarRealizeResult realize_guitar_shape_native(
    const int frets[6],
    const int deg_indices[6],
    int root_string_idx,
    int native_root_pc,
    bool open_only,
    int chord_root_pc,
    int max_fret,
    int octave_offset
) {
    GuitarRealizeResult res;
    if (open_only) {
        if (octave_offset != 0) return res;
        if (native_root_pc < 0 || (native_root_pc % 12) != (chord_root_pc % 12)) return res;

        struct Item { int pitch; int deg; int str_num; };
        Item items[6];
        int cnt = 0;
        for (int s = 0; s < 6; ++s) {
            if (frets[s] < 0) continue;
            items[cnt++] = {kOpenStrings[s] + frets[s], deg_indices[s], kStringNums[s]};
        }
        std::stable_sort(items, items + cnt, [](const Item& a, const Item& b) {
            return a.pitch < b.pitch;
        });
        res.valid = true;
        res.pitches.reserve(cnt);
        res.degree_indices.reserve(cnt);
        res.strings.reserve(cnt);
        for (int i = 0; i < cnt; ++i) {
            res.pitches.push_back(items[i].pitch);
            res.degree_indices.push_back(items[i].deg);
            res.strings.push_back(items[i].str_num);
        }
        res.root_fret = frets[root_string_idx];
        return res;
    }

    int eff_native = 0;
    if (native_root_pc >= 0) {
        eff_native = native_root_pc % 12;
    } else {
        eff_native = (kOpenStrings[root_string_idx] + frets[root_string_idx]) % 12;
    }
    int shift = ((chord_root_pc - eff_native) % 12 + 12) % 12 + octave_offset;

    int real_frets[6];
    for (int s = 0; s < 6; ++s) {
        if (frets[s] < 0) {
            real_frets[s] = -1;
        } else {
            int nf = frets[s] + shift;
            if (nf < 0 || nf > max_fret) return res;
            real_frets[s] = nf;
        }
    }

    struct Item { int pitch; int deg; int str_num; };
    Item items[6];
    int cnt = 0;
    for (int s = 0; s < 6; ++s) {
        if (real_frets[s] < 0) continue;
        items[cnt++] = {kOpenStrings[s] + real_frets[s], deg_indices[s], kStringNums[s]};
    }
    std::stable_sort(items, items + cnt, [](const Item& a, const Item& b) {
        return a.pitch < b.pitch;
    });
    res.valid = true;
    res.pitches.reserve(cnt);
    res.degree_indices.reserve(cnt);
    res.strings.reserve(cnt);
    for (int i = 0; i < cnt; ++i) {
        res.pitches.push_back(items[i].pitch);
        res.degree_indices.push_back(items[i].deg);
        res.strings.push_back(items[i].str_num);
    }
    res.root_fret = (real_frets[root_string_idx] >= 0) ? real_frets[root_string_idx] : shift;
    return res;
}

} // namespace pcg
