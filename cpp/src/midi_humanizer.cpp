#include "pcg/midi_humanizer.hpp"
#include "pcg/common.hpp"
#include "pcg/java_random.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pcg {
namespace {

constexpr int kPPQ = 128;
constexpr double kTargetJitterMs = 15.0;
constexpr double kVelocityJitterSigma = 8.0;

inline double channel_bias_ms(int ch) noexcept {
    switch (ch) {
        case 0: return 0.0;
        case 1: return 8.0;
        case 2: return -4.0;
        case 3: return -6.0;
        case 9: return 2.0;
        default: return 0.0;
    }
}

enum class EvKind : uint8_t {
    NoteOn = 0,
    NoteOff = 1,
    ProgramChange = 2,
    ControlChange = 3,
    MetaTempo = 4,
    MetaMarker = 5,
    PitchBend = 6,
};

struct MidiEv {
    int64_t tick = 0;
    EvKind kind = EvKind::NoteOn;
    uint8_t channel = 0;
    uint8_t data1 = 0;
    uint8_t data2 = 0;
    int32_t tempo_micros = 500000;
    std::string marker_text;
    int64_t source_boundary = std::numeric_limits<int64_t>::max();
    uint32_t seq_id = 0; // preserves stable ordering
};

inline bool is_note_on(const MidiEv& e) noexcept {
    return e.kind == EvKind::NoteOn && e.data2 > 0;
}

inline bool is_note_off(const MidiEv& e) noexcept {
    return e.kind == EvKind::NoteOff || (e.kind == EvKind::NoteOn && e.data2 == 0);
}

inline int note_letter_semitone(char c) noexcept {
    switch (std::toupper(static_cast<unsigned char>(c))) {
        case 'C': return 0;
        case 'D': return 2;
        case 'E': return 4;
        case 'F': return 5;
        case 'G': return 7;
        case 'A': return 9;
        case 'B': return 11;
        default: return -1;
    }
}

inline double duration_char_beats(char c) noexcept {
    switch (c) {
        case 'w': return 1.0;
        case 'h': return 0.5;
        case 'q': return 0.25;
        case 'i': return 0.125;
        case 's': return 0.0625;
        case 't': return 0.03125;
        case 'x': return 0.015625;
        case 'o': return 0.0078125;
        default: return -1.0;
    }
}

// Parse a single note/rest element like "C4w", "Eb3q.", "60h", "Rw", "C4/0.25a80d0"
void parse_note_token(
    const std::string& tok,
    int& out_pitch, // -1 for rest
    int64_t& out_ticks,
    int& out_vel_on,
    int& out_vel_off
) {
    out_pitch = -1;
    out_ticks = kPPQ; // default quarter = 128? In JFugue default duration is quarter (0.25 * 512 = 128)
    out_vel_on = 64;
    out_vel_off = 64;

    size_t i = 0;
    const size_t n = tok.size();
    if (i >= n) return;

    if (tok[i] == 'R' || tok[i] == 'r') {
        out_pitch = -1;
        ++i;
    } else if (tok[i] == '[') {
        ++i;
        size_t start = i;
        while (i < n && tok[i] != ']') ++i;
        std::string name = tok.substr(start, i - start);
        if (i < n && tok[i] == ']') ++i;
        static const std::unordered_map<std::string, int> kPercMap = {
            {"ACOUSTIC_BASS_DRUM", 35},
            {"BASS_DRUM", 36},
            {"SIDE_STICK", 37},
            {"ACOUSTIC_SNARE", 38},
            {"HAND_CLAP", 39},
            {"ELECTRIC_SNARE", 40},
            {"LOW_FLOOR_TOM", 41},
            {"CLOSED_HI_HAT", 42},
            {"HIGH_FLOOR_TOM", 43},
            {"PEDAL_HI_HAT", 44},
            {"LOW_TOM", 45},
            {"OPEN_HI_HAT", 46},
            {"LOW_MID_TOM", 47},
            {"HI_MID_TOM", 48},
            {"CRASH_CYMBAL_1", 49},
            {"HIGH_TOM", 50},
            {"RIDE_CYMBAL_1", 51},
            {"CHINESE_CYMBAL", 52},
            {"RIDE_BELL", 53},
            {"TAMBOURINE", 54},
            {"SPLASH_CYMBAL", 55},
            {"COWBELL", 56},
            {"CRASH_CYMBAL_2", 57},
            {"VIBRASLAP", 58},
            {"RIDE_CYMBAL_2", 59},
        };
        auto it = kPercMap.find(name);
        if (it != kPercMap.end()) {
            out_pitch = it->second;
        } else if (!name.empty() && std::isdigit(static_cast<unsigned char>(name[0]))) {
            out_pitch = std::max(0, std::min(127, std::stoi(name)));
        }
    } else if (std::isdigit(static_cast<unsigned char>(tok[i]))) {
        int val = 0;
        while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
            val = val * 10 + (tok[i] - '0');
            ++i;
        }
        out_pitch = std::max(0, std::min(127, val));
    } else {
        int semi = note_letter_semitone(tok[i]);
        if (semi < 0) return;
        ++i;
        while (i < n && (tok[i] == '#' || tok[i] == 'b' || tok[i] == 'n')) {
            if (tok[i] == '#') ++semi;
            else if (tok[i] == 'b') --semi;
            ++i;
        }
        int octave = 5; // JFugue default octave
        if (i < n && (std::isdigit(static_cast<unsigned char>(tok[i])) || tok[i] == '-')) {
            bool neg = false;
            if (tok[i] == '-') { neg = true; ++i; }
            int oct = 0;
            bool has_digit = false;
            while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
                oct = oct * 10 + (tok[i] - '0');
                has_digit = true;
                ++i;
            }
            if (has_digit) octave = neg ? -oct : oct;
        }
        out_pitch = std::max(0, std::min(127, octave * 12 + semi));
    }

    // Duration
    double whole_beats = 0.0;
    bool has_dur = false;
    if (i < n && tok[i] == '/') {
        ++i;
        size_t start = i;
        while (i < n && (std::isdigit(static_cast<unsigned char>(tok[i])) || tok[i] == '.')) ++i;
        if (i > start) {
            whole_beats = std::stod(tok.substr(start, i - start));
            has_dur = true;
        }
    } else {
        while (i < n) {
            double d = duration_char_beats(tok[i]);
            if (d > 0.0) {
                has_dur = true;
                ++i;
                double dot_add = d * 0.5;
                while (i < n && tok[i] == '.') {
                    d += dot_add;
                    dot_add *= 0.5;
                    ++i;
                }
                whole_beats += d;
            } else {
                break;
            }
        }
    }
    if (!has_dur) whole_beats = 0.25; // JFugue default quarter note

    // Optional tuplet *num:den
    if (i < n && tok[i] == '*') {
        ++i;
        int num = 1, den = 1;
        size_t s1 = i;
        while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) ++i;
        if (i > s1) num = std::stoi(tok.substr(s1, i - s1));
        if (i < n && tok[i] == ':') {
            ++i;
            size_t s2 = i;
            while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) ++i;
            if (i > s2) den = std::stoi(tok.substr(s2, i - s2));
        }
        if (num > 0 && den > 0) {
            whole_beats *= static_cast<double>(den) / static_cast<double>(num);
        }
    }

    out_ticks = std::max<int64_t>(1, std::llround(whole_beats * 4.0 * kPPQ));

    // Optional attack/decay velocities: a80 d64
    while (i < n) {
        if (tok[i] == 'a' || tok[i] == 'A') {
            ++i;
            int v = 0;
            while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
                v = v * 10 + (tok[i] - '0');
                ++i;
            }
            out_vel_on = std::max(0, std::min(127, v));
        } else if (tok[i] == 'd' || tok[i] == 'D') {
            ++i;
            int v = 0;
            while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
                v = v * 10 + (tok[i] - '0');
                ++i;
            }
            out_vel_off = std::max(0, std::min(127, v));
        } else {
            ++i;
        }
    }
}

std::vector<MidiEv> parse_staccato(const std::string& staccato) {
    std::vector<MidiEv> events;
    int cur_ch = 0;
    std::unordered_map<int, int64_t> ch_tick;
    uint32_t seq_id = 0;

    std::istringstream iss(staccato);
    std::string tok;
    while (iss >> tok) {
        if (tok == "|") continue;
        if (tok[0] == '@' && tok.size() > 1) {
            double whole_beats = std::stod(tok.substr(1));
            ch_tick[cur_ch] = std::max<int64_t>(0, std::llround(whole_beats * 4.0 * kPPQ));
            continue;
        }
        if (tok[0] == 'T' || tok[0] == 't') {
            if (tok.size() > 1 && std::isdigit(static_cast<unsigned char>(tok[1]))) {
                double bpm = std::stod(tok.substr(1));
                if (bpm > 0.0) {
                    MidiEv ev;
                    ev.tick = ch_tick[cur_ch];
                    ev.kind = EvKind::MetaTempo;
                    ev.tempo_micros = static_cast<int32_t>(std::llround(60000000.0 / bpm));
                    ev.seq_id = seq_id++;
                    events.push_back(std::move(ev));
                }
                continue;
            }
        }
        if (tok[0] == 'V' && tok.size() > 1 && std::isdigit(static_cast<unsigned char>(tok[1]))) {
            cur_ch = std::stoi(tok.substr(1)) & 0x0F;
            continue;
        }
        if (tok[0] == 'I' && tok.size() > 1 && std::isdigit(static_cast<unsigned char>(tok[1]))) {
            int prog = std::stoi(tok.substr(1)) & 0x7F;
            MidiEv ev;
            ev.tick = ch_tick[cur_ch];
            ev.kind = EvKind::ProgramChange;
            ev.channel = static_cast<uint8_t>(cur_ch);
            ev.data1 = static_cast<uint8_t>(prog);
            ev.seq_id = seq_id++;
            events.push_back(std::move(ev));
            continue;
        }
        if (tok[0] == '#') {
            MidiEv ev;
            ev.tick = ch_tick[cur_ch];
            ev.kind = EvKind::MetaMarker;
            ev.marker_text = tok.substr(1);
            ev.seq_id = seq_id++;
            events.push_back(std::move(ev));
            continue;
        }
        if (tok.rfind("KEY:", 0) == 0 || tok.rfind("TIME:", 0) == 0) {
            continue;
        }

        // Split '+'-joined simultaneous notes (chords)
        int64_t t_now = ch_tick[cur_ch];
        int64_t max_dur = 0;
        size_t pos = 0;
        while (pos < tok.size()) {
            size_t plus = tok.find('+', pos);
            std::string part = (plus == std::string::npos) ? tok.substr(pos) : tok.substr(pos, plus - pos);
            int pitch = -1, vel_on = 64, vel_off = 64;
            int64_t dur = 0;
            parse_note_token(part, pitch, dur, vel_on, vel_off);
            if (dur > max_dur) max_dur = dur;
            if (pitch >= 0) {
                MidiEv on;
                on.tick = t_now;
                on.kind = EvKind::NoteOn;
                on.channel = static_cast<uint8_t>(cur_ch);
                on.data1 = static_cast<uint8_t>(pitch);
                on.data2 = static_cast<uint8_t>(vel_on);
                on.seq_id = seq_id++;
                events.push_back(on);

                MidiEv off;
                off.tick = t_now + dur;
                off.kind = EvKind::NoteOff;
                off.channel = static_cast<uint8_t>(cur_ch);
                off.data1 = static_cast<uint8_t>(pitch);
                off.data2 = static_cast<uint8_t>(vel_off);
                off.seq_id = seq_id++;
                events.push_back(off);
            }
            if (plus == std::string::npos) break;
            pos = plus + 1;
        }
        ch_tick[cur_ch] = t_now + max_dur;
    }
    return events;
}

void humanize_events(std::vector<MidiEv>& events, JavaRandom& rng) {
    int tempo_micros = 500000;
    for (const auto& ev : events) {
        if (ev.kind == EvKind::MetaTempo) {
            tempo_micros = ev.tempo_micros;
            break;
        }
    }
    const double ms_per_tick = static_cast<double>(tempo_micros) / (kPPQ * 1000.0);
    const double tick_sigma = kTargetJitterMs / ms_per_tick;
    const int64_t chord_grouping_window = std::max<int64_t>(1, kPPQ / 48);
    const int64_t min_note_duration_ticks = std::max<int64_t>(1, kPPQ / 8);
    const int64_t retrigger_gap_ticks = std::max<int64_t>(1, kPPQ / 48);

    auto compare_events = [](const MidiEv& a, const MidiEv& b) -> bool {
        if (a.tick != b.tick) return a.tick < b.tick;
        bool a_off = is_note_off(a), b_off = is_note_off(b);
        bool a_on = is_note_on(a), b_on = is_note_on(b);
        if (a_off && b_on) return true;
        if (a_on && b_off) return false;
        return a.seq_id < b.seq_id;
    };

    std::sort(events.begin(), events.end(), compare_events);

    std::vector<int64_t> source_boundaries;
    std::unordered_map<int, int> channel_program;
    for (const auto& ev : events) {
        if (ev.kind == EvKind::MetaMarker && ev.marker_text.rfind("ARPEVENT", 0) == 0) {
            if (source_boundaries.empty() || source_boundaries.back() != ev.tick) {
                source_boundaries.push_back(ev.tick);
            }
        } else if (ev.kind == EvKind::ProgramChange) {
            channel_program[ev.channel] = ev.data1;
        }
    }

    auto next_boundary = [&](int64_t onset) -> int64_t {
        auto it = std::upper_bound(source_boundaries.begin(), source_boundaries.end(), onset);
        return (it != source_boundaries.end()) ? *it : std::numeric_limits<int64_t>::max();
    };

    // Group Note-Ons into chords per channel (preserve channel insertion order)
    std::vector<int> channel_order;
    std::unordered_map<int, std::vector<std::vector<size_t>>> channel_chords;
    for (size_t idx = 0; idx < events.size(); ++idx) {
        if (!is_note_on(events[idx])) continue;
        int ch = events[idx].channel;
        int64_t tick = events[idx].tick;
        if (ch != 2) {
            events[idx].source_boundary = next_boundary(tick);
        }
        if (channel_chords.find(ch) == channel_chords.end()) {
            channel_order.push_back(ch);
        }
        auto& chords = channel_chords[ch];
        if (chords.empty() || (tick - events[chords.back()[0]].tick) > chord_grouping_window) {
            chords.push_back({idx});
        } else {
            chords.back().push_back(idx);
        }
    }

    std::unordered_map<int, std::queue<int64_t>> note_on_offsets;
    std::vector<MidiEv> pedal_events;
    const int64_t strum_delay_ticks = std::max<int64_t>(1, std::llround(7.0 / ms_per_tick));
    uint32_t next_seq = static_cast<uint32_t>(events.size()) + 100;

    for (int ch : channel_order) {
        auto& chords = channel_chords[ch];
        auto prog_it = channel_program.find(ch);
        bool has_prog = (prog_it != channel_program.end());
        int prog = has_prog ? prog_it->second : -1;
        bool is_guitar = (has_prog && prog >= 24 && prog <= 31);
        bool is_piano = (has_prog && prog >= 0 && prog <= 7) || (!has_prog && ch == 0);
        double bias_ticks = channel_bias_ms(ch) / ms_per_tick;

        std::vector<int64_t> base_deltas;
        base_deltas.reserve(chords.size());
        for (size_t cidx = 0; cidx < chords.size(); ++cidx) {
            auto& chord = chords[cidx];
            int64_t base_delta = std::llround(rng.next_gaussian() * tick_sigma + bias_ticks);
            base_deltas.push_back(base_delta);

            if (is_guitar && chord.size() > 1) {
                bool downstroke = (cidx % 2 == 0);
                std::stable_sort(chord.begin(), chord.end(), [&](size_t a, size_t b) {
                    return downstroke ? (events[a].data1 < events[b].data1)
                                      : (events[a].data1 > events[b].data1);
                });
                for (size_t k = 0; k < chord.size(); ++k) {
                    int pitch = events[chord[k]].data1;
                    int key = (ch << 7) | pitch;
                    note_on_offsets[key].push(base_delta + static_cast<int64_t>(k) * strum_delay_ticks);
                }
            } else {
                for (size_t ev_idx : chord) {
                    int pitch = events[ev_idx].data1;
                    int key = (ch << 7) | pitch;
                    note_on_offsets[key].push(base_delta);
                }
            }
        }

        if (is_piano && !chords.empty()) {
            auto is_unison_chord = [&](const std::vector<size_t>& grp) -> bool {
                if (grp.empty()) return false;
                int pc0 = events[grp[0]].data1 % 12;
                for (size_t idx : grp) {
                    if ((events[idx].data1 % 12) != pc0) return false;
                }
                return true;
            };
            for (size_t cidx = 0; cidx < chords.size(); ++cidx) {
                int64_t base_delta = base_deltas[cidx];
                int64_t onset_tick = std::max<int64_t>(0, events[chords[cidx][0]].tick + base_delta);
                // Spec 22 §5.4: Strict bare unisons ('1') — lift CC64 immediately at unison boundary
                if (is_unison_chord(chords[cidx])) {
                    MidiEv cc_up;
                    cc_up.tick = onset_tick;
                    cc_up.kind = EvKind::ControlChange;
                    cc_up.channel = static_cast<uint8_t>(ch);
                    cc_up.data1 = 64;
                    cc_up.data2 = 0;
                    cc_up.seq_id = next_seq++;
                    pedal_events.push_back(cc_up);
                    continue;
                }
                MidiEv cc_down;
                cc_down.tick = onset_tick;
                cc_down.kind = EvKind::ControlChange;
                cc_down.channel = static_cast<uint8_t>(ch);
                cc_down.data1 = 64;
                cc_down.data2 = 127;
                cc_down.seq_id = next_seq++;
                pedal_events.push_back(cc_down);

                int64_t release_tick;
                if (cidx + 1 < chords.size()) {
                    int64_t next_onset = std::max<int64_t>(0, events[chords[cidx + 1][0]].tick + base_deltas[cidx + 1]);
                    release_tick = std::max(onset_tick + min_note_duration_ticks, next_onset - std::max<int64_t>(1, kPPQ / 48));
                } else {
                    release_tick = onset_tick + min_note_duration_ticks * 2;
                }
                MidiEv cc_up;
                cc_up.tick = release_tick;
                cc_up.kind = EvKind::ControlChange;
                cc_up.channel = static_cast<uint8_t>(ch);
                cc_up.data1 = 64;
                cc_up.data2 = 0;
                cc_up.seq_id = next_seq++;
                pedal_events.push_back(cc_up);
            }
        }
    }

    events.insert(events.end(), pedal_events.begin(), pedal_events.end());

    // Apply offsets & velocity jitter
    std::unordered_map<int, std::queue<size_t>> active_note_ons;
    std::unordered_map<int, std::queue<int64_t>> active_note_on_deltas;
    std::unordered_map<int, std::vector<std::pair<size_t, size_t>>> note_pairs;

    for (size_t idx = 0; idx < events.size(); ++idx) {
        MidiEv& ev = events[idx];
        if (!is_note_on(ev) && !is_note_off(ev)) continue;
        int ch = ev.channel;
        int key = (ch << 7) | ev.data1;
        int64_t delta = 0;
        if (is_note_on(ev)) {
            auto it = note_on_offsets.find(key);
            if (it != note_on_offsets.end() && !it->second.empty()) {
                delta = it->second.front();
                it->second.pop();
            }
            active_note_on_deltas[key].push(delta);
            active_note_ons[key].push(idx);
        } else {
            auto& dq = active_note_on_deltas[key];
            if (!dq.empty()) {
                delta = dq.front();
                dq.pop();
            }
            auto& oq = active_note_ons[key];
            if (!oq.empty()) {
                size_t on_idx = oq.front();
                oq.pop();
                note_pairs[key].emplace_back(on_idx, idx);
            }
        }

        ev.tick = std::max<int64_t>(0, ev.tick + delta);
        if (is_note_on(ev)) {
            double sigma = (ch == 9) ? (kVelocityJitterSigma * 0.5) : kVelocityJitterSigma;
            int64_t new_vel = std::llround(static_cast<double>(ev.data2) + rng.next_gaussian() * sigma);
            new_vel = std::max<int64_t>(1, std::min<int64_t>(127, new_vel));
            ev.data2 = static_cast<uint8_t>(new_vel);
        }
    }

    auto enforce_boundary = [&](size_t on_i, size_t off_i) {
        int64_t boundary = events[on_i].source_boundary;
        if (boundary == std::numeric_limits<int64_t>::max()) return;
        int64_t latest_onset = std::max<int64_t>(0, boundary - min_note_duration_ticks);
        if (events[on_i].tick >= boundary) events[on_i].tick = latest_onset;
        if (events[off_i].tick > boundary) events[off_i].tick = boundary;
        int64_t min_off = events[on_i].tick + min_note_duration_ticks;
        if (events[off_i].tick < min_off) {
            if (min_off > boundary) {
                events[on_i].tick = latest_onset;
                min_off = events[on_i].tick + min_note_duration_ticks;
            }
            events[off_i].tick = std::min(boundary, min_off);
        }
    };

    for (auto& [key, pairs] : note_pairs) {
        for (auto& p : pairs) enforce_boundary(p.first, p.second);
        std::stable_sort(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) {
            return events[a.first].tick < events[b.first].tick;
        });
        for (size_t i = 0; i < pairs.size(); ++i) {
            size_t on_i = pairs[i].first;
            size_t off_i = pairs[i].second;
            if (i > 0) {
                size_t prev_on = pairs[i - 1].first;
                size_t prev_off = pairs[i - 1].second;
                int64_t required_off = events[on_i].tick - retrigger_gap_ticks;
                int64_t prev_bound = events[prev_on].source_boundary;
                if (prev_bound != std::numeric_limits<int64_t>::max()) {
                    required_off = std::min(required_off, prev_bound);
                }
                if (events[prev_off].tick > required_off) {
                    int64_t new_off = std::max(events[prev_on].tick + min_note_duration_ticks, required_off);
                    if (prev_bound != std::numeric_limits<int64_t>::max()) {
                        new_off = std::min(new_off, prev_bound);
                    }
                    events[prev_off].tick = new_off;
                    if (new_off > required_off) {
                        int64_t shift = new_off + retrigger_gap_ticks - events[on_i].tick;
                        events[on_i].tick += shift;
                        events[off_i].tick += shift;
                    }
                }
            }
            int64_t min_off = events[on_i].tick + min_note_duration_ticks;
            if (events[off_i].tick < min_off) {
                int64_t bound = events[on_i].source_boundary;
                events[off_i].tick = (bound == std::numeric_limits<int64_t>::max()) ? min_off : std::min(min_off, bound);
            }
        }
        for (auto& p : pairs) enforce_boundary(p.first, p.second);
    }

    // Spec 22 §5.2: Expressive V2 (Channel 2) MIDI — CC1 vibrato + 14-bit Pitch Bend attack scoop on sustained vocal/lead notes
    {
        auto v2_it = channel_program.find(2);
        int v2_prog = (v2_it != channel_program.end()) ? v2_it->second : -1;
        bool is_v2_lead = (v2_prog >= 52 && v2_prog <= 54)
            || (v2_prog >= 56 && v2_prog <= 71)
            || (v2_prog >= 80 && v2_prog <= 87);
        if (is_v2_lead) {
            std::vector<MidiEv> expr_events;
            const int64_t half_note_ticks = 2 * kPPQ;
            // Collect V2 note pairs sorted chronologically
            std::vector<std::pair<int64_t, int64_t>> v2_notes;
            for (const auto& kv : note_pairs) {
                if ((kv.first >> 7) != 2) continue;
                for (const auto& p : kv.second) {
                    int64_t on_t = events[p.first].tick;
                    int64_t off_t = events[p.second].tick;
                    if (off_t - on_t >= half_note_ticks) {
                        v2_notes.emplace_back(on_t, off_t);
                    }
                }
            }
            std::sort(v2_notes.begin(), v2_notes.end());
            for (const auto& [on_t, off_t] : v2_notes) {
                int64_t dur = off_t - on_t;
                // CC1 Modulation Wheel (35..65) for FluidSynth LFO vibrato
                uint8_t mod_val = static_cast<uint8_t>(35 + static_cast<int>(std::abs(rng.next_gaussian()) * 15.0) % 31);
                int64_t vib_on_t = on_t + std::min<int64_t>(dur / 4, kPPQ / 2);
                MidiEv mod_on;
                mod_on.tick = vib_on_t;
                mod_on.kind = EvKind::ControlChange;
                mod_on.channel = 2;
                mod_on.data1 = 1;
                mod_on.data2 = mod_val;
                mod_on.seq_id = next_seq++;
                expr_events.push_back(mod_on);

                MidiEv mod_off;
                mod_off.tick = off_t;
                mod_off.kind = EvKind::ControlChange;
                mod_off.channel = 2;
                mod_off.data1 = 1;
                mod_off.data2 = 0;
                mod_off.seq_id = next_seq++;
                expr_events.push_back(mod_off);

                // Subtle 14-bit Pitch Bend attack scoop (-40..-80 cents over 40..70 ms -> center 8192)
                double scoop_cents = 40.0 + std::fmod(std::abs(rng.next_gaussian()) * 20.0, 40.0);
                double scoop_ms = 40.0 + std::fmod(std::abs(rng.next_gaussian()) * 15.0, 30.0);
                int64_t scoop_ticks = std::max<int64_t>(4, std::llround(scoop_ms / ms_per_tick));
                scoop_ticks = std::min<int64_t>(scoop_ticks, dur / 4);
                int bend_offset = static_cast<int>(std::llround((scoop_cents / 200.0) * 8192.0));
                int start_bend = std::max(0, 8192 - bend_offset);
                constexpr int kSteps = 4;
                for (int s = 0; s <= kSteps; ++s) {
                    int val = (s == kSteps) ? 8192 : (start_bend + ((8192 - start_bend) * s) / kSteps);
                    MidiEv pb;
                    pb.tick = on_t + (scoop_ticks * s) / kSteps;
                    pb.kind = EvKind::PitchBend;
                    pb.channel = 2;
                    pb.data1 = static_cast<uint8_t>(val & 0x7F);
                    pb.data2 = static_cast<uint8_t>((val >> 7) & 0x7F);
                    pb.seq_id = next_seq++;
                    expr_events.push_back(pb);
                }
            }
            events.insert(events.end(), expr_events.begin(), expr_events.end());
        }
    }

    std::sort(events.begin(), events.end(), compare_events);
}

void write_vlq(std::vector<uint8_t>& out, uint32_t value) {
    uint8_t buf[5];
    int n = 0;
    buf[n++] = value & 0x7F;
    while (value >>= 7) {
        buf[n++] = (value & 0x7F) | 0x80;
    }
    for (int i = n - 1; i >= 0; --i) {
        out.push_back(buf[i]);
    }
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void write_be16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

std::vector<uint8_t> serialize_smf_type1(const std::vector<MidiEv>& events) {
    std::vector<uint8_t> track_bytes;
    track_bytes.reserve(events.size() * 6 + 16);

    int64_t prev_tick = 0;
    for (const auto& ev : events) {
        int64_t delta = std::max<int64_t>(0, ev.tick - prev_tick);
        prev_tick = ev.tick;
        write_vlq(track_bytes, static_cast<uint32_t>(delta));

        switch (ev.kind) {
            case EvKind::NoteOn:
                track_bytes.push_back(static_cast<uint8_t>(0x90 | (ev.channel & 0x0F)));
                track_bytes.push_back(ev.data1 & 0x7F);
                track_bytes.push_back(ev.data2 & 0x7F);
                break;
            case EvKind::NoteOff:
                track_bytes.push_back(static_cast<uint8_t>(0x80 | (ev.channel & 0x0F)));
                track_bytes.push_back(ev.data1 & 0x7F);
                track_bytes.push_back(ev.data2 & 0x7F);
                break;
            case EvKind::ProgramChange:
                track_bytes.push_back(static_cast<uint8_t>(0xC0 | (ev.channel & 0x0F)));
                track_bytes.push_back(ev.data1 & 0x7F);
                break;
            case EvKind::ControlChange:
                track_bytes.push_back(static_cast<uint8_t>(0xB0 | (ev.channel & 0x0F)));
                track_bytes.push_back(ev.data1 & 0x7F);
                track_bytes.push_back(ev.data2 & 0x7F);
                break;
            case EvKind::PitchBend:
                track_bytes.push_back(static_cast<uint8_t>(0xE0 | (ev.channel & 0x0F)));
                track_bytes.push_back(ev.data1 & 0x7F);
                track_bytes.push_back(ev.data2 & 0x7F);
                break;
            case EvKind::MetaTempo:
                track_bytes.push_back(0xFF);
                track_bytes.push_back(0x51);
                track_bytes.push_back(0x03);
                track_bytes.push_back(static_cast<uint8_t>((ev.tempo_micros >> 16) & 0xFF));
                track_bytes.push_back(static_cast<uint8_t>((ev.tempo_micros >> 8) & 0xFF));
                track_bytes.push_back(static_cast<uint8_t>(ev.tempo_micros & 0xFF));
                break;
            case EvKind::MetaMarker:
                track_bytes.push_back(0xFF);
                track_bytes.push_back(0x06);
                write_vlq(track_bytes, static_cast<uint32_t>(ev.marker_text.size()));
                track_bytes.insert(track_bytes.end(), ev.marker_text.begin(), ev.marker_text.end());
                break;
        }
    }
    // End of track
    write_vlq(track_bytes, 0);
    track_bytes.push_back(0xFF);
    track_bytes.push_back(0x2F);
    track_bytes.push_back(0x00);

    std::vector<uint8_t> smf;
    smf.reserve(14 + 8 + track_bytes.size());
    // MThd
    smf.insert(smf.end(), {'M', 'T', 'h', 'd'});
    write_be32(smf, 6);
    write_be16(smf, 1); // Format 1
    write_be16(smf, 1); // 1 track
    write_be16(smf, static_cast<uint16_t>(kPPQ));
    // MTrk
    smf.insert(smf.end(), {'M', 'T', 'r', 'k'});
    write_be32(smf, static_cast<uint32_t>(track_bytes.size()));
    smf.insert(smf.end(), track_bytes.begin(), track_bytes.end());
    return smf;
}

} // namespace

std::vector<uint8_t> render_staccato_to_midi_bytes_native(
    const std::string& staccato,
    int64_t root_seed,
    int64_t ordinal
) {
    auto all_events = parse_staccato(staccato);
    int64_t seed = derive_seed_fnv1a64(root_seed, "humanization", ordinal);
    JavaRandom rng(seed);

    int tempo_micros = 500000;
    for (const auto& ev : all_events) {
        if (ev.kind == EvKind::MetaTempo) {
            tempo_micros = ev.tempo_micros;
            break;
        }
    }

    // JFugue creates one Track per voice (in order of appearance), and HumanizedMidiRenderer
    // humanizes each Track sequentially with the same RNG.
    std::vector<int> ch_order;
    std::unordered_map<int, std::vector<MidiEv>> per_ch;
    std::vector<MidiEv> global_events;
    for (auto& ev : all_events) {
        if (ev.kind == EvKind::MetaTempo) {
            global_events.push_back(ev);
        } else {
            int ch = ev.channel;
            if (per_ch.find(ch) == per_ch.end()) ch_order.push_back(ch);
            per_ch[ch].push_back(ev);
        }
    }

    std::vector<MidiEv> merged = std::move(global_events);
    for (int ch : ch_order) {
        auto& ch_evs = per_ch[ch];
        // Ensure each channel's humanize_events sees the song's tempo
        MidiEv tempo_ev;
        tempo_ev.tick = 0;
        tempo_ev.kind = EvKind::MetaTempo;
        tempo_ev.tempo_micros = tempo_micros;
        tempo_ev.seq_id = 0;
        ch_evs.push_back(tempo_ev);
        humanize_events(ch_evs, rng);
        for (auto& ev : ch_evs) {
            if (ev.kind != EvKind::MetaTempo) {
                merged.push_back(std::move(ev));
            }
        }
    }

    std::sort(merged.begin(), merged.end(), [](const MidiEv& a, const MidiEv& b) {
        if (a.tick != b.tick) return a.tick < b.tick;
        bool a_off = is_note_off(a), b_off = is_note_off(b);
        bool a_on = is_note_on(a), b_on = is_note_on(b);
        if (a_off && b_on) return true;
        if (a_on && b_off) return false;
        return a.seq_id < b.seq_id;
    });
    return serialize_smf_type1(merged);
}

std::vector<MidiFileRecord> render_midi_scores_native(
    const std::string& score_path,
    const std::string& output_dir,
    int64_t root_seed,
    int num_workers
) {
    std::ifstream ifs(score_path);
    if (!ifs) throw std::runtime_error("Cannot open score file: " + score_path);

    struct SongBlock {
        int64_t ordinal = 0;
        std::string name;
        std::string staccato;
    };
    std::vector<SongBlock> blocks;
    std::string line;
    SongBlock cur;
    bool recording = false;

    while (std::getline(ifs, line)) {
        // Trim whitespace
        size_t s = 0;
        while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
        size_t e = line.size();
        while (e > s && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
        std::string trimmed = line.substr(s, e - s);
        if (trimmed.empty()) continue;

        if (trimmed.rfind("START_SONG_", 0) == 0) {
            cur = SongBlock{};
            cur.name = trimmed;
            cur.ordinal = std::stoll(trimmed.substr(11));
            recording = true;
        } else if (trimmed.rfind("END_SONG", 0) == 0) {
            if (recording && !cur.staccato.empty()) {
                blocks.push_back(std::move(cur));
            }
            recording = false;
        } else if (recording) {
            if (!cur.staccato.empty()) cur.staccato.push_back(' ');
            cur.staccato.append(trimmed);
        }
    }

    std::filesystem::path out_dir_p(output_dir);
    std::filesystem::create_directories(out_dir_p);

    std::vector<MidiFileRecord> results(blocks.size());
    int eff_workers = std::max(1, std::min<int>(num_workers, static_cast<int>(blocks.size())));
    std::atomic<size_t> cursor{0};
    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mutex;

    auto worker_fn = [&]() {
        try {
            while (true) {
                size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= blocks.size()) break;
                const auto& blk = blocks[idx];
                int64_t seed = derive_seed_fnv1a64(root_seed, "humanization", blk.ordinal);
                std::vector<uint8_t> bytes = render_staccato_to_midi_bytes_native(blk.staccato, root_seed, blk.ordinal);

                std::filesystem::path mid_path = out_dir_p / (blk.name + ".mid");
                {
                    std::ofstream ofs(mid_path, std::ios::binary);
                    if (!ofs) throw std::runtime_error("Cannot write MIDI file: " + mid_path.string());
                    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                }

                MidiFileRecord rec;
                rec.ordinal = blk.ordinal;
                rec.path = std::filesystem::absolute(mid_path).string();
                rec.sha256 = sha256_hex(bytes.data(), bytes.size());
                rec.humanization_seed = std::to_string(seed);
                results[idx] = std::move(rec);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
        }
    };

    if (eff_workers <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(eff_workers);
        for (int t = 0; t < eff_workers; ++t) threads.emplace_back(worker_fn);
        for (auto& th : threads) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);

    return results;
}

} // namespace pcg
