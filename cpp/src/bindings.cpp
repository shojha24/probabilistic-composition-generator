#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include "pcg/audio_dsp.hpp"
#include "pcg/chord_sampler.hpp"
#include "pcg/common.hpp"
#include "pcg/melody_beam.hpp"
#include "pcg/midi_humanizer.hpp"
#include "pcg/synth_pool.hpp"
#include "pcg/voicing.hpp"

namespace nb = nanobind;
using namespace pcg;

NB_MODULE(pcg_native, m) {
    m.doc() = "Native C++20 acceleration module for probabilistic-composition-generator";
    m.attr("__version__") = "0.6.1";

    m.def("derive_seed_fnv1a64", &derive_seed_fnv1a64,
          nb::arg("root_seed"), nb::arg("domain"), nb::arg("ordinal"));

    // -------------------------------------------------------------------------
    // T1: Audio Mixing & Mastering DSP
    // -------------------------------------------------------------------------
    m.def("mix_wav_paths_and_encode_flac",
        [](const std::vector<std::pair<std::string, std::string>>& wav_paths,
           const std::string& out_flac_path,
           int sample_rate_hz,
           int bit_depth,
           int channels,
           const std::unordered_map<std::string, double>& role_gains_db,
           double loudness_target_lufs,
           double true_peak_ceiling_dbtp,
           const std::string& reverb,
           double detune_cents,
           bool production_fx,
           double eq_tilt_db,
           bool power_chord_distortion,
           double noise_floor_db,
           const std::string& noise_floor_type,
           uint64_t noise_seed,
           const std::string& amp_profile,
           const std::string& codec_profile,
           double v0_cab_presence_db) {
            MixConfig cfg;
            cfg.sample_rate_hz = sample_rate_hz;
            cfg.bit_depth = bit_depth;
            cfg.channels = channels;
            cfg.role_gains_db = role_gains_db;
            cfg.loudness_target_lufs = loudness_target_lufs;
            cfg.true_peak_ceiling_dbtp = true_peak_ceiling_dbtp;
            cfg.reverb = reverb;
            cfg.detune_cents = detune_cents;
            cfg.production_fx = production_fx;
            cfg.eq_tilt_db = eq_tilt_db;
            cfg.v0_cab_presence_db = v0_cab_presence_db;
            cfg.power_chord_distortion = power_chord_distortion;
            cfg.amp_profile = amp_profile;
            cfg.codec_profile = codec_profile;
            cfg.noise_floor_db = noise_floor_db;
            cfg.noise_floor_type = noise_floor_type;
            cfg.noise_seed = noise_seed;
            FlacResult res;
            {
                nb::gil_scoped_release release;
                res = mix_wav_paths_and_encode_flac(wav_paths, out_flac_path, cfg);
            }
            nb::dict d;
            d["path"] = res.path;
            d["sha256"] = res.sha256;
            return d;
        },
        nb::arg("wav_paths"),
        nb::arg("out_flac_path"),
        nb::arg("sample_rate_hz") = 22050,
        nb::arg("bit_depth") = 16,
        nb::arg("channels") = 1,
        nb::arg("role_gains_db") = std::unordered_map<std::string, double>{},
        nb::arg("loudness_target_lufs") = -18.0,
        nb::arg("true_peak_ceiling_dbtp") = -1.0,
        nb::arg("reverb") = "",
        nb::arg("detune_cents") = 0.0,
        nb::arg("production_fx") = false,
        nb::arg("eq_tilt_db") = 0.0,
        nb::arg("power_chord_distortion") = false,
        nb::arg("noise_floor_db") = -120.0,
        nb::arg("noise_floor_type") = "",
        nb::arg("noise_seed") = 0,
        nb::arg("amp_profile") = "",
        nb::arg("codec_profile") = "",
        nb::arg("v0_cab_presence_db") = 0.0
    );

    m.def("mix_stems_batch",
        [](const std::vector<nb::dict>& py_jobs, int num_workers) {
            std::vector<MixStemsJob> jobs;
            jobs.reserve(py_jobs.size());
            for (const auto& pj : py_jobs) {
                MixStemsJob j;
                j.ordinal = nb::cast<int64_t>(pj["ordinal"]);
                j.out_mix_flac_path = nb::cast<std::string>(pj["out_mix_flac_path"]);
                j.track_paths = nb::cast<std::vector<std::pair<std::string, std::string>>>(pj["track_paths"]);

                nb::dict mc = nb::cast<nb::dict>(pj["mix_config"]);
                j.mix_config.sample_rate_hz = nb::cast<int>(mc["sample_rate_hz"]);
                j.mix_config.bit_depth = nb::cast<int>(mc["bit_depth"]);
                j.mix_config.channels = nb::cast<int>(mc["channels"]);
                j.mix_config.loudness_target_lufs = nb::cast<double>(mc["loudness_target_lufs"]);
                j.mix_config.true_peak_ceiling_dbtp = nb::cast<double>(mc["true_peak_ceiling_dbtp"]);
                j.mix_config.role_gains_db = nb::cast<std::unordered_map<std::string, double>>(mc["role_gains_db"]);
                if (mc.contains("reverb") && !mc["reverb"].is_none()) {
                    j.mix_config.reverb = nb::cast<std::string>(mc["reverb"]);
                }
                j.mix_config.detune_cents = nb::cast<double>(mc["detune_cents"]);
                j.mix_config.production_fx = nb::cast<bool>(mc["production_fx"]);
                j.mix_config.eq_tilt_db = nb::cast<double>(mc["eq_tilt_db"]);
                if (mc.contains("v0_cab_presence_db") && !mc["v0_cab_presence_db"].is_none()) {
                    j.mix_config.v0_cab_presence_db = nb::cast<double>(mc["v0_cab_presence_db"]);
                }
                j.mix_config.power_chord_distortion = nb::cast<bool>(mc["power_chord_distortion"]);
                if (mc.contains("noise_floor_db") && !mc["noise_floor_db"].is_none()) {
                    j.mix_config.noise_floor_db = nb::cast<double>(mc["noise_floor_db"]);
                }
                if (mc.contains("noise_floor_type") && !mc["noise_floor_type"].is_none()) {
                    j.mix_config.noise_floor_type = nb::cast<std::string>(mc["noise_floor_type"]);
                }
                if (mc.contains("noise_seed") && !mc["noise_seed"].is_none()) {
                    j.mix_config.noise_seed = nb::cast<uint64_t>(mc["noise_seed"]);
                }
                if (mc.contains("amp_profile") && !mc["amp_profile"].is_none()) {
                    j.mix_config.amp_profile = nb::cast<std::string>(mc["amp_profile"]);
                }
                if (mc.contains("codec_profile") && !mc["codec_profile"].is_none()) {
                    j.mix_config.codec_profile = nb::cast<std::string>(mc["codec_profile"]);
                }

                jobs.push_back(std::move(j));
            }

            std::vector<MixStemsOutput> outs;
            {
                nb::gil_scoped_release release;
                outs = mix_stems_batch_native(jobs, num_workers);
            }

            nb::list py_outs;
            for (const auto& o : outs) {
                nb::dict d;
                d["ordinal"] = o.ordinal;
                nb::dict stems_d;
                for (const auto& [track, res] : o.stem_records) {
                    nb::dict r;
                    r["path"] = res.path;
                    r["sha256"] = res.sha256;
                    stems_d[track.c_str()] = r;
                }
                d["stem_records"] = stems_d;
                nb::dict m;
                m["path"] = o.mix_flac.path;
                m["sha256"] = o.mix_flac.sha256;
                d["mix_flac"] = m;
                d["decode_ms"] = o.decode_ms;
                d["dsp_ms"] = o.mix_flac.dsp_ms;
                d["flac_ms"] = o.mix_flac.flac_ms;
                py_outs.append(d);
            }
            return py_outs;
        },
        nb::arg("jobs"), nb::arg("num_workers") = 14
    );

    // -------------------------------------------------------------------------
    // T3 + T1: SoundFont-sharded FluidSynth Pool + In-Memory Stem & Mix FLAC
    // -------------------------------------------------------------------------
    m.def("render_audio_batch",
        [](const std::vector<nb::dict>& py_jobs, int num_workers) {
            std::vector<SongAudioJob> jobs;
            jobs.reserve(py_jobs.size());
            for (const auto& pj : py_jobs) {
                SongAudioJob j;
                j.ordinal = nb::cast<int64_t>(pj["ordinal"]);
                j.soundfont_path = nb::cast<std::string>(pj["soundfont_path"]);
                if (pj.contains("detune_cents") && !pj["detune_cents"].is_none()) {
                    j.detune_cents = nb::cast<double>(pj["detune_cents"]);
                }
                j.selected_roles = nb::cast<std::vector<std::string>>(pj["selected_roles"]);
                j.render_mix = nb::cast<bool>(pj["render_mix"]);
                if (pj.contains("out_mix_flac_path") && !pj["out_mix_flac_path"].is_none()) {
                    j.out_mix_flac_path = nb::cast<std::string>(pj["out_mix_flac_path"]);
                }

                auto stems_list = nb::cast<std::vector<nb::dict>>(pj["stems"]);
                for (const auto& ps : stems_list) {
                    SongStemInput st;
                    st.track = nb::cast<std::string>(ps["track"]);
                    st.role = nb::cast<std::string>(ps["role"]);
                    if (ps.contains("soundfont_path") && !ps["soundfont_path"].is_none()) {
                        st.soundfont_path = nb::cast<std::string>(ps["soundfont_path"]);
                    }
                    if (ps.contains("midi_path") && !ps["midi_path"].is_none()) {
                        st.midi_path = nb::cast<std::string>(ps["midi_path"]);
                    }
                    if (ps.contains("out_flac_path") && !ps["out_flac_path"].is_none()) {
                        st.out_flac_path = nb::cast<std::string>(ps["out_flac_path"]);
                    }
                    j.stems.push_back(std::move(st));
                }

                nb::dict mc = nb::cast<nb::dict>(pj["mix_config"]);
                j.mix_config.sample_rate_hz = nb::cast<int>(mc["sample_rate_hz"]);
                j.mix_config.bit_depth = nb::cast<int>(mc["bit_depth"]);
                j.mix_config.channels = nb::cast<int>(mc["channels"]);
                j.mix_config.loudness_target_lufs = nb::cast<double>(mc["loudness_target_lufs"]);
                j.mix_config.true_peak_ceiling_dbtp = nb::cast<double>(mc["true_peak_ceiling_dbtp"]);
                j.mix_config.role_gains_db = nb::cast<std::unordered_map<std::string, double>>(mc["role_gains_db"]);
                if (mc.contains("reverb") && !mc["reverb"].is_none()) {
                    j.mix_config.reverb = nb::cast<std::string>(mc["reverb"]);
                }
                j.mix_config.detune_cents = nb::cast<double>(mc["detune_cents"]);
                j.mix_config.production_fx = nb::cast<bool>(mc["production_fx"]);
                j.mix_config.eq_tilt_db = nb::cast<double>(mc["eq_tilt_db"]);
                if (mc.contains("v0_cab_presence_db") && !mc["v0_cab_presence_db"].is_none()) {
                    j.mix_config.v0_cab_presence_db = nb::cast<double>(mc["v0_cab_presence_db"]);
                }
                j.mix_config.power_chord_distortion = nb::cast<bool>(mc["power_chord_distortion"]);
                if (mc.contains("noise_floor_db") && !mc["noise_floor_db"].is_none()) {
                    j.mix_config.noise_floor_db = nb::cast<double>(mc["noise_floor_db"]);
                }
                if (mc.contains("noise_floor_type") && !mc["noise_floor_type"].is_none()) {
                    j.mix_config.noise_floor_type = nb::cast<std::string>(mc["noise_floor_type"]);
                }
                if (mc.contains("noise_seed") && !mc["noise_seed"].is_none()) {
                    j.mix_config.noise_seed = nb::cast<uint64_t>(mc["noise_seed"]);
                }
                if (mc.contains("amp_profile") && !mc["amp_profile"].is_none()) {
                    j.mix_config.amp_profile = nb::cast<std::string>(mc["amp_profile"]);
                }
                if (mc.contains("codec_profile") && !mc["codec_profile"].is_none()) {
                    j.mix_config.codec_profile = nb::cast<std::string>(mc["codec_profile"]);
                }

                jobs.push_back(std::move(j));
            }

            std::vector<SongAudioOutput> outs;
            {
                nb::gil_scoped_release release;
                outs = render_audio_batch_native(jobs, num_workers);
            }

            nb::list py_outs;
            for (const auto& o : outs) {
                nb::dict d;
                d["ordinal"] = o.ordinal;
                nb::dict stems_d;
                for (const auto& [track, res] : o.stem_flacs) {
                    nb::dict r;
                    r["path"] = res.path;
                    r["sha256"] = res.sha256;
                    stems_d[track.c_str()] = r;
                }
                d["stem_flacs"] = stems_d;
                if (o.has_mix) {
                    nb::dict m;
                    m["path"] = o.mix_flac.path;
                    m["sha256"] = o.mix_flac.sha256;
                    d["mix_flac"] = m;
                } else {
                    d["mix_flac"] = nb::none();
                }
                d["synth_ms"] = o.synth_ms;
                d["stem_flac_ms"] = o.stem_flac_ms;
                d["mix_dsp_ms"] = o.mix_dsp_ms;
                d["mix_flac_ms"] = o.mix_flac_ms;
                py_outs.append(d);
            }
            return py_outs;
        },
        nb::arg("jobs"), nb::arg("num_workers") = 14
    );

    // -------------------------------------------------------------------------
    // T2: Voicing Engine Hotspots
    // -------------------------------------------------------------------------
    m.def("vl_distance", &vl_distance_native,
          nb::arg("a"), nb::arg("b"), nb::arg("unmatched_penalty") = 2.0);
    m.def("low_interval_limit_ok", &low_interval_limit_ok_native, nb::arg("midi"));
    m.def("semitone_cluster_ok", &semitone_cluster_ok_native,
          nb::arg("midi"), nb::arg("min_gap") = 13);
    m.def("spacing_penalty", &spacing_penalty_native,
          nb::arg("midi"), nb::arg("max_close_pairs") = 2);

    m.def("apply_doubling_variants",
        [](const std::vector<std::pair<int, int>>& assignment,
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
           const std::vector<int>& forced_dct_options) {
            auto res = apply_doubling_variants_native(
                assignment, valid_roles, valid_role_names, role_options,
                window_lo, window_hi, max_doublings, mt_state_in,
                anchor_center, anchor_shift, max_variants,
                forced_dct_role_idx, forced_dct_options
            );
            return std::make_pair(std::move(res.variants), std::move(res.mt_state));
        });

    m.def("beam_octave_assignment", &beam_octave_assignment_native);

    m.def("free_placement_core",
        [](const std::vector<std::pair<int, int>>& role_pcs,
           int window_lo, int window_hi, int anchor_center,
           const std::vector<int>& prev_midi,
           const std::vector<int>& valid_doubling_roles,
           const std::vector<std::string>& valid_doubling_role_names,
           const std::vector<std::pair<int, int>>& role_pc_lookup,
           int max_doublings,
           const std::vector<uint32_t>& mt_state_in,
           int beam_width, int max_candidates, int anchor_shift,
           const std::string& template_name, int forced_dct_role_idx,
           const std::vector<std::pair<int, int>>& clash_edges,
           int cluster_min_gap, int max_base_assignments) {
            auto r = free_placement_core_native(
                role_pcs, window_lo, window_hi, anchor_center, prev_midi,
                valid_doubling_roles, valid_doubling_role_names, role_pc_lookup,
                max_doublings, mt_state_in, beam_width, max_candidates,
                anchor_shift, template_name, forced_dct_role_idx,
                clash_edges, cluster_min_gap, max_base_assignments
            );
            nb::list cands;
            for (const auto& c : r.candidates) {
                cands.append(std::make_tuple(c.pitches, c.roles, c.forced_dct_copy));
            }
            return std::make_tuple(cands, r.any_clash_clean, std::move(r.mt_state));
        });

    m.def("compute_select_base_costs", &compute_select_base_costs_native);

    m.def("hand_split_core",
        [](const std::vector<std::pair<int, int>>& role_pcs,
           int lh_lo, int lh_hi, int rh_lo, int rh_hi,
           int lh_max_voices, int rh_max_voices, int max_hand_span,
           int anchor_center, const std::vector<int>& prev_midi,
           const std::vector<int>& valid_doubling_roles,
           const std::vector<std::string>& valid_doubling_role_names,
           const std::vector<std::pair<int, int>>& role_pc_lookup,
           int max_doublings, const std::vector<uint32_t>& mt_state_in,
           int beam_width, int max_candidates, int anchor_shift,
           const std::string& template_name,
           const std::vector<std::tuple<int, int, int>>& role_windows,
           int forced_dct_role_idx,
           const std::vector<std::pair<int, int>>& clash_edges,
           int cluster_min_gap, int max_base_assignments) {
            auto r = hand_split_core_native(
                role_pcs, lh_lo, lh_hi, rh_lo, rh_hi,
                lh_max_voices, rh_max_voices, max_hand_span,
                anchor_center, prev_midi, valid_doubling_roles,
                valid_doubling_role_names, role_pc_lookup,
                max_doublings, mt_state_in, beam_width, max_candidates,
                anchor_shift, template_name, role_windows,
                forced_dct_role_idx, clash_edges, cluster_min_gap,
                max_base_assignments
            );
            nb::list cands;
            for (const auto& c : r.candidates) {
                cands.append(std::make_tuple(c.pitches, c.roles, c.lh_pitches, c.rh_pitches, c.forced_dct_copy));
            }
            return std::make_tuple(cands, r.any_clash_clean, std::move(r.mt_state));
        });

    m.def("compute_select_base_costs", &compute_select_base_costs_native);

    m.def("realize_guitar_shape",
        [](const std::vector<int>& frets_vec,
           const std::vector<int>& deg_vec,
           int root_string_idx,
           int native_root_pc,
           bool open_only,
           int chord_root_pc,
           int max_fret,
           int octave_offset) -> nb::object {
            if (frets_vec.size() != 6 || deg_vec.size() != 6) {
                throw std::invalid_argument("guitar shape requires 6 strings");
            }
            int frets[6], degs[6];
            for (int i = 0; i < 6; ++i) {
                frets[i] = frets_vec[i];
                degs[i] = deg_vec[i];
            }
            auto r = realize_guitar_shape_native(
                frets, degs, root_string_idx, native_root_pc,
                open_only, chord_root_pc, max_fret, octave_offset
            );
            if (!r.valid) return nb::none();
            nb::dict d;
            d["pitches"] = r.pitches;
            d["degree_indices"] = r.degree_indices;
            d["strings"] = r.strings;
            d["root_fret"] = r.root_fret;
            return d;
        });

    // -------------------------------------------------------------------------
    // T4: Melody Sequence Beam
    // -------------------------------------------------------------------------
    m.def("choose_sequence_beam",
        [](const std::vector<std::vector<std::tuple<int, double, int, int, int>>>& py_cands,
           const std::vector<uint16_t>& scale_masks,
           int hard_min,
           int hard_max,
           int tessitura_min,
           int tessitura_max,
           int max_leap_semitones,
           int beam_width,
           double stepwise_bonus,
           double repeat_penalty,
           const std::vector<uint32_t>& tie_mt_state) {
            std::vector<std::vector<MelodyCandPOD>> cands(py_cands.size());
            for (size_t t = 0; t < py_cands.size(); ++t) {
                cands[t].reserve(py_cands[t].size());
                for (const auto& item : py_cands[t]) {
                    MelodyCandPOD c{};
                    c.midi = static_cast<int16_t>(std::get<0>(item));
                    c.weight = std::get<1>(item);
                    c.role = static_cast<uint8_t>(std::get<2>(item));
                    c.metric_strength = static_cast<uint8_t>(std::get<3>(item));
                    c.resolution_target = static_cast<int8_t>(std::get<4>(item));
                    cands[t].push_back(c);
                }
            }
            std::vector<SlotKeyContextPOD> ctxs(scale_masks.size());
            for (size_t t = 0; t < scale_masks.size(); ++t) {
                ctxs[t].scale_pc_mask = scale_masks[t];
            }
            MelodyBeamProfile prof;
            prof.hard_min = hard_min;
            prof.hard_max = hard_max;
            prof.tessitura_min = tessitura_min;
            prof.tessitura_max = tessitura_max;
            prof.max_leap_semitones = max_leap_semitones;
            prof.beam_width = beam_width;
            prof.stepwise_bonus = stepwise_bonus;
            prof.repeat_penalty = repeat_penalty;

            return choose_sequence_beam_native(cands, ctxs, prof, tie_mt_state);
        });

    // -------------------------------------------------------------------------
    // T5: Direct MIDI Serialization & Sim2Real Humanization
    // -------------------------------------------------------------------------
    m.def("render_midi_scores",
        [](const std::string& score_path,
           const std::string& output_dir,
           int64_t root_seed,
           int num_workers) {
            std::vector<MidiFileRecord> recs;
            {
                nb::gil_scoped_release release;
                recs = render_midi_scores_native(score_path, output_dir, root_seed, num_workers);
            }
            nb::dict out;
            for (const auto& r : recs) {
                nb::dict d;
                d["path"] = r.path;
                d["sha256"] = r.sha256;
                d["humanization_seed"] = r.humanization_seed;
                std::string key = std::to_string(r.ordinal);
                out[key.c_str()] = d;
            }
            return out;
        },
        nb::arg("score_path"), nb::arg("output_dir"), nb::arg("root_seed"), nb::arg("num_workers") = 14);

    // -------------------------------------------------------------------------
    // T6: Stage 1 Chord Sampler
    // -------------------------------------------------------------------------
    m.def("stage1_distribution", &stage1_distribution_native);
}
