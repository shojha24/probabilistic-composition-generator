#include "pcg/synth_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pcg {
namespace {

struct FluidApi {
    void* handle = nullptr;
    void* (*new_settings)() = nullptr;
    void (*delete_settings)(void*) = nullptr;
    int (*settings_setnum)(void*, const char*, double) = nullptr;
    int (*settings_setint)(void*, const char*, int) = nullptr;
    void* (*new_synth)(void*) = nullptr;
    void (*delete_synth)(void*) = nullptr;
    int (*sfload)(void*, const char*, int) = nullptr;
    int (*system_reset)(void*) = nullptr;
    int (*write_float)(void*, int, void*, int, int, void*, int, int) = nullptr;
    int (*active_voice_count)(void*) = nullptr;
    void* (*new_player)(void*) = nullptr;
    void (*delete_player)(void*) = nullptr;
    int (*player_add)(void*, const char*) = nullptr;
    int (*player_add_mem)(void*, const void*, size_t) = nullptr;
    int (*player_play)(void*) = nullptr;
    int (*player_stop)(void*) = nullptr;
    int (*player_get_status)(void*) = nullptr;

    static const FluidApi& get() {
        static FluidApi api = []() {
            FluidApi a;
            a.handle = dlopen("libfluidsynth.so.3", RTLD_LAZY);
            if (!a.handle) a.handle = dlopen("libfluidsynth.so", RTLD_LAZY);
            if (!a.handle) throw std::runtime_error("Failed to dlopen libfluidsynth.so.3");
            a.new_settings = reinterpret_cast<void*(*)()>(dlsym(a.handle, "new_fluid_settings"));
            a.delete_settings = reinterpret_cast<void(*)(void*)>(dlsym(a.handle, "delete_fluid_settings"));
            a.settings_setnum = reinterpret_cast<int(*)(void*, const char*, double)>(dlsym(a.handle, "fluid_settings_setnum"));
            a.settings_setint = reinterpret_cast<int(*)(void*, const char*, int)>(dlsym(a.handle, "fluid_settings_setint"));
            a.new_synth = reinterpret_cast<void*(*)(void*)>(dlsym(a.handle, "new_fluid_synth"));
            a.delete_synth = reinterpret_cast<void(*)(void*)>(dlsym(a.handle, "delete_fluid_synth"));
            a.sfload = reinterpret_cast<int(*)(void*, const char*, int)>(dlsym(a.handle, "fluid_synth_sfload"));
            a.system_reset = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "fluid_synth_system_reset"));
            a.write_float = reinterpret_cast<int(*)(void*, int, void*, int, int, void*, int, int)>(dlsym(a.handle, "fluid_synth_write_float"));
            a.active_voice_count = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "fluid_synth_get_active_voice_count"));
            a.new_player = reinterpret_cast<void*(*)(void*)>(dlsym(a.handle, "new_fluid_player"));
            a.delete_player = reinterpret_cast<void(*)(void*)>(dlsym(a.handle, "delete_fluid_player"));
            a.player_add = reinterpret_cast<int(*)(void*, const char*)>(dlsym(a.handle, "fluid_player_add"));
            a.player_add_mem = reinterpret_cast<int(*)(void*, const void*, size_t)>(dlsym(a.handle, "fluid_player_add_mem"));
            a.player_play = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "fluid_player_play"));
            a.player_stop = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "fluid_player_stop"));
            a.player_get_status = reinterpret_cast<int(*)(void*)>(dlsym(a.handle, "fluid_player_get_status"));
            if (!a.new_settings || !a.new_synth || !a.sfload || !a.write_float || !a.new_player) {
                throw std::runtime_error("Missing symbols in libfluidsynth");
            }
            return a;
        }();
        return api;
    }
};

constexpr int kFluidPlayerPlaying = 1;

void synthesize_stem(
    const FluidApi& api,
    void* synth,
    const SongStemInput& stem,
    int sample_rate_hz,
    std::vector<float>& out_left,
    std::vector<float>& out_right,
    std::vector<float>& out_mono
) {
    api.system_reset(synth);
    void* player = api.new_player(synth);
    if (!player) throw std::runtime_error("new_fluid_player failed");

    int add_rc = -1;
    if (!stem.midi_bytes.empty()) {
        add_rc = api.player_add_mem(player, stem.midi_bytes.data(), stem.midi_bytes.size());
    } else {
        add_rc = api.player_add(player, stem.midi_path.c_str());
    }
    if (add_rc != 0) {
        api.delete_player(player);
        throw std::runtime_error("fluid_player_add failed for: " + stem.midi_path);
    }

    api.player_play(player);

    constexpr int kBlock = 1024;
    float blk_l[kBlock];
    float blk_r[kBlock];
    out_left.clear();
    out_right.clear();
    out_mono.clear();

    // Safety cap (15 minutes max per stem) so a stuck player can never OOM.
    const int max_play_blocks = std::max(1, (sample_rate_hz * 900) / kBlock);
    int play_blocks = 0;
    while (api.player_get_status(player) == kFluidPlayerPlaying && play_blocks < max_play_blocks) {
        api.write_float(synth, kBlock, blk_l, 0, 1, blk_r, 0, 1);
        out_left.insert(out_left.end(), blk_l, blk_l + kBlock);
        out_right.insert(out_right.end(), blk_r, blk_r + kBlock);
        ++play_blocks;
    }

    // Tail decay matching FluidSynth -F (until voices silent or max 3s)
    const int max_tail_blocks = std::max(1, (sample_rate_hz * 3) / kBlock);
    for (int t = 0; t < max_tail_blocks; ++t) {
        if (api.active_voice_count && api.active_voice_count(synth) == 0) break;
        api.write_float(synth, kBlock, blk_l, 0, 1, blk_r, 0, 1);
        double energy = 0.0;
        for (int i = 0; i < kBlock; ++i) {
            energy += static_cast<double>(blk_l[i]) * blk_l[i] + static_cast<double>(blk_r[i]) * blk_r[i];
        }
        double rms = std::sqrt(energy / (2.0 * kBlock));
        if (rms < 1e-4) break;
        out_left.insert(out_left.end(), blk_l, blk_l + kBlock);
        out_right.insert(out_right.end(), blk_r, blk_r + kBlock);
    }

    if (api.player_stop) api.player_stop(player);
    api.delete_player(player);

    out_mono.resize(out_left.size());
    for (size_t i = 0; i < out_left.size(); ++i) {
        out_mono[i] = 0.5f * (out_left[i] + out_right[i]);
    }
}

int sf_concurrency_cap(const std::string& sf_path, int num_workers) {
    std::error_code ec;
    auto sz = std::filesystem::file_size(sf_path, ec);
    if (ec) return num_workers;
    if (sz > 600ULL * 1024ULL * 1024ULL) {
        return 1; // e.g. Musyng_Kite.sf2 (~930 MB)
    }
    if (sz > 200ULL * 1024ULL * 1024ULL) {
        return std::min(num_workers, 2); // e.g. MuseScore_General_Full.sf2 (467 MB), FatBoy (316 MB)
    }
    if (sz > 50ULL * 1024ULL * 1024ULL) {
        return std::min(num_workers, 4); // e.g. FluidR3_GM.sf2 (142 MB)
    }
    return num_workers;
}

} // namespace

std::vector<SongAudioOutput> render_audio_batch_native(
    const std::vector<SongAudioJob>& jobs,
    int num_workers
) {
    if (jobs.empty()) return {};
    const FluidApi& api = FluidApi::get();

    struct SfGroup {
        std::string sf;
        int sr = 22050;
        std::vector<size_t> job_indices;
        size_t cursor = 0;
        int active_workers = 0;
        int max_workers = 14;
    };

    std::vector<SfGroup> groups;
    int eff_workers = std::max(1, std::min<int>(num_workers, static_cast<int>(jobs.size())));

    for (size_t idx = 0; idx < jobs.size(); ++idx) {
        const auto& sf = jobs[idx].soundfont_path;
        int sr = jobs[idx].mix_config.sample_rate_hz;
        auto it = std::find_if(groups.begin(), groups.end(), [&](const SfGroup& g) {
            return g.sf == sf && g.sr == sr;
        });
        if (it == groups.end()) {
            SfGroup g;
            g.sf = sf;
            g.sr = sr;
            g.max_workers = sf_concurrency_cap(sf, eff_workers);
            g.job_indices.push_back(idx);
            groups.push_back(std::move(g));
        } else {
            it->job_indices.push_back(idx);
        }
    }

    std::vector<SongAudioOutput> outputs(jobs.size());
    std::mutex sched_mutex;
    std::condition_variable sched_cv;
    std::exception_ptr first_exc = nullptr;
    bool abort_all = false;

    auto worker_fn = [&]() {
        void* settings = nullptr;
        void* synth = nullptr;
        int cur_group = -1;
        int songs_on_synth = 0;
        // Recycle fluid_synth_t every 100 songs so FluidSynth's 32-bit internal
        // sample tick counter (synth->ticks) can never wrap around UINT32_MAX
        // (~350-400 songs at 22050 Hz x 4 stems), which causes fluid_player to
        // spin forever and OOM.
        constexpr int kMaxSongsPerSynth = 100;

        auto close_synth = [&]() {
            if (synth) { api.delete_synth(synth); synth = nullptr; }
            if (settings) { api.delete_settings(settings); settings = nullptr; }
            songs_on_synth = 0;
        };

        // Pre-allocate stem buffers once per worker thread (~200s @ 22050 Hz)
        std::vector<float> buf_l, buf_r, buf_mono;
        int est_sr = jobs[0].mix_config.sample_rate_hz;
        buf_l.reserve(static_cast<size_t>(est_sr) * 200);
        buf_r.reserve(static_cast<size_t>(est_sr) * 200);
        buf_mono.reserve(static_cast<size_t>(est_sr) * 200);

        try {
            while (true) {
                int next_group = -1;
                size_t job_idx = 0;
                bool need_wait = false;

                {
                    std::unique_lock<std::mutex> lock(sched_mutex);
                    while (true) {
                        if (abort_all) break;

                        // 1. Prefer current SoundFont if it still has work
                        if (cur_group >= 0 && groups[cur_group].cursor < groups[cur_group].job_indices.size()) {
                            next_group = cur_group;
                            job_idx = groups[cur_group].job_indices[groups[cur_group].cursor++];
                            break;
                        }

                        // Release old SF2 slot before looking for a new one
                        if (cur_group >= 0) {
                            groups[cur_group].active_workers--;
                            cur_group = -1;
                            lock.unlock();
                            close_synth(); // free SF2 RAM before taking another!
                            lock.lock();
                            sched_cv.notify_all();
                        }

                        // 2. Pick group with most remaining jobs where active_workers < max_workers
                        bool any_remaining = false;
                        size_t best_rem = 0;
                        int best_g = -1;
                        for (size_t gi = 0; gi < groups.size(); ++gi) {
                            size_t rem = groups[gi].job_indices.size() - groups[gi].cursor;
                            if (rem > 0) {
                                any_remaining = true;
                                if (groups[gi].active_workers < groups[gi].max_workers && rem > best_rem) {
                                    best_rem = rem;
                                    best_g = static_cast<int>(gi);
                                }
                            }
                        }

                        if (!any_remaining) {
                            next_group = -1;
                            break; // All jobs done!
                        }
                        if (best_g >= 0) {
                            groups[best_g].active_workers++;
                            cur_group = best_g;
                            next_group = best_g;
                            job_idx = groups[best_g].job_indices[groups[best_g].cursor++];
                            break;
                        }
                        // All remaining groups are at RSS cap; wait for a slot
                        need_wait = true;
                        sched_cv.wait(lock);
                        (void)need_wait;
                    }
                }

                if (next_group < 0 || abort_all) break;

                if (synth && songs_on_synth >= kMaxSongsPerSynth) {
                    close_synth();
                }

                if (!synth) {
                    const auto& g = groups[next_group];
                    settings = api.new_settings();
                    api.settings_setnum(settings, "synth.sample-rate", static_cast<double>(g.sr));
                    api.settings_setint(settings, "synth.cpu-cores", 1);
                    api.settings_setint(settings, "synth.polyphony", 512);
                    synth = api.new_synth(settings);
                    if (!synth) throw std::runtime_error("new_fluid_synth failed");
                    if (api.sfload(synth, g.sf.c_str(), 1) < 0) {
                        throw std::runtime_error("fluid_synth_sfload failed: " + g.sf);
                    }
                    songs_on_synth = 0;
                }
                ++songs_on_synth;

                const SongAudioJob& job = jobs[job_idx];
                SongAudioOutput out;
                out.ordinal = job.ordinal;
                std::unordered_map<std::string, StemBuffer> role_stems;

                for (const auto& stem : job.stems) {
                    auto ts0 = std::chrono::steady_clock::now();
                    synthesize_stem(api, synth, stem, job.mix_config.sample_rate_hz, buf_l, buf_r, buf_mono);
                    auto ts1 = std::chrono::steady_clock::now();
                    out.synth_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                    if (!stem.out_flac_path.empty()) {
                        auto tf0 = std::chrono::steady_clock::now();
                        const float* l_ptr = (job.mix_config.channels == 2) ? buf_l.data() : buf_mono.data();
                        const float* r_ptr = (job.mix_config.channels == 2) ? buf_r.data() : nullptr;
                        out.stem_flacs[stem.track] = encode_flac_from_float(
                            l_ptr, r_ptr, buf_mono.size(),
                            stem.out_flac_path,
                            job.mix_config.sample_rate_hz,
                            job.mix_config.bit_depth,
                            job.mix_config.channels
                        );
                        auto tf1 = std::chrono::steady_clock::now();
                        out.stem_flac_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
                    }
                    if (job.render_mix) {
                        StemBuffer sb;
                        sb.role = stem.role;
                        sb.mono = buf_mono;
                        role_stems[stem.role] = std::move(sb);
                    }
                }

                if (job.render_mix) {
                    std::vector<StemBuffer> mix_stems;
                    mix_stems.reserve(job.selected_roles.size());
                    for (const auto& r : job.selected_roles) {
                        auto it = role_stems.find(r);
                        if (it != role_stems.end()) {
                            mix_stems.push_back(std::move(it->second));
                        }
                    }
                    if (!mix_stems.empty()) {
                        out.mix_flac = mix_and_encode_flac(
                            mix_stems, job.out_mix_flac_path, job.mix_config
                        );
                        out.mix_dsp_ms = out.mix_flac.dsp_ms;
                        out.mix_flac_ms = out.mix_flac.flac_ms;
                        out.has_mix = true;
                    }
                }

                outputs[job_idx] = std::move(out);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(sched_mutex);
            if (!first_exc) first_exc = std::current_exception();
            abort_all = true;
            sched_cv.notify_all();
        }

        if (cur_group >= 0) {
            std::lock_guard<std::mutex> lock(sched_mutex);
            groups[cur_group].active_workers--;
            sched_cv.notify_all();
        }
        close_synth();
    };

    if (eff_workers == 1) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(eff_workers);
        for (int t = 0; t < eff_workers; ++t) threads.emplace_back(worker_fn);
        for (auto& th : threads) th.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
    return outputs;
}

} // namespace pcg
