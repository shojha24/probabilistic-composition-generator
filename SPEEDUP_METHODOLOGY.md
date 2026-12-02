# Pipeline Speedup Notes

Notes on profiling the composition generator pipeline, what was actually slow (vs. what *looked* slow), how I sped each piece up, and the CS/systems ideas I learned.

**Links:**
- Numbers (baseline vs. C++ native): [`speedup.csv`](speedup.csv)
- Benchmark runner: [`tools/bench_pipeline.py`](tools/bench_pipeline.py)
- Parity check (Python/Java/FFmpeg vs. C++): [`tools/verify_parity.py`](tools/verify_parity.py)
- Original speedup design doc: [`SPEEDUP.md`](SPEEDUP.md)
- C++20 native extension (`pcg_native` via `nanobind`): [`cpp/`](cpp/)
- Backend switch (`PCG_BACKEND=auto|native|python`): [`pcg_backend.py`](pcg_backend.py)

---

## 1. Big Picture & Amdahl's Law

Before rewriting anything, I profiled the 5,000-song production setup (65/35 pop-rock/jazz, 14 workers, 4 SoundFonts up to 467 MB, reverb + detune + production FX). One thing jumped out right away:

- **~60–80% of total wall-clock time was already in C** (`fluidsynth` and `ffmpeg` CLI subprocesses), *not* Python.
- Classic Amdahl's Law trap: even if you made all the Python + Java code infinitely fast (0 seconds!), total end-to-end runtime would still only drop by **~1.25×–1.30×** because FluidSynth and FFmpeg dominate the clock.
- On the flip side, **symbolic-only** (`--stage score`) was 90%+ Python voicing + melody beam search — massive per-stage speedup factors (5×–260×), just a smaller slice of full audio render time.

So the game plan had to hit **three** things:
1. Kill the FluidSynth + FFmpeg subprocess graph — embed `libfluidsynth` in a persistent C++ worker pool and pipe audio straight into an in-memory C++20 DSP + FLAC chain (biggest *wall-clock* win).
2. Port the hot symbolic loops (voicing, melody beam, MIDI humanizer) to C++20 via `nanobind` (biggest *per-stage* speedups).
3. Fix a sneaky **~55 s Python import-time bug** that was tanking startup time and blowing up 5k benchmark projections.

### Old vs. New Pipeline (mental model)

```text
OLD (Python + Java + CLI Subprocesses + Disk Round-Trips)
─────────────────────────────────────────────────────────
[Startup]  import target_corpus_gen / render
             └─ runs 55s guitar shape derivation on EVERY fresh Python process
[Stage 1]  Python Markov + quota sampler ──► write JSON chord charts
[Stage 2]  14w Python ProcessPool: voicing (233M py calls, NumPy/SciPy per chord)
           + Python melody beam (cloning path lists every step) ──► Staccato .txt
[Stage 3]  Spawn 5 serial JVMs (HumanizedMidiRenderer.java + JFugue) ──► .mid files
[Stage 4]  Per song & track:
             spawn fluidsynth CLI (reload 467MB .sf2!) ──► stem audio on disk
             spawn ffmpeg CLI (decode stems, 3x aeval, 192kHz loudnorm) ──► mix .flac

NEW (Lazy Cache + C++20 nanobind Kernels + In-Memory Audio)
───────────────────────────────────────────────────────────
[Startup]  Lazy-load guitar shapes from SHA-256 disk cache (11 ms, or 0 ms if unused)
[Stage 1]  Python + cached distributions / native sampler ──► JSON chord charts
[Stage 2]  14w ProcessPool calling fused C++20 voicing + stack vl_distance
           + C++ arena melody beam ──► Staccato .txt
[Stage 3]  In-process C++ Staccato parser + bit-exact Java RNG + SMF binary writer
           (0 JVMs, parallel across tracks) ──► .mid files
[Stage 4]  Persistent C++ libfluidsynth pool (SF2s stay resident in RAM)
             ──► stereo float32 stems handed straight in RAM (0 temp disk I/O)
             ──► C++20 DSP (biquads, cached-plan FFT reverb, R128, limiter) + libFLAC ──► .flac
```

---

## 2. Final Benchmark Numbers

Run sequentially on 14-song cohorts (`--cohort small --warmup 1 --repeats 3`, median wall-clock, no CPU contention) via [`tools/bench_pipeline.py`](tools/bench_pipeline.py) → [`speedup.csv`](speedup.csv):

| Section | Cohort | Baseline (s) | Native (s) | Speedup | Projected 5k (pre → post) |
|---|---:|---:|---:|---:|---|
| `stage1_chord_gen` | 14 songs | 0.411 | 0.424 | **0.97×** | 2.4m → 2.5m |
| `stage2_symbolic_total` (14w) | 14 songs | 26.888 | 15.748 | **1.71×** | 2.67h → 1.56h |
| `stage2_6song_1w_total` (1w) | 6 songs | 136.617 | 29.140 | **4.69×** | 31.62h → 6.75h |
| `stage2_voicing_total` (1w) | 6 songs | 129.549 | 27.461 | **4.72×** | 29.99h → 6.36h |
| `stage2_voicing_vl_distance` | 6 songs | 1.461 | 0.006 | **263.76×** | 20.3m → 4.6s |
| `stage2_voicing_doubling`* | 6 songs | 75.901 | 0.000 | *(fused in C++)* | 17.57h → 0.0s |
| `stage2_melody_beam` | 6 songs | 5.312 | 0.066 | **80.24×** | 1.23h → 55.2s |
| `stage3_midi_humanize` | 14 songs | 3.427 | 0.027 | **126.79×** | 20.4m → 9.7s |
| `stage4_audio_stems` (14w) | 14 songs | 16.427 | 8.776 | **1.87×** | 1.63h → 52.2m |
| `stage4_audio_mix` (14w) | 14 songs | 27.422 | 5.074 | **5.40×** | 2.72h → 30.2m |
| **`rollup_audio_total`** | **14 songs** | **43.849** | **13.850** | **3.17×** | **4.35h → 1.37h** |
| **`rollup_end_to_end`** | **14 songs** | **74.575** | **30.049** | **2.48×** | **7.40h → 2.98h** |

*\*`stage2_voicing_doubling` reads `0.000 s` in Python profiling because `apply_doubling_variants` is now fused straight inside C++ `free_placement_core` / `hand_split_core` and never called from Python.*

---

## 3. Stage-by-Stage Notes

### 3.0 Sneaky Startup Bug: Guitar Shape Derivation (~55s → 11 ms)
- **Where:** [`voicing/guitar/pop_shapes.py`](voicing/guitar/pop_shapes.py), [`voicing/voicers/pop_guitar.py`](voicing/voicers/pop_guitar.py), [`voicing/voicers/jazz_guitar.py`](voicing/voicers/jazz_guitar.py)
- **What the old code did:**
  - Guitar voicing keeps a library of ~3,893 playable fretboard shapes (`ALL_SHAPES` / `SHAPES_BY_KEY`): hand-authored barre/open shapes plus auto-derived fallbacks so no chord in the vocabulary ever gets stuck without a fingering.
  - Problem: `pop_shapes.py` called `_close_completeness_gaps()` *at import time*. That function brute-forces the 5-deep Cartesian product `(triad × seventh × ninth × eleventh × thirteenth)` × 12 root pitch classes to check for missing shapes and derive gap-fills.
  - Because `pop_guitar.py` and `jazz_guitar.py` eagerly imported `ALL_SHAPES, SHAPES_BY_KEY` at top level, `python3 -X importtime` showed **54.83 seconds** burned on *every* fresh Python process — even `target_corpus_gen.py`, which doesn't even voice chords!
- **What the new code does:**
  - Moved derivation into `get_shape_library()` backed by a **SHA-256 content-addressed pickle cache** (`voicing/guitar/__pycache__/pop_shapes_cache_<hash>.pkl`). The hash covers the 6 source files that affect shapes (`pop_shapes.py`, `derive.py`, `model.py`, `library.py`, `types.py`, `dct.py`). If none of those changed, it just unpickles in **11.3 ms**; if you edit any of them, the hash changes and it rebuilds automatically (no stale cache).
  - Writes to a PID-unique temp file and calls `os.replace` (atomic rename) so 14 parallel workers can never corrupt or half-read the cache.
  - `pop_guitar.py` and `jazz_guitar.py` now build their shape source lazily on first `candidate_source()` call, with PEP 562 module `__getattr__` so anything referencing `pop_guitar.ALL_SHAPES` / `SHAPES_BY_KEY` still works unchanged.
- **Why it's faster:** *Lazy evaluation* (skip work you never need) + *content-addressed persistent memoization* (compute once per code hash instead of once per process) + *atomic rename* (lock-free multi-process safety).
- **Result:** Cold build = 52.6 s once; warm load = **11.3 ms** (~4,650×). `import target_corpus_gen` went from ~55 s → **0.87 s**.

---

### 3.1 Stage 4a: Audio Mixing & Mastering (`5.40×` | 2.72h → 30.2m)
- **Where:** [`audio_render.py`](audio_render.py) → [`cpp/src/audio_dsp.cpp`](cpp/src/audio_dsp.cpp), [`cpp/include/pcg/audio_dsp.hpp`](cpp/include/pcg/audio_dsp.hpp)
- **What the old code did:**
  - FluidSynth dumped 4 separate FLAC stems (`chords`, `bass`, `melody`, `percussion`) to disk.
  - `_mix_flac()` then built a giant FFmpeg `filter_complex` string and spawned a fresh `ffmpeg` process per song: decode 4 FLACs → per-stem EQ / distortion / reverb / detune → sum stems → compander + tape saturation + spectral tilt → `loudnorm` → re-encode mix FLAC to disk.
  - Two filters ate almost all the CPU:
    1. **`loudnorm`** internally upsamples the entire track to **192 kHz** (4.35× as many samples as 44.1 kHz) just for true-peak measurement.
    2. **3× `aeval` passes** run an *interpreted* math-expression parser on every single sample. A 3-minute stereo song at 44.1 kHz is ~16M samples → ~48M expression-tree evaluations per song!
- **What the new code does:**
  - Stems come straight from the C++ FluidSynth pool as contiguous stereo `float32` arrays in RAM (zero FLAC decode/encode round-trip).
  - RBJ biquad EQ/filters and power-chord waveshaping are plain compiled C++ loops over `float*` buffers — the compiler auto-vectorizes them with SIMD (e.g., AVX2 handles 8 floats per instruction).
  - **Overlap-add FFT convolution reverb** via `libfftw3f`, with **cached lock-free FFT plans** and **cached L1-normalized RIR spectra** (matching FFmpeg `afir`'s default `irnorm=1`). Direct time-domain convolution multiplies every sample by every tap of the room impulse response ($O(N \cdot M)$); overlap-add chunks audio into blocks, FFTs to frequency domain, multiplies element-wise by the cached room spectrum, IFFTs back, and overlaps the tails ($O(N \log N)$).
  - Pitch detune via `libsamplerate` (`SRC_SINC_FASTEST`).
  - Bus compander + tape saturation + two-pass EBU R128 loudness norm (pass 1 measures K-weighted loudness, pass 2 applies exact gain + lookahead true-peak limiter — no 192 kHz full-stream upsampling).
  - Direct `libFLAC` encoding + SHA-256 hash in memory.
  - Bonus trick: `libfftw3f.so.3`, `libsamplerate.so.0`, and `libFLAC.so.12` are loaded at runtime via `dlopen`, so building needs zero `sudo` or `-dev` apt packages.
- **Why it's faster:** *No subprocess/disk round-trips*, *compiled SIMD loops instead of FFmpeg's `aeval` interpreter*, *FFT overlap-add ($O(N \log N)$) + cached FFTW plans/spectra*, and *native two-pass R128 without 192 kHz upsampling*.

---

### 3.2 Stage 4b: Multi-SoundFont Synthesis (`1.87×` | 1.63h → 52.2m)
- **Where:** [`audio_render.py`](audio_render.py), [`tools/project_condition_corpus.py`](tools/project_condition_corpus.py) → [`cpp/src/synth_pool.cpp`](cpp/src/synth_pool.cpp), [`cpp/include/pcg/synth_pool.hpp`](cpp/include/pcg/synth_pool.hpp)
- **What the old code did:**
  - Python's `ProcessPoolExecutor` spawned a brand-new `fluidsynth` CLI process for *every single track* of *every single song*.
  - Each invocation opened the `.sf2` SoundFont on disk (up to **467 MB** for `MuseScore_General_Full.sf2`), parsed sample tables into RAM, rendered the MIDI, wrote audio to disk, and **exited** — throwing away all 467 MB of loaded SoundFont state just to reload it on the next track.
- **What the new code does:**
  - Persistent C++ thread pool (`synth_pool.cpp`) embedding `libfluidsynth.so.3` via `dlopen`.
  - Workers create persistent `fluid_synth_t` instances and **load each SoundFont once**, keeping it hot in RAM across songs.
  - Because 14 workers × 467 MB would eat too much RAM, the pool enforces **per-SF2 RSS caps** (keeps peak RSS around ~4.7 GB across 14 workers).
  - **Work-stealing queue**: instead of pre-assigning static chunks of songs to threads (where one thread gets unlucky with 5 long jazz songs), idle threads grab the next song off a shared queue.
  - Renders into **reused pre-allocated PCM buffers** and passes them straight in memory to `audio_dsp.cpp`.
- **Why it's faster:** *Resource pooling / amortizing cold startup* (pay the 467 MB SF2 load once instead of 20,000+ times), *work-stealing* (eliminates thread idle tails), *buffer reuse* (no repeated multi-MB `malloc`/free), and *in-memory handoff to DSP*.

---

### 3.3 Stage 2a: Symbolic Voicing Engine (`4.72×` 1w voicing | `263.76×` `vl_distance` | `1.71×` 14w Stage 2)
- **Where:** [`voicing/vl.py`](voicing/vl.py), [`voicing/spacing.py`](voicing/spacing.py), [`voicing/candidates.py`](voicing/candidates.py), [`voicing/guitar/model.py`](voicing/guitar/model.py), [`voicing/engine.py`](voicing/engine.py) → [`cpp/src/voicing.cpp`](cpp/src/voicing.cpp), [`cpp/src/voicing_guitar.cpp`](cpp/src/voicing_guitar.cpp), [`cpp/include/pcg/py_random.hpp`](cpp/include/pcg/py_random.hpp)
- **What the old code did:**
  - For every chord (~100 chords/song), the voicer runs:
    1. Generate candidate voicings (`free_placement`, `hand_split_free_placement`, or guitar shape `realize`).
    2. Expand candidates with octave doublings (`apply_doubling_variants`), making weighted random choices via Python's `random.Random`.
    3. Filter out theory violations (`low_interval_limit_ok` for muddy bass intervals, `semitone_cluster_ok` for harsh clashes).
    4. Score every candidate against the previous chord with `vl_distance` (optimal bipartite pitch matching via Hungarian algorithm), `spacing_penalty`, anchor drift, and role penalties, then softmax-sample.
  - Profiling 6 songs single-threaded showed voicing was **91%+ of Stage 2 CPU** (~233M Python calls + 13.7M RNG calls):
    - In Python, every tiny MIDI pitch `60` is a 28-byte heap `PyObject` with refcounting, and every loop step pays bytecode dispatch.
    - `apply_doubling_variants` alone burned **75.9 s** on 6 songs doing tiny list copies, `frozenset` dedup, and `_weighted_octave_choice`.
    - `vl_distance` built a brand-new 4×4 or 5×5 NumPy array in a nested Python loop and called `scipy.optimize.linear_sum_assignment` on every candidate pair — paying microseconds of NumPy/SciPy wrapper overhead to solve a 16-number matrix!
- **What the new code does:**
  - Ported the hot kernels to C++20 via `nanobind`:
    - `vl_distance`: builds the tiny $N \times M$ cost matrix on the **CPU stack** (zero `malloc`, zero NumPy/SciPy) and runs a tight C++ Hungarian solver in nanoseconds (**263.76×**).
    - `low_interval_limit_ok`, `semitone_cluster_ok`, `spacing_penalty`, `beam_octave_assignment`, `realize_guitar_shape`, `compute_select_base_costs`: raw packed `int`/`double` arrays, zero Python boxing.
    - **Fused `free_placement_core` / `hand_split_core`**: instead of bouncing back and forth across Python↔C++ for placement, doubling, dedup, and filtering, the whole pipeline runs in one C++ call.
  - **Bit-exact CPython MT19937 (`py_random.hpp`)**: Python passes its `rng.getstate()` (624 uint32 words + index) into C++; C++ steps the exact same Mersenne Twister and hands the updated state back. Same random draws → SHA-256 identical scores.
  - Compiled symbolic C++ with `-ffp-contract=off` so hardware FMA (fused multiply-add) can't cause 1-ULP rounding differences that flip softmax/min tie-breaks.
- **Why 14w Stage 2 is `1.71×` while 1w voicing is `4.72×`:**
  - Tail-latency stragglers! A 14-song parallel batch only finishes when the *slowest* song finishes — usually a jazz-guitar or jazz-synth track that still spends time in Python candidate filtering / `guitar/library.py`. Even if 13 cores wrap up in 2–4 s, the whole batch waits on core 14. That's the obvious next target if Stage 2 needs another push.

---

### 3.4 Stage 2b: Melody Beam Decoder (`80.24×` | 1.23h → 55.2s)
- **Where:** [`melody_module.py`](melody_module.py) → [`cpp/src/melody_beam.cpp`](cpp/src/melody_beam.cpp), [`cpp/include/pcg/melody_beam.hpp`](cpp/include/pcg/melody_beam.hpp)
- **What the old code did:**
  - `_choose_sequence_beam` generates naturalistic melodies via **beam search**: at each note step $t = 0 \dots T-1$, keep the top-$K$ partial melodies, try appending every legal next pitch, score transitions (stepwise bonus, repeat penalty, chord-tone fit), and prune back to top $K$.
  - Each Python beam entry stored its full pitch history as a `tuple`/`list`. Every expansion did `path + (next_pitch,)` — cloning the entire length-$t$ sequence over and over ($O(T)$ copy per expansion) inside nested Python loops.
- **What the new code does:**
  - Flat **arena** (`std::vector<BeamNode>`) of tiny fixed-size structs: `{pitch, score, parent_idx, ...}`.
  - Expanding a beam state is now **$O(1)$** — just `arena.push_back({next_pitch, new_score, cur_idx})`. Zero sequence copying during search.
  - At the end of the phrase, grab the best final node and walk `parent_idx` backward *once* to recover the melody.
- **Why it's faster:** *Arena allocation* (one contiguous array, zero per-node `malloc`/GC), *$O(1)$ persistent state via parent pointers* (instead of $O(T)$ clones), and *CPU cache locality*.

---

### 3.5 Stage 3: MIDI Conversion & Humanization (`126.79×` | 20.4m → 9.7s)
- **Where:** [`render.py`](render.py) (`render_midi_bundle`), `HumanizedMidiRenderer.java` → [`cpp/src/midi_humanizer.cpp`](cpp/src/midi_humanizer.cpp), [`cpp/include/pcg/java_random.hpp`](cpp/include/pcg/java_random.hpp)
- **What the old code did:**
  - Stage 2 outputs JFugue Staccato strings (`V0 I[Acoustic_Grand_Piano] C4q+E4q+G4q ...`, `V9 [BASS_DRUM]q ...`).
  - To add subtle timing/velocity humanization and write `.mid` files, Python called `subprocess.run(["java", ..., "HumanizedMidiRenderer"])` **5 times serially** (mixed, chords, bass, melody, percussion).
  - Each run paid full JVM boot + `jfugue-5.0.9.jar` classloading + string/AST object churn + `java.util.Random.nextGaussian()` jitter + MIDI serialization + JVM shutdown.
- **What the new code does:**
  - Self-contained C++20 Staccato parser + humanizer + Standard MIDI File (SMF Type-1) writer, running in-process across tracks in parallel (0 JVMs).
  - Parses notes, chords, durations, voices/channels, `[...]` GM percussion tokens, `@<beats>` time markers, and tempo/program changes in one pass.
  - Replicates `java.util.Random` bit-for-bit in `java_random.hpp` — exact 48-bit LCG `(seed * 0x5DEECE66DL + 0xBL) & ((1L << 48) - 1)` + Box-Muller `nextGaussian()` with cached spare — so every note lands on the exact same MIDI tick and velocity as Java.
  - Writes MIDI binary chunks + variable-length delta times straight into a byte buffer → `.mid` (**3.427 s → 0.027 s**).
- **Why it's faster:** *Zero JVM cold-starts*, *single-pass parsing + direct binary serialization*, and *bit-exact PRNG replication*.

---

### 3.6 Stage 1: Quota-Aware Chord Sampling (`0.97×` | 2.4m → 2.5m)
- **Where:** [`target_corpus_gen.py`](target_corpus_gen.py), [`chord_gen.py`](chord_gen.py) → [`cpp/src/chord_sampler.cpp`](cpp/src/chord_sampler.cpp)
- **What it does:** Loads empirical transition tables (`distributions/*.json`), samples chords via a 2nd-order Markov chain with backoff + self-transition discount + quota steering for rare triads/extensions, and writes per-song JSONs.
- **Reality check:** Stage 1 only *looked* slow in early runs (~56 s for 14 songs → ~5.5 hrs projected) because of the 55 s `pop_shapes.py` import bug! Once that was gone, 14 songs took **0.41 s** (~2.4 min for 5,000 songs — <1.5% of the pipeline).
- **What we did:** Added `stage1_distribution_native` in C++, distribution/state-part caching in Python, and single-pass `write_song(..., cohort=...)`. At ~0.4 s total, JSON serialization + Python object creation dominate, so native C++ breaks even (`0.97×`). Good lesson: always measure steady-state before optimizing something that isn't actually a bottleneck.

---

## 3.7 Concepts Cheat Sheet

- **Amdahl's Law:** Speeding up 20% of a pipeline by 100× only speeds up the whole thing by ~1.25×. Profile end-to-end wall-clock first so you hit the real time sink (Stage 4 audio).
- **FFI & `nanobind`:** Compiling C++20 into a Python `.so` extension so Python calls C++ in-process (microseconds/nanoseconds) instead of spawning subprocesses (tens/hundreds of milliseconds).
- **Kernel Fusion:** Packing multiple small steps (placement + doubling + dedup + filtering) into *one* C++ call so you don't pay Python↔C++ boundary conversion millions of times.
- **Stack vs. Heap & Arena Allocation:** Putting tiny matrices (5×5 `vl_distance`) on the CPU stack or packing beam search nodes into one flat `std::vector` avoids millions of heap allocations / Python GC churn and keeps memory hot in L1/L2 cache.
- **Resource Pooling & Amortization:** Pay expensive setup once, reuse it thousands of times — 467 MB SoundFonts kept resident per worker, cached FFTW plans + RIR spectra, and on-disk guitar shape cache.
- **Work-Stealing:** Threads pull the next song from a shared queue dynamically instead of static slicing, so fast threads pick up slack when another thread hits a heavy jazz song.
- **Overlap-Add FFT Convolution:** Doing long reverb in the frequency domain ($O(N \log N)$ via FFT multiply) instead of direct time-domain convolution ($O(N \cdot M)$).
- **Dynamic Loading (`dlopen`):** Loading pre-installed system `.so` libraries (`libfluidsynth`, `libfftw3f`, `libsamplerate`, `libFLAC`) at runtime — no `sudo` or `-dev` headers needed to compile.
- **Bit-Exact Determinism:** Matching exact PRNG math (CPython MT19937, Java 48-bit LCG) and turning off FMA contraction (`-ffp-contract=off`) so C++ generates the *exact same* symbolic corpus as Python/Java.

---

## 4. Verification & Gotchas

Fast code is useless if it quietly drifts the dataset, so everything stayed behind a dual-backend toggle (`PCG_BACKEND=auto|native|python`) and automated checks:

- **Golden-master parity ([`tools/verify_parity.py`](tools/verify_parity.py)):**
  - Stage 1: byte-for-byte identical canonical JSON.
  - Stage 2: 100% identical SHA-256 `track_hashes` and manifest records.
  - Stage 3: tick-exact & velocity-exact MIDI event streams across all 5 tracks/song.
  - Stage 4: stem RMS and mix true-peak / CQT spectral parity vs. FluidSynth + FFmpeg.
- **Unit/integration suite:** 77 tests across 9 `pytest` suites passing under `PCG_BACKEND=native` in ~8.8 s.

### Current limitations (worth remembering)
- **Subprocess benchmarks blow up startup time by $N/14$:** Timing 14 songs via a fresh subprocess and multiplying by $5000/14 = 357\times$ turned one 55 s import into a fake "+5.4 hours" in 5k projections. [`tools/bench_pipeline.py`](tools/bench_pipeline.py) now pre-warms the shape cache and times Stages 1–4 in-process for steady-state latency.
- **1-ULP float drift flips tie-breaks:** Compiler FMA (`a*b + c` with single rounding) caused a 1-ULP difference in `spacing_penalty` that occasionally flipped a tie-break. `-ffp-contract=off` on symbolic C++ targets fixed it completely.
- **CPython `randbelow(1)` quirk:** CPython's `random._randbelow(1)` still consumes `getrandbits(1)`! Changing `if (n <= 1)` → `if (n == 0)` in `py_random.hpp` kept the RNG streams locked in step.
- **FFmpeg `afir` hidden default:** FFmpeg L1-normalizes impulse responses by default (`irnorm=1`); matching that in `audio_dsp.cpp` snapped reverb CQT spectral parity right into place.

---

## 5. Re-running Parity & Benchmarks

```bash
# 1. Golden-master parity check (python vs native)
PYTHONPATH=. python3 tools/verify_parity.py --songs 14

# 2. Record baseline vs native sequentially (no CPU contention)
PYTHONPATH=. python3 tools/bench_pipeline.py record --backend python --cohort small --warmup 1 --repeats 3 --out /tmp/bench_python_final.json
PYTHONPATH=. python3 tools/bench_pipeline.py record --backend native --cohort small --warmup 1 --repeats 3 --out /tmp/bench_native_final.json

# 3. Print table + regenerate speedup.csv
PYTHONPATH=. python3 tools/bench_pipeline.py compare \
  --baseline /tmp/bench_python_final.json \
  --candidate /tmp/bench_native_final.json \
  --csv speedup.csv
```
