# Spec 20: Metrically Grounded Bass Fidelity, Bass-Absent Arrangements & Acoustic Realism

**Status:** Draft Specification  
**Target Branch:** `dataset-fixes` (next iteration: v4 corpus)  
**Motivating Diagnostics:** [V3_ZEROSHOT_PERFORMANCE_ANALYSIS.md](../V3_ZEROSHOT_PERFORMANCE_ANALYSIS.md) (Sections 1, 3, and 5)

---

## 1. Motivation & Empirical Context

Strict out-of-fold evaluation of `chordformer_head16_synth_ft_v3` with post-hoc bias calibration (Section 5.6 of `V3_ZEROSHOT_PERFORMANCE_ANALYSIS.md`) demonstrated that synthetic pretraining on the v3 corpus **already outperforms the real-only 1,217-song baseline on every head except Head 2 (Bass)**:

| Head / Metric | Real-Only 1,217 Baseline | `ft_v3` (Calibrated) | Zero-Shot v3 | Status |
| :--- | :---: | :---: | :---: | :--- |
| Triad Quality Acc / Macro-F1 | 80.45% / 45.75% | **81.24% / 48.28%** | 77.21% / 37.77% | Beats baseline |
| Head 1 (97-cls) Macro-F1 | 38.54% | **40.16%** | 29.29% | Beats baseline |
| **Head 2: Bass Frame Acc / Macro-F1** | **85.37% / 84.58%** | **84.42% / 83.54%** | **72.02% / 70.91%** | **Lagging (-0.95% / -1.04%)** |
| Head 3 (7th) Acc / Macro-F1 | 77.18% / 57.21% | **79.19% / 59.29%** | 74.03% / 50.64% | Beats baseline |
| Head 4 (9th) Acc / Macro-F1 | 91.52% / 34.06% | **91.59% / 40.92%** | 93.03% / 32.40% | Beats baseline |
| Head 5 (11th) Acc / Macro-F1 | 96.87% / 41.43% | **97.53% / 45.54%** | 98.50% / 33.12% | Beats baseline |
| Head 6 (13th) Macro-F1 | 35.21% | **36.69%** | 33.29% | Beats baseline |

Simultaneously, the v3 HDF5 CQT audit isolated the remaining acoustic domain gap:

| CQT Acoustic Metric | Synth v3 | Real 1,217 | Gap |
| :--- | :---: | :---: | :--- |
| **Overall Mean / Std (normalized)** | -0.445 / **0.168** | -0.414 / **0.146** | **+0.022 std** (under-compressed) |
| **Bass Band Mean** | **-0.366** | -0.377 | Bass still +0.011 louder than real |
| **Mid Band Mean (Octaves 3–5)** | **-0.419** | **-0.370** | **-0.049 mid-band deficit** |
| **High Band Mean** | -0.525 | -0.483 | -0.042 |
| **Percussion-less `N` Segments (30% of songs)** | Digital zero (`-∞ dBFS`) | Room / tape / ambient floor | Unrealistic silence floor |

This specification defines **purely dataset-level changes** across three pillars:
1. **Metrically Grounded, Annotation-Aligned Bass Motion** (§2)
2. **Realistic Bass Articulation, Velocity Dynamics & Bass-Absent Arrangements** (§3)
3. **Acoustic Realism: Per-Song Room/Tape Noise Floor, Mid-Band Glue & Commercial Bus Compression** (§4)

---

## 2. Pillar 1: Metrically Grounded, Annotation-Aligned Bass Motion

### 2.1 Design Principle: Structural Downbeat Anchoring
In real annotated corpora (Billboard, Isophonics, Real Book/JAMS), human annotators label the **structural bass** anchored on the downbeat rather than chopping walking basslines or groove pickups into per-beat slash chords.
* **100% static root-locked bass** causes models to over-segment real walking basslines and country/rock grooves into false `/3`, `/5`, `/b7` slash chords.
* **Current v3 unannotated motion** in `bass_module.py` introduces pathological contradictions:
  1. `pop_rock` whole notes play equal-weight 50/50 sustained half-note splits (`C2h G2h`) 25% of the time — acoustically indistinguishable from a genuine `/5` second inversion.
  2. `jazz` walking bass hardcodes `third_midi = midi + 4` (a **major 3rd**) even over `minor` and `diminished` chords.
  3. 100% of `jazz` whole notes move (0% straight pedal / two-feel) with flat velocity and no downbeat accent.

**Spec 20 Rule:** Teach the Conformer the exact cue human annotators use — **anchor Head 2 Bass on the metrically strong downbeat and smooth over brief, weaker weak-beat passing motion**, while keeping **true labeled inversions 100% empirically faithful**.

### 2.2 Concrete Changes in `bass_module.py`

#### A. Fix Chord-Quality-Aware Third & Fifth Intervals in `BassModule.render`
Replace the hardcoded `third_midi = midi + 4` with triad-aware interval resolution:
* `minor`, `min`, `diminished`, `dim`, `hdim7`: `third_offset = 3` (minor 3rd)
* `sus4`: `third_offset = 5` (perfect 4th)
* `sus2`: `third_offset = 2` (major 2nd)
* `major`, `augmented`, default: `third_offset = 4` (major 3rd)
* `diminished`, `dim`, `hdim7`: `fifth_offset = 6` (diminished 5th); `augmented`: `fifth_offset = 8`; default: `fifth_offset = 7`.

Clamp octave placement within the bass tessitura `[28, 55]` (`E1`–`G3`).

#### B. Downbeat Velocity Accent & Weak-Beat Attenuation
* Beat 1 (the structural labeled bass pitch) receives a **strong downbeat velocity**: `N(100, 6)` clamped to `[82, 118]`.
* Subsequent root/octave hits receive moderate velocity: `N(88, 7)` clamped to `[70, 108]`.
* Unannotated passing / 5th pickup / walking beats (beats 2–4) receive **attenuated weak-beat velocity**: `N(78, 7)` clamped to `[62, 96]`.

#### C. `pop_rock` Whole-Note (`w`) Root-Position (`bass_interval == 0`) Pattern Distribution
Replace the current `75% w / 25% (h root + h fifth)` split with metrically anchored rhythmic patterns (triads `1` and `5` keep their dedicated purity guards):
* **35% Rhythmic Root Quarter/Eighth Pulse:** e.g., `root(q) root(q) root(q) root(q)` or `root(q.) root(i) root(q) root(q)` (100% pitch-consistent with label, realistic pluck/decay envelope).
* **25% Root–Octave Bounce:** e.g., `root(q) root(q) root_oct(q) root(q)` or `root(q.) root_oct(i) root(h)` (where `root_oct = midi + 12` if `<= 55` else `midi`; 100% pitch-class consistent).
* **25% Sustained / Two-Beat Root Pedal:** `root(w)` or `root(h) root(h)` (preserves ballad/sustained textures).
* **15% Brief Weak-Beat 5th or Approach Pickup (Beat 4 only):** `root(h.) fifth(q)` (10%) or `root(h.) approach(q)` (5%), with beat 4 attenuated by ~12–18 velocity units. *Eliminates 50/50 sustained half-note 5th splits while teaching the model to ignore brief beat-4 pickups.*

#### D. `jazz` Whole-Note (`w`) Root-Position (`bass_interval == 0`) Pattern Distribution
Replace the current `100% moving` split (`50% walk / 30% h+h / 20% passing`) with realistic jazz variety:
* **40% Root Pedal / Two-Feel:** `root(w)` (20%) or `root(h) root(h)` (20%) — gives ballads and two-feel swing sections clean root anchoring.
* **45% Triad-Aware 4-Beat Walking Line:** `root(q) third(q) fifth(q) approach(q)` using the **fixed chord-quality `third_offset` and `fifth_offset`**, with beat 1 accented (`~100` vel) and beats 2–4 softer (`~78` vel).
* **15% Scalar Passing Line:** `root(q) passing_2nd(q) third(q) approach(q)` with beat-1 accent.

#### E. True Labeled Inversions (`bass_interval != 0`)
* Whenever `bass_interval != 0` (sustained `/3`, `/5`, etc. or explicit sub-measure slice), `BassModule.render` **must** play the labeled `bass_pc` on beat 1 and hold/pulse strictly on `bass_pc` (or its octave) for the entire segment — **never** substituting the root or 5th.
* In `slice_chord_events` (`bass_module.py`), reduce the jazz `h + h` `/5` slice rate slightly (`8% → 4%`) so corpus-wide `+7` (5th-in-bass) tightens from `4.02% → ~2.6–3.0%` and total inversion rate lands right around **`8.0–9.5%`** (real 1,217 = `8.18%`).

---

## 3. Pillar 2: Bass Articulation, Velocity Dynamics & Bass-Absent Arrangements

### 3.1 Plucked Articulation & Velocity Humanization (`bass_module.py`)
Real electric and acoustic bass notes decay rapidly between attacks and exhibit subtle gate-length variation (staccato/muted notes vs. legato sustains), unlike organ-like continuous MIDI whole notes.
* **Velocity Humanization (`velocity_humanization: bool = True`):** Add Gaussian per-hit velocity jitter (`a<vel>` JFugue suffix, mirroring `PercussionModule` Spec 18 §4.1) to `BassModule`, combined with the downbeat/weak-beat hierarchy in §2.2.B.
* **Articulation / Gate-Length Diversity:** On rhythmic quarter/eighth root pulses (`pop_rock`), randomly select per song between:
  * *Legato fingerstyle* (50%): full note durations (`q`, `h`).
  * *Articulate / staccato pick or muted groove* (35%): substitute `q` with `i. + Rs` (75% gate) or `i + Ri` (50% gate) on non-downbeats so low-end energy decays realistically between beats.
  * *Sustained ballad* (15%): full `w` / `h` sustains.
* **Wider Per-Song `V1` Mix Attenuation (`sound_design.py`):** In `sample_gain_jitter_for_ordinal`, shift `V1` jitter from symmetric `[-3.0, +3.0] dB` around `-0.5 dB` to asymmetric **`[-5.0, +1.5] dB`** around `-0.5 dB` (effective range `-5.5 dB` to `+1.0 dB`). This exposes the Conformer to mixes where bass is partially buried under kick drums and rhythm guitars (matching real CQT bass mean `-0.377` vs. v3 `-0.366`).

### 3.2 Bass-Absent Arrangements (`V1` Omitted — Handling Bass & Chord Annotations Safely)

In v3, `CONDITION_ROLES["naturalistic"] = ("V0", "V1", "V2", "V9")` includes a dedicated `V1` bass track in **100% of songs**. In real 1,217 songs (acoustic folk, piano ballads, solo guitar intros/verses, singer-songwriter recordings), ~15–20% of passages have **no dedicated bass instrument** — the structural bass pitch is carried by the **lowest note of the piano left hand or acoustic guitar (`V0`)**.

#### Critical Hazard: Why Naive `V1` Dropping Breaks Annotations
If `V1` is dropped *after* canonical rendering (during `project_condition_corpus.py`) on a song rendered with `bass_module_active=True`:
1. **Rootless Jazz Voicings Lose Their Root:** `voicing/rootless.py` permits root omission when `bass_module_active=True`, assuming `V1` supplies the root. Dropping `V1` later leaves the root pitch class completely absent from the audio.
2. **Silent Inversion / Bass Label Corruption:** When `bass_module_active=True`, `V0` voicers optimize voice-leading parsimony without constraining `min(V0.midi) % 12 == bass_pc`. For a chord labeled `C:maj` (`bass=C`), `V0` may voice `[E3, G3, C4]`. Dropping `V1` silently turns a `C:maj` annotation into an acoustic `C:maj/3` (`E` in bass), directly corrupting Head 2 Bass supervision.

#### Normative Contract for Bass-Absent Arrangements

To guarantee **100% chord and bass annotation fidelity** on bass-absent songs:

1. **Decision Point — Canonical Render Time (`render.py`), Never Post-Hoc Projection:**
   * Add `--bass-percent` CLI argument to `render.py` (default `100.0` for backward compatibility; **recommended production value `85.0`**, i.e., **15% bass-absent songs**).
   * Deterministically select which songs are bass-absent via `derive_seed(seed, "bass-inclusion", ordinal)`.
   * Restrict bass-absent selection preferentially to acoustic/ballad/solo-friendly `V0` families (`piano` and `guitar`, optionally `synth` pads), never on `1` (unison)-heavy songs where `V0` is muted.
   * For a bass-absent song:
     * Call `chord_module.render(progression, bass_module_active=False, ...)`.
     * Emit synchronized rests (`V1 R...`) for the `V1` track (or mark `V1` omitted in the canonical manifest with `"bass_module_active": False`, `"bass_absent": True`).

2. **Automatic Root-Retention Guarantee (`voicing/rootless.py`):**
   * Because `bass_module_active=False` is passed into `Engine`, `root_omission_condition_1(ctx)` (`voicing/rootless.py:15-18`) **automatically forces root omission to impossible** across all jazz and pop voicers. Every chord's root pitch class is guaranteed present in `V0`.

3. **Hard Lowest-Voice Bass Anchoring in `V0` (`voicing/engine.py` & `chord_module.py`):**
   * When `bass_module_active=False`, for every non-`N` chord event with labeled `expected_bass_pc = (song.tonic_pc + chord.root_interval + chord.bass_interval) % 12`:
     * **Step A (Candidate Preference):** In `voicing/engine.py`, when `not self.ctx["bass_module_active"]`, filter or strongly prioritize voicing candidates whose lowest pitch satisfies `min(cand.midi) % 12 == expected_bass_pc`.
     * **Step B (Deterministic Left-Hand / Low-String Anchor Fallback):** If the selected voicing's lowest note does not have pitch class `expected_bass_pc` (e.g., guitar shape library constraint or close-position piano chord), **prepend a single bass anchor pitch** to `voiced.midi` (with role `"bass_anchor"`) placed strictly below `min(voiced.midi)` in the instrument's natural low register:
       * `piano` / `synth`: highest octave of `expected_bass_pc` in `[36, 52]` (`C2`–`E3`) that is strictly `< min(voiced.midi)` (and `>= 36`, dropping to `[36, 47]` if needed so at least a minor 3rd separates the anchor from the upper voicing).
       * `guitar`: highest octave of `expected_bass_pc` in `[40, 52]` (`E2`–`E3`) strictly `< min(voiced.midi)` (matching standard 6-string guitar low E/A/D strings).
     * **Step C (Hard Post-Voicing Verification):** Assert `min(voiced.midi) % 12 == expected_bass_pc` for **100% of non-`N` chords** in every bass-absent song. Log `"bass_anchor_verified": True` and `"bass_anchor_added_count": int` in the song's manifest diagnostics.

4. **Arpeggio Mode Downbeat Bass Anchoring (`chord_module.py`):**
   * In `schedule_arpeggios`, when `bass_module_active=False`, enforce that the **beat-1 attack** (`onset == event_start`) of every non-`N` chord includes `min(voiced.midi)` (the anchored `expected_bass_pc`), e.g., restricting pattern families to `("up", "up_down", "outside_in")` (excluding `"down"` which puts the highest voice on beat 1). This guarantees beat-1 acoustic bass alignment even for solo fingerpicked guitar and arpeggiated piano.

5. **Annotation & Projection Guardrails (`tools/project_condition_corpus.py`):**
   * **Chord & Bass Labels:** Because `V0` retains the full chord (no root omission) and anchors `min(V0.midi) % 12 == expected_bass_pc` on beat 1 of every chord event, **all existing Harte chord labels (`root`, `triad`, `7th/9th/11th/13th`, and `bass` / `/slash`) remain 100% exact without altering corpus-level inversion priors**.
   * **No-Chord (`N`) Events:** `V0`, `V1`, and `V2` all rest (`R`), preserving `harte == "N"`, `bass == None`.
   * **Projection Safety Invariant:** `project_condition_corpus.py` must inspect each canonical record's `"bass_module_active"` flag:
     * If `bass_module_active=False`, omit `"V1"` from that song's `selected_roles` in `naturalistic` (so `V1` silent stem isn't needlessly mixed).
     * Never permit dropping `"V1"` from a song whose canonical manifest has `bass_module_active=True` (prevents accidental rootless/inversion corruption).

---

## 4. Pillar 3: Closing the Acoustic Gap (Noise Floor + Mid-Band Glue + Harder Compression)

All DSP changes below must be implemented with **exact parity** across the FFmpeg fallback ([audio_render.py](file:///home/shojha/probabilistic-composition-generator/audio_render.py)) and the native C++20 DSP engine ([cpp/src/audio_dsp.cpp](file:///home/shojha/probabilistic-composition-generator/cpp/src/audio_dsp.cpp)), with deterministic seeding via [sound_design.py](file:///home/shojha/probabilistic-composition-generator/sound_design.py).

### 4.1 Per-Song Random Low-Level Room / Tape Noise Floor
* **Purpose:** Eliminate digital-zero `-∞ dBFS` silence during `N` segments (especially on the 30% percussion-less songs) and raise the quiet spectral floor to match real analog/room recordings.
* **Deterministic Sampling (`sound_design.py`):**
  * Add `sample_noise_floor_for_ordinal(root_seed: int, ordinal: int, min_db: float = -42.0, max_db: float = -32.0) -> tuple[float, str]`:
    * Deterministically samples level in `[-42.0, -32.0] dBFS` (RMS relative to full scale, *applied pre-loudnorm* or calibrated relative to `-18 LUFS` so SNR is ~`14–24 dB` below average program level, i.e., `-42` to `-32 dB` relative to `-18 LUFS` ≈ `-60` to `-50 dBFS` absolute, OR `-42` to `-32 dBFS` post-loudnorm? **Specification:** apply **post-loudnorm / pre-limiter** at **`-44.0` to `-34.0 dBFS` RMS** so it is consistently audible as gentle room/tape hiss without ever triggering EBU R128 loudness measurement drift or masking quiet chord tones!).
    * Randomly selects noise spectral profile:
      * `pink` (60%): `-3 dB/oct` Paul Kellet pink filter (warm analog/room ambience).
      * `tape` (40%): pink noise gently band-limited (`highpass=f=80`, `lowpass=f=6500`) emulating cassette/analog tape hiss.
  * Seeded deterministically from `derive_seed(root_seed, "noise-floor", ordinal)` so Python and C++ produce reproducible per-song noise levels (and record `"noise_floor_db_applied"` and `"noise_floor_type"` in the audio manifest).
* **Implementation:**
  * **C++ (`cpp/src/audio_dsp.cpp`):** Deterministic xorshift64* PRNG seeded per song → Paul Kellet 7-pole pink noise filter (plus optional `Biquad::highpass(sr, 80.0)` + `Biquad::lowpass(sr, 6500.0)` for `tape`), RMS-normalized to target `noise_floor_db`, summed into `left` (and independent decorrelated channel into `right` if stereo) right before `apply_lookahead_limiter`.
  * **FFmpeg (`audio_render.py`):** Generate deterministic pink noise via `anoisesrc=color=pink:seed=<seed>:sample_rate=<sr>:duration=<dur>` (band-limited if `tape`), scaled to target `volume=<noise_floor_db>dB`, mixed post-`loudnorm` and pre-ceiling limiter.

### 4.2 Mid-Band Body / Presence Glue (`-0.419 → -0.370`)
* **Root Cause:** v3's `highshelf=f=2000:g=2.5` lifted the high band (`-0.540 → -0.525`) but left Octaves 3–5 (`300 Hz – 2 kHz`) dark at `-0.419` (vs. `-0.370` real).
* **DSP Addition (inside `production_fx`):**
  * Add a **peaking EQ bell** centered at **`1000 Hz`**, gain **`+3.0 dB`**, **`Q = 0.8`** (covering ~`450 Hz – 2200 Hz`, the core vocal/guitar/snare/chord-body range), paired with the existing `highshelf=f=2000:g=2.0` (slightly reduced from `+2.5 dB` to avoid over-brightening highs once the `1 kHz` bell is added).
  * **C++ (`cpp/src/audio_dsp.cpp`):** Add `Biquad::peaking(sr, 1000.0, 3.0, 0.8)` using the standard Audio EQ Cookbook peaking formula and apply in `cfg.production_fx`.
  * **FFmpeg (`audio_render.py`):** Add `equalizer=f=1000:t=q:w=0.8:g=3.0` before `highshelf=f=2000:g=2.0:t=q`.

### 4.3 Commercial Bus Compression (`std 0.168 → 0.145–0.155`)
* **Root Cause:** v3's `compand` curve (`-80/-80|-24/-18|-12/-10|0/-3`) had only `1.5:1–1.7:1` ratio above `-24 dB` with slow `20 ms` attack / `150 ms` release, reducing CQT `std` by only `-0.002` (`0.170 → 0.168` vs. real `0.146`).
* **Updated Bus Compressor Curve (exact Python + C++ parity):**
  * **Attack / Release:** `10 ms` attack (`0.01`), `120 ms` release (`0.12`).
  * **Transfer Points:** `-80/-80 | -36/-26 | -24/-16 | -12/-12 | 0/-8`
    * `-80 → -36 dB`: upward floor lift (`+10 dB` at `-36 dB`, bringing quiet tails/pads up).
    * `-36 → -24 dB`: `1.2:1` gentle glue (`10 dB` output span for `12 dB` input).
    * `-24 → -12 dB`: **`3.0:1` compression** (`4 dB` output span for `12 dB` input).
    * `-12 → 0 dB`: **`3.0:1` compression** (`4 dB` output span for `12 dB` input), followed by EBU R128 loudness normalization (`-18 LUFS`) + `-1.0 dBTP` lookahead limiter.
  * This tightens frame-to-frame RMS crest factor to bring normalized CQT `std` from `0.168` down to **`~0.145–0.155`** without audible pumping.

---

## 5. Implementation Map & Files Affected

| File | Changes |
| :--- | :--- |
| `bass_module.py` | Triad-aware `third_offset`/`fifth_offset`; velocity humanization + downbeat/weak-beat velocity hierarchy; rhythmic root/octave `pop_rock` patterns + brief beat-4 pickups; 40% pedal/two-feel + 60% fixed walking in `jazz`; articulation/gate-length diversity; `slice_chord_events` jazz `/5` `8% → 4%`. |
| `voicing/engine.py` | When `not ctx["bass_module_active"]`, prioritize candidates with `min(midi) % 12 == expected_bass_pc`. |
| `chord_module.py` | When `not bass_module_active`, enforce lowest-voice bass anchor fallback (`bass_anchor`) + post-voicing assertion `min(midi) % 12 == expected_bass_pc`; restrict arpeggio pattern families on bass-absent songs so beat-1 attack includes `min(midi)`. |
| `render.py` | Add `--bass-percent` CLI flag (default `100.0`, prod `85.0`); deterministic `bass_included` plan; pass `bass_module_active=bass_included` to `ChordModule.render`; emit `"bass_module_active"` & `"bass_anchor_verified"` in canonical manifest. |
| `tools/project_condition_corpus.py` | Honor canonical `"bass_module_active"` flag in `naturalistic` projection; guard against dropping `V1` on `bass_module_active=True` songs; forward `--noise-floor` flag (default `True`). |
| `sound_design.py` | Asymmetric `V1` gain jitter `[-5.0, +1.5] dB`; add `sample_noise_floor_for_ordinal`. |
| `audio_render.py` | FFmpeg `equalizer=f=1000:t=q:w=0.8:g=3.0` + `highshelf=f=2000:g=2.0:t=q`; updated `compand` (`0.01/0.12`, `-80/-80|-36/-26|-24/-16|-12/-12|0/-8`); post-loudnorm `anoisesrc` pink/tape noise floor; pass `noise_floor_db` & `noise_floor_type` to `pcg_native`. |
| `cpp/include/pcg/audio_dsp.hpp`, `cpp/src/audio_dsp.cpp`, `cpp/src/bindings.cpp`, `cpp/src/synth_pool.cpp` | Add `Biquad::peaking`; update `apply_bus_compand`; add deterministic pink/tape noise floor generator (`noise_floor_db`, `noise_floor_type`, `noise_seed`) in `MixConfig` & `mix_and_encode_flac`; rebuild both `pcg_native` `.so` targets (py311 & py312). |
| `CORPUS_GEN_REFERENCE.md` | Document `--bass-percent 85` in Step 2 and `--noise-floor` in Step 3. |
| `tests/test_spec20.py` | Unit + integration tests covering all acceptance gates below. |

---

## 6. Quantitative Acceptance Gates (Pre-Flight Verification)

Before launching a 5,000-song v4 render, all gates below must pass on a 200-song smoke corpus + 50-song audio CQT check:

| Gate | Metric | v3 Baseline | **Spec 20 Target Gate** | Real 1,217 Ref |
| :--- | :--- | :---: | :---: | :---: |
| **G1: Bass Quality Purity** | Major-3rd leakage in minor/dim jazz walking bass | >0% (bug) | **0.00%** | 0.00% |
| **G2: Beat-1 Bass Alignment** | Downbeat pitch class == labeled `bass_pc` (all songs) | ~98% | **100.0%** | ~100% |
| **G3: Inversion Rate** | `bass != root` / `+7` (5th in bass) frame share | 10.75% / 4.02% | **7.5–9.5% / 2.2–3.2%** | 8.18% / 2.64% |
| **G4: Bass-Absent Fidelity** | Bass-absent songs (`~15%`): `min(V0.midi) % 12 == bass_pc` & zero rootless voicings | N/A (0% bass-absent) | **100.0% anchored, 0 rootless** | ~15–20% songs |
| **G5: Noise Floor Non-Zero `N`** | RMS of percussion-less `N` segments | `-∞ dBFS` | **`-46` to `-32 dBFS`** | Ambient floor |
| **G6: CQT Mid-Band Mean** | Normalized CQT Mid band (Octaves 3–5) | -0.419 | **`-0.390` to `-0.355`** | -0.370 |
| **G7: CQT Dynamic Std** | Normalized CQT global std | 0.168 | **`0.140` to `0.156`** | 0.146 |
| **G8: CQT Bass-to-Mid Tilt** | `CQT_Bass - CQT_Mid` | +0.053 (bass-heavy) | **`-0.015` to `+0.015`** | -0.007 |
| **G9: Python ↔ C++ Parity** | `pcg_native` vs. FFmpeg output RMS & spectral tilt delta | — | **< 1.0 dB RMS, < 0.01 CQT mean** | — |
