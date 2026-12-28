# Spec 22: V6 CQT Bracketing, Sub-Section 4/8-Chord Looping & Per-Stem GM Timbral Diversity

**Status:** Draft Specification  
**Target Branch:** `dataset-fixes` (next iteration: v6 corpus)  
**Motivating Diagnostics:** [V5_ZEROSHOT_PERFORMANCE_ANALYSIS.md](../V5_ZEROSHOT_PERFORMANCE_ANALYSIS.md) (Sections 1–5)

---

## 1. Motivation, Constraints & Empirical Context

Pretraining v5 (`chordformer_head16_synth_pretrain_v5.best`) set new zero-shot highs on **9 of 12 MIREX/WCSR metrics**, **beat the Real-Only 1,217 Control zero-shot on Head 3 (7th) (`77.73%` vs. `77.18%`)**, matched Real 1,217 Bass CQT (`-0.373` vs. `-0.377`), and pushed calibrated Stage 2 `ft_v5` to all-time highs on **Triad Macro-F1 (`49.99%`, `+4.24%` over Control)**, **Head 1 Macro-F1 (`41.08%`)**, **Head 3 7th (`80.24%` OOF Acc)**, **Head 6 13th Macro-F1 (`37.25%`)**, and **MIREX Root+Quality Class Acc (`3.63%`)**.

Weight-drift analysis (§5.4–5.5 of `V5_ZEROSHOT_PERFORMANCE_ANALYSIS.md`) also proved that **every zero-shot strength and weakness transfers 1-to-1 into Stage 2** (`cos = 0.99769`, only `5.53%` L2 drift in Conformer L0). Specifically, v5's two targeted regressions (`-0.3%` Root/Bass and upper-extension `9th`/`11th`/`13th` recall collapse) and modest macro-structure gain (`-0.41%` wrong-pitch error) trace directly to **three exact, measurable gaps**:

| Diagnostic Metric | Synth v4 | **Synth v5** | Real 1,217 | V6 Target Action |
| :--- | :---: | :---: | :---: | :--- |
| **CQT Overall Mean / Std** | -0.397 / 0.125 | **-0.436 / 0.155** | **-0.414 / 0.146** | **Bracket v4 & v5 right on Real (`-0.414 / 0.146`)** |
| **CQT Mid (72–180) / High (180–288)** | -0.358 / -0.462 | **-0.399 / -0.514** | **-0.370 / -0.483** | **Lift halfway back toward v4 (`-0.370 / -0.483`)** |
| **CQT `N`-Frame vs. Chord (`Δ_N`)** | -0.442 vs -0.389 (`0.053`) | **-0.572 vs -0.424 (`0.148`)** | **-0.688 vs -0.407 (`0.281`)** | **Double `Δ_N` (`0.148 → ~0.27`, `N_mean ≈ -0.68`)** |
| **Mean Unique Chords / Song (`pop_rock`)** | — | **16.19** | **9.32** | **Sub-section 4/8-chord cell looping (`8.5–11.0`)** |
| **Top-4 Chord Share / Adj 4-Loop Rate** | — | **63.3% / 0.5%** | **81.1% / 13.6%** | **Tile 4/8-chord cells (`76–84%` / `10–16%`)** |
| **Triad `5` Share / Zero-Shot F1** | 1.63% / 13.1% | **1.86% / 11.1%** | **2.55% / 28.5%** | **Raise `5` share to `~2.55%` + harder amp drive** |

### Hard Design & Experimental Constraints
1. **GM SoundFont-Only:** Stay strictly on General MIDI `.sf2` SoundFonts (zero external SFZ/commercial sample libraries or neural vocal synthesizers) so the generator remains lightweight, modular, and reproducible out of the box.
2. **Hold Training Fixed Until Dataset Plateaus:** Keep Stage 1 pretraining and Stage 2 fine-tuning recipes identical to v4/v5 so every delta is cleanly attributable to dataset quality before running the final zero-confounder `(1.0, 1.0)` Control comparison.
3. **North-Star Goal:** Achieve **monotonic gains across all 12 MIREX/WCSR metrics** (including `Root`, `Thirds`, and `Thirds inv`, which dipped `-0.04%` to `-0.32%` zero-shot in v5) without sacrificing rare-chord recall, converging on full WCSR parity (or better) vs. the Real-Only Control with higher rare-chord F1.

---

## 2. Pillar 0 (Process Gate): Mandatory 100-Song Pre-Flight Audit (`tools/audit_preflight.py`)

Both of v5's acoustic misses (`mid/high` undershoot and stopping halfway on `Δ_N`) and its un-looped section prototypes could have been caught in **~5 minutes** before committing to a multi-hour 5,000-song render.

### Concrete Tool (`tools/audit_preflight.py`)
Add a standalone, fast CLI pre-flight validator that generates, renders, and audits a **100-song smoke corpus** (`85 pop_rock + 15 jazz`, seed `22001`) using the **exact 288-bin ChordFormer CQT extraction** (`fmin=C1`, `n_bins=288`, `bins_per_octave=36`, matching `synth_naturalistic_cqt.h5d` bands `Bass 0–72`, `Mid 72–180`, `High 180–288`) and **fails loudly** if any of the following hard gates miss:
* **CQT Band & Dynamics Gate:** `mean ∈ [-0.420, -0.405]`, `std ∈ [0.140, 0.152]`, `bass ∈ [-0.385, -0.368]`, `mid ∈ [-0.378, -0.362]`, `high ∈ [-0.492, -0.474]`.
* **`N`-Frame Loudness Contrast Gate:** `N_mean ∈ [-0.71, -0.64]` and `chord_mean − N_mean (Δ_N) ∈ [0.24, 0.30]`.
* **Macro-Structure Gate (`pop_rock`):** `mean_unique_chords ∈ [8.5, 11.0]`, `top4_chord_share ∈ [76%, 84%]`, `adj_4loop_rate ∈ [10%, 16%]`.
* **Symbolic Prior & Quota Gate:** `GenerationQuota.meets_targets()`, `inv_rate ∈ [8.0%, 9.8%]`, `5` share `∈ [2.2%, 3.0%]`, `100%` attested Markov transitions.

---

## 3. Pillar 1 (P0): Bracket V4 & V5 on Chord-Frame CQT While Pushing `Δ_N → 0.27`

All DSP changes below must maintain **exact parity** across `audio_render.py` (FFmpeg) and `cpp/src/audio_dsp.cpp` (C++20 `pcg_native`).

### 3.1 Chord-Frame Mid/High EQ & Dynamic Compression Bracketing
V4 (`mid -0.358, high -0.462, std 0.125`) and V5 (`mid -0.399, high -0.514, std 0.155`) cleanly bracket Real 1,217 (`mid -0.370, high -0.483, std 0.146`):
* **Updated `production_fx` EQ:**
  * **Low-shelf trim:** `140 Hz`, **`-3.0 dB`** (keeps Bass CQT locked at `-0.373` vs. Real `-0.377`).
  * **Mid-band body bell:** `600 Hz`, **`+3.2 dB`**, `Q = 0.65` (lifted halfway from V5's `+2.5 dB` back toward V4's `+3.5 dB`).
  * **Presence high-shelf:** `1800 Hz`, **`+2.8 dB`** (lifted from V5's `+2.0 dB` toward V4's `+3.0 dB` to restore 9th/11th/13th upper-harmonic audibility).
* **Updated Bus Compressor (`compand`):**
  * **Attack / Release:** `12 ms` (`0.012`) attack, `130 ms` (`0.13`) release.
  * **Transfer Points:** `-80/-80 | -48/-46 | -24/-17 | -12/-12 | 0/-7.5`
    * **Key design change vs. V4:** Almost **zero** upward floor lift below `-48 dB` (`+2 dB` vs. V4's `+10 dB` at `-36 dB`), so quiet `N` segments are **never** pumped up — while active chord frames (`-24 → 0 dB`) get crisp `2.4:1–2.7:1` glue to land global `std` squarely at **`~0.146`**!

### 3.2 Finish Widening `N`-Frame Loudness Contrast (`Δ_N: 0.148 → 0.27`)
* **Per-`N`-Segment Percussion Policy (`percussion_module.py`):**
  * Shift the V5 `50/30/20` split to **`70%` silent (`Rs`) / `20%` sparse-soft (`velocity - 28`) / `10%` full drum break**.
  * Why: On 70% percussion-active songs, keeping 50% of `N` segments with drums still held `N_mean` at `-0.572`. Shifting to `70%` silent aligns the mixture average directly with Real 1,217's `N_mean = -0.688`.
* **Ambient Noise Floor (`sound_design.py`):**
  * Lower `sample_noise_floor_for_ordinal` default from `[-58.0, -46.0]` to **`[-64.0, -52.0] dBFS`** RMS (with `150 Hz` HPF on `pink` / `150–6500 Hz` on `tape`), keeping silent `N` segments non-zero without lifting `N_mean` above `-0.68`.

---

## 4. Pillar 2 (P0): Sub-Section 4/8-Chord Harmonic Cell Looping in `_generate_structured()`

### 4.1 Root Cause of V5's Modest Macro-Structure Gain
V5's `_generate_structured()` (`target_corpus_gen.py`) repeated whole 13–15 chord sections (`A`, `B`, `C`), but each prototype was still an un-looped 13–15 chord Markov walk (`16.19` unique chords/song vs. `9.32` real; `0.5%` adjacent 4-chord loops vs. `13.6%` real).

### 4.2 Quota-Safe Sub-Section Cell Looping (`target_corpus_gen.py`)
In `_generate_structured()` for **`pop_rock`** songs:
1. **Cell-Based `A` (Verse) and `B` (Chorus) Prototypes:**
   * Sample a **cell length** $L_{\text{cell}} \in \{4, 8\}$ (70% 4-chord cell, 30% 8-chord cell).
   * Generate one **attested 2nd-order Markov cell** of length $L_{\text{cell}}$ starting from `self._first_state()` (using natural Stage 1–3 Markov sampling with `quota=None`), and **bridge the cell's final chord back into `cell[0]`** via `sample_markov_bridge(...)` so looping `cell | cell` is 100% Markov-attested!
   * **Tile the cell** `2×–4×` to fill the `A` or `B` section length (`slot_len`), applying optional turnaround variation on the final 1–2 chords of the section to bridge cleanly into the next section (`A → B` or `B → C`).
   * **Diatonic Cell Guard:** Reject accidental rare-triad (`augmented`, `diminished`, `sus2`) draws inside a tiled 4-chord `A`/`B` cell (resampling once from `dist1` without rare triads) so a single rare chord is never multiplied 12× across a song's verses/choruses.
2. **Un-Looped `C` (Bridge) & `jazz` + Exact Quota Safety:**
   * Keep `C` (bridge) **un-looped** with `use_quota = quota` (concentrating targeted rare triads/extensions naturally in bridges, matching real pop/rock harmony).
   * Keep `jazz` un-looped (32-bar AABA/ABAC choruses already match jazz form) and preserve the existing `25%` safety valve + exact expanded `quota.record(...)` so `GenerationQuota.meets_targets()` remains **100% deficit-free**.
3. **Target Metrics (`pop_rock`):** `mean_unique_chords ≈ 9.0–10.5`, `top4_chord_share ≈ 78–83%`, `adj_4loop_rate ≈ 11–15%`, `4-gram repeat ≈ 80–88%`.

---

## 5. Pillar 3 (P1): GM-Only Per-Stem Timbral Diversity, Expressive `V2` & `5`/`1` Texture Fixes

### 5.1 Per-Stem SoundFont Mixing (`sound_design.py`, `audio_render.py`, `cpp/src/synth_pool.cpp`)
* Currently, one SoundFont is sampled per song (`sample_soundfont_for_ordinal(sfs, seed, ordinal)`), so `V0`, `V1`, `V2`, and `V9` all share the same SoundFont's acoustic fingerprint.
* **Change (`--per-stem-soundfonts`, default `True`):**
  * Sample an independent SoundFont per role (`V0`, `V1`, `V2`, `V9`) using `derive_seed(root_seed, f"soundfont-selection-{role}", ordinal)` — e.g., `FatBoy` bass + `MuseScore` piano + `GeneralUser` guitar + `Musyng_Kite` drums in the same song!
  * In `cpp/src/synth_pool.cpp`, group stem synthesis tasks by `(soundfont_path, sample_rate_hz)` rather than song-level SoundFont (or keep the same SoundFont-sharded worker pool operating at the stem level) so RAM caps (`>600 MB → 1 worker`, `>200 MB → 2 workers`) remain strictly enforced with zero extra memory overhead!
  * Record per-role SoundFont attributions in each song's audio manifest (`"soundfonts_by_role": {"V0": ..., "V1": ..., ...}`).

### 5.2 Expressive `V2` Lead MIDI & Vocal-Band DSP (`cpp/src/midi_humanizer.cpp`, `HumanizedMidiRenderer.java`, `audio_dsp.cpp`, `audio_render.py`)
* **MIDI Expressivity on `V2` (Channel 2):**
  * On sustained `V2` notes (`duration >= half note`) using vocal/lead patches (GM 52–54, brass/sax/synth leads), emit **CC1 (Modulation Wheel `35–65`)** for FluidSynth LFO vibrato and subtle **14-bit Pitch Bend attack scoops** (`-40` to `-80 cents` over `40–70 ms` ramping to center `8192`).
* **Vocal-Band Mid Presence on `V2` Stem (`audio_dsp.cpp` & `audio_render.py`):**
  * Apply a gentle vocal-formant contour on `V2` (`highpass=f=220`, `peaking=f=1200:g=+1.5:q=1.0`, `lowpass=f=5500`) so GM choir/lead stems sit in the exact human vocal mid-band without brittle upper-register synth aliasing.

### 5.3 Wider Song-Level Micro-Tuning & `V0` Modulation Variety
* **Wider Detune (`CORPUS_GEN_REFERENCE.md`):** Raise default production `--detune-cents` from `25.0` → **`35.0`** (matching vintage 60s–90s off-A440 recordings and forcing pitch-bin invariance).
* **Subtle `V0` Amp/Cab Coloration:** Add mild deterministic low-pass/presence cab variation (`±1.5 dB` around `3 kHz`) across clean/crunch `V0` guitar/key stems.

### 5.4 Fix Bare & Distorted Textures (`5` Power Chords & `1` Unisons)
* **Restore `5` Power-Chord Share to `~2.55%` (`target_corpus_gen.py`):** Raise `RARE_TRIAD_TARGETS["pop_rock"]["5"]` from `7_500` → **`10_500`** so corpus-wide `5` frame share rises from `1.86%` to **`~2.4–2.8%`** (matching Real `2.55%`).
* **Harder `5` Amp Drive & Occasional `V2` 3rds (`sound_design.py`, `audio_dsp.cpp`, `audio_render.py`, `melody_module.py`):**
  * Shift `sample_amp_profile_for_ordinal` weights toward driven rock/metal (`classic_rock 35%`, `high_gain_metal 35%`, `clean_crunch 20%`, `acoustic_dry 10%`) and boost `high_gain_metal` drive (`tanh(3.2 * x)`).
  * On `20%` of `5` chords in `pop_rock`, permit weak/off-beat melodic `3` or `b3` in `V2` (modeling real rock singers singing a melody over a power-chord riff without turning the chord label into `maj`/`min`).
* **Strict Bare Unisons (`1`) (`cpp/src/midi_humanizer.cpp`, `HumanizedMidiRenderer.java`, `chord_module.py`):**
  * Lift piano sustain pedal **CC64 = 0** immediately at the boundary of every `triad == "1"` event so harmonic tail bleed from the preceding chord never leaks a 3rd/5th into `1`.

---

## 6. Implementation Map & Files Affected

| File | Changes |
| :--- | :--- |
| `tools/audit_preflight.py` *(new)* | Fast 100-song smoke render + exact 288-bin ChordFormer CQT band/std/`Δ_N` + macro-structure + quota gate checker. |
| `sound_design.py` | Lower `sample_noise_floor_for_ordinal` to `[-64.0, -52.0] dBFS`; add `sample_soundfont_for_role(...)`; update `sample_amp_profile_for_ordinal` weights & `high_gain_metal` drive. |
| `percussion_module.py` | Update per-`N`-segment drum policy from `50/30/20` to `70%` silent / `20%` sparse-soft / `10%` full break. |
| `audio_render.py`, `cpp/src/audio_dsp.cpp`, `cpp/include/pcg/audio_dsp.hpp`, `cpp/src/bindings.cpp` | Update `production_fx` EQ (`140Hz -3.0dB`, `600Hz +3.2dB`, `1800Hz +2.8dB`); update `compand` (`0.012/0.13`, `-80/-80|-48/-46|-24/-17|-12/-12|0/-7.5`); add `V2` vocal-band EQ; boost `high_gain_metal` drive; support per-stem SoundFonts (`soundfont_path` per stem in `SongStemInput`). |
| `cpp/src/synth_pool.cpp`, `cpp/include/pcg/synth_pool.hpp` | Allow each `SongStemInput` to carry its own `soundfont_path`, sharded by `(soundfont_path, sample_rate_hz)` under existing RSS caps. |
| `cpp/src/midi_humanizer.cpp`, `HumanizedMidiRenderer.java` | Add CC1 vibrato + 14-bit pitch-bend attack scoops on sustained `V2` leads; force CC64 pedal lift (`0`) at `triad == "1"` boundaries. |
| `target_corpus_gen.py` | Upgrade `_generate_structured()` for `pop_rock` `A`/`B` sections to tile 4/8-chord Markov-bridged cells (with diatonic cell guard); raise `pop_rock` `5` target `7_500 → 10_500`. |
| `melody_module.py` | Allow weak/off-beat melodic `3`/`b3` on `20%` of `pop_rock` `5` chords. |
| `CORPUS_GEN_REFERENCE.md` | Document `--detune-cents 35.0`, `--per-stem-soundfonts`, and mandatory `tools/audit_preflight.py` pre-flight check before 5k renders. |
| `tests/test_spec22.py` *(new)* | Unit + integration tests verifying all acceptance gates G1–G9 below. |

---

## 7. Quantitative Acceptance Gates (Pre-Flight Verification)

All gates below must pass on the **100-song pre-flight audit (`tools/audit_preflight.py`)** before launching the 5,000-song V6 render:

| Gate | Metric | V5 Baseline | **Spec 22 Target Gate** | Real 1,217 Ref |
| :--- | :--- | :---: | :---: | :---: |
| **G1: CQT Global Mean / Std** | 288-bin normalized CQT mean / std | -0.436 / 0.155 | **`[-0.420, -0.405]` / `[0.140, 0.152]`** | -0.414 / 0.146 |
| **G2: CQT Bass / Mid / High** | Bass (0–72) / Mid (72–180) / High (180–288) | -0.373 / -0.399 / -0.514 | **`[-0.385,-0.368]` / `[-0.378,-0.362]` / `[-0.492,-0.474]`** | -0.377 / -0.370 / -0.483 |
| **G3: `N`-Frame Loudness Contrast** | `N_mean` and `chord_mean − N_mean (Δ_N)` | -0.572 (`Δ 0.148`) | **`N_mean ∈ [-0.71, -0.64]`, `Δ_N ∈ [0.24, 0.30]`** | -0.688 (`Δ 0.281`) |
| **G4: Sub-Section Looping (`pop_rock`)** | Unique chords/song / Top-4 share / Adj 4-loop % | 16.19 / 63.3% / 0.5% | **`8.5–11.0` / `76%–84%` / `10%–16%`** | 9.32 / 81.1% / 13.6% |
| **G5: Exact Quota & Markov Attestation** | `GenerationQuota.meets_targets()` & seam attestation | Pass | **0 deficits, 100% attested transitions** | — |
| **G6: Power Chord (`5`) & Inversion Share** | `5` frame share / total inversion rate | 1.86% / 9.54% | **`2.2%–3.0%` / `8.0%–9.8%`** | 2.55% / 8.18% |
| **G7: Per-Stem SoundFont Diversity** | Songs mixing ≥2 distinct GM SoundFonts across stems | 0% | **`≥ 85%`** (with full per-stem attribution) | — |
| **G8: Spec 20/21 Regression Guard** | Bass quality purity (0% M3 leak), 100% beat-1 align, 100% bass-absent anchored | Pass | **100% preserved** | — |
| **G9: Python ↔ C++ Parity** | `pcg_native` vs. FFmpeg RMS & CQT delta | `< 1.0 dB` | **`< 1.0 dB` RMS, `< 0.01` CQT mean** | — |
