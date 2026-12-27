# Spec 21: V5 Zero-Shot Calibration, `N`-Frame Contrast, Markov-Preserving Macro-Structure & Timbral Realism

**Status:** Draft Specification  
**Target Branch:** `dataset-fixes` (next iteration: v5 corpus)  
**Motivating Diagnostics:** [V4_ZEROSHOT_PERFORMANCE_ANALYSIS.md](../V4_ZEROSHOT_PERFORMANCE_ANALYSIS.md) (Sections 1–5)

---

## 1. Motivation & Empirical Context

V4 (Spec 20) delivered the largest single-iteration zero-shot jump across the project — beating V3 on **all 12 MIREX/WCSR metrics by `+1.58%` to `+2.81%`** (`Sevenths +2.81%`, `Tetrads +2.61%`, `Thirds inv +2.44%`, `Root +1.99%`) and lifting **Head 3 (7th) Frame Acc to `77.13%`** (tied with the 1,217-song real-only control's `77.18%` zero-shot!) — **with virtually identical chord labels to V3**, isolating acoustic/mix realism as the primary lever. After Stage 2 calibration, `ft_v4` now beats the real-only `(1.0, 1.0)` control on **Head 1 (Full 97 Acc & Macro-F1), Triad Quality, 7th, 9th, 11th, and 13th**, trailing only on unadjusted Head 2 Bass (`84.71%` vs. `85.37%`, `-0.66%`).

Simultaneously, the V4 HDF5 CQT and confusion-matrix audit exposed **four exact, high-leverage gaps** holding back zero-shot performance (`73.45%` Root / `74.41%` Bass / `72.31%` MIREX vs. `84.67%` / `85.37%` / `83.43%` real-only control):

| Diagnostic Metric | Synth v3 | **Synth v4** | Real 1,217 | V4 Gap / Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| **CQT Overall Mean / Std** | -0.445 / 0.168 | **-0.397 / 0.125** | **-0.414 / 0.146** | **Over-compressed (`-0.021` std overshoot)** |
| **CQT `N`-Frame Mean vs. Chord Mean** | — | **-0.442 vs. -0.389 (Δ 0.053)** | **-0.688 vs. -0.407 (Δ 0.281)** | **`N` contrast 5.3× too small → `N` recall halved (`51.6% → 26.8%`)** |
| **4th/5th Root Swaps (`D→G`, `E→A`, `B→E`)** | 7–9% | **5–7%** | ~2–3% | Flat Markov walks lack repeating 4–8 bar tonal loops & cadences |
| **Residual `N → b7` Hallucination** | 20.05% | **15.15%** | ~8–9% | Synthetic melodies rarely play non-chord blue/passing `b7`/`9` over plain triads |
| **Triad `5` / `1` Zero-Shot F1** | 10.6% / 2.8% | **13.1% / 1.2%** | 28.5% / 14.5% | Single fixed power-chord distortion curve; `1` rendered with chord pad |
| **Rare Extensions (`#9, 11, #11, 13, b13`) ZS F1** | 0.0–0.1% | **0.0–2.7%** | 0.1–13.4% | Starved under unweighted 85/15 natural-prior pretraining |

This specification defines **four pillars** for the V5 corpus and evaluation pipeline:
1. **P0 — `N`-Frame Loudness Contrast & Dynamic-Range Calibration** (§2)
2. **P1 — Markov-Preserving, Quota-Exact Song Macro-Structure** (§3)
3. **P1 — Melodic Non-Chord Passing/Blue Tones, Multi-Amp Power Chords (`5`), and Bare Unisons (`1`)** (§4)
4. **P2 — Codec/Acoustic Augmentation, Two-Phase Pretraining & Zero-Confounder Control Protocol** (§5)

---

## 2. Pillar 1 (P0): Restoring `N`-Frame Loudness Contrast & Dynamic-Range Calibration

### 2.1 Root Cause of V4's `N`-Recall Collapse (`51.55% → 26.83%`)
V4's bus compressor (`-80/-80|-36/-26|-24/-16|-12/-12|0/-8`) applied `+10 dB` of upward floor lift at `-36 dB`, and the post-loudnorm ambient noise floor (`-44` to `-34 dBFS`) filled every `N` segment with `-38 dBFS` noise. Together they:
1. Over-compressed global CQT `std` to `0.125` (real = `0.146`) and over-lifted global mean to `-0.397` (real = `-0.414`).
2. Collapsed the loudness contrast between `N` segments and chord segments from `0.281` (real 1,217) down to `0.053` — causing `pretrain_v4` to predict `maj` on `57.3%` of true `N` frames (~`1.2%–1.5%` accuracy loss across Triad, Root, Bass, and MIREX).

### 2.2 Concrete DSP Changes (Exact Parity in `audio_render.py` & `cpp/src/audio_dsp.cpp`)

#### A. Ease Bus Compressor Upward Lift & Ratio (`std 0.125 → 0.142–0.150`)
* **Attack / Release:** `15 ms` (`0.015`) attack, `140 ms` (`0.14`) release.
* **Updated Transfer Points:** `-80/-80 | -42/-38 | -24/-18 | -12/-12 | 0/-7`
  * `-80 → -42 dB`: mild `+4 dB` floor lift (down from `+10 dB` at `-36 dB`), keeping quiet tails and `N` segments genuinely quiet.
  * `-42 → -24 dB`: `1.1:1` transparent glue.
  * `-24 → -12 dB`: **`2.0:1` compression** (`6 dB` output span for `12 dB` input).
  * `-12 → 0 dB`: **`2.4:1` compression** (`5 dB` output span for `12 dB` input).

#### B. Dial Back & Diversify Ambient Noise Floor (`N_mean -0.442 → -0.64..-0.70`)
* In `sound_design.py`, update `sample_noise_floor_for_ordinal` defaults:
  * **Level range:** **`min_db = -58.0, max_db = -46.0`** dBFS RMS (down `12–14 dB` from V4's `-44..-34 dBFS`), still eliminating digital-zero `-∞ dBFS` while restoring a `~22–34 dB` SNR below `-18 LUFS` program level!
  * **Spectral profile:** Keep `150 Hz` high-pass on `pink` (60%) and `150–6500 Hz` band-limit on `tape` (40%), so bass CQT is never inflated.
* **Quiet/Sparse `N` Segment Diversity (`percussion_module.py`):**
  * Currently, when percussion is active (70% of songs), `V9` plays full-volume drums through **100%** of `N` segments, which also inflates `N_mean` when compressed.
  * In `PercussionModule.render`, for each `N` segment, deterministically select per segment:
    * **50% Silent / Ambient-Only `N`:** `V9` rests (`Rs`) during the `N` segment (modeling intro/outro fades, rubato breaks, and silence — directly matching real 1,217's `N_mean = -0.688`).
    * **30% Sparse / Soft Percussion `N`:** hi-hat/ride count-in or soft rimshot/tom pattern (`velocity - 25`, attenuated by ~`8 dB`).
    * **20% Full Drum Break `N`:** full groove (preserving drum-only break robustness).

#### C. Mild Mid/High EQ Trim (Matching `mean ≈ -0.414`, `mid ≈ -0.370`, `high ≈ -0.483`)
* V4 slightly overshot both Mid (`-0.358` vs. `-0.370` real) and High (`-0.462` vs. `-0.483` real) by `+0.012` / `+0.021`.
* Adjust `production_fx` EQ in both `audio_render.py` and `cpp/src/audio_dsp.cpp` from `(-3.5, +3.5, +3.0)` to:
  * **Low-shelf trim:** `140 Hz`, **`-3.0 dB`**
  * **Mid-band body bell:** `600 Hz`, **`+2.5 dB`**, `Q = 0.65`
  * **Presence high-shelf:** `1800 Hz`, **`+2.0 dB`**

---

## 3. Pillar 2 (P1): Markov-Preserving, Quota-Exact Song Macro-Structure

### 3.1 Design Invariant
We must restore repeating 4–8 bar Verse/Chorus/Bridge harmonic loops and authentic tonic cadences **without** replacing the 2nd-order Markov-with-backoff generator or violating `GenerationQuota` exactness.

### 3.2 Concrete Architecture (`chord_gen.py`, `target_corpus_gen.py`, `render.py`)

#### A. Form-First Section Sampling (`--macro-structure-rate`, default `0.85`)
* In `target_corpus_gen.py`, for `85%` of songs (leaving `15%` through-composed for structural diversity), sample a genre-appropriate song form before generating chords:
  * **`pop_rock` forms:**
    * `["A", "A", "B", "A", "B", "C", "B"]` (Verse–Verse–Chorus–Verse–Chorus–Bridge–Chorus)
    * `["A", "B", "A", "B", "C", "B", "B"]`
    * `["A", "A", "B", "B", "A", "B"]`
    * Section lengths: `A` = 4–8 chords (typically 4–8 bars), `B` = 4–8 chords, `C` = 4–8 chords; scaled so total song length matches the existing `events_per_song` target (~`80–120` chords / `~210–230s`).
  * **`jazz` forms:**
    * `["A", "A", "B", "A"] * k` (32-bar AABA choruses, $k \in \{2, 3\}$)
    * `["A", "B", "A", "C"] * k` (32-bar ABAC choruses, $k \in \{2, 3\}$)
* Generate each **unique** section (`A`, `B`, `C`) using the **exact existing Stage 1 (2nd-order Markov with Witten-Bell backoff) → Stage 2 (Bass AR) → Stage 3 (4-slot extension trie)** pipeline.
* Start `A` (and optionally `B`) from the empirical `stage1["start"]` distribution (naturally tonic-weighted from real corpus counts). By linearity of expectation, repeating a Markov-sampled section preserves the exact marginal chord and $n$-gram distribution.

#### B. Exact Quota Accounting + Bridge-First Rare-Chord Routing
* **Exact Quota Accounting:** Call `quota.record(event)` for **every emitted occurrence** in the expanded song timeline (including repeats of `A` and `B`). `GenerationQuota` always reflects true corpus-wide frame/event counts and automatically regulates subsequent songs.
* **Bridge-First Rare-Chord Budget Guard:**
  * Inside high-repeat hook sections (`A` or `B` appearing $\ge 2\times$ in the form), suppress forced rare-triad/rare-extension overrides (`allow_rare_targeting=False`), letting them sample purely from the natural 2nd-order Markov chain (with common diatonic harmony).
  * Inside **low-repeat / non-repeating sections (`Bridge C`, `Turnaround`, or final chorus variation `B'`)** and on through-composed songs, enable full `quota.can_target()` rare targeting (`allow_rare_targeting=True`).
  * **Guarantee:** Rare chords (`dim`, `aug`, `sus2`, `#9`, `b9`, `11`, `#11`, `13`, `b13`) meet `GenerationQuota` with **zero deficit** while concentrating naturally in bridges and turnarounds rather than repeating unnaturally 4× in a chorus.

#### C. 2nd-Order Markov Bridge at Section Seams (`chord_gen.py`)
* Add `sample_markov_bridge(stage1, ctx1, ctx2, target_next, params, rng) -> str`:
  * Scores candidate final turnaround chords $c$ of a section by the exact Bayesian 2-step Markov bridge product:
    $$W(c) = P_{\text{Stage1}}(c \mid \text{ctx}_1, \text{ctx}_2) \cdot P_{\text{Stage1}}(\text{target\_next} \mid \text{ctx}_2, c)$$
  * Falls back cleanly to standard `backoff_sample_stage1` if no attested 2-step bridge exists.
* Automatically produces authentic `V → I`, `IV → I`, and `ii–V → I` cadences strictly from the empirical count tables — giving Conformer self-attention the multi-bar tonal anchor needed to cut 4th/5th root swaps (`D↔G`, `G↔C`, `E↔A`, `B↔E`).

#### D. Section-Aware Repeat Variation & Voicing Lift (`target_corpus_gen.py`, `render.py`, `voicing/engine.py`)
* On repeats of `A` or `B`, **lock Stage 1 `(Root, Triad)`** while permitting ~`15–20%` per-event independent Stage 2/3 re-sampling on the final chorus (subtle passing bass or extension enrichment).
* Emit `"section": "verse" | "chorus" | "bridge"` on each chord event in the song JSON.
* In `voicing/engine.py` (`Engine.run`), read `chord.section` (when present) into `self.ctx["section"]` per step so existing `SECTION_PROFILE` (`anchor_shift`, `max_voices`) in `pop_synth`, `jazz_piano`, etc. naturally lifts register/density on choruses vs. verses.

---

## 4. Pillar 3 (P1): Melodic Blue/Passing Tones, Multi-Amp Power Chords (`5`) & Bare Unisons (`1`)

### 4.1 Melodic Non-Chord Passing & Blue Notes Over Plain Triads (`melody_module.py`)
* **Problem:** Zero-shot `N → b7` hallucination is still `15.15%` because whenever `b7` is audible in synthetic mixes, the chord label almost always includes `b7`. In real pop/rock/blues, vocals and lead guitars routinely sing/play brief `b7`, `9`, and `4` passing/blue notes over plain `maj`/`min` chords.
* **Change (`melody_module.py`):**
  * On plain `major` and `minor` triads with `seventh == "N"` (in `pop_rock`), permit **weak-beat / off-beat** (`metric_strength in ("weak", "offbeat")`) melodic candidates from `{b7 (10), 9 (2), 4 (5)}` at a controlled weight (`0.12–0.18` relative to chord-tone weight), **strictly excluded from strong downbeats (`onset % 16 == 0`)** and **never added to the chord label**.
  * Teaches the Conformer to distinguish brief melodic/vocal `b7`/`9` inflections from sustained harmonic 7th/9th chords.

### 4.2 Multi-Amp Power Chord (`5`) Diversity & Vocal 3rd Tolerance (`sound_design.py`, `audio_render.py`, `cpp/src/audio_dsp.cpp`, `melody_module.py`)
* **Problem:** V4 `5` zero-shot F1 is `13.07%` (vs. `28.49%` control) because (a) `5` share fell to `1.63%` (below real `2.55%`), and (b) every `5` song uses a single fixed cubic distortion curve (`POWER_CHORD_DISTORTION_FILTER`).
* **Changes:**
  1. **Amp/Cabinet Profile Rotation (`sound_design.py`):** Deterministically sample 1 of 4 guitar amp profiles per `power_chord_distortion` song via `derive_seed(seed, "amp-profile", ordinal)`:
     * `clean_crunch` (25%): gentle overdrive (`drive=1.2`), `highshelf=5500:-1.5dB`
     * `classic_rock` (35%): current Spec 19 cubic soft-clip (`drive=1.5`), `highshelf=5000:-2.5dB`, `lowshelf=250:+1.0dB`
     * `high_gain_metal` (25%): harder `tanh(2.5*x)` clipping + mid-scoop (`equalizer=800:-3.0dB`), `lowpass=4200Hz`
     * `acoustic_dry` (15%): bypass distortion (acoustic/clean electric power chords)
     * Implement with exact parity in both `audio_render.py` and `cpp/src/audio_dsp.cpp`.
  2. **Restore `5` Corpus Share (`target_corpus_gen.py`):** Set minimum `5` triad quota floor to **`~2.5–3.0%`** in `pop_rock` (matching real `2.55%`).

### 4.3 Bare Unison (`1`) Rendering (`chord_module.py`, `bass_module.py`)
* **Problem:** V4 `1` zero-shot F1 collapsed to `1.22%` (`1 → maj` `69.6%`, `min` `20.5%`).
* **Change:** On `triad == "1"` events, render `V0` as a **strict single-pitch / octave-only unison riff** (never adding harmonic pad bleed from adjacent chords via sustain pedal CC64 — lift CC64 immediately on `1` entry in `HumanizedMidiRenderer.java` and `cpp/src/midi_humanizer.cpp`!) and keep `V1` locked to the unison root.

---

## 5. Pillar 4 (P2): Acoustic Codec Realism, Two-Phase Pretraining & Controlled Proof Protocol

### 5.1 Real Lossy Codec Round-Trip & Deduplicated Multi-SoundFont Bank

#### A. Real Lossy Codec Round-Trip (`--codec-aug`, default `True`)
* Real 1,217 recordings (Billboard, Isophonics, RWC) span decades of analog tape, vinyl, FM radio, and 96–160 kbps MP3/AAC mastering. Simple biquad low-pass filters do not replicate true MDCT psychoacoustic spectral holes or pre-echo transient smearing.
* Deterministically sample a per-song codec/bandwidth profile via `sample_codec_profile_for_ordinal(root_seed, ordinal)`:
  * `clean` (65%): pristine lossless FLAC (no codec round-trip).
  * `mp3_128` (15%): real encode/decode round-trip via FFmpeg `libmp3lame` at `96`, `128`, or `160 kbps` (deterministically chosen per song), then re-encoded to target FLAC.
  * `aac_128` (10%): real encode/decode round-trip via FFmpeg `aac` at `96` or `128 kbps`, then re-encoded to target FLAC.
  * `vintage_lofi` (10%): band-limited `highpass=f=60, lowpass=f=7500` (emulating 60s/70s analog tape/vinyl/AM-FM recordings).
* Record `"codec_aug_applied"` (`"clean" | "mp3_96" | "mp3_128" | "mp3_160" | "aac_96" | "aac_128" | "vintage_lofi"`) in every song's audio manifest.

#### B. Deduplicated & Broadened SoundFont Ensemble (With Full Attribution)
* **De-duplication:** `FluidR3_GM.sf2` and `MuseScore_General_Full.sf2` share the same FluidR3 sample heritage across most GM patches. **Retire `FluidR3_GM.sf2`** from the active rotation (keeping the higher-fidelity multi-velocity `MuseScore_General_Full.sf2` instead) so rotation does not over-weight FluidR3 timbres at 50%.
* **Broader Distinct `.sf2` Bank:** Pair `MuseScore_General_Full.sf2`, `GeneralUser_GS.sf2`, and `TimGM6mb.sf2` with 2–3 genuinely distinct, openly redistributable GM SoundFonts (e.g., `SGM-v2.01`, `Arachno SoundFont`, `Roland SC-55 / VirtualMIDISynth`-style or CC-licensed community GM banks) placed in `./soundfonts/`.
* **Mandatory Attribution Registry (`sound_design.py` & `CORPUS_GEN_REFERENCE.md`):** Add a `SOUNDFONT_ATTRIBUTIONS` registry keyed by SoundFont filename/SHA-256 containing `name`, `author`, `license`, `source_url`, and `attribution_notice`, automatically embedded into `soundfont_asset_manifest(...)` and documented in `CORPUS_GEN_REFERENCE.md` so every rendered corpus carries complete provenance and licensing attribution.

#### C. Vocal Formant Vibrato & Expressive Pitch-Bend (Optional V5.1 / Works on Existing `.sf2`)
* Works directly with **existing `.sf2` SoundFonts** via FluidSynth's native MIDI controller support (no SFZ engine required):
  * On `V2` melody tracks using vocal/lead patches (GM 52–54 Choir/Voice, sax/brass/leads), emit **CC1 (Modulation Wheel)** for LFO vibrato on sustained notes (`>= h`), subtle **14-bit Pitch Bend** attack scoops (`-50` to `-100 cents` over `40–80 ms` into note onset), and **CC11 (Expression)** phrase swells in `cpp/src/midi_humanizer.cpp` & `HumanizedMidiRenderer.java`.
* **SFZ Multi-Velocity Real Samples (`sfizz`):** Requires a separate engine (`libsfizz`) and raw multi-velocity WAV/FLAC `.sfz` sample libraries (cannot reuse `.sf2` files); deferred to V6 if V5's broadened `.sf2` bank + real codec round-trip leaves a timbral ceiling.

### 5.2 Two-Phase Synthetic Pretraining (Decoupling Representation from Priors)
To break the `0%` zero-shot floor on `#9`, `11`, `#11`, `13`, `b13` without distorting common-chord priors:
* **Phase A (Backbone Representation — 6 epochs, `lr = 1e-3 → 1e-4`):** Pretrain on a **rare-enriched** 5k corpus (`--pop-rock-ratio 0.75`, `--bimodal-natural-ratio 0.45`, `--triad-target-scale 2.0`, ensuring `5` ≈ `3.0%` and `#9/b9/11/#11/13/b13` ≥ `1.2–2.0%`).
* **Phase B (Prior Calibration — 2 epochs, `lr = 1e-5`):** Anneal on the **natural-prior 85/15** subset (`--bimodal-natural-ratio 0.65`, `--triad-target-scale 1.0`) so output head biases align with real-world 1,217 priors while preserving Phase A's rare-chord feature geometry.

### 5.3 Zero-Confounder 1-to-1 Control & Real-World Effectiveness Protocol
In `ChordFormer-Artificial-Dataset-Benchmarking`:
1. **Zero-Confounder 1-to-1 Control Proof (`ft_v5_controlled`):** Fine-tune `pretrain_v5` across all 5 folds with the **exact same hyperparameters as the Real-Only `(1.0, 1.0)` Control** (unweighted CE loss, no clamps, `--replay_ratio 0.0`, `--no_discriminative_lr`, no logit adjustment, no post-hoc bias calibration). Evaluates both CRF and HMM/MIREX 1-to-1.
2. **Bias Weight-Folding for Reweighted FT:** Fold `calibrated_biases_v5.pkl` into `output_layer.bias` before running `val_chordformer_head16.py` + `test_for_all_mirex.py` so CRF and HMM/MIREX share identical calibrated logits.
3. **Low-Data Regime Learning Curves (`5%`, `10%`, `25%`, `50%`, `100%` of Real 1,217):** Plot `Real-Only (scratch)` vs. `Pretrain v5 → Controlled FT` to quantify real-world label-efficiency gains alongside long-tail rare-chord F1 wins.

---

## 6. Implementation Map & Files Affected

| File | Changes |
| :--- | :--- |
| `sound_design.py` | Lower `sample_noise_floor_for_ordinal` default to `[-58.0, -46.0] dBFS`; add `sample_amp_profile_for_ordinal` (4 profiles), `sample_codec_profile_for_ordinal` (`clean`/`mp3_*`/`aac_*`/`vintage_lofi`), and `SOUNDFONT_ATTRIBUTIONS` registry wired into `soundfont_asset_manifest`. |
| `audio_render.py` | Update `compand` (`0.015/0.14`, `-80/-80|-42/-38|-24/-18|-12/-12|0/-7`); update `production_fx` EQ (`140Hz -3.0dB`, `600Hz +2.5dB Q=0.65`, `1800Hz +2.0dB`); add 4 power-chord amp profiles and `--codec-aug` real FFmpeg `libmp3lame`/`aac` round-trip + `vintage_lofi` filter. |
| `cpp/include/pcg/audio_dsp.hpp`, `cpp/src/audio_dsp.cpp`, `cpp/src/bindings.cpp` | Exact C++20 parity for updated `apply_bus_compand`, EQ, 4 amp profiles (`amp_profile`), and `vintage_lofi` filter; rebuild both `pcg_native` `.so` targets (py311 `wsl_new_aam` & py312 `chordgen`). |
| `CORPUS_GEN_REFERENCE.md` | Retire redundant `FluidR3_GM.sf2` (keep `MuseScore_General_Full.sf2`), document broadened `.sf2` ensemble with full author/license attributions, and add `--macro-structure-rate 0.85` / `--codec-aug` flags. |
| `percussion_module.py` | Per-`N`-segment drum policy: 50% silent, 30% sparse/soft, 20% full break (restoring `N`-frame loudness contrast). |
| `chord_gen.py` | Add `sample_markov_bridge(stage1, ctx1, ctx2, target_next, params, rng)` for exact 2-step Markov section seam cadences. |
| `target_corpus_gen.py` | Add `--macro-structure-rate` (default `0.85`), form-first section generation (`A`/`B`/`C`), exact expanded `quota.record(...)`, bridge-first rare-chord routing, `"section"` event tagging, and `5` triad quota floor `2.5–3.0%`. |
| `voicing/engine.py` & `render.py` | Pass per-event `chord.section` into `Engine.ctx["section"]` for chorus/verse register contrast. |
| `melody_module.py` | Add weak/off-beat melodic passing/blue tones (`b7`, `9`, `4`) over plain `maj`/`min` (`seventh == "N"`) triads in `pop_rock`. |
| `tests/test_spec21.py` | Unit, integration, and pre-flight gate tests covering G1–G10 below. |

---

## 7. Quantitative Acceptance Gates (Pre-Flight Verification)

Before launching the 5,000-song V5 render, all gates must pass on a 200-song symbolic smoke corpus + 30-song real SoundFont audio CQT audit:

| Gate | Metric | V4 Baseline | **Spec 21 Target Gate** | Real 1,217 Ref |
| :--- | :--- | :---: | :---: | :---: |
| **G1: CQT Global Mean / Std** | Normalized CQT mean / std | -0.397 / 0.125 | **`-0.425` to `-0.405` / `0.138` to `0.154`** | -0.414 / 0.146 |
| **G2: `N`-Frame Loudness Contrast** | `chord_mean - N_mean` (normalized CQT) | 0.053 (broken) | **`0.22` to `0.32`** (`N_mean ≈ -0.64..-0.72`) | 0.281 |
| **G3: CQT Mid & High Alignment** | Mid (Oct 3–5) / High (Oct 6) / `Bass - Mid` | -0.358 / -0.462 / +0.006 | **`-0.385..-0.360` / `-0.495..-0.470` / `[-0.015, +0.015]`** | -0.370 / -0.483 / -0.007 |
| **G4: Macro-Structure Repetition** | Fraction of songs with ≥2 repeated 4–8 bar sections | 0% | **`80%–90%`** | ~85–95% |
| **G5: Exact Quota Preservation** | `GenerationQuota.meets_targets()` on 200-song corpus | Pass | **0 deficits, 100% attested Markov transitions** | — |
| **G6: Seam Cadence Attestation** | Section boundary transitions attested in `stage1_backbone.json` | N/A | **100.0% attested** | — |
| **G7: Melodic Blue-Note Injection** | Weak/off-beat `b7`/`9`/`4` share over plain `maj`/`min` (`seventh=="N"`) | 0% | **`4%–12%`** (0% on beat 1) | Present in real |
| **G8: Power Chord (`5`) Coverage & Amps** | `5` frame share / amp profile entropy | 1.63% / 1 fixed amp | **`2.3%–3.2%` / all 4 amp profiles active** | 2.55% |
| **G9: Spec 20 Regression Guard** | Bass quality purity (0% M3 leak), 100% beat-1 align, 100% bass-absent anchored | Pass | **100% preserved** | — |
| **G10: Python ↔ C++ Parity** | `pcg_native` vs. FFmpeg RMS & CQT delta across all 4 amps + codec profiles | `< 1.0 dB` | **`< 1.0 dB` RMS, `< 0.01` CQT mean** | — |
