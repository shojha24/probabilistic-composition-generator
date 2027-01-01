# Spec 23: V7 Zero-Leakage Pop/Rock Symbolic Priors, 7(6) Extraction Parity & ISMIR 2027 Reproducibility

**Status:** Active Implementation Specification  
**Target Branch:** `dataset-fixes` (next iteration: `v7` clean corpus for ISMIR 2027)  
**Upstream Motivation:** [MASTER_PLAN.html](../../ChordFormer-Artificial-Dataset-Benchmarking/plans/MASTER_PLAN.html) · [V6_1_NEXT_STEPS.md](../../ChordFormer-Artificial-Dataset-Benchmarking/plans/V6_1_NEXT_STEPS.md)

---

## 1. Motivation & Hard Constraints

Pretraining `v6.1` (`d4f04270`) achieved our target GM-only zero-shot realism (`78.16%` Root / `77.40%` MIREX; `sus2`, `dim`, `aug`, and `9th` Macro-F1 beating the Real-Only Control zero-shot) and strict 1-to-1 `(1.0, 1.0)` WCSR parity with `+26%` relative rare-chord Class Accuracy (`2.62%` vs. `2.08%`). All acoustic mastering, CQT bracketing (`std = 0.145`, `Δ_N = 0.269`), zero-drift FluidSynth micro-tuning, 4/8-chord sub-section looping, voicing, and dual-backend (`pcg_native` ↔ Python/Java/FFmpeg) parity invariants are now **proven and frozen**.

However, auditing `distributions/extraction_report.json` ahead of **ISMIR 2027** revealed one critical scientific confound and three smaller hygiene gaps in this repository:
1. **Symbolic Data Leakage (CRITICAL):** `distributions/pop_rock/` is currently extracted 100% from **McGill Billboard (`119,978` chords)** and **Isophonics (`19,100` chords)**—both of which directly overlap the 1,217-song real ACR benchmark (731 Billboard + 287 USPop2002/MARL + 199 Isophonics). Meanwhile, `distributions/jazz/` (**iReal Pro** `134,924` chords + **Weimar Jazz** `26,098` chords) is already out-of-benchmark.
2. **Dropped `(6)` on 7th Chords (`extract_distributions.py:348`):** `parse_harte()` routed `tok == "6"` to `seventh = "bb7"` *only* when `seventh == "N"`, silently discarding `(6)` on chords like `C:7(6)` or `C:maj7(6)` instead of routing it to `thirteenth = "13"`.
3. **Pre-Flight Distribution Swapping & Fold-0-Only Calibration (`tools/audit_preflight.py`):** `audit_preflight.py` hardcoded `dist_dir="./distributions"` (no `--dist-dir` CLI override) and compared against reference metrics measured over all 1,217 songs rather than Fold 0's training split (`730` songs).
4. **Open-Source Reproducibility Packaging:** SoundFont setup was manual (`CORPUS_GEN_REFERENCE.md`), and `tests/corpus_paths.py` still pointed at legacy `gen/acr-target-500k` rather than `gen/acr-target-5k`.

### Hard Constraints (Frozen from `v6.1`)
- **Do NOT alter** `v6.1` audio mastering/EQ/`compand`/reverb/codec DSP (`cpp/src/audio_dsp.cpp`, `audio_render.py`), pitch-only FluidSynth micro-tuning, voicing engines (`voicing/`), `bass_module.py`, `melody_module.py`, `percussion_module.py`, or the GM SoundFont-only constraint.
- **Zero overlap with 1,217 benchmark:** Every pop/rock and jazz song ingested into `distributions/` must pass automated `(artist, title)` deduplication against all 1,217 benchmark tracks (`0` overlapping songs certified).

---

## 2. Pillar 1 (P0): Zero-Leakage Pop/Rock Symbolic Data Ingestion & Normalization

### 2.1 Approved Clean Pop/Rock Source Corpora (Zero Billboard / Isophonics / USPop2002)
Replace `data_normalized/billboard` and `data_normalized/isophonics` in `pop_rock` extraction with strictly external public pop/rock chord corpora:

| Source Corpus | Approx. Scale | Format & License | Role in `v7` `pop_rock` |
| :--- | :---: | :--- | :--- |
| **CHORDONOMICON (2024)** *(pop/rock subset)* | ~100k–400k tracks (pop/rock/country/soul/alt filtered) | CSV/JSON chord progressions + genre/key metadata (**Apache 2.0 License**; cite `kantarelis2024chordonomicon`) | **Primary pop/rock transition & extension source** (deduplicated against all 1,217 test songs via `tools/check_corpus_overlap.py`). |
| **ChoCo: Robbie Williams** *(optional)* | 65 pop/rock songs | ChoCo JAMS (academic research) | Clean JAMS-native pop/rock supplement (verify 0 overlap via `check_corpus_overlap.py`). *(Note: **do NOT use RWC Popular Music** — 96–100 `MARL-Chords` tracks in the 1,217 test set are RWC-Pop `N001–N100`; **do NOT use POP909 CL** — it omits extensions above 7ths and would dilute Stage 3 extension priors.)* |
| **iReal Pro + Weimar Jazz** *(retained jazz / lead-sheet umbrella)* | ~2,389 clean tracks (`111` iReal Pro + `4` Weimar Jazz overlaps excluded via `tools/overlap_exclude_jazz.txt`) | Existing `data_normalized/ireal-pro` & `data_normalized/weimar-jazz` | **Deduplicated `jazz` / lead-sheet umbrella** (`0` overlap with 1,217 certified by `tools/check_corpus_overlap.py`). |

### 2.2 Normalization Contract (`scripts/ingest_clean_pop.py`)
Convert every new pop/rock source into the exact normalized JAMS schema consumed by `extract_distributions.py` under `data_normalized/<corpus_name>/jams/*.jams` (plus `data/<corpus_name>/meta.csv` with `id,artist,title,genre,jams_path`):
1. **Standard Harte Chord Syntax (`namespace="chord_harte"`):**
   - Normalize chord symbols to canonical Harte before writing JAMS:
     - Triads: `maj`, `min`, `dim`, `aug`, `sus4`, `sus2`, `5`, `1`.
     - Sixths & Sevenths: `maj6`, `min6`, `7`, `maj7`, `min7`, `minmaj7`, `dim7`, `hdim7`, `7sus4`, `aug7`.
     - Upper extensions: `9`, `maj9`, `min9`, `11`, `maj11`, `min11`, `13`, `maj13`, `min13`, plus parenthesized alterations `(b9)`, `(#9)`, `(#11)`, `(b13)`, `(13)` / `(6)`.
     - Slash bass: retain `/3`, `/5`, `/b7` or note-name `/E` (already supported by `parse_harte()`).
     - Silence/unlabeled: `N`.
2. **Key-Mode Annotation (`namespace="key_mode"`):**
   - Emit time-aligned `key_mode` intervals (e.g. `"C:major"`, `"A:minor"`). For corpora without explicit key annotations, estimate tonic/mode deterministically via Krumhansl-Schmuckler / Roman-numeral key estimation over the chord sequence (and log estimated vs. annotated key rate in the ingestion report).
3. **Zero Parse Failures Gate:** Every normalized JAMS file must achieve `chord_parse_failures == 0` when passed through `extract_distributions.py`.

### 2.3 Mandatory Overlap Deduplication Gate (`tools/check_corpus_overlap.py`)
Before running `extract_distributions.py`, build and run `tools/check_corpus_overlap.py`:
- **Blocklist construction:** Load all 1,217 test songs from:
  1. `ChordFormer-Artificial-Dataset-Benchmarking/chord_data_1217/references_v2/*.jams` (`file_metadata.artist`, `file_metadata.title`, `sandbox.original_filename`), AND
  2. Local legacy `data/billboard/meta.csv` (`track_performer`, `track_title`) and `data/isophonics/meta.csv` (`file_performer`, `file_title`) as an extra safety net.
- **Normalization & Matching:** Lowercase, strip punctuation/parentheticals (`(Remastered)`, `(Live)`, `feat. ...`), collapse whitespace, and flag BOTH exact `(artist, title)` matches AND fuzzy title matches (`SequenceMatcher >= 0.88` within the same normalized artist).
- **Exclusion & Certificate:** Automatically quarantine/skip any matched source track prior to distribution extraction and write `distributions_v7/overlap_certificate.json`:
  ```json
  {
    "benchmark_songs_checked": 1217,
    "blocklist_entries": 2200,
    "sources_audited": ["chordonomicon_pop_rock", "robbie_williams", "ireal-pro", "weimar-jazz"],
    "tracks_excluded_for_overlap": 0,
    "overlapping_tracks_remaining": 0,
    "certified_clean": true
  }
  ```

### 2.4 Updating `extract_distributions.py` & Building Clean `distributions_v7/`
1. Add the clean pop/rock corpus names (`"chordonomicon"`, `"chordonomicon_pop_rock"`, `"robbie-williams"`, `"robbie_williams"`) to `CORPUS_TO_GENRE` mapped to `"pop_rock"`.
2. Add a `--exclude-corpora` CLI flag (defaulting to none for backward compatibility, invoked with `--exclude-corpora billboard,isophonics` when building `distributions_v7/`).
3. Run extraction into `./distributions_v7`:
   ```bash
   python3 extract_distributions.py \
     --data-dir ./data_normalized \
     --out-dir ./distributions_v7 \
     --exclude-corpora billboard,isophonics
   ```
4. Verify `distributions_v7/extraction_report.json` shows `0` files from `McGill Billboard` / `isophonics`, `chord_parse_failures == 0`, and `validation_problems == []`.

---

## 3. Pillar 2 (P0): `C:7(6)` / `C:maj7(6)` Extraction Fix (`extract_distributions.py`)

In `extract_distributions.py:parse_harte()`, parenthesized `(6)` previously used:
```python
elif tok == "6" and seventh == "N":
    seventh = "bb7"
```
This silently dropped `(6)` whenever a chord already had an active 7th (e.g., `C:7(6)`, `C:maj7(6)`, `C:min7(6)`).

**Fix (implemented alongside this spec):**
```python
elif tok == "6":
    if seventh == "N":
        seventh = "bb7"
    else:
        thirteenth = "13"
```
- Plain `C:maj(6)` / `C:min(6)` continues to map to `seventh="bb7"` (preserving close-register `maj6`/`min6` voicing and standard Harte `"C:maj6"` / `"C:min6"` output, which `ChordFormer/complex_chord.py` maps to `ThirteenthTypes.add_13` under Akram parity).
- Combined `C:7(6)` / `C:maj7(6)` / `C:min7(6)` now properly preserves **both** `seventh ∈ {"b7", "7"}` and `thirteenth = "13"`, matching `C:7(13)` / `C:maj7(13)` in both voicing and ChordFormer targets!

---

## 4. Pillar 3 (P1): Pre-Flight Audit & Calibration Hygiene (`tools/audit_preflight.py`)

1. **`--dist-dir` CLI Support (implemented alongside this spec):**
   - Pass `--dist-dir ./distributions_v7` to `tools/audit_preflight.py` so the 100-song pre-flight audit runs end-to-end on the clean `v7` tables before committing to a 5,000-song render.
   - Optionally pass `--overlap-cert ./distributions_v7/overlap_certificate.json` to assert `certified_clean == True` and `overlapping_tracks_remaining == 0` as **Gate G0**.
2. **Post-Swap Prior Re-Check:**
   - Because deduplicated external pop/rock corpora (e.g., Chordonomicon) have slightly different natural `min`, `5`, `sus4`, `b7`, and inversion rates than Billboard/Isophonics, inspect the first 100-song `preflight_report.json` on `distributions_v7` and adjust `RARE_TRIAD_TARGETS` / `RARE_EXTENSION_TARGETS` / `no_chord_rate` in `target_corpus_gen.py` *only* if any gate (`min_share`, `five_share`, `sus2_share`, `inv_rate`, `n_frame_share`) falls outside the `v6.1` corridor.
3. **Fold-0 Train-Only Reference Calibration:**
   - Record real-domain CQT/label reference stats strictly from **Fold 0's training split** (`730` songs, excluding validation/test folds) when documenting Gate targets in the ISMIR 2027 manuscript.

---

## 5. Pillar 4 (P1): Reproducibility, Ablations & Repository Hygiene

1. **Deterministic SoundFont Fetcher (`scripts/fetch_soundfonts.py`, implemented alongside this spec):**
   - Links/downloads the 4 open GM SoundFonts (`MuseScore_General_Full.sf2`, `GeneralUser_GS.sf2`, `TimGM6mb.sf2`, `FatBoy-v0.786.sf2`) into `./soundfonts/`, prints full license attributions from `sound_design.py`, and verifies SHA-256 digests (`--check-only` mode for CI/reproducibility verification). Never redistribute `.sf2` binaries inside Zenodo/GitHub releases.
2. **Verified CLI Ablation Support (for ISMIR 2027 Table 3):**
   - **Ablation A (Dry GM vs. Calibrated Mastering):** `project_condition_corpus.py --no-reverb --detune-cents 0.0 --no-production-fx --no-power-chord-distortion --no-noise-floor --no-codec-aug`
   - **Ablation B (Un-looped vs. 4/8-Chord Looping):** `target_corpus_gen.py --macro-structure-rate 0.0` vs. `0.85`
   - **Ablation C (100% Natural vs. Bimodal 0.60):** `target_corpus_gen.py --bimodal-natural-ratio 1.0` vs. `0.60`
3. **Dual-Backend Parity (Verified Dec 30, 2026):**
   - `audio_render.py` (`PCG_BACKEND=python`) now matches `pcg_native` (`PCG_BACKEND=native`) across all 4 stages (`tools/verify_parity.py`: canonical JSON, track hashes, MIDI event streams, stem RMS `<= 0.1 dB`, zero-drift FluidSynth pitch-only tuning, and `V0`-anchored mix duration).
4. **Regression Test Hygiene (`tests/corpus_paths.py`, implemented alongside this spec):**
   - Add `gen/acr-target-5k` to `corpus_dir()` fallback order so corpus-dependent voicing tests (`test_pop_*`, `test_jazz_*`) run cleanly without requiring the legacy `gen/acr-target-500k` directory.

---

## 6. Acceptance Criteria (Sign-Off Before Launching 5k `v7` Render)

| Gate | Requirement | Verification Command |
| :--- | :--- | :--- |
| **G0: Zero Leakage** | `0` Billboard/Isophonics files in `distributions_v7/`; `0` `(artist, title)` overlaps with 1,217 test songs. | `python3 tools/check_corpus_overlap.py --out distributions_v7/overlap_certificate.json` |
| **G1–G6: Pre-Flight** | 100-song `audit_preflight.py --dist-dir ./distributions_v7` prints `ALL GATES PASSED` (`std ∈ [0.140, 0.152]`, `Δ_N ∈ [0.24, 0.30]`, `adj_4loop ∈ [0.10, 0.16]`, `markov >= 0.995`). | `python3 tools/audit_preflight.py --dist-dir ./distributions_v7 --out-dir ./gen/preflight-v7` |
| **G7: 7(6) Parsing** | `parse_harte("C:7(6)", 0)` → `(seventh="b7", thirteenth="13")`; `parse_harte("C:maj7(6)", 0)` → `(seventh="7", thirteenth="13")`; `parse_harte("C:maj(6)", 0)` → `(seventh="bb7", thirteenth="N")`. | `pytest tests/test_spec22.py -q` |
| **G8: Dual Parity** | `tools/verify_parity.py --songs 2 --stress-songs 0` passes all 4 stages cleanly. | `python3 tools/verify_parity.py --songs 2 --stress-songs 0` |
| **G9: Reproducibility** | `python3 scripts/fetch_soundfonts.py --check-only` verifies all local GM SoundFonts + licenses cleanly. | `python3 scripts/fetch_soundfonts.py --check-only` |
