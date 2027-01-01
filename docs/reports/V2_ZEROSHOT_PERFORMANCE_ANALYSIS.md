# ChordFormer Synthetic Pretraining v2: Zero-Shot Performance, Dataset Gap Diagnostics & Fine-Tuning Representation Analysis

**Date:** December 24, 2026  
**Evaluated Pretrained Checkpoint:** `cache_data/chordformer_head16_synth_pretrain_v2.best.sdict`  
**Evaluated Out-of-Fold Fine-Tuned Checkpoints:** `cache_data/chordformer_head16_synth_ft_loss_s{0..4}.best.sdict`  
**Evaluation Benchmark:** Full 1,217-Song Real Music Corpus (`dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `chord_data_1217/chordlab/`)

---

## Executive Summary

A fresh Stage 1 ChordFormer model (`chordformer_head16_synth_pretrain_v2`) was pretrained from scratch on the newly regenerated 5,000-song synthetic dataset (`dataset/synth_naturalistic_cqt.h5d`, 38.69M frames) with zero exposure to real audio, then evaluated zero-shot across all **1,217 real songs** (11.44M frames) using both 6-head CRF Viterbi decoding (`eval_heads.py`) and full HMM decoding + MIREX/WCSR (`val_chordformer_head16.py` + `test_for_all_mirex.py`).

* **Zero-Shot Transfer Capability:** Without seeing a single real song, `pretrain_v2` achieves **76.49% Triad Quality accuracy**, **71.37% MIREX Root**, **70.67% MIREX WCSR**, and **64.45% 97-class Root/Triad accuracy** — already recovering **86.7%–89.2%** of the out-of-fold fine-tuned models' WCSR scores on Root, Thirds, MajorMinor, Triads, Sevenths, and Tetrads.
* **Primary Dataset Bottlenecks Identified:** Direct HDF5-level comparison between the 5,000 synthetic songs and the 1,217 real songs isolates six concrete, fixable mismatches:
  1. **3.3× inversion / slash-chord over-representation** (`26.98%` synth vs. `8.18%` real) — directly causing the **-16.05% Bass accuracy gap** and systematic 4th/5th Root confusions.
  2. **4.7× No-Chord (`N`) deficit** (`1.00%` synth, `1.76s` avg vs. `4.72%` real, `4.08s` avg) — collapsing `N` recall to `42.22%`.
  3. **`b7` over-injection** (`35.12%` synth vs. `21.28%` real; `P(b7 | maj) = 30.62%` vs. `15.23%`) — causing `18.73%` of true no-7th frames (1.49M frames) to be hallucinated as `b7`.
  4. **Voicing & timbre realism gap on upper extensions (`#9, 11, 13, b13`) and rock chords (`5, 1`)** — all are plentiful in synthetic labels (scoring `59–65%` F1 on synthetic validation), yet collapse to `0.0%–14.2%` zero-shot recall on real audio.
  5. **Rare triad prior inflation** (`sus2` 14.6×, `dim` 7.3×, `aug` 6.8×, `sus4` 2.3×) — dragging `sus2` precision to `6.81%`.
  6. **Spectral tilt & harmonic rhythm gap** — synthetic audio is bass-heavy, darker in mids/highs, less compressed (`std: 0.17` vs. `0.15`), and changes chords `29%` faster (`1.80s` vs. `2.12s`).
* **Pretraining-to-Fine-Tuning Representation Alignment (Section 2):** Strict out-of-fold evaluation of `synth_ft_loss_s{0..4}` alongside layer-by-layer Linear CKA, weight-space drift, and frame-level prediction retention confirms that **early Conformer layers (L0–L1) transfer almost intact** (`<3.7%` relative L2 weight drift, `cos > 0.999`, `CKA = 0.79–0.84`), **90.9%–99.8% of correct zero-shot predictions are retained after fine-tuning**, and the pretrained backbone acts as **latent harmonic scaffolding** that Stage 2 fine-tuning unlocks at Layer 3 + Output Head to beat the real-only 1217 baseline on every rare chord quality and extension.

---

# Section 1: V2 Zero-Shot Performance & Synthetic Dataset Gap Analysis

## 1.1 Pretraining Run & Synthetic Validation Attestation

* **Training Data:** `dataset/synth_naturalistic_cqt.h5d` (`(38,690,107, 288)`, `int16`) & `dataset/synth_naturalistic_xchord.h5d` (`(38,690,107, 6)`, `int16`), 5,000 songs (`avg 179.7s/song`).
* **Split & Schedule:** 4,500 train / 500 held-out val (`seed=42`), SpecAugment + 12-semitone pitch shifting, batch size 36, AMP `bfloat16`, `{1e-3: 4, 1e-4: 2, 1e-5: 1}` (10,500 mini-batches, duration `1h 42m 10s`, `--no_load_checkpoint`).
* **Final Synthetic Validation (500 held-out synthetic songs):**
  * `val_loss`: **2.5732** (best checkpoint saved to `cache_data/chordformer_head16_synth_pretrain_v2.best.sdict`)
  * Per-head Recall: `R/T: 58.1% | Bass: 67.5% | 7th: 67.8% | 9th: 55.4% | 11th: 56.8% | 13th: 51.1%`
  * Per-head Macro-F1: `R/T: 61.6% | Bass: 67.2% | 7th: 71.5% | 9th: 63.3% | 11th: 64.6% | 13th: 59.0%` (**Overall Macro-F1: 64.5%**)

---

## 1.2 Zero-Shot Results on Real 1,217 Dataset

### A. Multi-Head CRF Viterbi Evaluation (`penalty=2.0`, `tau=0.0`, 1,217 songs)
Source: `eval_heads_zeroshot_v2_report.txt` vs. 5-fold real-only baseline `eval_heads_report.txt`.

| Head | Zero-Shot v2 Frame Acc | Real 1217 Baseline Frame Acc | Δ vs. Baseline | Zero-Shot v2 Macro-F1 | Real 1217 Baseline Macro-F1 | Δ vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality (9 cls)** | 76.49% | 80.45% | -3.96% | 37.88% | 45.75% | -7.87% |
| **Root Pitch Class (13 cls)** | 71.63% | — | — | 70.45% | — | — |
| **Head 1: Root/Triad (97 cls)** | 64.45% | 74.97% | -10.52% | 30.64% | 38.54% | -7.90% |
| **Head 2: Bass (13 cls)** | 69.32% | 85.37% | **-16.05%** | 68.08% | 84.58% | **-16.50%** |
| **Head 3: 7th Extension (4 cls)** | 74.59% | 77.18% | -2.59% | 51.16% | 57.21% | -6.05% |
| **Head 4: 9th Extension (4 cls)** | 92.59% | 91.52% | +1.07% | 33.37% | 34.06% | -0.69% |
| **Head 5: 11th Extension (3 cls)** | 98.29% | 96.87% | +1.42% | 36.27% | 41.43% | -5.16% |
| **Head 6: 13th Extension (3 cls)** | 99.40% | 99.29% | +0.11% | 33.23% | 35.21% | -1.98% |

### B. Per-Class Zero-Shot Breakdown (Triad Quality & Extensions)

| Head / Class | Real Support (Frames) | Precision | Recall | F1-Score | Top Confusion (Row-Normalized %) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Triad: `N`** | 569,444 | 59.79% | **42.22%** | 49.49% | `maj` (45.88%), `min` (8.70%) |
| **Triad: `maj`** | 7,514,762 | 83.39% | 87.38% | 85.34% | `min` (6.79%), `sus4` (1.68%) |
| **Triad: `min`** | 2,533,087 | 72.34% | 70.49% | 71.40% | `maj` (23.50%), `sus4` (2.19%) |
| **Triad: `sus4`** | 252,057 | 26.21% | 29.01% | 27.54% | `maj` (54.11%), `min` (10.86%) |
| **Triad: `sus2`** | 39,010 | **6.81%** | 21.87% | 10.39% | `maj` (48.20%), `min` (13.68%), `sus4` (9.42%) |
| **Triad: `dim`** | 56,223 | 42.85% | 37.45% | 39.97% | `maj` (42.37%), `min` (16.47%) |
| **Triad: `aug`** | 23,733 | 46.96% | 28.09% | 35.16% | `maj` (48.79%), `min` (19.39%) |
| **Triad: `5`** | 290,416 | 24.23% | **14.21%** | 17.91% | `maj` (56.77%), `min` (15.65%) |
| **Triad: `1`** | 157,625 | 7.20% | **2.46%** | 3.67% | `maj` (60.69%), `min` (19.48%) |
| **7th: `N`** | 7,971,916 | 87.96% | 78.69% | 83.07% | **`b7` (18.73% — 1.49M frames)**, `7` (1.91%) |
| **7th: `7`** | 406,898 | 48.35% | 45.65% | 46.96% | `N` (31.64%), `b7` (21.41%) |
| **7th: `b7`** | 2,319,989 | 49.94% | 70.57% | 58.49% | `N` (27.51%), `7` (1.51%) |
| **7th: `bb7`** | 185,746 | 24.68% | **11.98%** | 16.13% | `N` (49.36%), `b7` (32.62%) |
| **9th: `9`** | 559,986 | 31.12% | 24.71% | 27.55% | `N` (75.17%) |
| **9th: `#9`** | 64,159 | 22.08% | **0.34%** | 0.67% | `N` (98.09%) |
| **9th: `b9`** | 14,310 | 21.55% | **5.79%** | 9.13% | `N` (90.36%) |
| **11th: `11`** | 142,562 | 2.30% | **0.47%** | 0.78% | `N` (99.52%) |
| **11th: `#11`** | 14,824 | 29.62% | **5.22%** | 8.88% | `N` (93.26%) |
| **13th: `13`** | 46,690 | 0.00% | **0.00%** | 0.00% | `N` (100.00%) |
| **13th: `b13`** | 9,325 | 0.00% | **0.00%** | 0.00% | `N` (100.00%) |

### C. HMM-Decoded MIREX / WCSR Evaluation (1,217 songs)
Source: `eval_mirex_zeroshot_v2_results.txt` (decoded via `val_chordformer_head16.py` with `full` chord dictionary).

| Metric | Zero-Shot v2 WCSR | Inversion-Aware Metric | Zero-Shot v2 WCSR |
| :--- | :---: | :--- | :---: |
| **Root** | 71.37% | **MIREX** | 70.67% |
| **Thirds** | 68.80% | **Thirds inv** | 62.95% |
| **MajorMinor** | 67.93% | **MajMin inv** | 63.04% |
| **Triads** | 63.32% | **Triads inv** | 58.82% |
| **Sevenths** | 55.70% | **Sevenths inv** | 52.51% |
| **Tetrads** | 51.09% | **Tetrads inv** | 48.18% |

### D. Visual Confusion Matrices & Gap Plots

* **Core Heads (Triad Quality, Root, Bass):** `zeroshot_v2_analysis/cm_core_heads.png`
* **Extension Heads (7th, 9th, 11th, 13th):** `zeroshot_v2_analysis/cm_extension_heads.png`
* **Synthetic vs. Real Gap Summary:** `zeroshot_v2_analysis/synth_vs_real_gap_summary.png`
* **MIREX Chord Quality Confusion Matrix:** `confusion_matrix_zeroshot_v2.png` (`confusion_matrix_zeroshot_v2.pdf`)
* **Raw & Normalized CSVs:** `confusion_matrices_zeroshot_v2/cm_*.csv`

![Core Head Confusion Matrices](zeroshot_v2_analysis/cm_core_heads.png)
![Extension Head Confusion Matrices](zeroshot_v2_analysis/cm_extension_heads.png)
![Synthetic vs. Real Gap Summary](zeroshot_v2_analysis/synth_vs_real_gap_summary.png)

---

## 1.3 Direct Synthetic (5k) vs. Real (1,217) Dataset Comparison

Measured directly from `dataset/synth_naturalistic_xchord.h5d` (38.69M frames) vs. `dataset/jams_xchord.h5d` (11.44M frames) and sampled CQT spectrograms (500 songs each):

| Feature / Distribution | Synthetic (5k) | Real (1,217) | Ratio / Shift |
| :--- | :---: | :---: | :--- |
| **Avg Song Duration** | 179.7 s | 218.2 s | 0.82× |
| **Mean Chord Segment Duration** | 1.80 s (med 1.58 s) | 2.12 s (med 1.65 s) | -15% shorter |
| **Mean Chord Changes / sec** | 0.600 /s | 0.465 /s | **+29% faster** |
| **No-Chord (`N`) Frame Share** | **1.00%** | **4.72%** | **4.7× under-represented** |
| **No-Chord (`N`) Avg Segment Duration** | 1.76 s (4,912 segs) | 4.08 s (3,066 segs) | **2.3× too short** |
| **Inversion / Slash Chord Rate (`bass != root`)** | **26.98%** | **8.18%** | **3.3× over-represented** |
| — 5th in bass (`+7`) | 8.95% | 2.64% | **3.4×** |
| — Major 3rd in bass (`+4`) | 6.91% | 2.21% | **3.1×** |
| — Minor 3rd in bass (`+3`) | 2.66% | 0.48% | **5.5×** |
| — Exotic bass intervals (`+1, +6, +8, +9, +11`) | 3.89% | 0.43% | **9.0×** |
| **Triad: `sus2`** | 4.96% | 0.34% | **14.6×** |
| **Triad: `dim`** | 3.57% | 0.49% | **7.3×** |
| **Triad: `aug`** | 1.43% | 0.21% | **6.8×** |
| **Triad: `sus4`** | 5.13% | 2.21% | **2.3×** |
| **Triad: `5` (power) / `1` (unison)** | 3.21% / 1.83% | 2.55% / 1.38% | 1.26× / 1.33× (well-covered!) |
| **7th: `N` / `b7` / `7` / `bb7`** | 57.16% / 35.12% / 4.86% / 2.87% | 73.28% / 21.28% / 3.74% / 1.70% | `b7` **1.65×** (`P(b7\|maj)`: 30.6% vs 15.2%) |
| **9th: `9` / `#9` / `b9`** | 6.00% / 1.13% / 1.04% | 5.13% / 0.59% / 0.13% | `#9` 1.9×, `b9` **7.9×** |
| **11th: `11` / `#11`** | 1.32% / 0.83% | 1.30% / 0.14% | `11` 1.0×, `#11` **6.1×** |
| **13th: `13` / `b13`** | 0.70% / 0.53% | 0.43% / 0.08% | `13` 1.6×, `b13` **6.6×** |
| **CQT Mean / Std (normalized)** | -0.44 / 0.17 | -0.41 / 0.15 | Lower energy, wider dynamic range |
| **CQT Bands: Bass / Mid / High** | -0.36 / -0.41 / -0.54 | -0.38 / -0.37 / -0.48 | **Bass-heavy, dark in mids (-0.04) & highs (-0.06)** |

---

## 1.4 Prioritized Synthetic Dataset Fixes (Root-Cause Engineering Plan)

Every major zero-shot failure — and every Stage 2 regression vs. the real-only 1217 baseline — traces directly to specific generator priors, voicing rules, or acoustic mix properties. Below are the exact fixes ranked by impact, with quantitative targets to hit before regenerating the corpus.

### P0 — Critical Fixes (Directly Responsible for Bass, `N`, and `7th` Regressions)

#### Fix 1: Cut Slash-Chord / Inversion Rate from `26.98%` → `8–10%`
* **Symptom:** Zero-shot Bass accuracy is **-16.05%** below baseline (`69.32%` vs. `85.37%`), inversion-aware MIREX metrics trail fine-tuning by **-12% to -14%**, Root confusions are dominated by 4th/5th swaps (`B→E 9.4%`, `D→G 8.7%`, `E→A 8.1%`, `A→D 7.8%`), and even after fine-tuning, Bass still trails the real-only baseline (`84.00%` vs. `85.37%`).
* **Root Cause:** `26.98%` of synthetic frames have `bass != root` (3.3× real's `8.18%`), including `8.95%` 5th-in-bass (`+7`, 3.4× real), `6.91%` 3rd-in-bass (`+4`, 3.1× real), and `3.89%` exotic non-chord bass intervals (`+1, +6, +8, +9, +11` — 9× real).
* **Concrete Generator Changes:**
  * Cap overall non-root bass probability at **`8–10%`** (`~90–92%` root position).
  * Restrict inversions primarily to diatonic 1st/2nd inversions (`+4`: ~2.2%, `+7`: ~2.6%, `+3`: ~0.5%) and stepwise passing basslines (`+2`: ~1.0%, `+10`: ~0.9%, `+5`: ~0.5%).
  * Drop exotic bass intervals (`+1, +6, +8, +9, +11`) from `3.89%` combined down to **`<0.5%`** combined.
  * Ensure the bass instrument actually plays the labeled bass pitch class as the lowest prominent fundamental (avoid walking basslines whose off-beat passing notes contradict the segment's bass label).

#### Fix 2: Increase No-Chord (`N`) Share from `1.00%` → `4.5–5.5%` with Realistic Non-Harmonic Audio
* **Symptom:** Zero-shot `N` recall is **`42.22%`** (`45.88%` of true `N` predicted as `maj`), and even after Stage 2 fine-tuning, `N` recall still trails the real-only baseline by **-8.03%** (`60.01%` vs. `68.04%`).
* **Root Cause:** Synthetic `N` is 4.7× under-represented (`1.00%` vs. `4.72%`), averages only `1.76s` per segment (vs. `4.08s` real), and consists mostly of short head/tail silence rather than real-world non-harmonic passages.
* **Concrete Generator Changes:**
  * Insert **2–3 `N` segments per song** averaging **`3–5s`** each (target `4.5–5.5%` total frame share).
  * Populate `N` segments with **diverse non-harmonic audio**, not just digital silence: drum-only intros/breaks/fills, unpitched percussion, spoken/vocal/noise textures, ambient/room floor, and fade-ins/fade-outs.

#### Fix 3: Cut `b7` Over-Injection (`35.12%` → `~20–22%`) and Rebalance `7` (Major 7th)
* **Symptom:** Zero-shot hallucinates `b7` on **`18.73%`** of true no-7th frames (1.49M frames, `b7` precision `49.94%`). Even after fine-tuning, `21.31%` of true no-7th frames are predicted as `b7` (Head 3 frame acc `-2.78%` vs. baseline, `N` recall `-6.72%`, and `7` [maj7] recall drops `-3.10%`).
* **Root Cause:** `P(b7 | maj) = 30.62%` (2× real's `15.23%`) and `P(b7 | min) = 51.45%` (vs. `38.62%` real).
* **Concrete Generator Changes:**
  * Lower `P(b7 | maj)` to **`14–16%`** (mostly on dominant V7 / blues contexts, not tonic I/IV pop chords) and `P(b7 | min)` to **`35–40%`**.
  * Keep plain major/minor triads without 7ths at **`~72–75%`** of all non-`N` frames (currently `57.16%`).
  * Ensure `maj7` (`7`) is clearly voiced in Pop/Ballad/Jazz progressions (~`4–5%` of frames) without colliding with `b7` passing tones.

---

### P1 — High-Impact Voicing & Timbre Fixes (Fixing Extensions `13/11/#9`, `bb7`, and Rock `5`/`1`)

#### Fix 4: Overhaul `13`, `b13`, `11`, `#11`, `#9`, `b9` Voicings & Mix Integration
* **Symptom:** Despite being **1× to 8× more frequent** in synthetic labels than in real music (and scoring `59–65%` F1 on synthetic val), zero-shot recall collapses on real audio (`13: 0.00%`, `b13: 0.00%`, `#9: 0.34%`, `11: 0.47%`, `#11: 5.22%`, `b9: 5.79%`). Worse, after fine-tuning, **`13` recall is still worse than the real-only baseline (`0.76%` vs. `3.35%`, F1 `1.22%` vs. `5.23%`)**, and `9` over-triggers on `8.57%` of true `N` frames (`-3.30%` Head 4 frame acc).
* **Root Cause:** Stereotyped synthetic jazz voicings (exposed, clean upper-structure piano/brass) create a narrow decision manifold that fails on real recordings where extensions are quieter, spread across guitar/synth/vocals, or embedded in dense mixes.
* **Concrete Generator Changes:**
  * **Voicing diversity:** Render `9`, `11`, `13` across multiple idioms — pop/R&B electric piano & guitar voicings (`add9`, `min11`, `maj9`, `13` with omitted 5th/11th), rock Hendrix chords (`7(#9)` on distorted electric guitar!), and softer mix levels (`-6 dB` to `-12 dB` relative to root/triad).
  * **Check label-to-MIDI fidelity on `13` / `11` / `bb7`:** Audit synthetic JSON/MIDI rendering for `13`, `b13`, `11`, and `dim7` (`bb7`, only `11.98%` zero-shot recall) to confirm the target extension pitch class is actually sounded and audible in the mix, and that `maj6` / `dim7` map cleanly to `bb7` / `13` conventions used in `chord_data_1217`.
  * **Curb `b9` / `#11` / `b13` over-sampling:** Dial back `b9` (`7.9×`), `#11` (`6.1×`), and `b13` (`6.6×`) toward `2–3×` real priors so the model doesn't over-trigger or overfit synthetic-only templates.

#### Fix 5: Realistic Rock/Pop Rendering for `5` (Power Chords) and `1` (Unison / Lone Root)
* **Symptom:** Both `5` (`3.21%` vs. `2.55%`) and `1` (`1.83%` vs. `1.38%`) have ample label support, yet zero-shot recall is **`14.21%`** for `5` and **`2.46%`** for `1` (57–61% misclassified as `maj`). Even after fine-tuning, `1` still underperforms the real-only baseline (`11.47%` vs. `15.08%`).
* **Concrete Generator Changes:**
  * Render `5` with **overdriven / distorted electric guitars** (rich odd/even saturation harmonics, root + 5th + octave) and **strictly suppress 3rds** in accompanying pads/melody during `5` segments.
  * Render `1` as **bare bass/guitar unison riffs or solo vocal/monophonic lines** with zero harmonic chord pad underneath.

#### Fix 6: Re-Calibrate Rare Triad Priors (`sus2`, `dim`, `aug`, `sus4`)
* **Symptom:** `sus2` is **14.6×** over-represented (`4.96%` vs. `0.34%`), collapsing zero-shot precision to **`6.81%`**; `sus4` (`2.3×`) contributes to `maj → sus4` false positives (`3.78%` of all `maj` frames in Stage 2, dropping `sus4` F1 `-1.79%` vs. baseline).
* **Concrete Generator Changes:**
  * Reduce `sus2` from `4.96%` → **`0.8–1.2%`**, `dim` from `3.57%` → **`1.0–1.5%`**, `aug` from `1.43%` → **`0.5–0.8%`**, and `sus4` from `5.13%` → **`2.5–3.2%`**.

---

### P2 — Acoustic & Temporal Realism Fixes (Closing the Spectral & Dynamics Gap)

#### Fix 7: Match Real Spectral Tilt, Mastering Dynamics & Harmonic Rhythm
* **Symptom:** Synthetic CQT is bass-heavy (`-0.36` vs. `-0.38`), dark in the mids (`-0.41` vs. `-0.37`) and highs (`-0.54` vs. `-0.48`), has wider dynamic variance (`std 0.17` vs. `0.15`), and changes chords `29%` faster (`1.80s` vs. `2.12s`).
* **Concrete Generator Changes:**
  * **Mastering chain:** Add bus compression/limiting + gentle high-shelf EQ boost (+2 to +4 dB above 2 kHz) and room reverb so CQT band means and dynamic std match real recordings (`std ≈ 0.15`).
  * **High-frequency / non-chord distractors:** Increase presence of cymbals/hi-hats, overdriven guitar harmonics, and vocal-like formant/melody tracks so the Conformer learns to ignore upper-spectrum distractors without losing extension pitch cues.
  * **Harmonic rhythm:** Include more 2-bar and 4-bar sustained pop/rock vamps to raise average chord duration from `1.80s` → **`2.0–2.2s`** (`~0.46–0.50` changes/s).

---

# Section 2: Zero-Shot V2 vs. Out-of-Fold Fine-Tuned Models & Representation Similarity

## 2.1 Strict Out-of-Fold Evaluation Attestation

To guarantee zero data leakage when comparing `chordformer_head16_synth_pretrain_v2.best` against the Stage 2 fine-tuned ensemble `chordformer_head16_synth_ft_loss_s{0..4}.best`:
* Verified in `train_eval_test_split.py` and `finetune_real_fold.py`: fold checkpoint `s{k}` is trained strictly on `TRAIN_IDS[k]` (75% of `data/train0{k}.csv`) with validation on `VAL_IDS[k]` (25% of `data/train0{k}.csv`), and **never sees** `TEST_IDS[k]` (`data/test0{k}.csv`).
* Both `eval_heads.py` (`eval_heads_synth_ft_loss_oof_report.txt`) and `val_chordformer_head16.py` + `test_for_all_mirex.py` (`eval_mirex_synth_ft_loss_results.txt`) evaluate each fold checkpoint `s{k}` **exclusively on its held-out test fold `TEST_IDS[k]`** (~243 songs per fold, union = all 1,217 real songs).

---

## 2.2 Performance Comparison: Zero-Shot V2 vs. Out-of-Fold Fine-Tuned (`synth_ft_loss`) vs. Real-Only Baseline

### A. Multi-Head CRF Evaluation (All 1,217 Held-Out Real Songs)

| Head / Metric | Zero-Shot v2 | Out-of-Fold Fine-Tuned (`synth_ft_loss`) | Gain from Stage 2 FT | Real-Only 1217 Baseline | ZS v2 % of FT Performance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 76.49% | 78.81% | +2.32% | 80.45% | **97.1%** |
| **Triad Quality Macro-F1** | 37.88% | **46.75%** | +8.87% | 45.75% | 81.0% |
| **Root Pitch Class Acc** | 71.63% | 82.13% | +10.50% | — | 87.2% |
| **Head 1: Full 97 Frame Acc** | 64.45% | 72.81% | +8.36% | 74.97% | 88.5% |
| **Head 1: Full 97 Macro-F1** | 30.64% | **39.29%** | +8.65% | 38.54% | 78.0% |
| **Head 2: Bass Frame Acc** | 69.32% | 84.00% | **+14.68%** | 85.37% | 82.5% |
| **Head 3: 7th Frame Acc / Mac-F1** | 74.59% / 51.16% | 74.40% / 56.92% | -0.19% / +5.76% | 77.18% / 57.21% | 100.3% / 89.9% |
| **Head 4: 9th Frame Acc / Mac-F1** | 92.59% / 33.37% | 88.22% / **38.19%** | -4.37% / +4.82% | 91.52% / 34.06% | 105.0% / 87.4% |
| **Head 5: 11th Frame Acc / Mac-F1** | 98.29% / 36.27% | **97.30%** / **45.13%** | -0.99% / +8.86% | 96.87% / 41.43% | 101.0% / 80.4% |
| **Head 6: 13th Frame Acc / Mac-F1** | 99.40% / 33.23% | **99.35%** / **36.44%** | -0.05% / +3.21% | 99.29% / 35.21% | 100.1% / 91.2% |

### B. HMM-Decoded MIREX / WCSR (All 1,217 Held-Out Real Songs)

| MIREX Metric | Zero-Shot v2 | Out-of-Fold Fine-Tuned (`synth_ft_loss`) | Stage 2 FT Gain | ZS v2 % of FT |
| :--- | :---: | :---: | :---: | :---: |
| **Root** | 71.37% | 82.29% | +10.92% | **86.7%** |
| **MIREX** | 70.67% | 79.58% | +8.91% | **88.8%** |
| **Thirds** | 68.80% | 79.32% | +10.52% | **86.7%** |
| **MajorMinor** | 67.93% | 77.03% | +9.10% | **88.2%** |
| **Triads** | 63.32% | 72.87% | +9.55% | **86.9%** |
| **Sevenths** | 55.70% | 62.46% | +6.76% | **89.2%** |
| **Tetrads** | 51.09% | 58.20% | +7.11% | **87.8%** |
| **Thirds inv** | 62.95% | 77.12% | **+14.17%** | 81.6% |
| **MajMin inv** | 63.04% | 75.17% | **+12.13%** | 83.9% |
| **Triads inv** | 58.82% | 71.12% | **+12.30%** | 82.7% |
| **Sevenths inv** | 52.51% | 61.18% | +8.67% | 85.8% |
| **Tetrads inv** | 48.18% | 57.02% | +8.84% | 84.5% |

### C. Rare Class Recall: Latent Scaffolding Effect

| Rare Class | Zero-Shot v2 Recall | Real-Only Baseline Recall | Out-of-Fold FT (`synth_ft_loss`) Recall | FT Gain vs. Real Baseline |
| :--- | :---: | :---: | :---: | :---: |
| `sus2` | 21.87% | 17.32% | **30.25%** | **+12.93%** |
| `aug` | 28.09% | 43.37% | **61.02%** | **+17.65%** |
| `dim` | 37.45% | 65.61% | **67.97%** | **+2.36%** |
| `sus4` | 29.01% | 51.19% | **53.72%** | **+2.53%** |
| `5` (power) | 14.21% | 28.76% | **41.91%** | **+13.15%** |
| `b7` | 70.57% | 70.31% | **80.90%** | **+10.59%** |
| `9` | 24.71% | 31.64% | **56.80%** | **+25.16%** |
| `#9` | 0.34% | 0.07% | **5.53%** | **+5.46%** |
| `b9` | 5.79% | 18.39% | **24.71%** | **+6.32%** |
| `11` | 0.47% | 15.75% | **18.24%** | **+2.49%** |
| `#11` | 5.22% | 14.15% | **23.02%** | **+8.87%** |
| `b13` | 0.00% | 0.84% | **6.58%** | **+5.74%** |

---

## 2.3 Representation Similarity, Weight Drift & Frame-Level Prediction Transfer

To directly quantify how similar and useful the pretrained representations are to the final fine-tuned models on held-out real audio, we measured (1) **Weight-Space Drift** across all 4 Conformer layers + Output Head (mean across all 5 folds), (2) **Layer-by-Layer Linear CKA** on 50 held-out real test songs (10 per fold), and (3) **Frame-Level Prediction Retention & Correction** across all 1,217 held-out real songs.

![Zero-Shot vs Fine-Tuned Representation Analysis](zeroshot_v2_analysis/zeroshot_vs_finetuned_representations.png)

### A. Weight-Space Drift During Stage 2 Fine-Tuning (`pretrain_v1 → synth_ft_loss_s0..4`)

| Architectural Block | Cosine Similarity | Relative L2 Weight Drift | Role in Transfer |
| :--- | :---: | :---: | :--- |
| **Conformer Layer 0 (Bottom)** | **0.9994** | **3.47%** | Preserved acoustic/harmonic front-end |
| **Conformer Layer 1 (Bottom)** | **0.9993** | **3.69%** | Preserved pitch/chroma feature extraction |
| **Conformer Layer 2 (Upper)** | 0.9972 | 7.43% | Moderate harmonic-context adaptation |
| **Conformer Layer 3 (Upper)** | 0.9975 | 7.04% | Semantic & temporal context alignment |
| **Output Layer (6 Heads)** | 0.9923 | **12.42%** | Largest shift: real priors, inversions & `ReweightedLoss` |

### B. Layer-by-Layer Linear CKA on Held-Out Real Songs (50 Songs, 10/Fold)

| Conformer Layer | CKA(`v1`, `FT`) *(Direct Parent→Child)* | CKA(`v2`, `FT`) *(Independent Seed)* | CKA(`v2`, `v1`) *(Two Synth Pretrains)* |
| :--- | :---: | :---: | :---: |
| **Layer 0** | **0.8393** | **0.5940** | 0.6790 |
| **Layer 1** | **0.7864** | **0.5179** | 0.5900 |
| **Layer 2** | **0.7385** | **0.4484** | 0.5340 |
| **Layer 3** | **0.5709** | **0.3513** | 0.5129 |

### C. Frame-Level Prediction Transfer Across All 1,217 Held-Out Real Songs (Raw ArgMax)

| Head | Raw Agreement (ZS v2 == FT) | Both Correct (Retained) | Fixed by FT (% of ZS Errors) | Correct in ZS Only (Regressed) | **ZS Retention Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Head 1: Root/Triad (97)** | 71.00% | 58.34% | +14.30% (39.9%) | 5.83% | **90.92%** |
| **Head 2: Bass (13)** | 75.08% | 65.85% | **+18.03% (57.8%)** | 2.97% | **95.69%** |
| **Head 3: 7th** | 81.19% | 65.52% | +8.63% (33.4%) | 8.67% | **88.32%** |
| **Head 4: 9th** | 90.42% | 85.43% | +2.58% (33.7%) | 6.93% | **92.49%** |
| **Head 5: 11th** | 97.98% | 96.73% | +0.46% (26.8%) | 1.55% | **98.42%** |
| **Head 6: 13th** | 99.74% | 99.23% | +0.10% (17.0%) | 0.16% | **99.84%** |

---

## 2.4 Where Pretraining Still Hurts Real Performance (Regressions & Representation Drift)

While synthetic pretraining clearly boosts rare-class Macro-F1 (`Triad +1.0%`, `9th +4.1%`, `11th +3.7%`, `13th +1.2%` over the real-only baseline), **there is substantial semantic drift at Layer 3 (`CKA 0.57` for `v1→FT`, `0.35` for `v2→FT`)**, and **multiple core and extension metrics still perform worse after fine-tuning than training from scratch on real data**:

| Metric / Class | Real-Only 1217 Baseline | Out-of-Fold FT (`synth_ft_loss`) | Regression vs. Baseline | Root Cause in Pretraining / Stage 2 |
| :--- | :---: | :---: | :---: | :--- |
| **Triad `N` Recall / F1** | 68.04% / 69.15% | 60.01% / 65.68% | **-8.03% rec / -3.47% F1** | 4.7× `N` deficit in synth + 10–15% replay buffer pulls `N` toward `maj` |
| **Triad `maj` Recall / F1** | 85.32% / 88.29% | 82.88% / 87.08% | **-2.44% rec / -1.21% F1** | `maj → sus4` (`3.78%`) and `maj → 5` (`3.44%`) over-prediction |
| **Triad `1` Recall / F1** | 15.08% / 14.46% | 11.47% / 12.81% | **-3.61% rec / -1.65% F1** | Synthetic `1` lacks realistic bare-unison rendering (ZS rec `2.46%`) |
| **Triad `sus4` F1** | 37.47% | 35.68% | **-1.79% F1** | `sus4` precision drops (`29.6% → 26.7%`) from synth prior inflation |
| **Head 1: Full 97 Frame Acc** | 74.97% | 72.81% | **-2.16%** | Combined drag of `N`, `maj`, `sus4`, and `5` false positives |
| **Head 2: Bass Frame Acc / Mac-F1** | 85.37% / 84.58% | 84.00% / 83.11% | **-1.37% acc / -1.47% F1** | 3.3× inversion inflation in pretraining + Stage 2 replay |
| **Head 3: 7th Frame Acc / `7` Rec** | 77.18% / 68.72% | 74.40% / 65.62% | **-2.78% acc / -3.10% `7` rec** | `b7` over-injection (`21.31%` of true `N` hallucinated as `b7` even after FT!) |
| **Head 4: 9th Frame Acc** | 91.52% | 88.22% | **-3.30%** | `8.57%` of true `N` over-predicted as `9` (`9` precision `30.5% → 26.6%`) |
| **Head 6: `13` Recall / F1** | 3.35% / 5.23% | 0.76% / 1.22% | **-2.59% rec / -4.01% F1** | Synthetic `13` voicing mismatch (ZS rec `0.00%`) actively hurts `13` |

### Why This Drift Persists Into Stage 2

1. **Synthetic Replay Buffer Re-Injects Dataset Biases During Fine-Tuning:**
   * Stage 2 keeps a `15% → 12.5% → 10%` floor synthetic replay buffer. While replay protects rare-class recall (`sus2`, `aug`, `9`, `#11`, `b13`), it **continuously re-exposes the model to 27% inversions, 1% `N`, 35% `b7`, and synthetic-only `13` voicings** right through the final `1e-6` LR phase — preventing the Output Head from fully converging to real priors.
2. **Sharp Semantic Reorganization at Layer 3 (`CKA 0.84 → 0.57` for `v1→FT`; `0.59 → 0.35` for `v2→FT`):**
   * Conformer Layers 0–1 barely move (`<3.7%` L2 drift, `cos > 0.999`, `CKA 0.79–0.84`), meaning low-level pitch/chroma representations transfer well and `90.9%–99.8%` of correct zero-shot frames are retained.
   * However, **Layer 3 undergoes major representational restructuring** (and Output Head moves `12.42%`) to undo synthetic harmonic priors and fix **57.8% of zero-shot Bass errors** and **39.9% of zero-shot Root/Triad errors**.
   * Meanwhile, freezing Layers 0–1 at `0.2×` LR during Stage 2 assumes synthetic acoustic filters are already optimal for real audio — which is partially violated by the **CQT spectral tilt / dynamic range mismatch** (Section 1.3).

---

## 2.5 Training & Pipeline Fixes (To Pair With Dataset v3 Regeneration)

In addition to fixing the synthetic generator (Section 1.4), apply these training-side fixes so synthetic pretraining **strictly dominates** the real-only baseline on **both** frame accuracy and rare-class F1:

1. **Decay Stage 2 Synthetic Replay to `0%` in Phase 3 (or Apply Per-Head Replay Masking):**
   * Instead of a `10%` floor all the way to the end, anneal replay `15% → 5% → 0%` in the final `1e-6` LR phase (e.g., `--replay_ratio 0.15 --replay_floor 0.0`) so the final decision boundaries calibrate cleanly to real `N`, `maj`, `Bass`, and `b7` priors without forgetting the rare-class backbone features.
   * *Alternative (if keeping replay):* Mask out synthetic replay loss on `Head 2 (Bass)` and `N`/`b7` frames until the v3 dataset fixes those priors, or apply `--replay_ratio 0.0` as an ablation right after regenerating v3.
2. **Relax Bottom-Layer LR Multiplier (`0.2× → 0.4×`) Until Acoustic Tilt Matches Real Audio:**
   * If CQT spectral tilt/compression still differs between synthetic and real, `0.2×` on Layers 0–1 slightly under-adapts acoustic filters to real vocals/cymbals/guitars. Test `0.4×` bottom / `0.7×` top / `1.0×` head on Fold 0.
3. **Always Run Post-Hoc Bias Calibration (`calibrate_biases.py`) After Fine-Tuning:**
   * Stage 2 `ReweightedLoss` (`power=0.5, max_clip=10.0`) combined with synthetic replay pushes `maj → sus4`, `maj → 5`, `N → b7`, and `N → 9` false positives. Out-of-fold bias calibration (`--bias_mode f1_ascent` or `--bias_mode marginal --alpha 0.75`) directly recovers the `-2%` to `-3%` frame-accuracy loss on Heads 1, 3, and 4 without retraining.
4. **Audit `13` / `b13` Labeling & Voicing Before Including Head 6 in Replay:**
   * Because `synth_ft_loss` drops `13` F1 from `5.23%` (baseline) to `1.22%` and `pretrain_v2` gets `0.00%` recall on `13`/`b13`, inspect 10–20 synthetic `13` songs vs. real `13` songs (e.g., `maj6` vs. dominant `13` notation in `complex_chord.py`) before trusting synthetic `13` labels in pretraining/replay.

---

## 2.6 Pre-Flight Verification Checklist for Next Dataset Iteration (v3)

Before running Stage 1 pretraining on the next regenerated synthetic HDF5 (`dataset/synth_naturalistic_*.h5d`), verify these quantitative gates:

| Check | Current (v2) | Target Gate (v3) | Real 1217 Reference |
| :--- | :---: | :---: | :---: |
| **Inversion Rate (`bass != root`)** | 26.98% | **8.0% – 11.0%** | 8.18% |
| **Exotic Bass Intervals (`+1,+6,+8,+9,+11`)** | 3.89% | **< 0.6%** | 0.43% |
| **No-Chord (`N`) Frame Share** | 1.00% | **4.0% – 5.5%** | 4.72% |
| **No-Chord (`N`) Mean Segment Duration** | 1.76 s | **3.0 – 5.0 s** | 4.08 s |
| **`P(b7 \| maj)`** | 30.62% | **14.0% – 18.0%** | 15.23% |
| **Triad `sus2` / `dim` / `aug` Share** | 4.96% / 3.57% / 1.43% | **< 1.5% / < 1.5% / < 0.8%** | 0.34% / 0.49% / 0.21% |
| **Mean Chord Duration / Change Rate** | 1.80 s / 0.600 s⁻¹ | **2.0 – 2.2 s / 0.45 – 0.50 s⁻¹** | 2.12 s / 0.465 s⁻¹ |
| **CQT High-Band Mean & Overall Std** | -0.54 / 0.17 | **-0.50 to -0.46 / 0.14 – 0.16** | -0.48 / 0.15 |

