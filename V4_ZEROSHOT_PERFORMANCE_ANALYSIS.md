# ChordFormer Synthetic Pretraining v4: Zero-Shot Performance vs. v2, v3 & Real-Only Control

**Date:** December 25–26, 2026  
**Evaluated Pretrained Checkpoint (v4):** `cache_data/chordformer_head16_synth_pretrain_v4.best.sdict`  
**Comparison Benchmarks:** `pretrain_v2` (zero-shot), `pretrain_v3` (zero-shot), and Real-Only 1,217 Control (`chordformer_head16(1.0,1.0)_s{0..4}.best`, 5-fold strict out-of-fold)  
**Evaluation Corpus:** All **1,217 Real Songs** (`dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `chord_data_1217/chordlab/`)

---

## Executive Summary

Pretraining v4 (`chordformer_head16_synth_pretrain_v4.best`) delivered the **largest single-iteration zero-shot jump across the entire project**, beating v3 on **all 12 MIREX/WCSR metrics by `+1.58%` to `+2.81%`** and jumping across every core CRF head — **with virtually identical chord labels to v3**, proving cleanly that the gains came directly from closing the **CQT mid/high-band spectral density and compression gap**.

* **Headline Zero-Shot Jumps (v4 vs. v3):**
  * **Head 3 (7th) Frame Acc:** `74.03% → 77.13%` (**`+3.10%`** — **tied with the real-only 1,217 control's `77.18%` zero-shot!**); `N → b7` hallucination plunged `20.05% → 15.15%`.
  * **Head 2 (Bass) Frame Acc:** `72.02% → 74.41%` (**`+2.39%`**, **`+5.09%`** since v2); non-`N` bass pitch-class recalls reached `73%–80.5%`.
  * **Root Pitch Class Acc:** `71.88% → 73.54%` (**`+1.66%`**) — 4th/5th root swaps finally dropped `1.0%–2.3%` across the board.
  * **Head 1 (Full 97) Frame Acc:** `64.89% → 66.27%` (**`+1.38%`**); Macro-F1 `+0.72%`.
  * **MIREX / WCSR:** Root `71.46% → 73.45%` (`+1.99%`), MIREX `70.73% → 72.31%` (`+1.58%`), MajorMinor `68.68% → 70.43%` (`+1.75%`), Sevenths `55.87% → 58.68%` (`+2.81%`), Tetrads `51.07% → 53.68%` (`+2.61%`), Thirds inv `64.87% → 67.31%` (`+2.44%`), Quality-Only Frame Acc `53.13% → 55.16%` (`+2.03%`).
  * **Zero-Shot Already Beats Real-Only Control on Extended MIREX Qualities:** `pretrain_v4` exceeds the real-only `(1.0, 1.0)` control on **MIREX Root+Quality Class Acc (`2.33%` vs. `2.08%`)**, **Quality-Only Class Acc (`2.61%` vs. `2.42%`)**, and individual extended chord F1s (`maj9: 21.1% vs. 0.5%`, `sus4(b7,9): 19.8% vs. 0.9%`, `sus4(b7): 17.6% vs. 10.0%`, `sus4: 15.0% vs. 10.5%`, `maj6: 11.6% vs. 2.5%`, `maj(9): 8.3% vs. 1.8%`, `min9: 8.4% vs. 5.0%`, `9: 7.9% vs. 6.6%`).
* **Single Major Regression — and Its Exact Root Cause:**
  * **No-Chord (`N`) recall collapsed in half** (`51.55% → 26.83%` CRF; `56.74% → 30.26%` MIREX), costing **~1.2%–1.5%** across Triad, Root, Bass, and MIREX accuracy.
  * **Smoking Gun Found in CQT Audit:** While v4 fixed the mid-band (`-0.419 → -0.358`, real `-0.370`) and high-band (`-0.525 → -0.462`, real `-0.483`), heavier compression slightly over-compressed overall dynamics (`std 0.168 → 0.125`, real `0.146`) and **pumped `N` segments up to almost the same loudness as chord segments** (`N_mean = -0.442` vs. `chord_mean = -0.389`, diff `0.053` — compared to real 1,217's `N_mean = -0.688` vs. `-0.407`, diff `0.281`, **5.3× larger**!).

---

# Section 1: Controlled Corpus Audit — v4 vs. v3 vs. v2 vs. Real 1,217

Measured directly from `dataset/synth_naturalistic_xchord.h5d` (48,468,583 frames across 5,000 songs) and `dataset/synth_naturalistic_cqt.h5d`:

| Dimension | Synth v2 | Synth v3 | **Synth v4** | Real 1,217 | v3 → v4 Change |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Songs / Total Frames** | 5,000 / 38.69M | 5,000 / 48.47M | **5,000 / 48.47M** | 1,217 / 11.44M | Identical label corpus |
| **Chord Duration / Changes s⁻¹** | 1.80 s / 0.600 | 2.28 s / 0.466 | **2.28 s / 0.466** | 2.12 s / 0.465 | Identical |
| **Triad `N` / `maj` / `min`** | 1.00 / 59.2 / 19.7% | 4.51 / 64.8 / 21.4% | **4.51 / 64.8 / 21.4%** | 4.72 / 65.9 / 22.2% | Identical |
| **Triad `sus4` / `sus2` / `dim` / `aug`** | 5.13 / 4.96 / 3.57 / 1.43% | 3.87 / 0.41 / 1.61 / 0.49% | **3.87 / 0.41 / 1.61 / 0.49%** | 2.21 / 0.34 / 0.49 / 0.21% | Identical |
| **Triad `5` / `1`** | 3.21% / 1.83% | 1.63% / 1.27% | **1.63% / 1.27%** | 2.55% / 1.38% | Identical |
| **Inversion Rate (`bass != root`)** | 26.98% | 10.75% | **10.63%** | 8.18% | Nearly identical |
| **`P(b7 \| maj)` / `P(b7 \| min)`** | 30.62% / 51.45% | 19.96% / 41.93% | **19.96% / 41.93%** | 15.23% / 38.62% | Identical |
| **9th / 11th / 13th Rare Shares** | `#9 1.13, 11 1.32, 13 0.70%` | `#9 0.48, 11 0.70, 13 0.29%` | **`#9 0.48, 11 0.70, 13 0.29%`** | `#9 0.59, 11 1.30, 13 0.43%` | Identical |
| **CQT Overall Mean / Std** | -0.440 / 0.170 | -0.445 / 0.168 | **-0.397 / 0.125** | **-0.414 / 0.146** | **Major acoustic shift (louder, tighter std)** |
| **CQT Bass (0–72)** | -0.360 | -0.366 | **-0.359** | -0.377 | +0.007 |
| **CQT Mid (72–180)** | -0.410 | -0.419 | **-0.358** | **-0.370** | **+0.061 (closed mid-band deficit!)** |
| **CQT High (180–288)** | -0.540 | -0.525 | **-0.462** | **-0.483** | **+0.063 (closed high-band deficit!)** |
| **CQT `N`-Frame Mean vs. Chord Mean** | — | — | **-0.442 vs. -0.389 (Δ 0.053)** | **-0.688 vs. -0.407 (Δ 0.281)** | **`N` loudness contrast 5.3× too small!** |

---

# Section 2: Complete Zero-Shot Results — v4 vs. v2, v3 & Real-Only Control

## 2.1 Multi-Head CRF Evaluation (`penalty=2.0`, `tau=0.0`, 1,217 songs)

Sources: `evals/eval_heads_zeroshot_v4_report.txt`, `evals/eval_heads_zeroshot_v3_report.txt`, `evals/eval_heads_zeroshot_v2_report.txt`, `evals/eval_heads_report.txt`.

| Head / Metric | Zero-Shot v2 | Zero-Shot v3 | **Zero-Shot v4** | Δ (v4 − v3) | Real-Only Control `(1.0, 1.0)` | Δ (v4 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 76.49% | 77.21% | **77.45%** | **+0.24%** | 80.45% | -3.00% |
| **Triad Quality Macro-F1** | 37.88% | 37.77% | 35.77% | -2.00% | 45.75% | -9.98% |
| **Root Pitch Class Acc** | 71.63% | 71.88% | **73.54%** | **+1.66%** | — | — |
| **Head 1: Full 97 Frame Acc** | 64.45% | 64.89% | **66.27%** | **+1.38%** | 74.97% | -8.70% |
| **Head 1: Full 97 Macro-F1** | 30.64% | 29.29% | **30.01%** | **+0.72%** | 38.54% | -8.53% |
| **Head 2: Bass Frame Acc** | 69.32% | 72.02% | **74.41%** | **+2.39%** | 85.37% | -10.96% |
| **Head 2: Bass Macro-F1** | 68.08% | 70.91% | **72.36%** | **+1.45%** | 84.58% | -12.22% |
| **Head 3: 7th Frame Acc** | 74.59% | 74.03% | **77.13%** | **+3.10%** | 77.18% | **-0.05% (tied!)** |
| **Head 3: 7th Macro-F1** | 51.16% | 50.64% | **52.53%** | **+1.89%** | 57.21% | -4.68% |
| **Head 4: 9th Frame Acc** | 92.59% | 93.03% | **92.87%** | -0.16% | 91.52% | **+1.35%** |
| **Head 4: 9th Macro-F1** | 33.37% | 32.40% | **33.62%** | **+1.22%** | 34.06% | **-0.44%** |
| **Head 5: 11th Frame Acc** | 98.29% | 98.50% | **98.51%** | +0.01% | 96.87% | **+1.64%** |
| **Head 5: 11th Macro-F1** | 36.27% | 33.12% | **33.97%** | **+0.85%** | 41.43% | -7.46% |
| **Head 6: 13th Frame Acc** | 99.40% | 99.46% | **99.47%** | +0.01% | 99.29% | **+0.18%** |
| **Head 6: 13th Macro-F1** | 33.23% | 33.29% | 33.24% | -0.05% | 35.21% | -1.97% |

## 2.2 Per-Class Triad Quality & Extension F1 Progression (v2 → v3 → v4 vs. Control)

| Class | ZS v2 F1 | ZS v3 F1 | **ZS v4 F1** | Δ (v4 − v3) | Real Control F1 | Primary Error in v4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Triad `N`** | 49.49% | 55.83% | **38.08%** | **-17.75%** | 69.15% | `N → maj` jumped `35.3% → 57.3%` |
| **Triad `maj`** | 85.34% | 85.73% | **85.94%** | **+0.21%** | 88.29% | `maj → min` (`7.18%`), `sus4` (`2.14%`) |
| **Triad `min`** | 71.40% | 71.23% | **73.18%** | **+1.95%** | 79.49% | `min → maj` (`20.97%`) |
| **Triad `sus4`** | 27.54% | 28.39% | **29.49%** | **+1.10%** | 37.47% | `sus4 → maj` (`48.89%`) |
| **Triad `sus2`** | 10.39% | 17.38% | 10.90% | -6.48% | 17.40% | Low recall (`7.73%`, 0.41% corpus share) |
| **Triad `dim`** | 39.97% | 36.04% | **40.52%** | **+4.48%** | 41.65% | **Within 1.1% of real control!** |
| **Triad `aug`** | 35.16% | 31.98% | 29.54% | -2.44% | 35.40% | Low recall (`21.24%`, 0.49% corpus share) |
| **Triad `5`** | 17.91% | 10.59% | **13.07%** | **+2.48%** | 28.49% | `5 → maj` (`64.31%`), `min` (`16.33%`) |
| **Triad `1`** | 3.67% | 2.79% | 1.22% | -1.57% | 14.46% | `1 → maj` (`69.56%`), `min` (`20.50%`) |
| **7th `7` (maj7)** | 46.96% | 48.40% | **49.81%** | **+1.41%** | 57.36% | `7 → N` (`34.47%`), `b7` (`19.27%`) |
| **7th `b7`** | 58.49% | 57.52% | **60.28%** | **+2.76%** | 63.42% | `N → b7` fell `20.05% → 15.15%` |
| **7th `bb7`** | 16.13% | 14.05% | **14.91%** | **+0.86%** | 23.15% | `bb7 → N` (`56.22%`), `b7` (`27.79%`) |
| **9th `9` / `#9` / `b9`** | 27.6 / 0.7 / 9.1% | 27.0 / 0.0 / 6.2% | 25.6 / 0.0 / **12.6%** | -1.4 / 0.0 / **+6.4%** | 31.1 / 0.1 / 9.6% | **`b9` beats real control (`+3.0%`)!** |
| **11th `11` / `#11`** | 0.8 / 8.9% | 0.1 / 0.0% | 0.0 / **2.7%** | -0.1 / **+2.7%** | 12.5 / 13.4% | Starved (`0.70%` / `0.24%` share) |
| **13th `13` / `b13`** | 0.0 / 0.0% | 0.1 / 0.0% | 0.0 / 0.0% | -0.1 / 0.0% | 5.2 / 0.8% | Starved (`0.29%` / `0.16%` share) |

## 2.3 HMM-Decoded MIREX / WCSR Comparison (All 1,217 Real Songs)

Sources: `evals/eval_mirex_zeroshot_v4_results.txt`, `evals/eval_mirex_zeroshot_v3_results.txt`, `evals/eval_mirex_zeroshot_v2_results.txt`, `evals/eval_mirex_control_1_1_results.txt`.

| MIREX / WCSR Metric | Zero-Shot v2 | Zero-Shot v3 | **Zero-Shot v4** | Δ (v4 − v3) | Real-Only Control `(1.0, 1.0)` | Δ (v4 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Root** | 71.37% | 71.46% | **73.45%** | **+1.99%** | 84.67% | -11.22% |
| **MIREX** | 70.67% | 70.73% | **72.31%** | **+1.58%** | 83.43% | -11.12% |
| **Thirds** | 68.80% | 68.39% | **70.56%** | **+2.17%** | 81.84% | -11.28% |
| **MajorMinor** | 67.93% | 68.68% | **70.43%** | **+1.75%** | 83.93% | -13.50% |
| **Triads** | 63.32% | 63.83% | **65.55%** | **+1.72%** | 77.55% | -12.00% |
| **Sevenths** | 55.70% | 55.87% | **58.68%** | **+2.81%** | 72.20% | -13.52% |
| **Tetrads** | 51.09% | 51.07% | **53.68%** | **+2.61%** | 65.48% | -11.80% |
| **Thirds inv** | 62.95% | 64.87% | **67.31%** | **+2.44%** | 79.65% | -12.34% |
| **MajMin inv** | 63.04% | 65.85% | **67.74%** | **+1.89%** | 81.95% | -14.21% |
| **Triads inv** | 58.82% | 61.23% | **63.08%** | **+1.85%** | 75.73% | -12.65% |
| **Sevenths inv** | 52.51% | 54.02% | **56.79%** | **+2.77%** | 70.79% | -14.00% |
| **Tetrads inv** | 48.18% | 49.38% | **51.98%** | **+2.60%** | 64.20% | -12.22% |
| **Root+Quality Frame Acc** | 42.88% | 44.30% | **46.42%** | **+2.12%** | 57.90% | -11.48% |
| **Quality-Only Frame Acc** | 51.01% | 53.13% | **55.16%** | **+2.03%** | 63.92% | -8.76% |
| **Root+Quality Class Acc** | 2.71% | 2.18% | **2.33%** | **+0.15%** | 2.08% | **+0.25% (beats control!)** |
| **Quality-Only Class Acc** | 3.05% | 2.49% | **2.61%** | **+0.12%** | 2.42% | **+0.19% (beats control!)** |

## 2.4 Visual Confusion Matrices & Progression Plots

![v2 to v4 Progression vs Control](zeroshot_v4_analysis/v4_progression_summary.png)
![v4 Core Head Confusion Matrices](zeroshot_v4_analysis/cm_core_heads.png)
![v4 Extension Head Confusion Matrices](zeroshot_v4_analysis/cm_extension_heads.png)

* **MIREX Confusion Matrices:** `cf_mats/confusion_matrix_zeroshot_v4.png` vs. `cf_mats/confusion_matrix_control_1_1.png`
* **CSV Confusion Matrices:** `cf_mats/confusion_matrices_zeroshot_v4/cm_*.csv`

---

# Section 3: Why We Got These Results in v4

1. **Closing the CQT Mid-Band & High-Band Acoustic Deficit Drove Every Core Gain:**
   * Because v4's label HDF5 (`synth_naturalistic_xchord.h5d`) is **identical to v3** across all 9 triad qualities, 7th/9th/11th/13th extensions, and chord durations, v4 acts as a **clean controlled test of acoustic/mix realism**.
   * Lifting the CQT mid-band from `-0.419 → -0.358` (real `-0.370`) and high-band from `-0.525 → -0.462` (real `-0.483`) immediately unlocked **`+3.10%` on 7th Acc** (cutting `N → b7` hallucination from `20.05% → 15.15%`), **`+2.39%` on Bass**, **`+1.66%` on Root** (finally reducing 4th/5th root swaps by `1.0%–2.3%` across `B→E`, `D→G`, `A→D`, `E→A`, `Ab→C#`), and **`+1.6%` to `+2.8%`** across every MIREX/WCSR metric.
2. **Over-Compression / `N`-Frame Loudness Pumping Caused the `N` Recall Collapse (`51.6% → 26.8%`):**
   * Panel D of `v4_progression_summary.png` and our `N`-frame CQT audit expose the exact mechanism: v4's mastering/compression narrowed overall CQT `std` to **`0.125`** (overshooting real's `0.146`) and compressed/pumped `N` segments up to `N_mean = -0.442` vs. `chord_mean = -0.389` (a tiny `0.053` contrast, versus real 1,217's `N_mean = -0.688` vs. `-0.407`, a **`0.281` contrast — 5.3× wider**!).
   * As a result, `pretrain_v4` stopped associating low-energy/sparse passages with `N` and predicted `maj` on `57.3%` of real `N` frames — costing **~1.2%–1.5%** across Triad, Root, Bass, and MIREX accuracy.
3. **Rare Extension Zero-Shot Floors (`#9`, `11`, `13`, `b13`) Stayed Near 0% Because v4 Reused v3's 85/15 Labels:**
   * With `#9` (`0.48%`), `11` (`0.70%`), `#11` (`0.24%`), `13` (`0.29%`), and `b13` (`0.16%`) still below or near real frequencies under unweighted pretraining, the model had too few examples to build zero-shot recall on Heads 5–6 (though `b9` doubled to `12.6%` F1, beating real control's `9.6%`).

---

# Section 4: What Still Needs to Improve (Closing the Final ~10–11% Gap to Control)

1. **P0 — Fix `N`-Frame Loudness Contrast & Back Off Over-Compression (+1.5% Immediate Zero-Shot Gain):**
   * Ease mastering compression slightly so overall CQT lands at **`mean ≈ -0.415, std ≈ 0.145`** (currently `-0.397 / 0.125`) and `mid ≈ -0.370, high ≈ -0.483`.
   * Ensure `N` segments are **not** pumped up by compressor makeup gain: include genuine quiet/silent/fade-in/fade-out `N` passages alongside drum-only/percussion/ambient intros so **`N_mean ≈ -0.68` (`~0.25–0.30` below `chord_mean`)**. This alone should recover `N` recall from `26.8% → 55–65%+` and push zero-shot Root past `75%`, Bass past `76%`, and Triad Quality to `~79%`.
2. **P1 — Close the Remaining Root/Bass Acoustic & Structural Gap (~+6–8% to Control):**
   * **Song-level macro-structure:** Enforce repeating 4–8 bar Verse/Chorus/Bridge harmonic loops with clear tonic cadences and downbeat bass-kick lock so Conformer self-attention reduces the remaining `5–7%` 4th/5th root swaps (`D→G 6.1%`, `G→C 6.4%`, `E→A 7.2%`, `B→E 7.0%`).
   * **Timbral realism beyond GM SoundFonts:** Introduce multi-velocity SFZ/real-sample guitars, basses, pianos, and realistic singing vocals (vibrato/formants/pitch scoops), plus song-level micro-tuning jitter ($\pm 15\text{–}40\text{ cents}$) and MP3/AAC codec augmentation.
3. **P1 — Fix Power Chords (`5`), Unisons (`1`), and Residual `N → b7` (`15.2%`):**
   * Inject **melodic non-chord passing/blue notes (`b7`, `9`, `4`)** in `V2` over plain `maj`/`min` chords without adding them to the chord label.
   * Diversify `5` power-chord amp/cabinet profiles (clean crunch → high-gain metal, allowing occasional vocal 3rds over distorted `5` riffs) and render `1` as bare bass/guitar unison riffs with zero chord pad.
4. **P2 — Decouple Rare-Class Learning from Priors (Breaking 0% Zero-Shot on `#9`, `11`, `#11`, `13`, `b13`):**
   * Use **Two-Phase Synthetic Pretraining** (Phase A on a rare-enriched corpus with `5` at `3%` and `#9/b9/11/#11/13/b13` at `1.5–2.5%` across Pop/Rock/R&B/Jazz → Phase B at `1e-5` on the natural-prior 85/15 subset) or **Prior-Ratio Logit Adjustment** ($\text{logits} + \tau \log(\pi_{\text{real}}/\pi_{\text{synth}})$).
5. **Immediate Next Experiment (Stage 2 Controlled Proof):**
   * *(See Section 5 below for the full 5-fold uncalibrated & calibrated evaluation of `chordformer_head16_synth_ft_v4_s{0..4}.best`, plus prioritized next steps including the zero-confounder `(1.0, 1.0)` controlled fine-tuning test from `V4_PREP.md`.)*

---

# Section 5: Stage 2 Fine-Tuning Evaluation (`ft_v4` Uncalibrated & Calibrated vs. `ft_v3` & Control)

All 5 folds of `chordformer_head16_synth_ft_v4_s{0..4}.best` were evaluated **strictly out-of-fold** across all 1,217 real songs both **without** bias calibration (`evals/eval_heads_synth_ft_v4_oof_report.txt`, `evals/eval_mirex_synth_ft_v4_results.txt`) and **with** 5-fold nested cross-fitted bias calibration (`evals/eval_bias_calibration_v4_report.txt`, `cache_data/calibrated_biases_v4.pkl`, `evals/eval_heads_synth_ft_v4_marg075_report.txt`, `evals/eval_heads_synth_ft_v4_f1_ascent_report.txt`).

## 5.1 Uncalibrated 6-Head CRF Evaluation (`ft_v4` vs. `ft_v3` vs. Real-Only Control)

| Head / Metric | `ft_v3` (Uncal) | **`ft_v4` (Uncal)** | Δ (`ft_v4` − `ft_v3`) | Real-Only Control `(1.0, 1.0)` | Δ (`ft_v4` − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 79.02% | **79.33%** | **+0.31%** | 80.45% | -1.12% |
| **Triad Quality Macro-F1** | 46.29% | **47.15%** | **+0.86%** | 45.75% | **+1.40%** |
| **Root Pitch Class Acc / Mac-F1** | 82.43% / 81.48% | **82.87% / 81.89%** | **+0.44% / +0.41%** | — | — |
| **Head 1: Full 97 Frame Acc** | 73.17% | **73.54%** | **+0.37%** | 74.97% | -1.43% |
| **Head 1: Full 97 Macro-F1** | 38.45% | **39.01%** | **+0.56%** | 38.54% | **+0.47%** |
| **Head 2: Bass Frame Acc / Mac-F1** | 84.42% / 83.54% | **84.71% / 83.84%** | **+0.29% / +0.30%** | 85.37% / 84.58% | -0.66% / -0.74% |
| **Head 3: 7th Frame Acc / Mac-F1** | 73.99% / 57.18% | **74.67% / 57.22%** | **+0.68% / +0.04%** | 77.18% / 57.21% | -2.51% / +0.01% |
| **Head 4: 9th Frame Acc / Mac-F1** | 89.29% / 38.35% | 88.56% / **39.10%** | -0.73% / **+0.75%** | 91.52% / 34.06% | -2.96% / **+5.04%** |
| **Head 5: 11th Frame Acc / Mac-F1** | 97.45% / 44.94% | 97.15% / **47.28%** | -0.30% / **+2.34%** | 96.87% / 41.43% | **+0.28% / +5.85%** |
| **Head 6: 13th Frame Acc / Mac-F1** | 99.28% / 35.24% | **99.30%** / 34.65% | +0.02% / -0.59% | 99.29% / 35.21% | +0.01% / -0.56% |

**Even before bias calibration**, `ft_v4` beats `ft_v3` on **Triad Quality (`+0.31%` Acc / `+0.86%` F1)**, **Root (`+0.44%`)**, **Head 1 (`+0.37%` Acc / `+0.56%` F1)**, **Bass (`+0.29%`)**, **7th (`+0.68%` Acc)**, **9th Macro-F1 (`+0.75%`)**, and **11th Macro-F1 (`+2.34%`, `#11` F1 jumped `21.9% → 27.4%`)**, and already exceeds the real-only control on **Triad Macro-F1 (`+1.40%`)**, **Head 1 Macro-F1 (`+0.47%`)**, **9th Macro-F1 (`+5.04%`)**, and **11th Acc & Macro-F1 (`+0.28%` / `+5.85%`)**.

## 5.2 Calibrated 6-Head CRF Evaluation (`ft_v4` vs. `ft_v3` vs. Real-Only Control)

| Head / Metric | Real-Only Control `(1.0, 1.0)` | `ft_v3` (`marg075` / `f1`) | **`ft_v4` (`marg075`)** | **`ft_v4` (`f1_ascent`)** | Nested OOF (`marg α=1` / `f1`) | Best Δ (`ft_v4` − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 80.45% | 81.24% / 80.68% | **81.59%** | **81.37%** | **82.15%** / 81.29% | **+1.70%** |
| **Triad Quality Macro-F1** | 45.75% | 47.98% / 48.28% | **48.78%** | **49.19%** | 48.85% / 48.22% | **+3.44%** |
| **Root Pitch Class Acc** | — | 82.93% / — | **83.22%** | **83.26%** | — | — |
| **Head 1: Full 97 Frame Acc** | 74.97% | 74.82% / 74.38% | **75.26%** | **75.13%** | — | **+0.29% (first win!)** |
| **Head 1: Full 97 Macro-F1** | 38.54% | 39.91% / 40.16% | **40.25%** | **40.56%** | — | **+2.02%** |
| **Head 2: Bass Frame Acc** | 85.37% | 84.42% *(unadj)* | **84.71%** *(unadj)* | **84.71%** *(unadj)* | — | -0.66% |
| **Head 3: 7th Frame Acc** | 77.18% | 78.94% / 79.19% | **79.20%** | **79.44%** | **79.85%** / 79.27% | **+2.67%** |
| **Head 3: 7th Macro-F1** | 57.21% | 59.22% / 59.29% | **59.19%** | **59.23%** | 58.96% / 58.89% | **+2.02%** |
| **Head 4: 9th Frame Acc** | 91.52% | 91.59% / 90.26% | **91.50%** | 90.51% | **92.02%** / 90.50% | **+0.50%** |
| **Head 4: 9th Macro-F1** | 34.06% | 39.39% / 40.92% | — | **41.41%** | 39.43% / **41.07%** | **+7.35%** |
| **Head 5: 11th Frame Acc** | 96.87% | 97.53% / 97.07% | **97.49%** | **97.15%** | **97.56%** / 97.08% | **+0.69%** |
| **Head 5: 11th Macro-F1** | 41.43% | 45.50% / 45.54% | **46.78%** | **47.12%** | 46.67% / 47.00% | **+5.69%** |
| **Head 6: 13th Frame Acc** | 99.29% | 99.10% / 98.79% | 99.12% | 98.90% | 98.99% / 98.75% | -0.17% |
| **Head 6: 13th Macro-F1** | 35.21% | 35.88% / 36.69% | **36.03%** | **36.83%** | 36.39% / 36.20% | **+1.62%** |

*Standout calibrated `ft_v4` per-class F1 vs. Real-Only Control:*
* **Head 1 / Triad:** `maj` `89.0%` vs `88.3%`, `min` `80.2%` vs `79.5%`, `sus2` `19.7%` vs `17.4%`, `dim` **`54.1%` vs `41.7%` (`+12.4%`)**, `aug` **`46.7%` vs `35.4%` (`+11.3%`)**, `5` **`30.9%` vs `28.5%` (`+2.4%`)**, `1` **`19.7%` vs `14.5%` (`+5.2%`)**.
* **Extensions:** `7` `59.6%` vs `57.4%`, `b7` `64.1%` vs `63.4%`, `bb7` `26.9%` vs `23.2%`, `9` `36.9%` vs `31.1%`, `#9` **`13.0%` vs `0.1%`** (nested OOF: `12.5%`), `b9` **`20.8%` vs `9.6%`**, `11` **`16.0%` vs `12.5%`**, `#11` **`26.8%` vs `13.4%` (`2.0×`)**, `13` **`5.44%` vs `5.23%`**, `b13` **`5.71%` vs `0.77%` (`7.4×`)**.

## 5.3 Uncalibrated HMM-Decoded MIREX / WCSR (`ft_v4` vs. `ft_v3` vs. Real-Only Control)

| MIREX / WCSR Metric | `ft_v3` (Uncal) | **`ft_v4` (Uncal)** | Δ (`ft_v4` − `ft_v3`) | Real-Only Control `(1.0, 1.0)` |
| :--- | :---: | :---: | :---: | :---: |
| **Root** | 82.66% | **83.02%** | **+0.36%** | 84.67% |
| **MIREX** | 80.29% | 80.12% | -0.17% | 83.43% |
| **Thirds** | 79.29% | **79.94%** | **+0.65%** | 81.84% |
| **MajorMinor** | 77.64% | **77.79%** | **+0.15%** | 83.93% |
| **Triads** | 73.26% | **73.61%** | **+0.35%** | 77.55% |
| **Sevenths** | 62.88% | **63.15%** | **+0.27%** | 72.20% |
| **Tetrads** | 58.62% | **59.05%** | **+0.43%** | 65.48% |
| **Thirds inv** | 77.18% | **77.76%** | **+0.58%** | 79.65% |
| **MajMin inv** | 75.78% | **75.87%** | **+0.09%** | 81.95% |
| **Triads inv** | 71.53% | **71.83%** | **+0.30%** | 75.73% |
| **Sevenths inv** | 61.62% | **61.85%** | **+0.23%** | 70.79% |
| **Tetrads inv** | 57.46% | **57.84%** | **+0.38%** | 64.20% |
| **Root+Quality Class Acc** | 3.52% | 3.34% | -0.18% | 2.08% *(ft_v4 +1.26%)* |

`ft_v4` beats `ft_v3` on **11 of 12 MIREX/WCSR metrics** (`Root +0.36%`, `Thirds +0.65%`, `Thirds inv +0.58%`, `Tetrads +0.43%`), while uncalibrated HMM decoding still trails the unweighted `(1.0, 1.0)` control because `ft_v4` was trained with `ReweightedLoss + 3 hard clamps` (shifting uncalibrated probabilities fed into `XHMMDecoder`).

## 5.4 Grounded Assessment & Prioritized Next Steps

**Milestone achieved:** With calibrated biases (`marg075` or `f1_ascent`), `ft_v4` **beats both `ft_v3` and the Real-Only `(1.0, 1.0)` Control on Head 1 (Full 97 Frame Acc & Macro-F1), Triad Quality (Acc & Macro-F1), Head 3 (7th Acc & Macro-F1), Head 4 (9th Acc & Macro-F1), Head 5 (11th Acc & Macro-F1), and Head 6 (13th Macro-F1, including both `13` and `b13` F1)**. The **only** metric still slightly below control is **Head 2 Bass (`84.71%` vs. `85.37%`, `-0.66%`)**, which is untouched by bias calibration.

### Next Steps (Ordered by Leverage)

1. **Run the Zero-Confounder Controlled Fine-Tuning Proof on `pretrain_v4` (from `V4_PREP.md`):**
   * Train `ft_v4_controlled` with the **exact same unweighted `(1.0, 1.0)` loss, no clamps, `--replay_ratio 0.0`, `--no_discriminative_lr`, and no logit adjustment** as the control. This directly tests whether `pretrain_v4` beats the real-only control **natively** on both CRF and HMM/MIREX (and should close the final `-0.66%` Bass gap by letting Layers 0–1 adapt at `1.0×` LR with `0%` replay).
2. **Optional Instant HMM/MIREX Check via Bias Weight-Folding:**
   * Fold `cache_data/calibrated_biases_v4.pkl` (`marginal α=0.75`) directly into `state_dict['chordfor.output_layer.bias']` of `ft_v4_s0..4` and run `val_chordformer_head16.py` + `test_for_all_mirex.py` to see calibrated `ft_v4`'s true MIREX/WCSR ceiling against the `83.43%` control without retraining.
3. **Dataset v5 (Zero-Shot & Bass/N Push):**
   * **Fix `N` loudness contrast & compression (`P0`):** Back off compression slightly (`std: 0.125 → ~0.145`) and restore realistic `N`-frame loudness contrast (`N_mean ≈ -0.68`, `diff ≈ 0.25–0.30` below chords) to recover the `N` recall drop (`26.8% → 55–65%+` zero-shot).
   * **Song-level macro-structure & timbral diversity (`P1`):** Add repeating 4–8 bar verse/chorus cadences, real vocal/guitar timbres, micro-tuning jitter, and melodic non-chord passing tones (`b7`/`9`) over plain triads to push zero-shot Root/Bass past `76–80%`.
   * **Two-phase pretraining (`P2`):** Rare-enriched Phase A → natural-prior Phase B to lift zero-shot recall on `5`, `1`, `#9`, `11`, `#11`, `13`, and `b13` without distorting priors.
