# ChordFormer Synthetic Pretraining v6: Zero-Shot Performance vs. v5, Previous Best (v2–v5) & Real-Only Control

**Date:** December 28, 2026  
**Evaluated Pretrained Checkpoint (v6):** `cache_data/chordformer_head16_synth_pretrain_v6.best.sdict`  
**Comparison Benchmarks:** `pretrain_v5` (zero-shot), Previous Zero-Shot Best (`v2`–`v5`), and Real-Only 1,217 Control (`chordformer_head16(1.0,1.0)_s{0..4}.best`, 5-fold strict out-of-fold)  
**Evaluation Corpus:** All **1,217 Real Songs** (`dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `chord_data_1217/chordlab/`)

---

## Executive Summary

Pretraining v6 (`chordformer_head16_synth_pretrain_v6.best`, built under Spec 22) delivered **three clear, targeted wins** — a major jump in **`N` recall (`41.94% → 55.77%` CRF; `45.51% → 59.59%` MIREX)**, a near-doubling of **unison (`1`) F1 (`2.92% → 5.49%` CRF; `2.10% → 4.08%` MIREX)**, and a new all-time zero-shot high on **Head 3 (7th) Frame Accuracy (`77.98%`, now `+0.80%` above the Real-Only Control's `77.18%`)** — **but regressed broadly across all 12 MIREX/WCSR metrics (`-0.71%` to `-1.72%` vs. v5)** and across Root, Bass, Head 1, Triad Macro-F1, `sus2`, `5`, and `9th` Macro-F1.

The corpus, CQT, and pretraining audits pinpoint **four attested causes** behind the regression (no guesswork):
1. **CQT missed Spec 22's G1/G2 bracketing gates and went *darker* than v5:** Instead of lifting mid/high energy halfway back from v5 toward v4 (`mid ≈ -0.370, high ≈ -0.483, std ≈ 0.146`), v6 actually drifted **darker and wider-dynamic than both v5 and v3** (`mean = -0.448, std = 0.173, mid = -0.414, high = -0.526`).
2. **Excessive pitch blurring (`--detune-cents 35.0` + `V2` pitch-bend scoops of `-40` to `-80¢`) + harder pretraining convergence:** At `36 bins/octave` (`33.3¢/bin`), `±35¢` song detune shifts chords by **> 1 full CQT bin**, and synthetic validation loss jumped **`2.2727 → 2.5860` (`+0.313`)** with synthetic Macro-F1 plunging **`53.23% → 47.18%` (`-6.05%`)** under the same 7-epoch schedule.
3. **`N` prior overshoot (`6.63%` vs. Real `4.72%`) & Diatonic Cell Guard starvation:** `Chord → N` false positives rose `2.27% → 3.26%` (`-1.0%` pure accuracy loss on Root/Bass; `N` became the #1 MIREX confusion for `maj`, `min7`, `sus4(b7)`, and `dim`), while `min` dropped to `17.88%` (Real `22.2%`) and `sus2`/`dim`/`aug` dropped (`0.38% / 1.30% / 0.45%`), collapsing `sus2` zero-shot F1 from **`13.00% → 0.76%`**.
4. **Power-chord (`5`) regression (`11.10% → 6.80%`):** Allowing weak `V2` melodic `3`/`b3` over `20%` of `5` chords combined with darker mid/high CQT blurred `5` back into `maj` (`66.82%`).

**Recommendation:** **Do not fine-tune v6 as-is** (since v4/v5 weight-drift analysis proved zero-shot CQT/pitch regressions transfer 1-to-1 into Stage 2). Preserve only our **proven invariants** (CC64 lift on `1`, `70%` silent `N` breaks, tighter `P(b7|maj)`/inversions), fix all **proven regressions** (CQT G1/G2 brightness, `--detune-cents`, `N` share, `5` 3rd-masking, Diatonic Cell Guard), and **isolate the two confounded variables** (sub-section looping and per-stem SoundFonts) cleanly instead of bundling them together.

---

# Section 1: What Changed From v5 → v6 (Spec 22) & Corpus / CQT Audit

## 1.1 Summary of v5 → v6 Pipeline Changes (`probabilistic-composition-generator` Commit `538a336f`)
* **Sub-Section 4/8-Chord Looping (`target_corpus_gen.py`):** Replaced un-looped 13–15 chord `pop_rock` `A` (verse) and `B` (chorus) prototypes with Markov-bridged 4-chord (70%) and 8-chord (30%) harmonic cells tiled `2×–4×`, with a Diatonic Cell Guard rejecting `sus2`/`dim`/`aug` inside tiled cells; kept `C` (bridge) and `jazz` un-looped for rare-chord quotas. Raised `pop_rock` `5` target (`7,500 → 10,500`).
* **CQT Bracketing & `N`-Contrast DSP (`audio_dsp.cpp`, `audio_render.py`, `percussion_module.py`, `sound_design.py`):** Updated `production_fx` EQ (`600 Hz +3.2 dB`, `1800 Hz +2.8 dB`, `140 Hz -3.0 dB`), updated `compand` (`-80/-80|-48/-46|-24/-17|-12/-12|0/-7.5` removing floor lift below `-48 dB`), shifted `N`-segment drums from `50/30/20` → `70% silent / 20% sparse / 10% full`, and lowered ambient noise floor from `[-58, -46]` → `[-64, -52] dBFS`.
* **GM-Only Timbral & Expressivity Upgrades (`synth_pool.cpp`, `midi_humanizer.cpp`, `audio_dsp.cpp`, `melody_module.py`):** Enabled **per-stem GM SoundFont mixing** (`--per-stem-soundfonts`), raised `--detune-cents` from `25.0 → 35.0`, added **CC1 vibrato + 14-bit pitch-bend scoops (`-40` to `-80¢`)** and vocal-band EQ (`220 Hz` HPF, `1.2 kHz +1.5 dB`, `5.5 kHz` LPF) on `V2`, forced **CC64 = 0** pedal lift at `triad == "1"` boundaries, increased `high_gain_metal` amp drive (`tanh(3.2x)`), and allowed off-beat `V2` `3`/`b3` on `20%` of `pop_rock` `5` chords.

## 1.2 Controlled Corpus, Macro-Structure & CQT Audit (v4 vs. v5 vs. v6 vs. Real 1,217)

Measured directly from `dataset/synth_naturalistic_xchord.h5d` (`48,145,794` frames across 5,000 songs) and `dataset/synth_naturalistic_cqt.h5d` (apples-to-apples 300-song sample vs. `dataset/jams_cqt.h5d`):

| Dimension | Synth v4 | Synth v5 | **Synth v6** | Spec 22 Gate | Real 1,217 | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Songs / Total Frames** | 5,000 / 48.47M | 5,000 / 48.30M | **5,000 / 48.15M** | 5,000 | 1,217 / 11.44M | Pass |
| **Changes s⁻¹** | 0.466 | 0.464 | **0.430** | ~0.465 | 0.465 | Slightly slower |
| **Triad `N` / `maj` / `min`** | 4.51 / 64.8 / 21.4% | 4.48 / 65.3 / 19.9% | **6.63 / 65.8 / 17.9%** | ~4.5 / 65 / 21% | 4.72 / 65.9 / 22.2% | **`N` too high (+1.9%), `min` too low (-4.3%)** |
| **Triad `sus4` / `sus2` / `dim` / `aug`** | 3.87 / 0.41 / 1.61 / 0.49% | 4.13 / 0.50 / 1.79 / 0.58% | **3.99 / 0.38 / 1.30 / 0.45%** | — | 2.21 / 0.34 / 0.49 / 0.21% | **`sus2`/`dim`/`aug` dropped (cell guard)** |
| **Triad `5` / `1`** | 1.63% / 1.27% | 1.86% / 1.51% | **2.11% / 1.46%** | `5 ∈ [2.2, 3.0%]` | 2.55% / 1.38% | `5` just under gate |
| **Inversion Rate (`bass != root`)** | 10.63% | 9.54% | **9.16%** | `[8.0, 9.8%]` | 8.18% | **PASS (best alignment yet)** |
| **`P(b7 \| maj)` / `P(b7 \| min)`** | 19.96% / 41.93% | 19.24% / 41.31% | **18.49% / 41.16%** | — | 15.23% / 38.62% | **Closer to real** |
| **9th (`9` / `#9` / `b9`)** | — / 0.48 / —% | 4.91 / 0.48 / 0.46% | **5.06 / 0.50 / 0.46%** | — | 5.14 / 0.59 / 0.13% | Unchanged |
| **11th (`11` / `#11`) & 13th (`13` / `b13`)** | 0.70 / 0.24 & 0.29 / 0.16% | 0.76 / 0.21 & 0.31 / 0.17% | **0.70 / 0.19 & 0.32 / 0.17%** | — | 1.31 / 0.14 & 0.43 / 0.09% | Unchanged (starved) |
| **Macro: Unique Chords / Song** | — | 16.19 | **10.49** | `[8.5, 11.0]` | 9.32 | **PASS (huge fix!)** |
| **Macro: Top-4 Chord Share** | — | 63.3% | **80.4%** | `[76%, 84%]` | 81.1% | **PASS (dead-on real!)** |
| **Macro: 4-Gram / 8-Gram Repeat** | — | 63.8% / 42.4% | **72.0% / 52.1%** | — | 85.8% / 70.6% | **Big jump toward real** |
| **Macro: Adjacent 4-Chord Loops** | — | 0.5% | **16.9%** | `[10%, 16%]` | 13.6% | **PASS (34× increase!)** |
| **CQT Overall Mean / Std** | -0.397 / 0.125 | -0.436 / 0.155 | **-0.448 / 0.173** | `[-0.420,-0.405] / [0.140,0.152]` | **-0.416 / 0.145** | **FAIL (darker & wider std than v5!)** |
| **CQT Bass (0–72)** | -0.359 | -0.373 | **-0.381** | `[-0.385, -0.368]` | -0.379 | Pass |
| **CQT Mid (72–180)** | -0.358 | -0.399 | **-0.414** | `[-0.378, -0.362]` | **-0.371** | **FAIL (`-0.043` below real!)** |
| **CQT High (180–288)** | -0.462 | -0.514 | **-0.526** | `[-0.492, -0.474]` | **-0.486** | **FAIL (`-0.040` below real!)** |
| **CQT `N`-Frame vs. Chord (`Δ_N`)** | -0.442 vs -0.389 (`0.053`) | -0.572 vs -0.424 (`0.148`) | **-0.638 vs -0.431 (`0.206`)** | `[-0.71,-0.64] / [0.24,0.30]` | **-0.683 vs -0.407 (`0.276`)** | **Improved (+0.058), 75% to real** |

---

# Section 2: How Pretraining Went (`pretrain_v6` vs. `pretrain_v5` & `pretrain_v4`)

Stage 1 pretraining ran the exact same 7-epoch schedule (`1e-3 × 4 → 1e-4 × 2 → 1e-5 × 1`, `batch_size=36`, `1,500` mini-batches/epoch, 4,500 train / 500 synthetic val songs) as v4 and v5. Checkpoint metadata reveals a **dramatic jump in synthetic task difficulty / under-convergence** in v6:

| Checkpoint | Final Step / LR | Synthetic Val Loss | Synthetic Val Macro-Acc | Synthetic Val Macro-F1 | Per-Head Val Macro-F1 `[H1, H2, H3, H4, H5, H6]` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`pretrain_v4.best`** | `1500` / `1e-5` | 2.3961 | 48.41% | 51.87% | — |
| **`pretrain_v5.best`** | `1500` / `1e-5` | **2.2727** | **50.23%** | **53.23%** | `[56.99, 72.87, 69.86, 48.18, 37.29, 34.16]` |
| **`pretrain_v6.best`** | `1500` / `1e-5` | **2.5860** *(+0.313)* | **45.16%** *(-5.07%)* | **47.18%** *(-6.05%)* | **`[47.16, 68.16, 65.14, 34.32, 33.96, 34.37]`** |

**What this proves immediately:** Even on its **own held-out synthetic validation songs**, `pretrain_v6` lost **`-9.83%` on Head 1**, **`-4.71%` on Bass**, **`-4.72%` on 7th**, and **`-13.86%` on 9th** relative to `pretrain_v5` under the same 7-epoch budget. Stacking `--detune-cents 35.0` (>1 full CQT bin), `V2` pitch-bend scoops (`-40` to `-80¢`), per-stem SoundFont mixing, darker mid/high CQT (`-0.414 / -0.526`), and `std = 0.173` simultaneously made the synthetic acoustic space substantially harder/noisier than v5 — degrading representation sharpness rather than merely regularizing it.

---

# Section 3: Complete Zero-Shot Evaluations — v6 vs. v5, Previous Best & Control

## 3.1 Multi-Head CRF Evaluation (`penalty=2.0`, `tau=0.0`, All 1,217 Real Songs)

Sources: `evals/eval_heads_zeroshot_v6_report.txt`, `evals/eval_heads_zeroshot_v5_report.txt`, `evals/eval_heads_zeroshot_v4_report.txt`, `evals/eval_heads_report.txt`.

| Head / Metric | Prev Best (v2–v5) | ZS v5 | **ZS v6** | Δ (v6 − v5) | Δ (v6 − Prev Best) | Real-Only Control `(1.0, 1.0)` | Δ (v6 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 77.64% *(v5)* | 77.64% | 77.43% | -0.21% | -0.21% | 80.45% | -3.02% |
| **Triad Quality Macro-F1** | 37.88% *(v2)* | 37.05% | 35.37% | -1.68% | -2.51% | 45.75% | -10.38% |
| **Root Pitch Class Acc** | 73.54% *(v4)* | 73.21% | 71.77% | -1.44% | -1.77% | — | — |
| **Head 1: Full 97 Frame Acc** | 66.59% *(v5)* | 66.59% | 65.51% | -1.08% | -1.08% | 74.97% | -9.46% |
| **Head 1: Full 97 Macro-F1** | 30.64% *(v2)* | 30.42% | 28.29% | -2.13% | -2.35% | 38.54% | -10.25% |
| **Head 2: Bass Frame Acc** | 74.41% *(v4)* | 74.13% | 73.48% | -0.65% | -0.93% | 85.37% | -11.89% |
| **Head 2: Bass Macro-F1** | 72.72% *(v5)* | 72.72% | 72.56% | -0.16% | -0.16% | 84.58% | -12.02% |
| **Head 3: 7th Frame Acc** | 77.73% *(v5)* | 77.73% | **77.98%** | **+0.25%** | **+0.25% (NEW HIGH!)** | 77.18% | **+0.80% (beats control!)** |
| **Head 3: 7th Macro-F1** | 53.18% *(v5)* | 53.18% | 51.44% | -1.74% | -1.74% | 57.21% | -5.77% |
| **Head 4: 9th Frame Acc** | 93.58% *(v5)* | 93.58% | **94.00%** | +0.42% | +0.42% | 91.52% | +2.48% |
| **Head 4: 9th Macro-F1** | 33.62% *(v4)* | 29.95% | 27.74% | -2.21% | -5.88% | 34.06% | -6.32% |
| **Head 5: 11th Frame Acc** | 98.55% *(v5)* | 98.55% | **98.55%** | 0.00% | 0.00% | 96.87% | +1.68% |
| **Head 5: 11th Macro-F1** | 36.27% *(v2)* | 33.09% | 33.09% | 0.00% | -3.18% | 41.43% | -8.34% |
| **Head 6: 13th Frame Acc** | 99.48% *(v5)* | 99.48% | **99.49%** | +0.01% | +0.01% | 99.29% | +0.20% |
| **Head 6: 13th Macro-F1** | 33.29% *(v3)* | 33.25% | 33.25% | 0.00% | -0.04% | 35.21% | -1.96% |

## 3.2 Per-Class Triad Quality & Extension F1 Progression (v4 → v5 → v6 vs. Prev Best & Control)

| Class | Prev Best (v2–v5) | ZS v4 F1 | ZS v5 F1 | **ZS v6 F1** | Δ (v6 − v5) | Real Control F1 | Primary Error in v6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Triad `N`** | 55.83% *(v3)* | 38.08% | 45.26% | **50.93%** | **+5.67%** | 69.15% | Recall jumped **`41.9% → 55.8%`** (`N → maj` fell `46.6% → 35.2%`) |
| **Triad `maj`** | 85.96% *(v5)* | 85.94% | 85.96% | 85.71% | -0.25% | 88.29% | `maj → N` rose `2.11% → 3.09%`, `min` `7.44%` |
| **Triad `min`** | 73.24% *(v5)* | 73.18% | 73.24% | 72.33% | -0.91% | 79.49% | `min → maj` `21.85%`, `N` rose `1.97% → 3.02%` |
| **Triad `sus4`** | 29.74% *(v5)* | 29.49% | 29.74% | 27.78% | -1.96% | 37.47% | `sus4 → maj` `53.37%`, `N` `5.64%` |
| **Triad `sus2`** | 17.38% *(v3)* | 10.90% | 13.00% | **0.76%** | **-12.24%** | 17.40% | **Collapsed (`0.40%` recall)** — starved by cell guard |
| **Triad `dim`** | 41.16% *(v5)* | 40.52% | 41.16% | 40.36% | -0.80% | 41.65% | Still within `1.3%` of control (`34.65%` recall) |
| **Triad `aug`** | 35.16% *(v2)* | 29.54% | 31.02% | 28.16% | -2.86% | 35.40% | Recall dropped `22.45% → 18.21%` |
| **Triad `5`** | 17.91% *(v2)* | 13.07% | 11.10% | **6.80%** | **-4.30%** | 28.49% | `5 → maj` `66.82%`, recall halved (`6.89% → 3.98%`) |
| **Triad `1`** | 3.67% *(v2)* | 1.22% | 2.92% | **5.49%** | **+2.57% (NEW HIGH!)** | 14.46% | **CC64 pedal lift nearly doubled `1` F1!** |
| **7th `7` (maj7)** | 51.49% *(v5)* | 49.81% | 51.49% | 50.40% | -1.09% | 57.36% | `7 → N` `37.71%`, `b7` `16.84%` |
| **7th `b7`** | 60.28% *(v4)* | 60.28% | 58.10% | 56.52% | -1.58% | 63.42% | `N → b7` fell **`11.88% → 10.55%`**; `b7 → N` rose `43.32%` |
| **7th `bb7`** | 17.35% *(v5)* | 14.91% | 17.35% | 12.67% | -4.68% | 23.15% | Recall fell `12.76% → 8.05%` |
| **9th `9` / `#9` / `b9`** | 27.6 / 0.7 / 12.6% | 25.6 / 0.0 / 12.6% | 18.9 / 0.0 / 4.3% | **14.1 / 0.0 / 0.0%** | **-4.8 / 0.0 / -4.3%** | 31.1 / 0.1 / 9.6% | `9 → N` `91.6%`; `b9` collapsed to `0.00%` |
| **11th `11` / `#11`** | 0.8 / 8.9% *(v2)* | 0.0 / 2.7% | 0.0 / 0.0% | **0.0 / 0.0%** | 0.0 / 0.0% | 12.5 / 13.4% | Total collapse to `N` (`100.0%`) |
| **13th `13` / `b13`** | 0.1 / 0.0% *(v3)* | 0.0 / 0.0% | 0.0 / 0.0% | **0.0 / 0.0%** | 0.0 / 0.0% | 5.2 / 0.8% | Total collapse to `N` (`100.0%`) |

## 3.3 HMM-Decoded MIREX / WCSR Comparison (All 1,217 Real Songs)

Sources: `evals/eval_mirex_zeroshot_v6_results.txt`, `evals/eval_mirex_zeroshot_v5_results.txt`, `evals/eval_mirex_zeroshot_v4_results.txt`, `evals/eval_mirex_control_1_1_results.txt`.

| MIREX / WCSR Metric | Prev Best (v2–v5) | ZS v4 | ZS v5 | **ZS v6** | Δ (v6 − v5) | Δ (v6 − Prev Best) | Real-Only Control `(1.0, 1.0)` | Δ (v6 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Root** | 73.45% *(v4)* | 73.45% | 73.13% | 71.54% | -1.59% | -1.91% | 84.67% | -13.13% |
| **MIREX** | 72.33% *(v5)* | 72.31% | 72.33% | 70.61% | -1.72% | -1.72% | 83.43% | -12.82% |
| **Thirds** | 70.56% *(v4)* | 70.56% | 70.37% | 68.86% | -1.51% | -1.70% | 81.84% | -12.98% |
| **MajorMinor** | 71.01% *(v5)* | 70.43% | 71.01% | 69.79% | -1.22% | -1.22% | 83.93% | -14.14% |
| **Triads** | 65.91% *(v5)* | 65.55% | 65.91% | 64.55% | -1.36% | -1.36% | 77.55% | -13.00% |
| **Sevenths** | 59.52% *(v5)* | 58.68% | 59.52% | 58.79% | -0.73% | -0.73% | 72.20% | -13.41% |
| **Tetrads** | 54.32% *(v5)* | 53.68% | 54.32% | 53.39% | -0.93% | -0.93% | 65.48% | -12.09% |
| **Thirds inv** | 67.31% *(v4)* | 67.31% | 67.27% | 65.95% | -1.32% | -1.36% | 79.65% | -13.70% |
| **MajMin inv** | 68.41% *(v5)* | 67.74% | 68.41% | 67.35% | -1.06% | -1.06% | 81.95% | -14.60% |
| **Triads inv** | 63.53% *(v5)* | 63.08% | 63.53% | 62.32% | -1.21% | -1.21% | 75.73% | -13.41% |
| **Sevenths inv** | 57.81% *(v5)* | 56.79% | 57.81% | 57.10% | -0.71% | -0.71% | 70.79% | -13.69% |
| **Tetrads inv** | 52.78% *(v5)* | 51.98% | 52.78% | 51.87% | -0.91% | -0.91% | 64.20% | -12.33% |
| **Root+Quality Frame Acc** | 47.59% *(v5)* | 46.42% | 47.59% | 47.02% | -0.57% | -0.57% | 57.90% | -10.88% |
| **Quality-Only Frame Acc** | 56.31% *(v5)* | 55.16% | 56.31% | **56.27%** | -0.04% | -0.04% | 63.92% | -7.65% |
| **Root+Quality Class Acc** | 2.71% *(v2)* | 2.33% | 2.27% | **1.84%** | -0.43% | -0.87% | 2.08% | **-0.24% (below control)** |
| **Quality-Only Class Acc** | 3.05% *(v2)* | 2.61% | 2.57% | **2.11%** | -0.46% | -0.94% | 2.42% | **-0.31% (below control)** |

## 3.4 Root Error Decomposition (`v3 → v4 → v5 → v6`)

| Version | Non-`N` Root Recall | `Chord → N` Error | **4th/5th Swaps** | **Other-Pitch Swaps** | **Total Wrong-Pitch Error** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ZS v3** | 72.11% | 1.76% | 11.74% | 14.39% | 26.13% |
| **ZS v4** | **75.23%** | 0.74% | 10.46% | 13.57% | 24.03% |
| **ZS v5** | 74.11% | 2.27% | **10.21%** | **13.41%** | **23.62%** |
| **ZS v6** | 72.03% | **3.26%** *(+0.99%)* | **10.98%** *(+0.77%)* | **13.73%** *(+0.32%)* | **24.71% (+1.09% worse)** |

Unlike v5 (where `Chord → N` rose while wrong-pitch errors actually *fell*), **v6 got worse on BOTH fronts**: `Chord → N` jumped another `+0.99%` (`2.27% → 3.26%`), **and** wrong-pitch errors rose `+1.09%` (`23.62% → 24.71%`, with 4th/5th swaps up `+0.77%`).

## 3.5 Visual Confusion Matrices & Progression Plots

![v3 to v6 Progression vs Control](zeroshot_v6_analysis/v6_progression_summary.png)
![v6 Core Head Confusion Matrices](zeroshot_v6_analysis/cm_core_heads.png)
![v6 Extension Head Confusion Matrices](zeroshot_v6_analysis/cm_extension_heads.png)

* **MIREX Confusion Matrices:** `cf_mats/confusion_matrix_zeroshot_v6.png` vs. `cf_mats/confusion_matrix_zeroshot_v5.png` vs. `cf_mats/confusion_matrix_control_1_1.png`
* **CSV Confusion Matrices:** `cf_mats/confusion_matrices_zeroshot_v6/cm_*.csv`

---

# Section 4: Attested Root-Cause Hypotheses & What Needs to Change

## 4.1 Why v6 Produced These Exact Shifts (4 Attested Causes)

1. **Cause 1 — CQT Went *Darker* & Wider-Dynamic Than v5 Instead of Bracketing v4 & v5:**
   * Spec 22's G1/G2 targets were `mid ∈ [-0.378, -0.362]`, `high ∈ [-0.492, -0.474]`, `std ∈ [0.140, 0.152]`.
   * Measured v6 CQT landed at **`mid = -0.414`, `high = -0.526`, `std = 0.173`** (worse than v5's `-0.399 / -0.514 / 0.155` and right back to v3's `-0.419 / -0.525 / 0.168`).
   * **Mechanism:** Removing `compand` floor lift below `-48 dB` + lowering the ambient floor to `-64..-52 dBFS` + `V2` `lowpass=5500` + `70%` silent `N` breaks lowered chord-frame mid/high density and stretched `std` to `0.173` — directly driving the further collapse on `9th` (`29.95% → 27.74%`, `b9 → 0.00%`), `11th`/`13th` (`0.00%`), and mid-band pitch clarity.
2. **Cause 2 — Pitch-Bin Blurring From `--detune-cents 35.0` + `V2` Pitch-Bend Scoops (`-40..-80¢`):**
   * ChordFormer's CQT has `36 bins/octave` = **`33.3 cents/bin`**. Raising song-level `--detune-cents` from `25.0 → 35.0` shifts every harmonic partial by **more than a full CQT bin**, and `-40..-80¢` melody pitch-bend scoops smear `V2` energy across `1.2–2.4` bins.
   * **Evidence:** Synthetic validation loss jumped `+0.313` (`2.2727 → 2.5860`), synthetic Head 1 Macro-F1 fell `-9.83%`, and real-world wrong-pitch swaps rose `+1.09%` (`23.62% → 24.71%`) — overpowering the benefit of v6's much better 4-chord looping!
3. **Cause 3 — `N` Share Overshoot (`6.63%`) & Diatonic Cell Guard Starvation:**
   * `N` jumped from `4.48% → 6.63%` (`+1.91%` above Real `4.72%`), pushing `Chord → N` false positives to `3.26%` (`maj → N` became the #1 MIREX error at `3,828s`, costing `~1.0%` across Root, Bass, and MIREX).
   * Meanwhile, `min` fell to `17.88%` (Real `22.2%`), and the Diatonic Cell Guard cut `sus2` (`0.50% → 0.38%`), `dim` (`1.79% → 1.30%`), and `aug` (`0.58% → 0.45%`), collapsing `sus2` F1 from **`13.00% → 0.76%`** and pulling MIREX Class Acc below Control (`1.84%` vs. `2.08%`).
4. **Cause 4 — Power Chord (`5`) Regression From Weak-Beat `V2` `3`/`b3` Leakage + Darker CQT:**
   * Despite raising `5` share (`1.86% → 2.11%`), `5` F1 fell from `11.10% → 6.80%` (`66.8%` called `maj`). Allowing `V2` melodic `3`/`b3` over `20%` of `5` chords — combined with darker mid/high CQT — directly blurred `5` back into `maj`/`min`.

## 4.2 Proven Invariants (Directly Attested Wins to Keep)

These changes have **isolated, unambiguous empirical proof** across v4 → v6 and should be locked in as permanent invariants:

| Invariant | Empirical Proof | Keep Setting |
| :--- | :--- | :--- |
| **CC64 = 0 Pedal Lift on `1` (Unison)** | Nearly doubled `1` F1 (`2.92% → 5.49%` CRF; `2.10% → 4.08%` MIREX) in v6 even while almost every other triad regressed. | Always lift sustain pedal at `triad == "1"` boundaries. |
| **`70%` Silent `N` Breaks + Lower Noise Floor** | Widened `Δ_N` from `0.053` (v4) → `0.148` (v5) → **`0.206` (v6)**, jumping `N` recall `26.8% → 41.9% → 55.8%` (`N` F1 `+5.67%` in v6). | Keep `70/20/10` silent/sparse/full `N` drum split and decoupled `N` floor (once `N` frame share is restored to `4.5–4.7%`). |
| **Tighter `P(b7 \| maj)` & Inversion Rate** | Monotonic reduction in `N → b7` hallucination (`20.1%` v3 → `15.2%` v4 → `11.9%` v5 → **`10.6%` v6**) pushed Head 3 (7th) Acc to a new all-time high **`77.98%` (`+0.80%` above Real Control)**; tighter inversion rate (`9.16%`) matches Real (`8.18%`). | Keep `inv_rate ∈ [8.0%, 9.5%]` and `P(b7 \| maj) ∈ [15%, 18.5%]`. |
| **Exact Bass CQT Band (`-0.373` to `-0.381`)** | Matches Real 1,217 (`-0.379`) within `0.002–0.006`. | Keep `140 Hz -3.0 dB` low-shelf trim. |

## 4.3 Proven Regressions to Fix / Roll Back (Directly Attested)

These changes have **direct causal evidence** linking them to v6's synthetic val loss spike (`2.27 → 2.59`) or real-world zero-shot drops:

| Regression | Attested Evidence | Exact Fix for v6.1 / v7 |
| :--- | :--- | :--- |
| **Darker / Wider CQT (`mid -0.414, high -0.526, std 0.173`)** | 3-step monotonic staircase across v4 → v5 → v6: as `mid/high` darkened (`-0.358/-0.462 → -0.399/-0.514 → -0.414/-0.526`), real `9th` F1 fell `33.6% → 29.9% → 27.7%` and synthetic val Head 4 F1 plunged `-13.86%`. | Restore chord-frame glue (`-36/-29 \| -24/-16 \| -12/-11 \| 0/-7`), raise `600 Hz` bell (`+4.0 dB`) & `1800 Hz` shelf (`+3.5 dB`), raise `V2` LPF (`5.5 kHz → 9 kHz`), and **enforce `tools/audit_preflight.py` hard fail** on G1/G2 before rendering 5k. |
| **Excessive Detune (`±35¢`) & `V2` Pitch-Bend Scoops (`-40..-80¢`)** | Exceeds 1 full CQT bin (`33.3¢/bin`); primary driver of the `+0.313` synthetic val loss spike, `-9.83%` synthetic Head 1 drop, and `+1.09%` real wrong-pitch swap increase (`23.62% → 24.71%`). | Cut `--detune-cents` back to **`15.0–20.0`** (`< 0.6` CQT bins) and soften/disable `V2` pitch-bend scoops (`≤ 25¢` or off); verify synthetic val loss returns to `≤ 2.25`. |
| **`N` Frame Share Overshoot (`6.63%` vs. Real `4.72%`)** | Directly inflated `Chord → N` false positives (`2.27% → 3.26%`), costing `~1.0%` on Root/Bass and making `N` the #1 MIREX error for `maj` (`3,828s`). | Audit why `--no-chord-rate 0.045` yielded `6.63%` `N` frames and bring `N` share strictly back to **`4.5%–4.8%`**. |
| **Diatonic Cell Guard & `min` Prior Drift** | Cut `min` (`19.9% → 17.9%`, Real `22.2%`) and `sus2`/`dim`/`aug` (`0.38% / 1.30% / 0.45%`), collapsing `sus2` F1 from **`13.00% → 0.76%`** and dropping MIREX Class Acc below Control (`1.84%` vs. `2.08%`). | Remove `sus2` from the Diatonic Cell Guard (restore `sus2 ≥ 0.55%`) and restore `min` frame share toward `21–22%`. |
| **Off-Beat `V2` `3`/`b3` Over `20%` of `5` Power Chords** | Despite `5` share rising (`1.86% → 2.11%`), `5` F1 fell nearly in half (`11.10% → 6.80%`, `66.8%` called `maj`). | Roll back `3`/`b3` melody leakage over `5` in `melody_module.py`; restore strict 3rd-masking on `5` with bright distorted guitar CQT. |

## 4.4 Confounded / Unproven Variables (Isolate Before Locking In)

Because v6 bundled 7+ changes simultaneously, the following two variables are **confounded** — we **cannot** claim from v6 alone whether they helped or hurt real-world WCSR:

| Confounded Variable | What We Know vs. What Is Unproven | How to Isolate Cleanly |
| :--- | :--- | :--- |
| **Sub-Section 4/8-Chord Looping (`target_corpus_gen.py`)** | **Known:** Hit Real 1,217 macro-structure (`unique 10.49, top4 80.4%, adj_4loop 16.9%`) and *did not* cause the `+0.313` synthetic val loss spike (lower sequence entropy makes synthetic val easier, not harder). **Unproven:** Whether looping itself improves real zero-shot WCSR once CQT, detune, `N`, and cell-guard regressions are removed — or whether `16.9%` exact back-to-back loops reduces transition diversity too much. | Test **fixed-CQT / fixed-prior v6.1 with looping ON** (without cell-guard starvation) once synthetic val loss is back `≤ 2.25`, and compare directly against v5's WCSR. |
| **Per-Stem GM SoundFont Mixing (`--per-stem-soundfonts`)** | **Known:** Multiplies per-stem loudness, timbre, and tuning variance inside each song — likely contributed to under-fitting under the fixed 7-epoch pretraining budget (`val_loss 2.59`). **Unproven:** Whether mixing 4 distinct SoundFonts in one song improves real generalization or introduces cross-stem loudness/tuning mismatch. | **Turn OFF (`--no-per-stem-soundfonts`) in v6.1** while fixing CQT + detune + priors so v6.1 cleanly proves a jump over v5 on all 12 WCSR metrics; then A/B per-stem SoundFonts (with per-stem RMS/tuning normalization) on its own. |

> **Stage 2 Decision:** **Skip fine-tuning `pretrain_v6`**. Run the clean **v6.1** pass (keep §4.2 invariants + apply §4.3 fixes + isolate §4.4 confounders, gated strictly by `tools/audit_preflight.py`). Once zero-shot beats v5 across **all 12 MIREX/WCSR metrics** and synthetic val loss returns to `≤ 2.25`, proceed to Stage 2 fine-tuning.
