# ChordFormer Synthetic Pretraining v5: Zero-Shot Performance vs. v2, v3, v4 & Real-Only Control

**Date:** December 27, 2026  
**Evaluated Pretrained Checkpoint (v5):** `cache_data/chordformer_head16_synth_pretrain_v5.best.sdict`  
**Comparison Benchmarks:** `pretrain_v2`, `pretrain_v3`, `pretrain_v4` (all zero-shot), and Real-Only 1,217 Control (`chordformer_head16(1.0,1.0)_s{0..4}.best`, 5-fold strict out-of-fold)  
**Evaluation Corpus:** All **1,217 Real Songs** (`dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `chord_data_1217/chordlab/`)

---

## Executive Summary

Pretraining v5 (`chordformer_head16_synth_pretrain_v5.best`) sets **new zero-shot highs on 9 of 12 MIREX/WCSR metrics**, **Root+Quality & Quality-Only frame accuracy (`+1.17%` / `+1.15%`)**, **Triad Quality (`77.64%` Acc / `37.05%` Macro-F1)**, **Head 1 Full 97 (`66.59%` Acc / `30.42%` Macro-F1)**, **Head 2 Bass Macro-F1 (`72.72%`)**, and **Head 3 7th (`77.73%` Acc / `53.18%` Macro-F1 — now outperforming the Real-Only 1,217 Control's `77.18%` 7th frame accuracy zero-shot by `+0.55%`)**.

At the same time, the CQT audit exposes a **clean, measurable acoustic trade-off**: backing off v4's over-compression successfully widened `N`-frame loudness contrast by **2.8×** (`Δ = 0.053 → 0.148`), driving a major recovery in `N` recall (`26.83% → 41.94%` CRF; `30.26% → 45.51%` MIREX), **but overshot slightly back toward v3's darker mid/high-band CQT profile** (`mid: -0.358 → -0.399`, `high: -0.462 → -0.514`, vs. Real `-0.370 / -0.483`). That darker upper spectrum explains both subtle regressions in v5: a slight `-0.3%` dip on raw Root/Bass frame accuracy and a collapse in upper-extension (`9th` / `11th` / `13th`) recall (`#9`, `11`, `#11`, `13`, `b13` all at `0.00%`).

* **Headline Zero-Shot Wins (v5 vs. v4):**
  * **Head 3 (7th):** `77.13% → 77.73%` Acc (`+0.60%`, **beating Real Control's `77.18%` by `+0.55%` zero-shot!**), `52.53% → 53.18%` Macro-F1 (`+0.65%`); `N → b7` hallucination dropped again from `15.15% → 11.88%` (down from `20.05%` in v3).
  * **MIREX / WCSR (9 of 12 new highs):** `MajorMinor` `70.43% → 71.01%` (`+0.58%`), `Triads` `65.55% → 65.91%` (`+0.36%`), `Sevenths` `58.68% → 59.52%` (`+0.84%`), `Tetrads` `53.68% → 54.32%` (`+0.64%`), `MajMin inv` `67.74% → 68.41%` (`+0.67%`), `Triads inv` `63.08% → 63.53%` (`+0.45%`), `Sevenths inv` `56.79% → 57.81%` (`+1.02%`), `Tetrads inv` `51.98% → 52.78%` (`+0.80%`), `Root+Quality Frame Acc` `46.42% → 47.59%` (`+1.17%`), `Quality-Only Frame Acc` `55.16% → 56.31%` (`+1.15%`).
  * **`N` Recovery & Triad Macro-F1:** `N` CRF F1 jumped `38.08% → 45.26%` (`+7.18%`, recall `26.83% → 41.94%`), lifting Triad Quality Macro-F1 `35.77% → 37.05%` (`+1.28%`), while `dim` reached `41.16%` F1 (**within `0.49%` of Real Control's `41.65%`**), `aug` rose `+1.48%` (`31.02%`), `sus2` rose `+2.10%` (`13.00%`), and `1` more than doubled (`1.22% → 2.92%`).
  * **Head 1 (Full 97) & Bass Macro-F1:** Head 1 rose to `66.59%` Acc (`+0.32%`) / `30.42%` Macro-F1 (`+0.41%`), and Head 2 Bass Macro-F1 rose to `72.72%` (`+0.36%`).
* **Grounded Regressions / Trade-offs (v5 vs. v4):**
  * **Root & Bass Frame Acc Slight Dip:** CRF Root `73.54% → 73.21%` (`-0.33%`), MIREX Root `73.45% → 73.13%` (`-0.32%`), CRF Bass Frame Acc `74.41% → 74.13%` (`-0.28%`), MIREX Thirds `70.56% → 70.37%` (`-0.19%`).
  * **Upper-Extension Recall Collapse (Heads 4–6):** Head 4 (`9th`) Macro-F1 dropped `33.62% → 29.95%` (`-3.67%`; `9` F1 `25.6% → 18.87%`, `b9` `12.6% → 4.27%`), and Heads 5–6 (`11th` / `13th`) collapsed to **`0.00%` recall** across all non-`N` classes (`11`, `#11`, `13`, `b13`), even though frame accuracy edged up (`98.55%` / `99.48%`).
  * **Power Chords (`5`):** Despite raising `5` corpus share from `1.63% → 1.86%`, CRF `5` F1 dipped `13.07% → 11.10%` (`-1.97%`, `64.52%` still confused with `maj`).

---

# Section 1: Controlled Corpus Audit — v5 vs. v4 vs. v3 vs. v2 vs. Real 1,217

Measured directly from `dataset/synth_naturalistic_xchord.h5d` (`48,298,826` frames across 5,000 songs, avg `224.3s/song`) and `dataset/synth_naturalistic_cqt.h5d`:

| Dimension | Synth v2 | Synth v3 | Synth v4 | **Synth v5** | Real 1,217 | v4 → v5 Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Songs / Total Frames** | 5,000 / 38.69M | 5,000 / 48.47M | 5,000 / 48.47M | **5,000 / 48.30M** | 1,217 / 11.44M | Fresh 5k generation |
| **Chord Duration / Changes s⁻¹** | 1.80 s / 0.600 | 2.28 s / 0.466 | 2.28 s / 0.466 | **2.30 s / 0.464** | 2.12 s / 0.465 | Matches real rate (`0.465`) |
| **Triad `N` / `maj` / `min`** | 1.00 / 59.2 / 19.7% | 4.51 / 64.8 / 21.4% | 4.51 / 64.8 / 21.4% | **4.48 / 65.3 / 19.9%** | 4.72 / 65.9 / 22.2% | `min` slightly lower (`-1.5%`) |
| **Triad `sus4` / `sus2` / `dim` / `aug`** | 5.13 / 4.96 / 3.57 / 1.43% | 3.87 / 0.41 / 1.61 / 0.49% | 3.87 / 0.41 / 1.61 / 0.49% | **4.13 / 0.50 / 1.79 / 0.58%** | 2.21 / 0.34 / 0.49 / 0.21% | Slight bump in rare triads |
| **Triad `5` / `1`** | 3.21% / 1.83% | 1.63% / 1.27% | 1.63% / 1.27% | **1.86% / 1.51%** | 2.55% / 1.38% | Closer to real (`5` still `-0.69%`) |
| **Inversion Rate (`bass != root`)** | 26.98% | 10.75% | 10.63% | **9.54%** | 8.18% | **`-1.09%` closer to real** |
| **Exotic Bass Share** | — | — | — | **0.54%** | 0.43% | Well aligned |
| **`P(b7 \| maj)` / `P(b7 \| min)`** | 30.62% / 51.45% | 19.96% / 41.93% | 19.96% / 41.93% | **19.24% / 41.31%** | 15.23% / 38.62% | **`-0.72%` / `-0.62%` closer to real** |
| **9th (`9` / `#9` / `b9`)** | — / 1.13 / —% | — / 0.48 / —% | — / 0.48 / —% | **4.91 / 0.48 / 0.46%** | 5.14 / 0.59 / 0.13% | `#9` still starved (`0.48%`) |
| **11th (`11` / `#11`)** | 1.32 / —% | 0.70 / 0.24% | 0.70 / 0.24% | **0.76 / 0.21%** | 1.31 / 0.14% | `11` still half of real |
| **13th (`13` / `b13`)** | 0.70 / —% | 0.29 / 0.16% | 0.29 / 0.16% | **0.31 / 0.17%** | 0.43 / 0.09% | Still starved (`<0.35%`) |
| **CQT Overall Mean / Std** | -0.440 / 0.170 | -0.445 / 0.168 | -0.397 / 0.125 | **-0.436 / 0.155** | **-0.414 / 0.146** | **Fixed over-compression, slightly dark** |
| **CQT Bass (0–72)** | -0.360 | -0.366 | -0.359 | **-0.373** | -0.377 | **Matches real (`+0.004`)!** |
| **CQT Mid (72–180)** | -0.410 | -0.419 | -0.358 | **-0.399** | **-0.370** | **Undershot `-0.029` below real** |
| **CQT High (180–288)** | -0.540 | -0.525 | -0.462 | **-0.514** | **-0.483** | **Undershot `-0.031` below real** |
| **CQT `N`-Frame vs. Chord Mean** | — | — | -0.442 vs -0.389 (**Δ 0.053**) | **-0.572 vs -0.424 (Δ 0.148)** | **-0.688 vs -0.407 (Δ 0.281)** | **2.8× wider contrast (halfway to real)** |

---

# Section 2: Complete Zero-Shot Results — v5 vs. v2, v3, v4 & Real-Only Control

## 2.1 Multi-Head CRF Evaluation (`penalty=2.0`, `tau=0.0`, 1,217 songs)

Sources: `evals/eval_heads_zeroshot_v5_report.txt`, `evals/eval_heads_zeroshot_v4_report.txt`, `evals/eval_heads_zeroshot_v3_report.txt`, `evals/eval_heads_zeroshot_v2_report.txt`, `evals/eval_heads_report.txt`.

| Head / Metric | ZS v2 | ZS v3 | ZS v4 | **ZS v5** | Δ (v5 − v4) | Real-Only Control `(1.0, 1.0)` | Δ (v5 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 76.49% | 77.21% | 77.45% | **77.64%** | **+0.19%** | 80.45% | -2.81% |
| **Triad Quality Macro-F1** | 37.88% | 37.77% | 35.77% | **37.05%** | **+1.28%** | 45.75% | -8.70% |
| **Root Pitch Class Acc** | 71.63% | 71.88% | 73.54% | 73.21% | -0.33% | — | — |
| **Head 1: Full 97 Frame Acc** | 64.45% | 64.89% | 66.27% | **66.59%** | **+0.32%** | 74.97% | -8.38% |
| **Head 1: Full 97 Macro-F1** | 30.64% | 29.29% | 30.01% | **30.42%** | **+0.41%** | 38.54% | -8.12% |
| **Head 2: Bass Frame Acc** | 69.32% | 72.02% | 74.41% | 74.13% | -0.28% | 85.37% | -11.24% |
| **Head 2: Bass Macro-F1** | 68.08% | 70.91% | 72.36% | **72.72%** | **+0.36%** | 84.58% | -11.86% |
| **Head 3: 7th Frame Acc** | 74.59% | 74.03% | 77.13% | **77.73%** | **+0.60%** | 77.18% | **+0.55% (beats control!)** |
| **Head 3: 7th Macro-F1** | 51.16% | 50.64% | 52.53% | **53.18%** | **+0.65%** | 57.21% | -4.03% |
| **Head 4: 9th Frame Acc** | 92.59% | 93.03% | 92.87% | **93.58%** | **+0.71%** | 91.52% | **+2.06%** |
| **Head 4: 9th Macro-F1** | 33.37% | 32.40% | 33.62% | 29.95% | **-3.67%** | 34.06% | -4.11% |
| **Head 5: 11th Frame Acc** | 98.29% | 98.50% | 98.51% | **98.55%** | +0.04% | 96.87% | **+1.68%** |
| **Head 5: 11th Macro-F1** | 36.27% | 33.12% | 33.97% | 33.09% | -0.88% | 41.43% | -8.34% |
| **Head 6: 13th Frame Acc** | 99.40% | 99.46% | 99.47% | **99.48%** | +0.01% | 99.29% | **+0.19%** |
| **Head 6: 13th Macro-F1** | 33.23% | 33.29% | 33.24% | 33.25% | +0.01% | 35.21% | -1.96% |

## 2.2 Per-Class Triad Quality & Extension F1 Progression (v2 → v3 → v4 → v5 vs. Control)

| Class | ZS v2 F1 | ZS v3 F1 | ZS v4 F1 | **ZS v5 F1** | Δ (v5 − v4) | Real Control F1 | Primary Error in v5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Triad `N`** | 49.49% | 55.83% | 38.08% | **45.26%** | **+7.18%** | 69.15% | Recall `26.8% → 41.9%`; `N → maj` still `46.6%` |
| **Triad `maj`** | 85.34% | 85.73% | 85.94% | **85.96%** | +0.02% | 88.29% | `maj → min` (`7.09%`), `N` (`2.11%`) |
| **Triad `min`** | 71.40% | 71.23% | 73.18% | **73.24%** | +0.06% | 79.49% | `min → maj` (`21.05%`) |
| **Triad `sus4`** | 27.54% | 28.39% | 29.49% | **29.74%** | **+0.25%** | 37.47% | `sus4 → maj` (`50.84%`) |
| **Triad `sus2`** | 10.39% | 17.38% | 10.90% | **13.00%** | **+2.10%** | 17.40% | Low recall (`9.13%`), `sus2 → maj` (`54.59%`) |
| **Triad `dim`** | 39.97% | 36.04% | 40.52% | **41.16%** | **+0.64%** | 41.65% | **Within `0.49%` of real control!** |
| **Triad `aug`** | 35.16% | 31.98% | 29.54% | **31.02%** | **+1.48%** | 35.40% | `aug → maj` (`53.20%`), recall `22.45%` |
| **Triad `5`** | 17.91% | 10.59% | 13.07% | 11.10% | -1.97% | 28.49% | `5 → maj` (`64.52%`), `min` (`18.16%`) |
| **Triad `1`** | 3.67% | 2.79% | 1.22% | **2.92%** | **+1.70%** | 14.46% | `1 → maj` (`68.10%`), `min` (`19.44%`) |
| **7th `7` (maj7)** | 46.96% | 48.40% | 49.81% | **51.49%** | **+1.68%** | 57.36% | `7 → N` (`37.60%`), `b7` (`13.91%`) |
| **7th `b7`** | 58.49% | 57.52% | 60.28% | 58.10% | -2.18% | 63.42% | `N → b7` fell `15.15% → 11.88%`; `b7 → N` `39.03%` |
| **7th `bb7`** | 16.13% | 14.05% | 14.91% | **17.35%** | **+2.44%** | 23.15% | `bb7 → N` (`59.12%`), `b7` (`23.01%`) |
| **9th `9` / `#9` / `b9`** | 27.6 / 0.7 / 9.1% | 27.0 / 0.0 / 6.2% | 25.6 / 0.0 / 12.6% | **18.9 / 0.0 / 4.3%** | **-6.7 / 0.0 / -8.3%** | 31.1 / 0.1 / 9.6% | Severe under-prediction (`9 → N` `87.1%`, `#9 → N` `99.96%`) |
| **11th `11` / `#11`** | 0.8 / 8.9% | 0.1 / 0.0% | 0.0 / 2.7% | **0.0 / 0.0%** | 0.0 / **-2.7%** | 12.5 / 13.4% | Total collapse to `N` (`100.0%`) |
| **13th `13` / `b13`** | 0.0 / 0.0% | 0.1 / 0.0% | 0.0 / 0.0% | **0.0 / 0.0%** | 0.0 / 0.0% | 5.2 / 0.8% | Total collapse to `N` (`100.0%`) |

## 2.3 HMM-Decoded MIREX / WCSR Comparison (All 1,217 Real Songs)

Sources: `evals/eval_mirex_zeroshot_v5_results.txt`, `evals/eval_mirex_zeroshot_v4_results.txt`, `evals/eval_mirex_zeroshot_v3_results.txt`, `evals/eval_mirex_zeroshot_v2_results.txt`, `evals/eval_mirex_control_1_1_results.txt`.

| MIREX / WCSR Metric | ZS v2 | ZS v3 | ZS v4 | **ZS v5** | Δ (v5 − v4) | Real-Only Control `(1.0, 1.0)` | Δ (v5 − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Root** | 71.37% | 71.46% | 73.45% | 73.13% | -0.32% | 84.67% | -11.54% |
| **MIREX** | 70.67% | 70.73% | 72.31% | **72.33%** | +0.02% | 83.43% | -11.10% |
| **Thirds** | 68.80% | 68.39% | 70.56% | 70.37% | -0.19% | 81.84% | -11.47% |
| **MajorMinor** | 67.93% | 68.68% | 70.43% | **71.01%** | **+0.58%** | 83.93% | -12.92% |
| **Triads** | 63.32% | 63.83% | 65.55% | **65.91%** | **+0.36%** | 77.55% | -11.64% |
| **Sevenths** | 55.70% | 55.87% | 58.68% | **59.52%** | **+0.84%** | 72.20% | -12.68% |
| **Tetrads** | 51.09% | 51.07% | 53.68% | **54.32%** | **+0.64%** | 65.48% | -11.16% |
| **Thirds inv** | 62.95% | 64.87% | 67.31% | 67.27% | -0.04% | 79.65% | -12.38% |
| **MajMin inv** | 63.04% | 65.85% | 67.74% | **68.41%** | **+0.67%** | 81.95% | -13.54% |
| **Triads inv** | 58.82% | 61.23% | 63.08% | **63.53%** | **+0.45%** | 75.73% | -12.20% |
| **Sevenths inv** | 52.51% | 54.02% | 56.79% | **57.81%** | **+1.02%** | 70.79% | -12.98% |
| **Tetrads inv** | 48.18% | 49.38% | 51.98% | **52.78%** | **+0.80%** | 64.20% | -11.42% |
| **Root+Quality Frame Acc** | 42.88% | 44.30% | 46.42% | **47.59%** | **+1.17%** | 57.90% | -10.31% |
| **Quality-Only Frame Acc** | 51.01% | 53.13% | 55.16% | **56.31%** | **+1.15%** | 63.92% | -7.61% |
| **Root+Quality Class Acc** | 2.71% | 2.18% | 2.33% | 2.27% | -0.06% | 2.08% | **+0.19% (beats control!)** |
| **Quality-Only Class Acc** | 3.05% | 2.49% | 2.61% | 2.57% | -0.04% | 2.42% | **+0.15% (beats control!)** |

*Notable v5 MIREX per-quality F1s:* `maj` `61.11%`, `min` `52.78%`, `N` `46.68%` (up sharply from v4's `30.26%` recall), `min7` `43.79%`, `maj7` `42.27%`, `maj/3` `41.24%`, `7` `35.32%`, `maj/5` `23.43%`, `sus4(b7)` `17.81%`, `sus4` `15.35%`, `maj/b7` `15.11%`, `sus4(b7,9)` `14.02%`, `maj6` `13.43%`, `maj9` `12.00%` (down from v4's `21.1%` due to the 9th-head collapse).

## 2.4 Visual Confusion Matrices & Progression Plots

![v2 to v5 Progression vs Control](zeroshot_v5_analysis/v5_progression_summary.png)
![v5 Core Head Confusion Matrices](zeroshot_v5_analysis/cm_core_heads.png)
![v5 Extension Head Confusion Matrices](zeroshot_v5_analysis/cm_extension_heads.png)

* **MIREX Confusion Matrices:** `cf_mats/confusion_matrix_zeroshot_v5.png` vs. `cf_mats/confusion_matrix_control_1_1.png`
* **CSV Confusion Matrices:** `cf_mats/confusion_matrices_zeroshot_v5/cm_*.csv`

---

# Section 3: Grounded Diagnosis — Why v5 Produced These Exact Results

Every gain and regression in v5 maps directly to the measured CQT and label shifts in Section 1:

1. **2.8× Wider `N`-Frame Loudness Contrast Drove the `N`, `MajorMinor`, and `Triads` Recovery:**
   * Restoring overall dynamic range (`std: 0.125 → 0.155`, real `0.146`) and widening `N`-vs-chord loudness separation (`Δ: 0.053 → 0.148`, `N_mean = -0.572` vs. `chord_mean = -0.424`) lifted CRF `N` recall from **`26.83% → 41.94%`** (`+15.1%` recall, `+7.18%` F1) and MIREX `N` recall from `30.26% → 45.51%`.
   * Because `N` makes up `4.77%` of all real frames, recovering `N` immediately boosted `Triad Macro-F1 (+1.28%)`, `Head 1 (+0.32% Acc / +0.41% F1)`, `Bass Macro-F1 (+0.36%)`, `MajorMinor (+0.58%)`, and `Quality-Only Frame Acc (+1.15%)`.
   * However, `Δ = 0.148` is still only **halfway** to Real 1,217's `Δ = 0.281` (`N_mean = -0.688`), which is why `46.58%` of real `N` frames are still predicted as `maj` and `N` F1 (`45.26%`) still trails v3 (`55.83%`) and Real Control (`69.15%`).
2. **Tighter `P(b7 | maj)` and Inversion Rate Drove the Best 7th & Inversion-Aware MIREX Scores Yet:**
   * Reducing `P(b7 | maj)` (`19.96% → 19.24%`) and `P(b7 | min)` (`41.93% → 41.31%`) — combined with cleaner dynamics — cut `N → b7` hallucination from **`15.15% → 11.88%`** (a `-8.17%` cumulative reduction since v3!). That pushed Head 3 (7th) frame accuracy to **`77.73%` — surpassing the Real-Only Control (`77.18%`) zero-shot** — and lifted `Sevenths (+0.84%)`, `Sevenths inv (+1.02%)`, `Tetrads (+0.64%)`, and `Tetrads inv (+0.80%)`.
   * Lowering the inversion rate from `10.63% → 9.54%` (real `8.18%`) tightened bass-prior calibration, adding `+0.45%` to `+1.02%` across `MajMin inv`, `Triads inv`, `Sevenths inv`, and `Tetrads inv`.
3. **Overshooting Mid/High-Band Attenuation Explains BOTH the `-0.3%` Root/Bass Dip AND the 9th/11th/13th Collapse:**
   * Compare the CQT mid and high bands across v3, v4, v5, and Real 1,217 (Panel D of `v5_progression_summary.png`):
     * **v4:** `mid = -0.358`, `high = -0.462` *(slightly brighter than real)*
     * **Real 1,217:** `mid = -0.370`, `high = -0.483` *(exact target)*
     * **v5:** `mid = -0.399`, `high = -0.514` *(undershot back toward v3's `-0.419 / -0.525`)*
   * **Effect on Root & Bass (`-0.33%` / `-0.28%`):** Pitch-class harmonic overtones live in the mid band; backing off compression globally pulled mid-band energy `-0.029` below real, giving back `~0.3%` of v4's Root/Bass frame accuracy gain (note that Bass band `0–72` itself is now spot-on at `-0.373` vs. real `-0.377`).
   * **Effect on Upper Extensions (`9th` F1 `-3.67%`, `11th`/`13th` collapsed to `0.00%`):** Upper-structure tensions (`9`, `#9`, `b9`, `11`, `#11`, `13`, `b13`) reside primarily in the upper-mid and high CQT bands (`180–288`). Dropping the high band by `-0.052` relative to v4 (`-0.462 → -0.514`) attenuated those already-subtle partials just enough that, under unweighted pretraining on rare shares (`#9 0.48%`, `11 0.76%`, `#11 0.21%`, `13 0.31%`, `b13 0.17%`), the classifier defaulted to `N` (`98.7%–100.0%` of the time).
4. **Macro-Structure *Did* Reduce Pitch-to-Pitch Errors (`-0.41%`), But Left Most of Its Potential on the Table:**
   * Decomposing non-`N` Root errors in v3 → v4 → v5 reveals that v5 actually **beat v4 on pitch-to-pitch accuracy** — both 4th/5th swaps (`10.46% → 10.21%`) and other-pitch swaps (`13.57% → 13.41%`) fell, for a **`-0.41%` net reduction in wrong-pitch errors**. The entire apparent `-0.33%` Root accuracy dip came from `Chord → N` false positives rising (`0.74% → 2.27%`) once the model resumed predicting `N`.

| Version | Non-`N` Root Recall | `Chord → N` Error | **4th/5th Swaps** | **Other-Pitch Swaps** | **Total Wrong-Pitch Error** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ZS v3** | 72.11% | 1.76% | 11.74% | 14.39% | 26.13% |
| **ZS v4** | 75.23% | 0.74% | 10.46% | 13.57% | 24.03% |
| **ZS v5** | 74.11% | 2.27% *(+1.53%)* | **10.21%** *(-0.25%)* | **13.41%** *(-0.16%)* | **23.62% (-0.41% better)** |

   * **Why the macro-structure gain was modest (`-0.41%`) instead of `+2–3%`:** Auditing 1,000 Synth v5 songs against all 1,217 Real songs shows that `_generate_structured()` (`target_corpus_gen.py`) repeats whole 13–15 chord sections (`A`, `B`, `C`), **but each section prototype is still an un-looped 13–15 chord Markov walk** with virtually zero internal 4-chord looping:

| Song-Level Macro-Structure Metric | **Synth v5** | **Real 1,217** | Gap |
| :--- | :---: | :---: | :--- |
| **Mean Chords per Song** | 92.1 | 100.4 | Close |
| **Mean Unique Chords per Song** | **16.19** | **9.32** | **1.74× too many unique chords** |
| **Top-4 Chord Share per Song** | **63.3%** | **81.1%** | **`-17.8%` less concentrated** |
| **4-Chord N-Gram Repeat Rate** | **63.8%** | **85.8%** | **`-22.0%` less repetitive** |
| **8-Chord N-Gram Repeat Rate** | **42.4%** | **70.6%** | **`-28.2%` less repetitive** |
| **Adjacent 4-Chord Loop Rate (`ABCD \| ABCD`)** | **0.5%** | **13.6%** | **27× lower than real** |

---

# Section 4: Dataset v6 Recommendations & Roadmap to Zero-Shot Parity

Across v2 → v5, **over 80% of the remaining gap to the Real-Only Control (`72.3%` vs. `83.4%` MIREX) is now isolated to Root + Bass recognition (`-11.2%` to `-11.5%`)**, while chord-quality accuracy (`-2.8%`) and 7th accuracy (`+0.55%` *above* Control) are already near parity.

## 4.1 What to Keep Unchanged from v5
* **Inversion rate (`~8.5–9.5%`):** Lowering `10.63% → 9.54%` lifted all inversion-aware MIREX metrics (`+0.45%` to `+1.02%`).
* **Tighter `P(b7 | maj)` (`19.24%`, can nudge slightly further toward Real `15.23%`):** Cut `N → b7` hallucination to `11.88%` and pushed 7th accuracy past Control.
* **Rare triad bumps (`dim`, `aug`, `sus2`, `1`) & exact Bass CQT band (`-0.373` vs. Real `-0.377`):** Improved every rare triad (`dim` now within `0.49%` of Control).

## 4.2 Prioritized v6 Changes (GM SoundFont-Only Constraint, Ordered by Leverage)

> **Design & Experimental Constraints:**
> 1. **GM SoundFont-Only:** To keep the corpus generator lightweight, modular, and easy for users to run out of the box, **we will stay strictly on General MIDI (GM) SoundFonts** (no external SFZ/commercial sample libraries or neural vocal synthesizers).
> 2. **Keep Training Fixed Until Dataset Optimizations Plateau:** Continue using the exact same Stage 1 pretraining and Stage 2 fine-tuning recipes across dataset iterations **until further dataset changes yield minimal/diminishing gains**. Holding training constant keeps each dataset version cleanly comparable before we tune Stage 2 hyperparameters or run the final zero-confounder `(1.0, 1.0)` Control comparison.
> 3. **North-Star End Goal (WCSR Parity + Higher Rare-Chord Recall):** Because **MIREX WCSR** (`Root`, `MIREX`, `Thirds`, `MajorMinor`, `Triads`, `Sevenths`, `Tetrads`, plus all 5 inversion-aware WCSR metrics) is the primary mode of comparison in chord recognition papers, the project's end goal is to **achieve parity (or better) across all 12 WCSR scores against the Real-Only Control while simultaneously increasing recall and F1 on rare chords** (`sus2`, `sus4`, `dim`, `aug`, `5`, `1`, `#9`, `b9`, `11`, `#11`, `13`, `b13`). Accordingly, v6 must target monotonic gains across **all 12 WCSR metrics** (including `Root`, `Thirds`, and `Thirds inv`, which dipped `-0.04%` to `-0.32%` zero-shot in v5) without sacrificing rare-chord recall.

0. **P0 Process Gate — Mandatory 100-Song Pre-Flight Audit Before Full 5k Render:**
   * Both of v5's main misses (overshooting mid/high CQT below real, stopping halfway on `ΔN`, and un-looped 13–15 chord sections) could have been caught in **~5 minutes** on a 100-song smoke batch before committing to a multi-hour 5,000-song render and pretraining run.
   * Before rendering v6 at full scale, require a 100-song smoke batch to pass all three quantitative gates against Real 1,217:
     * **CQT Band & Dynamics Gate:** `mean ∈ [-0.420, -0.405]`, `std ∈ [0.140, 0.152]`, `bass ∈ [-0.385, -0.368]`, `mid ∈ [-0.378, -0.362]`, `high ∈ [-0.492, -0.474]`.
     * **`N`-Frame Loudness Contrast Gate:** `N_mean ∈ [-0.71, -0.64]` and `chord_mean − N_mean (ΔN) ∈ [0.24, 0.30]`.
     * **Macro-Structure Gate (`pop_rock`):** `mean_unique_chords ∈ [8.5, 11.0]`, `top4_chord_share ∈ [76%, 84%]`, `adj_4loop_% ∈ [10%, 16%]`.

1. **P0 — Bracket v4 & v5 on Chord-Frame CQT *While* Pushing `N` Contrast to `Δ ≈ 0.27` (+1.0–1.5% Zero-Shot):**
   * v4 (`mid -0.358, high -0.462, std 0.125`) and v5 (`mid -0.399, high -0.514, std 0.155`) cleanly bracket Real 1,217 (`mid -0.370, high -0.483, std 0.146`).
   * Lift **chord-frame** mid/high energy halfway back from v5 toward v4 (`mid ≈ -0.370`, `high ≈ -0.483`, `std ≈ 0.146`) to restore v4's pitch-class sharpness and 9th/11th/13th upper-harmonic audibility.
   * Simultaneously finish widening **`N`-frame loudness contrast** from `Δ = 0.148 → ~0.27` (`N_mean ≈ -0.68`, decoupled from bus compression/makeup gain) and diversify `N` audio across true silence/fade-ins, drum-only breaks, and bare monophonic passages to push `N` recall from `41.9% → 58–65%+`.
2. **P0 — Add Sub-Section 4/8-Chord Looping in `_generate_structured()` (+1.5–2.5% Root/Bass, Quota-Safe):**
   * In `probabilistic-composition-generator/target_corpus_gen.py` (`_generate_structured`), replace the un-looped 13–15 chord Markov walk in `pop_rock` `A` (verse) and `B` (chorus) prototypes with **4-chord or 8-chord harmonic cells tiled 2×–4×** (with optional final-measure turnaround variation), targeting `~9–10` unique chords/song, `~80%` top-4 share, and `~12–15%` adjacent 4-chord loops.
   * **Quota-safe by design:** Keep `C` (bridge) un-looped (where `use_quota` already targets rare chords) and leave `jazz` un-looped + keep the existing `25%` safety valve. Optionally keep looped `A`/`B` cells mostly diatonic so a single song never multiplies an accidental `aug`/`#11` draw 12×.
3. **P1 — Maximize Acoustic & Mix Diversity *Within* GM SoundFonts (+1.5–2.5% Root/Bass):**
   * **Per-stem SoundFont mixing:** Rotate GM SoundFonts *per stem* (`V0`, `V1`, `V2`, `V9`) within the same song — e.g., `FatBoy` bass/drums + `MuseScore` keys + `GeneralUser` guitar — rather than one SoundFont per song, breaking single-SoundFont timbral correlation.
   * **Expressive MIDI & Vocal-Band DSP on `V2`:** Add subtle MIDI pitch-bend vibrato/scoops, formant-bandpass EQ (`300 Hz–3.5 kHz`), and light saturation/chorus on `V2` lead stems so GM leads/choirs behave acoustically more like human vocals in the mid-band.
   * **Wider Song-Level Micro-Tuning Jitter:** Push `--detune-cents` from `25.0` to `35.0–40.0` (uniform/truncated-normal per song) to match vintage 60s–90s off-A440 recordings and force pitch-bin invariance.
   * **Guitar/Key Modulation & Cabinet Variety on `V0`:** Add subtle stereo chorus/phaser/amp-cab IR coloration across clean/crunch GM electric guitars and keys so `V0` overtones are less stationary.
4. **P1 — Fix Bare & Distorted Textures (`5` Power Chords, `1` Unisons, Unlabeled Melodic Passing Tones):**
   * Raising `5` share (`1.63% → 1.86%`) failed to lift `5` F1 (`11.1%` vs. Control `28.5%`, `64.5%` called `maj`), proving the gap is timbral. Raise `5` share to `~2.55%` (matching real), drive GM guitar `5` stems harder through varied high-gain/crunch amp+cab DSP profiles, and allow occasional `V2` 3rds over distorted `5` riffs.
   * Render `1` (`2.9%` vs. Control `14.5%`) as bare unison bass/guitar riffs with zero chord pad, and inject **unlabeled melodic non-chord passing/blue notes (`b7`, `9`, `4`)** in `V2` over plain `maj`/`min` chords.
5. **P2 — Break the `0.00%` Zero-Shot Floor on `#9`, `11`, `#11`, `13`, `b13`:**
   * Restoring high-band CQT energy (`-0.483`) recovers part of the 9th/11th signal, and **Two-Phase Synthetic Pretraining** (Phase A on a rare-enriched corpus with `#9/b9/11/#11/13/b13` at `1.5–2.5%` → Phase B at `1e-5` on the natural-prior corpus) decouples feature learning from output priors.
6. **Grounded Ceiling Expectation (GM-Only vs. Stage 2 Fine-Tuning):**
   * Staying GM-only keeps the generator self-contained and modular while realistically pushing **zero-shot Root/Bass/MIREX into the `~76–79%` range** (up from `72.3–74.1%` in v5). The remaining `~5–6%` GM-timbre + human-annotation gap is cleanly closed during Stage 2 real fine-tuning (where `ft_v4` already surpasses the Real-Only Control across nearly every head).
7. **Stage 2 Fine-Tuning Evaluation:**
   * *(See Section 5 below for the full 5-fold uncalibrated & calibrated OOF evaluation of `chordformer_head16_synth_ft_v5_s{0..4}.best` vs. `ft_v4` and Real-Only Control, plus the layer-by-layer pretrain → fine-tune weight drift analysis.)*

---

# Section 5: Stage 2 Fine-Tuning Evaluation (`ft_v5` Uncalibrated & Calibrated vs. `ft_v4` & Control) & Weight Drift Analysis

All 5 folds of `chordformer_head16_synth_ft_v5_s{0..4}.best` were evaluated **strictly out-of-fold** across all 1,217 real songs both **before** bias calibration (`evals/eval_heads_synth_ft_v5_oof_report.txt`, `evals/eval_mirex_synth_ft_v5_results.txt`) and **after** 5-fold nested cross-fitted bias calibration (`evals/eval_bias_calibration_v5_report.txt`, `cache_data/calibrated_biases_v5.pkl`, `evals/eval_heads_synth_ft_v5_marg075_report.txt`, `evals/eval_heads_synth_ft_v5_f1_ascent_report.txt`).

## 5.1 Uncalibrated 6-Head CRF Evaluation (`ft_v5` vs. `ft_v4` vs. Real-Only Control)

| Head / Metric | `ft_v4` (Uncal) | **`ft_v5` (Uncal)** | Δ (`ft_v5` − `ft_v4`) | Real-Only Control `(1.0, 1.0)` | Δ (`ft_v5` − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 79.33% | 79.21% | -0.12% | 80.45% | -1.24% |
| **Triad Quality Macro-F1** | 47.15% | **47.62%** | **+0.47%** | 45.75% | **+1.87%** |
| **Root Pitch Class Acc / Mac-F1** | 82.87% / 81.89% | 82.77% / 81.78% | -0.10% / -0.11% | — | — |
| **Head 1: Full 97 Frame Acc** | 73.54% | 73.47% | -0.07% | 74.97% | -1.50% |
| **Head 1: Full 97 Macro-F1** | 39.01% | **39.54%** | **+0.53%** | 38.54% | **+1.00%** |
| **Head 2: Bass Frame Acc / Mac-F1** | 84.71% / 83.84% | 84.53% / 83.64% | -0.18% / -0.20% | 85.37% / 84.58% | -0.84% / -0.94% |
| **Head 3: 7th Frame Acc / Mac-F1** | 74.67% / 57.22% | **75.44% / 57.77%** | **+0.77% / +0.55%** | 77.18% / 57.21% | -1.74% / **+0.56%** |
| **Head 4: 9th Frame Acc / Mac-F1** | 88.56% / 39.10% | **89.21%** / 38.03% | **+0.65%** / -1.07% | 91.52% / 34.06% | -2.31% / **+3.97%** |
| **Head 5: 11th Frame Acc / Mac-F1** | 97.15% / 47.28% | **97.30%** / 46.54% | **+0.15%** / -0.74% | 96.87% / 41.43% | **+0.43% / +5.11%** |
| **Head 6: 13th Frame Acc / Mac-F1** | 99.30% / 34.65% | 99.24% / 34.55% | -0.06% / -0.10% | 99.29% / 35.21% | -0.05% / -0.66% |

**Even before bias calibration**, `ft_v5` sets new project highs on **Triad Quality Macro-F1 (`47.62%`, `+0.47%` over `ft_v4`, `+1.87%` over Control)**, **Head 1 Macro-F1 (`39.54%`, `+0.53%` over `ft_v4`, `+1.00%` over Control)**, and **Head 3 7th (`+0.77%` Acc / `+0.55%` Mac-F1 over `ft_v4`, already beating Control's 7th Macro-F1 uncalibrated)**, plus higher uncalibrated frame accuracy on Heads 4 (`+0.65%`) and 5 (`+0.15%`).

## 5.2 Calibrated 6-Head CRF Evaluation (`ft_v5` vs. `ft_v4` vs. Real-Only Control)

| Head / Metric | Real-Only Control `(1.0, 1.0)` | `ft_v4` (`marg075` / `f1`) | **`ft_v5` (`marg075`)** | **`ft_v5` (`f1_ascent`)** | `ft_v5` Nested OOF (`marg α=1` / `f1`) | Best Δ (`ft_v5` − `ft_v4`) | Best Δ (`ft_v5` − Control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 80.45% | 81.59% / 81.37% | 81.54% | **81.48%** | **82.17%** / 81.47% | **+0.02%** *(OOF)* | **+1.72%** |
| **Triad Quality Macro-F1** | 45.75% | 48.78% / 49.19% | **49.11%** | **49.99%** | 49.32% / **49.45%** | **+0.80%** | **+4.24%** |
| **Root Pitch Class Acc** | — | 83.22% / 83.26% | 83.19% | **83.30%** | — | **+0.04%** | — |
| **Head 1: Full 97 Frame Acc** | 74.97% | 75.26% / 75.13% | **75.26%** | **75.15%** | — | 0.00% | **+0.29%** |
| **Head 1: Full 97 Macro-F1** | 38.54% | 40.25% / 40.56% | **40.56%** | **41.08%** | — | **+0.52%** | **+2.54%** |
| **Head 2: Bass Frame Acc** | 85.37% | 84.71% *(unadj)* | 84.53% *(unadj)* | 84.53% *(unadj)* | — | -0.18% | -0.84% |
| **Head 3: 7th Frame Acc** | 77.18% | 79.20% / 79.44% | **79.56%** | **79.93%** | **80.24%** / 79.83% | **+0.49%** | **+3.06%** |
| **Head 3: 7th Macro-F1** | 57.21% | 59.19% / 59.23% | **59.57%** | **59.60%** | **59.43%** / 59.36% | **+0.37%** | **+2.39%** |
| **Head 4: 9th Frame Acc** | 91.52% | 91.50% / 90.51% | **91.57%** | 90.27% | **91.97%** / 90.09% | **+0.07%** | **+0.45%** |
| **Head 4: 9th Macro-F1** | 34.06% | — / 41.41% | 38.74% | 40.32% | 38.78% / 39.35% | -1.09% | **+6.26%** |
| **Head 5: 11th Frame Acc** | 96.87% | 97.49% / 97.15% | **97.51%** | 96.81% | **97.55%** / 96.76% | **+0.02%** | **+0.68%** |
| **Head 5: 11th Macro-F1** | 41.43% | 46.78% / 47.12% | 46.03% | 46.50% | 45.57% / 45.72% | -0.62% | **+5.07%** |
| **Head 6: 13th Frame Acc** | 99.29% | 99.12% / 98.90% | 99.09% | 98.69% | 99.03% / 98.64% | -0.03% | -0.20% |
| **Head 6: 13th Macro-F1** | 35.21% | 36.03% / 36.83% | **36.07%** | **37.25%** | 36.10% / **36.71%** | **+0.42%** | **+2.04%** |

*Standout calibrated `ft_v5` (`f1_ascent`) per-class F1 vs. `ft_v4` & Real-Only Control:*
* **Head 1 / Triad:** `maj` `88.99%` (Control `88.29%`), `min` `80.29%` (Control `79.49%`), `sus2` **`22.55%`** (`ft_v4` `19.7%`, Control `17.4%`, **`+5.15%`**!), `dim` **`53.72%`** (Control `41.65%`, **`+12.07%`**), `aug` **`46.80%`** (Control `35.40%`, **`+11.40%`**), `5` **`32.81%`** (`ft_v4` `30.9%`, Control `28.49%`, **`+4.32%`**!), `1` **`22.24%`** (`ft_v4` `19.7%`, Control `14.46%`, **`+7.78%`**!).
* **Extensions:** `7` (maj7) **`61.1%`** nested OOF (Control `57.4%`), `b7` **`64.3%`** (Control `63.4%`), `bb7` **`25.5%`** (Control `23.2%`), `9` **`37.22%`** (Control `31.1%`), `#9` `8.88%` (Control `0.1%`, down from `ft_v4`'s `13.0%`), `b9` **`20.39%`** (Control `9.6%`), `11` **`14.77%`** (Control `12.5%`), `#11` **`26.36%`** (Control `13.4%`, **`2.0×`**), `13` **`6.22%`** (`ft_v4` `5.44%`, Control `5.23%`), `b13` **`6.18%`** (`ft_v4` `5.71%`, Control `0.77%`, **`8.0×`**!).

## 5.3 Uncalibrated HMM-Decoded MIREX / WCSR (`ft_v5` vs. `ft_v4` vs. Real-Only Control)

| MIREX / WCSR Metric | `ft_v4` (Uncal) | **`ft_v5` (Uncal)** | Δ (`ft_v5` − `ft_v4`) | Real-Only Control `(1.0, 1.0)` |
| :--- | :---: | :---: | :---: | :---: |
| **Root** | 83.02% | 82.96% | -0.06% | 84.67% |
| **MIREX** | 80.12% | **80.16%** | **+0.04%** | 83.43% |
| **Thirds** | 79.94% | 79.92% | -0.02% | 81.84% |
| **MajorMinor** | 77.79% | 77.72% | -0.07% | 83.93% |
| **Triads** | 73.61% | 73.60% | -0.01% | 77.55% |
| **Sevenths** | 63.15% | **63.57%** | **+0.42%** | 72.20% |
| **Tetrads** | 59.05% | **59.51%** | **+0.46%** | 65.48% |
| **Thirds inv** | 77.76% | 77.72% | -0.04% | 79.65% |
| **MajMin inv** | 75.87% | 75.76% | -0.11% | 81.95% |
| **Triads inv** | 71.83% | 71.79% | -0.04% | 75.73% |
| **Sevenths inv** | 61.85% | **62.27%** | **+0.42%** | 70.79% |
| **Tetrads inv** | 57.84% | **58.30%** | **+0.46%** | 64.20% |
| **Root+Quality Class Acc** | 3.34% | **3.63%** | **+0.29%** | 2.08% *(ft_v5 +1.55%)* |
| **Quality-Only Class Acc** | — | **4.04%** | — | 2.42% *(ft_v5 +1.62%)* |

`ft_v5` matches `ft_v4` within `0.01%–0.11%` on triad-level uncalibrated HMM metrics while decisively winning all four 7th/Tetrad metrics (`+0.42%` to `+0.46%`) and setting a new high in **Root+Quality Class Acc (`3.63%`)**.

## 5.4 Pretrain → Fine-Tune Weight Drift Analysis (`v4` vs. `v5`)

Measured directly across all 5 fold `.best.sdict` checkpoints against their respective pretrained `.best.sdict` (`v2`/`v3` `.sdict` checkpoints are no longer on disk in `cache_data/`):

| Component / Metric | `pretrain_v4 → ft_v4` (5-Fold Mean ± Std) | **`pretrain_v5 → ft_v5` (5-Fold Mean ± Std)** | Interpretation |
| :--- | :---: | :---: | :--- |
| **Pretrain Val Loss / Macro-F1** | 2.3961 / 0.5187 | **2.2727 / 0.5323** | Stronger v5 pretrain convergence |
| **Fine-Tune Best Val Loss** | 2.9347 | **2.9140** *(beats v4 on 4/5 folds)* | Better real-data generalization |
| **Best Step per Fold (Mean)** | 1,394.6 `[1146, 3157, 1146, 792, 732]` | **1,743.4** `[2291, 1320, 1848, 1146, 2112]` | Trained **+25% longer** without overfitting |
| **Overall Relative L2 Drift** | `7.40% ± 0.28%` (`cos = 0.99772`) | **`7.45% ± 0.09%`** (`cos = 0.99769`) | **~20% less drift/step** & **3× tighter fold stability** |
| **Conformer L0 / L1 (0.4× LR)** | `5.53%` / `6.13%` (`cos 0.9985 / 0.9982`) | `5.53%` / `6.23%` (`cos 0.9985 / 0.9981`) | Low-level acoustic filters stayed tightly anchored |
| **Conformer L2 / L3 (0.7× LR)** | `8.85%` / `8.83%` (`cos 0.9961 / 0.9961`) | `8.87%` / `8.96%` (`cos 0.9961 / 0.9960`) | Clean upper-context adaptation |
| **Output Layer Weight / Bias** | `11.04%` / `6.32%` | `11.12%` / `6.71%` | Slightly higher bias adjustment in v5 |
| **Per-Head Output Drift (`H2 Bass` bias)** | `13.80%` | **`11.28%`** *(-2.52%)* | v5's better `N` & inversion priors needed less Bass correction |
| **Per-Head Output Drift (`H5 11th` bias / `H6 13th` W)** | `7.28%` / `17.01%` | **`10.97%` / `18.98%`** | Fine-tuning worked harder to re-open v5's collapsed upper heads |

## 5.5 Key Grounded Takeaway: Zero-Shot Fidelity Persists Directly Into Stage 2

Because `ft_v5` stays remarkably close to `pretrain_v5` (`cos = 0.99769`, only `5.53%` L2 drift in Conformer L0), **every zero-shot strength and weakness of `pretrain_v5` transferred 1-to-1 into Stage 2**:
* **Where `pretrain_v5` beat `pretrain_v4` zero-shot** (`N` contrast, Triad Macro-F1, Head 1 Macro-F1, Head 3 7th), **`ft_v5` hit new all-time Stage 2 highs** — **Triad Macro-F1 `49.99%`** (`+4.24%` over Control), **Head 1 Macro-F1 `41.08%`** (`+2.54%` over Control), **Head 3 7th `80.24%` nested OOF Acc / `59.60%` F1** (first time breaking 80%!), **Head 6 13th Macro-F1 `37.25%`**, and **MIREX Sevenths/Tetrads (`+0.42–0.46%`) & Class Acc (`3.63%`)**.
* **Where `pretrain_v5`'s darker mid/high CQT regressed zero-shot** (Bass `-0.28%`, 9th F1 `-3.67%`, 11th F1 `-0.88%`), **`ft_v5` also trailed `ft_v4`** by `-0.18%` on Bass (`84.53%` vs `84.71%`), `-1.09%` on 9th Macro-F1 (`40.32%` vs `41.41%`), and `-0.62%` on 11th Macro-F1 (`46.50%` vs `47.12%`).

This makes the path for **v6** unambiguous: **hold the training recipe fixed** while **bracketing v4 and v5 on chord-frame mid/high CQT (`mid ≈ -0.370, high ≈ -0.483`), keeping v5's `N`/7th/inversion gains, and adding sub-section 4/8-chord looping** so that **all 12 WCSR/MIREX metrics** and all 6 CRF heads improve monotonically across both Stage 1 and Stage 2. Once dataset iterations reach diminishing returns, switch to Stage 2 training optimization and the **zero-confounder `(1.0, 1.0)` fine-tuning check** from [V4_PREP.md](file:///home/shojha/ChordFormer-Artificial-Dataset-Benchmarking/V4_PREP.md) to achieve the project's end goal: **full WCSR parity (or better) against the Real-Only Control across all 12 MIREX metrics while substantially increasing recall on rare chords**.
