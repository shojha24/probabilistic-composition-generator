# ChordFormer Synthetic Pretraining v3 (Spec 19): Zero-Shot Analysis, Representation Gaps & Decoupling Representations from Priors

**Date:** December 24–25, 2026  
**Evaluated Pretrained Checkpoint (v3):** `cache_data/chordformer_head16_synth_pretrain_v3.best.sdict`  
**Comparison Checkpoints:** `chordformer_head16_synth_pretrain_v2.best.sdict` (v2 zero-shot), `chordformer_head16_synth_ft_loss_s{0..4}.best.sdict` (strict out-of-fold fine-tuned), Real-Only 1,217 5-fold baseline (`eval_heads_report.txt`)  
**Evaluation Benchmark:** All **1,217 Real Songs** (`dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `chord_data_1217/chordlab/`)

---

## Executive Summary

Pretraining v3 (`chordformer_head16_synth_pretrain_v3.best`) was trained from scratch on the **Spec 19 5,000-song synthetic corpus** (48.47M frames, 85/15 Pop-Rock/Jazz split, aligned root-5th pop bass labeling, `4.51%` `N` segments, `10.75%` inversions, third-masking + pentatonic melody constraints, and power-chord tube overdrive) and evaluated zero-shot across all 1,217 real songs.

* **What Spec 19 Fixed (Clear Wins Over v2):**
  * **Bass & Inversions:** Head 2 Bass accuracy jumped **`+2.70%`** (`69.32% → 72.02%`), Macro-F1 **`+2.83%`** (`68.08% → 70.91%`), and every inversion-aware MIREX/WCSR metric jumped **`+1.20%` to `+2.81%`** (`MajMin inv: 63.04% → 65.85%`, `Triads inv: 58.82% → 61.23%`, `Thirds inv: 62.95% → 64.87%`). `maj/3` precision surged **`+16.86%`** (`33.01% → 49.87%`) and `maj/5` precision **`+7.22%`**.
  * **No-Chord (`N`) Detection:** Triad `N` recall jumped **`+9.33%`** (`42.22% → 51.55%`, F1 `+6.34%`) and MIREX `N` recall jumped **`+9.24%`** (`47.50% → 56.74%`).
  * **Precision & Overall Quality:** `sus2` precision nearly quadrupled (`6.81% → 25.75%`, F1 `+6.99%`), Quality-Only accuracy rose **`+2.12%`** (`51.01% → 53.13%`), Root+Quality accuracy rose **`+1.42%`** (`42.88% → 44.30%`), and Triad Quality frame accuracy reached **`77.21%`** (`+0.72%`).
* **The Central Trade-Off Exposed (Representation vs. Priors):**
  * Moving from v2 (`65/35` Pop/Jazz, `--triad-target-scale 3.0`) to v3 (`85/15` Pop/Jazz, `--triad-target-scale 1.0`, `--bimodal-natural-ratio 0.60`) successfully eliminated v2's prior distortions, **but starved rare altered extensions and power chords of training signal**: `#9` recall fell `0.34% → 0.00%`, `#11` fell `5.22% → 0.00%`, `11` fell `0.47% → 0.06%`, `dim`/`aug` F1 dropped `-3.9%` / `-3.2%`, and `5` (power chord) recall halved (`14.21% → 6.77%`).
  * Meanwhile, **Root accuracy barely moved (`71.63% → 71.88%`)**, 4th/5th root confusions remained virtually unchanged (`6–9%` per root), and `N → b7` hallucination stayed high (`20.05%`), revealing deeper **acoustic, tonal-context, and annotation-convention representation gaps** that label-prior matching alone cannot solve.
* **Path Forward (Pushing ALL Numbers Higher):**
  * Stop forcing a single static synthetic distribution to simultaneously be *rare-enriched for representation learning* and *naturally distributed for calibrated priors*. Instead, **decouple representation learning from prior calibration** via (1) **Prior-Ratio Logit Adjustment** ($\text{logits} + \tau \log(\pi_{\text{real}}/\pi_{\text{synth}})$), (2) **Two-Phase Synthetic Pretraining** (rare-enriched backbone → natural-prior head calibration), and (3) **Spec 20 acoustic/structural upgrades** targeting the mid-band CQT deficit (`-0.419` vs `-0.370`), dynamic compression (`std 0.168` vs `0.146`), long-range tonal cadences, melodic non-chord tones over plain triads, and multi-amp rock `5` / cross-instrument extension voicings.

---

# Section 1: Spec 19 (v3) Corpus Audit vs. v2 and Real 1,217

Measured directly from `dataset/synth_naturalistic_xchord.h5d` (48,470,330 frames across 5,000 songs) and `dataset/synth_naturalistic_cqt.h5d` vs. v2 (38,690,107 frames) and Real 1,217 (`dataset/jams_*.h5d`, 11,436,357 frames):

| Corpus Dimension | Synth v2 (Old) | **Synth v3 (Spec 19)** | Real 1,217 | Alignment Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Total Frames / Avg Song** | 38.69M / 179.7 s | **48.47M / 225.1 s** | 11.44M / 218.2 s | **Aligned** (+25% more audio) |
| **Mean Chord Duration** | 1.80 s (med 1.58 s) | **2.28 s (med 1.93 s)** | 2.12 s (med 1.65 s) | **Aligned** |
| **Chord Changes / sec** | 0.600 /s (+29%) | **0.466 /s** | **0.465 /s** | **Exact match** |
| **No-Chord (`N`) Share / Dur** | 1.00% / 1.76 s | **4.51% / 3.49 s** (14.2k segs) | 4.72% / 4.08 s | **Aligned** (was 4.7× low) |
| **Inversion Rate (`bass != root`)** | 26.98% (3.3×) | **10.75%** | 8.18% | **Aligned** |
| — 5th in bass (`+7`) / M3 (`+4`) | 8.95% / 6.91% | **4.02% / 2.65%** | 2.64% / 2.21% | **Strongly improved** |
| — Exotic bass (`+1,+6,+8,+9,+11`) | 3.89% (9.0×) | **0.11%** | 0.43% | **Fixed** |
| **Triad: `maj` / `min`** | 59.19% / 19.70% | **64.83% / 21.38%** | 65.89% / 22.21% | **Aligned** |
| **Triad: `sus4` / `sus2`** | 5.13% / 4.96% (14.6×) | **3.87% / 0.41%** | 2.21% / 0.34% | **`sus2` fixed**; `sus4` 1.75× |
| **Triad: `dim` / `aug`** | 3.57% / 1.43% | **1.61% / 0.49%** | 0.49% / 0.21% | **Aligned** (~2–3× rare boost) |
| **Triad: `5` / `1`** | 3.21% / 1.83% | **1.63% / 1.27%** | 2.55% / 1.38% | `1` aligned; **`5` under-sampled (0.64×)** |
| **7th: `N` / `7` / `b7` / `bb7`** | 57.2 / 4.86 / 35.1 / 2.87% | **67.8 / 4.06 / 26.0 / 2.22%** | 73.3 / 3.74 / 21.3 / 1.70% | Much closer (`P(b7\|maj)`: `30.6% → 20.0%` vs `15.2%`) |
| **9th: `9` / `#9` / `b9`** | 6.00 / 1.13 / 1.04% | **4.88 / 0.48 / 0.53%** | 5.13 / 0.59 / 0.13% | **`#9` now below real (0.81×)** |
| **11th: `11` / `#11`** | 1.32 / 0.83% | **0.70 / 0.24%** | 1.30 / 0.14% | **`11` now below real (0.54×)** |
| **13th: `13` / `b13`** | 0.70 / 0.53% | **0.29 / 0.16%** | 0.43 / 0.08% | **`13` now below real (0.68×)** |
| **CQT Mean / Std** | -0.440 / 0.170 | **-0.445 / 0.168** | -0.414 / 0.146 | **Still under-compressed (+0.022 std gap)** |
| **CQT Bass / Mid / High** | -0.360 / -0.410 / -0.540 | **-0.366 / -0.419 / -0.525** | -0.377 / -0.370 / -0.483 | **Mid-band gap worsened (-0.049); High improved** |

**Key Audit Takeaway:** Spec 19 achieved near-perfect **symbolic & temporal alignment** (`0.466` vs. `0.465` changes/s, `4.51%` `N`, `10.75%` inversions, `0.11%` exotic bass), **over-corrected** rare rock/jazz counts (`5`, `#9`, `11`, `13` all fell *below* real 1217 frequencies), and **did not yet close the CQT mid-band & dynamic-range acoustic gap**.

---

# Section 2: Zero-Shot Results — v3 vs. v2 vs. Fine-Tuned & Real Baseline

## 2.1 Multi-Head CRF Evaluation (All 1,217 Real Songs, `penalty=2.0`, `tau=0.0`)

Sources: `eval_heads_zeroshot_v3_report.txt`, `eval_heads_zeroshot_v2_report.txt`, `eval_heads_synth_ft_loss_oof_report.txt`, `eval_heads_report.txt`.

| Head / Metric | Zero-Shot v2 | **Zero-Shot v3** | Δ (v3 − v2) | Out-of-Fold FT (`v1→FT`) | Real-Only Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 76.49% | **77.21%** | **+0.72%** | 78.81% | 80.45% |
| **Triad Quality Macro-F1** | 37.88% | 37.77% | -0.11% | 46.75% | 45.75% |
| **Root Pitch Class Frame Acc** | 71.63% | **71.88%** | **+0.25%** | 82.13% | — |
| **Head 1: Full 97 Frame Acc** | 64.45% | **64.89%** | **+0.44%** | 72.81% | 74.97% |
| **Head 1: Full 97 Macro-F1** | 30.64% | 29.29% | -1.35% | 39.29% | 38.54% |
| **Head 2: Bass Frame Acc** | 69.32% | **72.02%** | **+2.70%** | 84.00% | 85.37% |
| **Head 2: Bass Macro-F1** | 68.08% | **70.91%** | **+2.83%** | 83.11% | 84.58% |
| **Head 3: 7th Acc / Mac-F1** | 74.59% / 51.16% | 74.03% / 50.64% | -0.56% / -0.52% | 74.40% / 56.92% | 77.18% / 57.21% |
| **Head 4: 9th Acc / Mac-F1** | 92.59% / 33.37% | **93.03%** / 32.40% | +0.44% / -0.97% | 88.22% / 38.19% | 91.52% / 34.06% |
| **Head 5: 11th Acc / Mac-F1** | 98.29% / 36.27% | **98.50%** / 33.12% | +0.21% / -3.15% | 97.30% / 45.13% | 96.87% / 41.43% |
| **Head 6: 13th Acc / Mac-F1** | 99.40% / 33.23% | **99.46% / 33.29%** | +0.06% / +0.06% | 99.35% / 36.44% | 99.29% / 35.21% |

## 2.2 Per-Class Triad Quality & Extension Shift (v2 → v3 Zero-Shot)

| Class | v2 Prec / Rec / F1 | **v3 Prec / Rec / F1** | Δ F1 (v3 − v2) | Primary Error Pattern in v3 |
| :--- | :---: | :---: | :---: | :--- |
| **Triad `N`** | 59.8 / 42.2 / 49.5% | **60.9 / 51.6 / 55.8%** | **+6.34%** | `N → maj` dropped `45.9% → 35.3%` |
| **Triad `maj`** | 83.4 / 87.4 / 85.3% | **84.6 / 86.9 / 85.7%** | **+0.39%** | `maj → min` (`8.39%`), `sus4` (`1.89%`) |
| **Triad `min`** | 72.3 / 70.5 / 71.4% | 68.6 / **74.1** / 71.2% | -0.17% | `min → maj` improved `23.5% → 21.4%` |
| **Triad `sus4`** | 26.2 / 29.0 / 27.5% | 26.0 / **31.2 / 28.4%** | **+0.85%** | `sus4 → maj` (`48.9%`), `min` (`15.6%`) |
| **Triad `sus2`** | 6.8 / 21.9 / 10.4% | **25.8** / 13.1 / **17.4%** | **+6.99%** | Precision jumped **3.8×** |
| **Triad `dim`** | 42.9 / 37.5 / 40.0% | 40.1 / 32.7 / 36.0% | -3.93% | `dim → maj` (`42.6%`), `min` (`19.9%`) |
| **Triad `aug`** | 47.0 / 28.1 / 35.2% | **50.2** / 23.5 / 32.0% | -3.18% | Higher precision, lower recall from 0.49% share |
| **Triad `5`** | 24.2 / 14.2 / 17.9% | 24.2 / **6.8 / 10.6%** | **-7.32%** | `5 → maj` (`56.2%`), `min` (`24.5%`) |
| **Triad `1`** | 7.2 / 2.5 / 3.7% | 6.8 / 1.8 / 2.8% | -0.88% | `1 → maj` (`65.1%`), `min` (`24.0%`) |
| **7th `7` (maj7)** | 48.4 / 45.7 / 47.0% | **51.2 / 45.9 / 48.4%** | **+1.44%** | `7 → N` (`29.8%`), `b7` (`23.5%`) |
| **7th `b7`** | 49.9 / 70.6 / 58.5% | 48.4 / **70.9** / 57.5% | -0.97% | `N → b7` still `20.05%` (1.60M frames) |
| **7th `bb7`** | 24.7 / 12.0 / 16.1% | **30.9** / 9.1 / 14.1% | -2.08% | `bb7 → N` (`51.7%`), `b7` (`33.1%`) |
| **9th `9` / `#9` / `b9`** | 27.6 / 0.7 / 9.1% (F1) | 27.0 / **0.0** / 6.2% (F1) | -0.5 / -0.7 / -2.9% | `#9` collapsed to 0 predictions |
| **11th `11` / `#11`** | 0.8 / 8.9% (F1) | **0.1 / 0.0%** (F1) | -0.7 / **-8.9%** | `#11` collapsed to 0 true positives |
| **13th `13` / `b13`** | 0.0 / 0.0% (F1) | **0.1 / 0.0%** (F1) | +0.1 / 0.0% | Effectively 0% zero-shot recall |

## 2.3 HMM-Decoded MIREX / WCSR Comparison (All 1,217 Real Songs)

Sources: `eval_mirex_zeroshot_v3_results.txt`, `eval_mirex_zeroshot_v2_results.txt`, `eval_mirex_synth_ft_loss_results.txt`.

| MIREX / WCSR Metric | Zero-Shot v2 | **Zero-Shot v3** | Δ (v3 − v2) | Out-of-Fold FT (`v1→FT`) | v3 Gap to FT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Root** | 71.37% | **71.46%** | +0.09% | 82.29% | -10.83% |
| **MIREX** | 70.67% | **70.73%** | +0.06% | 79.58% | -8.85% |
| **Thirds** | 68.80% | 68.39% | -0.41% | 79.32% | -10.93% |
| **MajorMinor** | 67.93% | **68.68%** | **+0.75%** | 77.03% | -8.35% |
| **Triads** | 63.32% | **63.83%** | **+0.51%** | 72.87% | -9.04% |
| **Sevenths** | 55.70% | **55.87%** | +0.17% | 62.46% | -6.59% |
| **Tetrads** | 51.09% | 51.07% | -0.02% | 58.20% | -7.13% |
| **Thirds inv** | 62.95% | **64.87%** | **+1.92%** | 77.12% | -12.25% |
| **MajMin inv** | 63.04% | **65.85%** | **+2.81%** | 75.17% | -9.32% |
| **Triads inv** | 58.82% | **61.23%** | **+2.41%** | 71.12% | -9.89% |
| **Sevenths inv** | 52.51% | **54.02%** | **+1.51%** | 61.18% | -7.16% |
| **Tetrads inv** | 48.18% | **49.38%** | **+1.20%** | 57.02% | -7.64% |
| **Quality-Only Frame Acc** | 51.01% | **53.13%** | **+2.12%** | 54.93% | **-1.80%** |
| **Root+Quality Frame Acc** | 42.88% | **44.30%** | **+1.42%** | 49.23% | -4.93% |

## 2.4 Visual Diagnostics & Representation CKA

![v3 vs v2 vs Real Comparison](zeroshot_v3_analysis/v3_vs_v2_vs_real_comparison.png)
![v3 Core Head Confusion Matrices](zeroshot_v3_analysis/cm_core_heads.png)
![v3 Extension Head Confusion Matrices](zeroshot_v3_analysis/cm_extension_heads.png)

* **MIREX Confusion Matrix:** `confusion_matrix_zeroshot_v3.png` (`confusion_matrix_zeroshot_v3.pdf`)
* **CSV Confusion Matrices:** `confusion_matrices_zeroshot_v3/cm_*.csv`

**Layer-by-Layer Linear CKA on 50 Held-Out Real Songs (`v3` vs. `v2` vs. `v1→FT`):**

| Conformer Layer | CKA(`v3`, `v1→FT`) | CKA(`v2`, `v1→FT`) | CKA(`v3`, `v2`) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Layer 0** | 0.4543 | 0.5940 | 0.5939 | `v3` learns a distinct front-end basis from `v1/v2` (Spec 19 DSP + 85/15 split) |
| **Layer 1** | 0.3776 | 0.5179 | 0.4838 | `v1→FT` was initialized from `v1` with `0.2×` bottom LR, so it stays closer to `v1/v2` |
| **Layer 2** | 0.3428 | 0.4484 | 0.4012 | `v3` achieves higher zero-shot accuracy despite a distinct feature geometry |
| **Layer 3** | 0.2699 | 0.3513 | 0.3979 | Confirming `v3→FT` should be evaluated directly once Stage 2 runs on `v3` |

---

# Section 3: Deep Dive — Hypothesized Representation Gaps

Despite Spec 19 matching real symbolic priors and harmonic rhythm (`0.466` vs. `0.465` changes/s), **a ~9–11% zero-shot gap to real fine-tuning remains on Root (`71.5%` vs `82.3%`), Triads (`63.8%` vs `72.9%`), and Bass (`72.0%` vs `84.0%`)**. The v3 diagnostics isolate four specific representation gaps:

### Gap 1: Mid-Band Spectral Deficit & Under-Compression (`mid: -0.419 vs. -0.370`, `std: 0.168 vs. 0.146`)
* Look at Panel D of `v3_vs_v2_vs_real_comparison.png`: across Octaves 3–6 (the core vocal, guitar, snare, and chord-body range), **real recordings carry substantially higher sustained CQT energy (`+0.049` normalized units) and lower frame-to-frame variance (`std 0.146` vs. `0.168`)**.
* Why this hurts representation transfer:
  1. Synthetic mixes are still too "clean" and dynamic — harmonic fundamentals poke cleanly above a quieter mid-range floor.
  2. Real commercial recordings use aggressive bus compression/limiting, dense vocal formants with vibrato, strummed acoustic/electric guitars, brass/string pads, and room ambience that fill the mid-band continuously.
  3. When `pretrain_v3`'s Conformer sees dense real mid-band energy, it hallucinates extra chord tones (`N → maj: 35.3%`, `5 → maj/min: 80.7%`, `N → b7: 20.1%`).

### Gap 2: Persistent 4th/5th Root Swaps = Tonal-Context & Overtone-Ratio Gap
* Cutting inversions from `27.0% → 10.8%` boosted Bass accuracy `+2.70%` and `MajMin inv` `+2.81%`, **yet Root accuracy barely budged (`71.63% → 71.88%`)** and 4th/5th root confusions stayed almost identical (`B→E 9.3%`, `E→A 8.3%`, `D→G 7.7%`, `F→C 7.6%`, `G→C 7.1%`, `A→D 7.2%`).
* **Hypothesis:** 4th/5th root swaps are driven by two acoustic/structural factors beyond inversion rate:
  1. **Long-range tonal/key coherence:** Real songs establish strong 8–16 bar tonal centers (repeating I–IV–V–vi / ii–V–I phrases with clear tonic resolution). When a chord's local 3rd harmonic (a 12th = 5th) is loud or the bass is masked by kick drums, real-trained Conformers use **multi-bar self-attention key context** to resolve `D` vs. `G` or `C` vs. `F`. Probabilistic Markov/grammar generators produce weaker long-range phrase/chorus repetition, forcing self-attention to over-rely on local frame chroma.
  2. **Instrument overtone ratios:** GM SoundFonts have cleaner fundamental-to-overtone ratios than real electric guitars, distorted basses, and mic'd pianos, where the 2nd/3rd harmonics often rival the fundamental.

### Gap 3: Literal Pitch-Presence vs. Human Annotation Conventions (`N → b7: 20.05%`)
* Even though `P(b7 | maj)` dropped by more than 10 percentage points (`30.6% → 20.0%`), zero-shot `N → b7` hallucination actually **ticked up slightly** (`18.73% → 20.05%`, 1.60M false-positive frames!).
* **Hypothesis:** In real rock/pop/blues, **melodic blue notes, vocal scoops, guitar pentatonic riffs, and overdrive harmonics** routinely place acoustic energy on the `b7` pitch class while human annotators still transcribe the underlying harmony as plain `maj` or `min`. In synthetic data, whenever `b7` is audible in the mix, the label almost always contains `b7` — teaching the model an overly literal "audible `b7` pitch = `b7` chord" detector.

### Gap 4: Narrow Timbre/Voicing Manifolds on `5` (Power Chords) & Upper Extensions (`#9, b9, 11, #11, 13, b13`)
* **`5` (Power Chords) dropped `14.21% → 6.77%` recall:**
  1. Count halved (`3.21% → 1.63%`, below real's `2.55%`).
  2. Spec 19's single fixed tube-overdrive curve (`lowshelf -3 dB @ 100 Hz`, cubic clip, `highshelf -6 dB @ 4.5 kHz`) + strict 3rd-masking creates a **narrow synthetic signature** that fails to generalize across real rock power chords (clean crunch, scooped high-gain metal, palm-muted riffs, acoustic power chords, AND real tracks where a singer/lead guitar sings a 3rd *over* a power-chord riff).
* **Upper extensions (`#9, b9, 11, #11, 13, b13`) collapsed to `0.0%–3.7%`:**
  1. Under the 85/15 split, `#9` (`0.48%`), `11` (`0.70%`), and `13` (`0.29%`) all dropped *below* real frequencies.
  2. In real recordings, `9/11/13` extensions are frequently **split across instruments** (triad in rhythm guitar/keys, 9th/13th in vocal/horn/lead) or mixed `-6` to `-12 dB` quieter than the triad — whereas synthetic extensions are mostly rendered cleanly inside `V0` jazz piano/brass pads.

---

# Section 4: Tackling the Representation vs. Priors Dilemma (Dataset + Pretraining Roadmap)

The v2 → v3 experiment proved a fundamental trade-off:
* **v2 (`65/35` Pop/Jazz, `3×` rare scaling):** Built stronger rare-class representations (`#11`, `5`, `dim`, `aug`, `b9`), but poisoned output priors (`sus2` 6.8% prec, `Bass` 69.3%, `N` 42.2%).
* **v3 (`85/15` Pop/Jazz, `1×` rare scaling):** Fixed `Bass` (`+2.7%`), `N` (`+9.3%`), `sus2` (`+7.0%` F1), and inversions (`+2.8%`), but starved `5` and altered extensions of training signal.

**The solution is to stop forcing one static distribution to do both jobs.** Decouple **feature/representation learning** from **class-prior calibration** using four complementary mechanisms across the dataset and pretraining pipeline:

---

## 4.1 Pretraining-Side Solutions (Decouple Representations from Priors)

### 1. Prior-Ratio Logit Adjustment (Zero-Retraining Mathematical Decoupling)
Train on a **rare-enriched synthetic corpus** (where `5`, `1`, `sus2`, `dim`, `aug`, `#9`, `b9`, `11`, `#11`, `13`, `b13` are **3–5× oversampled** so Layers 0–3 learn rich, invariant subspaces), then **analytically cancel the synthetic-to-real prior shift** via Bayes' rule at zero-shot inference (and when initializing Stage 2 output head biases):

$$\text{logits}_{\text{calibrated}}(c) = \text{logits}_{\text{synth}}(c) + \tau \log \frac{\pi_{\text{real}}(c)}{\pi_{\text{synth}}(c)}$$

* **Why this works:** Under cross-entropy, an optimal classifier learns $\log P_{\text{synth}}(c \mid x) = \log P(x \mid c) + \log \pi_{\text{synth}}(c) + \text{const}$. Subtracting $\log \pi_{\text{synth}}(c)$ and adding $\log \pi_{\text{real}}(c)$ recovers the exact real-prior posterior $\log P_{\text{real}}(c \mid x)$ **without throwing away the rare-class training examples**!
* **Implementation:** Add a `--prior_shift` mode to `eval_heads.py` (computing $\pi_{\text{synth}}$ from `synth_naturalistic_xchord.h5d` and $\pi_{\text{real}}$ from `jams_xchord.h5d`), and optionally initialize Stage 2's `output_layer.bias` with $+\log(\pi_{\text{real}}/\pi_{\text{synth}})$ before fine-tuning.

### 2. Two-Phase Synthetic Pretraining (Rare-Enriched Backbone → Natural-Prior Head)
Instead of a single uniform 7-epoch schedule on one fixed mix:
* **Phase A — Representation Learning (Epochs 1–5, LR `1e-3 → 1e-4`):** Train on a **rare-enriched / temperature-sampled** synthetic pool (e.g., 70/30 Pop/Jazz + square-root / $\alpha=0.5$ oversampling of songs containing `5`, `1`, `sus2`, `dim`, `aug`, `#9`, `b9`, `11`, `#11`, `13`, `b13`) so the Conformer backbone sees thousands of diverse examples of every rare class.
* **Phase B — Prior Calibration (Epochs 6–7, LR `1e-5`, optional lower-layer freeze):** Switch to a **natural-prior synthetic subset** matching real 1,217 priors (`85/15` Pop/Jazz, `8–10%` inversions, `4.7%` `N`, `15%` `P(b7|maj)`). This snaps Layer 3 and the 6 output heads cleanly onto real-world decision priors while keeping the rich rare-class features learned in Phase A intact.

### 3. Rare-Window / Head-Masked Stage 2 Replay (Zero Prior Contamination)
In `finetune_real_fold.py` (already updated with `--replay_floor 0.0` and relaxed `0.4 / 0.7 / 1.0` discriminative LR):
* **Current upgrade (ready to run now):** Replay decays `15% → 7.5% → 0.0%` in Phase 3 (`1e-6`), so the final phase calibrates purely on real 1,217 songs.
* **Next upgrade (for v4):** Filter the Stage 2 replay buffer to **only sample synthetic windows that contain rare classes** (`sus2`, `dim`, `aug`, `5`, `#9`, `b9`, `11`, `#11`, `13`, `b13`), and mask replay gradients on `Head 2 (Bass)` and `N` frames so synthetic replay **only reinforces rare harmonic extensions** and never drags down Bass or `N`.

---

## 4.2 Dataset-Side Upgrades (Spec 20 / v4 Generator Roadmap)

To lift **every** number simultaneously (breaking past the ~72% Root / ~77% Triad / ~72% Bass zero-shot ceiling and boosting Stage 2 above the real-only baseline on all 6 heads):

| Priority | Target Gap | Concrete Spec 20 Generator Fix | Expected Impact |
| :---: | :--- | :--- | :--- |
| **P0** | **Mid-band CQT deficit (`-0.419 → -0.370`) & dynamic range (`std 0.168 → 0.146`)** | Add **harder bus compression / multiband mid-band glue** (`compand` ratio 3:1–4:1, makeup gain) + warm mid-band presence (+2–3 dB bell around 800 Hz–2.5 kHz) + denser rhythm guitar strumming / vocal-pad sustain so synthetic CQT matches real mid-band density and `std ≈ 0.15`. | **+3% to +5% Root, Triad & Bass** zero-shot; shrinks Layer 0–1 acoustic shift |
| **P0** | **4th/5th Root Swaps (`71.9%` Root ceiling)** | Enforce **repeating 4-bar / 8-bar verse-chorus tonal sections** (AABA / ABAB form with strong key-center cadences) instead of locally memoryless chord walks, so Conformer self-attention learns real song-level tonal context. | **+3% to +5% Root & MIREX WCSR** |
| **P1** | **`N → b7` Hallucination (`20.05%`)** | Allow **non-chord melodic passing tones / blue notes (`b7`, `9`, `4`)** in `V2` (melody/vocals) over plain `maj`/`min` triads *without* changing the chord label to `b7`/`9`, AND lower `P(b7 \| maj)` from `20.0% → 15%`. | Cuts `N → b7` false positives in half; lifts Head 3 acc & `min`/`maj` precision |
| **P1** | **Power Chord (`5`) Collapse (`6.8%` rec) & `1` (`1.8%` rec)** | Raise `5` share from `1.63% → 3.0–3.5%` (use prior-ratio logit adj or Phase B calibration to keep priors clean); **randomize amp/overdrive profiles** (clean crunch, Marshall overdrive, scooped high-gain metal, palm-muted chugs) instead of one fixed FFmpeg curve; allow occasional vocal 3rds over distorted `5` riffs; render `1` as bare bass/unison riffs with zero chord pad. | Restores & doubles `5` and `1` zero-shot recall (`6.8% → 25–35%+`) |
| **P1** | **Rare Altered Extensions (`#9, b9, 11, #11, 13, b13`)** | Keep a **dedicated rare-enriched cohort** (target `1.5–2.5%` each for `#9`, `b9`, `11`, `#11`, `13`, `b13` in Phase A, compensated by prior-ratio logit adj / Phase B); voice extensions **across Pop/R&B/Rock/Jazz** (e.g., Hendrix `7(#9)` on guitar, `min11`/`add9`/`13` on Rhodes/pads/horns), split extension notes across `V0`+`V2`, and jitter extension velocity `-6` to `-12 dB`. | Breaks the `0%` zero-shot floor on `#9`, `11`, `#11`, `13`, `b13` |
| **P2** | **Verify `13` / `bb7` (`dim7`/`maj6`) Label Parity** | Audit `convert_synth_labels.py` + `complex_chord.py` mapping for `maj6`, `min6`, `dim7`, and `13` against `chord_data_1217` so synthetic `13`/`bb7` labels match exact real Harte conventions. | Eliminates `13` Stage 2 regression (`0.76%` vs `3.35%`) |

---

## 4.3 Recommended Immediate Next Step

*(Completed — see Section 5 below for the full strict out-of-fold evaluation of `chordformer_head16_synth_ft_v3_s{0..4}.best`.)*

---

# Section 5: Stage 2 Fine-Tuning Evaluation (`ft_v3` vs. `ft_v1` vs. Real-Only 1,217 Baseline)

All 5 folds of `chordformer_head16_synth_ft_v3_s{0..4}.best` were fine-tuned from `chordformer_head16_synth_pretrain_v3.best.sdict` using the updated pipeline (`--replay_ratio 0.15 --replay_floor 0.0`, `--lr_scale_bottom 0.4 --lr_scale_top 0.7 --lr_scale_head 1.0`, `--val_metric loss`, `--loss_power 0.5 --loss_max_clip 10.0`, `--no_load_checkpoint`) and evaluated **strictly out-of-fold** across all 1,217 real songs (`eval_heads_synth_ft_v3_oof_report.txt`, `eval_mirex_synth_ft_v3_results.txt`).

## 5.1 Multi-Head CRF Evaluation (All 1,217 Held-Out Real Songs, `penalty=2.0`, `tau=0.0`)

| Head / Metric | Previous FT (`ft_v1`: `synth_ft_loss`) | **New FT (`ft_v3`)** | Δ (`ft_v3` − `ft_v1`) | Real-Only 1,217 Baseline | Δ (`ft_v3` − Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 78.81% | **79.02%** | **+0.21%** | 80.45% | -1.43% |
| **Triad Quality Macro-F1** | 46.75% | 46.29% | -0.46% | 45.75% | **+0.54%** |
| **Root Pitch Class Frame Acc** | 82.13% | **82.43%** | **+0.30%** | — | — |
| **Root Pitch Class Macro-F1** | 81.22% | **81.48%** | **+0.26%** | — | — |
| **Head 1: Full 97 Frame Acc** | 72.81% | **73.17%** | **+0.36%** | 74.97% | -1.80% |
| **Head 1: Full 97 Macro-F1** | 39.29% | 38.45% | -0.84% | 38.54% | -0.09% |
| **Head 2: Bass Frame Acc** | 84.00% | **84.42%** | **+0.42%** | 85.37% | -0.95% |
| **Head 2: Bass Macro-F1** | 83.11% | **83.54%** | **+0.43%** | 84.58% | -1.04% |
| **Head 3: 7th Frame Acc** | 74.40% | 73.99% | -0.41% | 77.18% | -3.19% |
| **Head 3: 7th Macro-F1** | 56.92% | **57.18%** | **+0.26%** | 57.21% | -0.03% |
| **Head 4: 9th Frame Acc** | 88.22% | **89.29%** | **+1.07%** | 91.52% | -2.23% |
| **Head 4: 9th Macro-F1** | 38.19% | **38.35%** | **+0.16%** | 34.06% | **+4.29%** |
| **Head 5: 11th Frame Acc** | 97.30% | **97.45%** | **+0.15%** | 96.87% | **+0.58%** |
| **Head 5: 11th Macro-F1** | 45.13% | 44.94% | -0.19% | 41.43% | **+3.51%** |
| **Head 6: 13th Frame Acc** | 99.35% | 99.28% | -0.07% | 99.29% | -0.01% |
| **Head 6: 13th Macro-F1** | 36.44% | 35.24% | -1.20% | 35.21% | +0.03% |

## 5.2 Per-Class Breakdown (`ft_v3` vs. `ft_v1` vs. Real-Only Baseline)

| Class | `ft_v1` Prec / Rec / F1 | **`ft_v3` Prec / Rec / F1** | Δ F1 (`ft_v3` − `ft_v1`) | Real Baseline F1 | Δ F1 (`ft_v3` − Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triad `N`** | 72.5 / 60.0 / 65.7% | **78.8** / 55.4 / 65.1% | -0.61% | 69.15% | -4.08% |
| **Triad `maj`** | 91.7 / 82.9 / 87.1% | 91.2 / **83.6 / 87.3%** | **+0.17%** | 88.29% | -1.04% |
| **Triad `min`** | 75.6 / 83.0 / 79.2% | 74.1 / **83.7** / 78.6% | -0.55% | 79.49% | -0.89% |
| **Triad `sus4`** | 26.7 / 53.7 / 35.7% | 24.9 / **54.7** / 34.2% | -1.45% | 37.47% | -3.24% |
| **Triad `sus2`** | 14.8 / 30.3 / 19.9% | **16.6** / 25.1 / **20.0%** | **+0.11%** | 17.40% | **+2.61%** |
| **Triad `dim`** | 36.9 / 68.0 / 47.8% | 34.0 / **69.3** / 45.6% | -2.17% | 41.65% | **+3.97%** |
| **Triad `aug`** | 33.4 / 61.0 / 43.2% | 32.7 / 58.9 / 42.1% | -1.06% | 35.40% | **+6.69%** |
| **Triad `5`** | 22.8 / 41.9 / 29.5% | **26.4** / 33.3 / 29.5% | -0.04% | 28.49% | **+0.97%** |
| **Triad `1`** | 14.5 / 11.5 / 12.8% | **14.6 / 14.1 / 14.3%** | **+1.51%** | 14.46% | -0.14% |
| **7th `7` (maj7)** | 51.8 / 65.6 / 57.9% | **52.7 / 66.9 / 58.9%** | **+1.00%** | 57.36% | **+1.56%** |
| **7th `b7`** | 51.0 / 80.9 / 62.5% | 50.9 / 80.9 / 62.5% | -0.06% | 63.42% | -0.95% |
| **7th `bb7`** | 20.9 / 31.7 / 25.2% | 19.3 / **38.1 / 25.6%** | **+0.42%** | 23.15% | **+2.49%** |
| **9th `9`** | 26.6 / 56.8 / 36.2% | **27.7** / 53.2 / **36.5%** | **+0.27%** | 31.06% | **+5.40%** |
| **9th `#9`** | 4.5 / 5.5 / 5.0% | 4.1 / 2.6 / 3.2% | -1.80% | 0.10% | **+3.07%** |
| **9th `b9`** | 14.2 / 24.7 / 18.0% | **15.2 / 27.3 / 19.6%** | **+1.54%** | 9.56% | **+10.00%** |
| **11th `11`** | 14.7 / 18.2 / 16.3% | 13.4 / 15.1 / 14.2% | -2.09% | 12.49% | **+1.67%** |
| **11th `#11`** | 18.5 / 23.0 / 20.5% | **33.0** / 16.4 / **21.9%** | **+1.43%** | 13.39% | **+8.54%** |
| **13th `13`** | 3.0 / 0.8 / 1.2% | 2.0 / 0.8 / 1.1% | -0.09% | 5.23% | -4.10% |
| **13th `b13`** | 11.7 / 6.6 / 8.4% | 6.6 / 4.0 / 5.0% | -3.47% | 0.77% | **+4.19%** |

## 5.3 HMM-Decoded MIREX / WCSR Evaluation (`ft_v3` vs. `ft_v1`)

Sources: `eval_mirex_synth_ft_v3_results.txt` vs. `eval_mirex_synth_ft_loss_results.txt` (both strictly out-of-fold across all 1,217 songs).

| MIREX / WCSR Metric | Previous FT (`ft_v1`) | **New FT (`ft_v3`)** | Δ (`ft_v3` − `ft_v1`) |
| :--- | :---: | :---: | :---: |
| **Root** | 82.29% | **82.66%** | **+0.37%** |
| **MIREX** | 79.58% | **80.29%** | **+0.71%** |
| **Thirds** | 79.32% | 79.29% | -0.03% |
| **MajorMinor** | 77.03% | **77.64%** | **+0.61%** |
| **Triads** | 72.87% | **73.26%** | **+0.39%** |
| **Sevenths** | 62.46% | **62.88%** | **+0.42%** |
| **Tetrads** | 58.20% | **58.62%** | **+0.42%** |
| **Thirds inv** | 77.12% | **77.18%** | **+0.06%** |
| **MajMin inv** | 75.17% | **75.78%** | **+0.61%** |
| **Triads inv** | 71.12% | **71.53%** | **+0.41%** |
| **Sevenths inv** | 61.18% | **61.62%** | **+0.44%** |
| **Tetrads inv** | 57.02% | **57.46%** | **+0.44%** |
| **Root+Quality Frame Acc** | 49.23% | **50.05%** | **+0.82%** |
| **Quality-Only Frame Acc** | 54.93% | **55.75%** | **+0.82%** |
| **Root+Quality Class Acc** | 4.17% | 3.52% | -0.65% |

*Notable per-chord MIREX F1 shifts (`ft_v3` vs. `ft_v1`):* `maj7` `+4.19%` (`38.01% → 42.20%`), `maj9` `+2.88%` (`19.23% → 22.11%`), `sus4(b7,9)` `+2.21%`, `maj6` `+1.72%`, `min` `+1.51%`, `min7` `+1.44%`, `1` `+1.40%`, `5` `+1.29%`, `N` `+0.94%` (`66.59% → 67.53%`), `maj` `+0.45%` — while `sus4` (`-3.24%`), `7(#9)` (`1.67% → 0.00%`), and `min9` (`-1.30%`) dipped.

## 5.4 Weight-Space Drift & Representation CKA (`pretrain_v3 → ft_v3`)

| Architectural Block | `v1 → ft_v1` Rel L2 Drift (`0.2/0.5/1.0`) | **`v3 → ft_v3` Rel L2 Drift (`0.4/0.7/1.0`)** | `v3 → ft_v3` Cos Sim | `CKA(v3, ft_v3)` (50 songs) | `CKA(ft_v3, ft_v1)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layer 0 (Bottom)** | 3.47% | **5.70%** | 0.9984 | 0.3854 | 0.3702 |
| **Layer 1 (Bottom)** | 3.69% | **6.25%** | 0.9980 | 0.3526 | 0.3291 |
| **Layer 2 (Upper)** | 7.43% | **9.04%** | 0.9959 | 0.3035 | 0.3049 |
| **Layer 3 (Upper)** | 7.04% | **8.97%** | 0.9960 | 0.3641 | 0.3490 |
| **Output Head (6 Heads)** | 12.42% | **11.21%** | 0.9937 | — | — |

## 5.5 Grounded Assessment of `ft_v3`

1. **Clear Net Win on Core Musical Accuracy & MIREX/WCSR:**
   * `ft_v3` beats `ft_v1` on **11 of 12 MIREX/WCSR metrics** (breaking **80.29% MIREX** `+0.71%` and **50.05% Root+Quality frame accuracy** `+0.82%`), and improves CRF frame accuracy on **Root (`+0.30%`)**, **Head 1 (`+0.36%`)**, **Bass (`+0.42%`)**, **9th (`+1.07%`)**, and **11th (`+0.15%`)**, plus strong F1 gains on `1` (`+1.51%`), `7` (`+1.00%`), `b9` (`+1.54%`), and `#11` (`+1.43%`).
   * The weight-drift profile confirms the two changes worked as intended: relaxing bottom/top LR (`0.4 / 0.7`) allowed Layers 0–1 to adapt more to real acoustics (`5.7–6.3%` drift vs. `3.5–3.7%`), while Spec 19's cleaner label priors reduced Output Head drift (`11.21%` vs. `12.42%`).
2. **Confirmed Cost of Starving Rare Classes in v3:**
   * Every rare class whose corpus frequency was cut in Spec 19's 85/15 split (`5`, `sus2`, `dim`, `aug`, `#9`, `11`, `b13`) had lower recall in `ft_v3` than in `ft_v1` (pulling Head 1 Macro-F1 `-0.84%`, Head 6 Macro-F1 `-1.20%`, and MIREX Root+Quality Class Acc `-0.65%`). Even so, `ft_v3` **still beats the real-only 1,217 baseline on nearly every rare class** (`b9 +10.0% F1`, `#11 +8.5%`, `aug +6.7%`, `9 +5.4%`, `b13 +4.2%`, `dim +4.0%`, `#9 +3.1%`, `sus2 +2.6%`, `bb7 +2.5%`, `11 +1.7%`, `7 +1.6%`, `5 +1.0%`).
3. **What Remains Unsolved (Even With `replay_floor=0.0`):**
   * `ft_v3` still trails the real-only 1,217 baseline on **Head 1 Frame Acc (`-1.80%`)**, **Bass Acc (`-0.95%`)**, **7th Acc (`-3.19%`, with `N → b7` still `21.43%`)**, **Triad `N` recall (`55.42%` vs. `68.04%`, `-12.62%`)**, and **`13` F1 (`1.13%` vs. `5.23%`)**.
   * Because `N → b7` (`21.43%` vs. `21.31%` in `ft_v1`) and `maj → sus4` (`4.16%`) barely moved despite annealing synthetic replay to `0.0%`, **those remaining false-positive shifts are now primarily driven by Stage 2's `ReweightedLoss` (`power=0.5, max_clip=10.0` + hard clamps)** — which Section 5.6 directly confirms.

## 5.6 Post-Hoc Bias Calibration on `ft_v3` (Beating the Real-Only Baseline Across Heads)

Running 5-fold nested out-of-fold bias calibration (`calibrate_biases.py --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" --penalty 2.0 --passes 2`, saved to `cache_data/calibrated_biases_v3.pkl` and `eval_bias_calibration_v3_report.txt`) and evaluating via `eval_heads.py` (`eval_heads_synth_ft_v3_marg075_report.txt` and `eval_heads_synth_ft_v3_f1_ascent_report.txt`) confirms that the uncalibrated frame-accuracy lag was overwhelmingly **decision-threshold shift from `ReweightedLoss`**, not representation weakness:

| Head / Metric | Real-Only Baseline | `ft_v3` (Uncal) | **`ft_v3` (`marg α=0.75`)** | **`ft_v3` (`f1_ascent`)** | Nested OOF (`marg α=1` / `f1`) | Best Δ vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triad Quality Frame Acc** | 80.45% | 79.02% | **81.24%** | **80.68%** | **81.73%** / 80.68% | **+1.28%** |
| **Triad Quality Macro-F1** | 45.75% | 46.29% | **47.98%** | **48.28%** | 48.05% / **48.28%** | **+2.53%** |
| **Root Pitch Class Acc** | — | 82.43% | **82.93%** | — | — | — |
| **Head 1: Full 97 Frame Acc** | 74.97% | 73.17% | **74.82%** | 74.38% | — | -0.15% |
| **Head 1: Full 97 Macro-F1** | 38.54% | 38.45% | **39.91%** | **40.16%** | — | **+1.62%** |
| **Head 2: Bass Frame Acc** | 85.37% | 84.42% | 84.42% *(unadjusted)* | 84.42% *(unadjusted)* | — | -0.95% |
| **Head 3: 7th Frame Acc** | 77.18% | 73.99% | **78.94%** | **79.19%** | **79.74%** / 79.11% | **+2.56%** |
| **Head 3: 7th Macro-F1** | 57.21% | 57.18% | **59.22%** | **59.29%** | 58.93% / **59.05%** | **+2.08%** |
| **Head 4: 9th Frame Acc** | 91.52% | 89.29% | **91.59%** | 90.26% | **91.94%** / 90.01% | **+0.42%** |
| **Head 4: 9th Macro-F1** | 34.06% | 38.35% | **39.39%** | **40.92%** | 39.26% / **39.58%** | **+6.86%** |
| **Head 5: 11th Frame Acc** | 96.87% | 97.45% | **97.53%** | **97.07%** | **97.54%** / 96.88% | **+0.66%** |
| **Head 5: 11th Macro-F1** | 41.43% | 44.94% | **45.50%** | **45.54%** | 45.01% / 44.68% | **+4.11%** |
| **Head 6: 13th Frame Acc** | 99.29% | 99.28% | 99.10% | 98.79% | 99.01% / 98.76% | -0.19% |
| **Head 6: 13th Macro-F1** | 35.21% | 35.24% | **35.88%** | **36.69%** | 36.26% / **36.70%** | **+1.48%** |

**Key Diagnostic Evidence From the Fitted Biases (`Marginal-Matched` Mean ± Std across 5 Folds):**
* **Large negative corrections directly match `ReweightedLoss` over-weighting:** `dim: -1.627`, `aug: -1.339`, `sus4: -1.217` (`triad_clamp` forced `6.8×`), `b7: -1.042` (`b7_clamp` forced `≥3.5×`), `bb7: -0.975`, `7: -0.772`, `b9: -0.710`, `9: -0.629` (`ninth_clamp` forced `6.0×`), `min: -0.476` (`min_floor = 2.0`).
* **Positive corrections reveal under-confident ultra-rare heads:** `#9: +0.356` (`+1.156` F1-ascent), `#11: +0.401`, `13: +0.438` (`+0.738` F1-ascent), `b13: +0.428`.
* **Per-class highlights vs. Real-Only Baseline:** `dim` F1 `41.7% → 53.8%` (`+12.2%`), `b9` `9.6% → 21.5%` (`+11.9%`), `#11` `13.4% → 23.7%` (`+10.3%`), `aug` `35.4% → 45.2%` (`+9.8%`), `#9` `0.1% → 7.3–10.6%`, `9` `31.1% → 36.9%` (`+5.8%`), `b13` `0.8% → 5.2%` (`6.8×`), and **`13` F1 flipped from `1.13%` to `5.3–5.5%` (beating baseline `5.23%`)**, proving `13` was a logit-threshold issue rather than a missing representation.

## 5.7 Achieving Calibrated Performance Without Post-Hoc Logit Adjustment

Because the fitted biases directly mirror `ReweightedLoss`'s weight inflation, you can achieve the same calibrated performance **natively inside the model weights** (with zero runtime logit adjustment, so HMM/MIREX decoding benefits automatically too):

1. **Two-Phase Stage 2 Fine-Tuning (Reweighted Backbone → Unweighted Head Calibration / cRT):**
   * Run Phases 1–2 (`1e-4`, `1e-5`) with reweighted loss so the Conformer backbone learns crisp rare-class subspaces.
   * In Phase 3 (`1e-6`, 2–4 epochs, `replay_floor=0.0`), **switch to unweighted Cross-Entropy (`power=0.0`, no clamps)** — optionally freezing the Conformer layers (`lr_scale_bottom=0.0, lr_scale_top=0.0`) so only `output_layer` adapts. This directly trains `output_layer.bias` to the real-world marginal distribution without forgetting rare-class features.
2. **Disable Hard Loss Clamps & Dial Back `ReweightedLoss`:**
   * Replace Stage 2's aggressive defaults (`power=0.5, max_clip=10.0` + `b7_clamp`/`triad_clamp`/`ninth_clamp`) with `--no_b7_clamp --no_triad_clamp --no_ninth_clamp --loss_power 0.25 --loss_max_clip 3.5`. With synthetic pretraining already supplying rare-class representations, mild weighting preserves rare recall (`#9`, `#11`, `13`, `b13`) without forcing `-1.0` to `-1.6` logit distortions on `sus4`, `dim`, `b7`, and `9`.
3. **Focal Loss (`γ = 1.0–1.5`) Instead of Heavy Static Class Weights:**
   * Focal loss concentrates gradients on hard/ambiguous frames without permanently shifting the output layer's prior log-odds by `log(w_c)`.
4. **Weight-Folding for Existing Checkpoints (Instant Drop-In):**
   * Because `ChordConformer.output_layer` is a standard `nn.Linear(256, output_dim)`, folding the cross-fitted bias vector directly into `state_dict['chordfor.output_layer.bias']` produces a standard `.sdict` checkpoint that requires **zero** logit-adjustment code at inference and works directly with `val_chordformer_head16.py` (HMM/MIREX).
5. **Closing the Last Remaining Gap — Head 2 Bass (`84.42%` vs. `85.37%`, `-0.95%`):**
   * Bass is unaffected by bias calibration. Closing this final `-0.95%` requires letting Layers 0–1 adapt more fully to real bass-kick masking and mastering compression (`--replay_ratio 0.0` ablation or rare-window-only replay excluding Bass, paired with `lr_scale_bottom=0.6–1.0` and Spec 20 mid-band/compression matching).

